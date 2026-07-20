#!/usr/bin/env python3
"""LPU simulation pipeline (non-viz).

Parses lpu.log into RunInsts, builds a dependency DAG, runs transitive
reduction, dispatches per-unit translators, and stitches the resulting sim
groups together.

Public surface:
    parse_log(path)              -> List[RunInst]
    build_deps(insts)            -> None (fills inst.deps)
    build_sim_commands(insts)    -> list of (gid, pre_group, cmd_list) for sim.sim
    run_sim_pipeline(log, yaml)  -> latency

Visualization (make_html and related) lives in viz/dep_viz.py.
"""

from __future__ import annotations
import os, re, sys, importlib
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Set

_LPU_DIR = os.path.dirname(os.path.abspath(__file__))
if _LPU_DIR not in sys.path:
    sys.path.insert(0, _LPU_DIR)

# ── constants ────────────────────────────────────────────────────────────────

UNIT_MAP: Dict[int, str] = {0: 'LD', 1: 'ST', 2: 'MM', 3: 'PVPU', 4: 'RS', 5: 'DMA'}
UNIT_ID: Dict[str, int] = {v: k for k, v in UNIT_MAP.items()}
UNIT_ORDER = ['LD', 'ST', 'MM', 'PVPU', 'RS', 'DMA']

_TRANSLATOR_MODULES = {
    'MM':   'translators.mm',
    'LD':   'translators.ld',
    'ST':   'translators.st',
    'PVPU': 'translators.pvpu',
    'RS':   'translators.rs',
}


# ── data model ───────────────────────────────────────────────────────────────

class RunInst:
    """One hardware run instruction with its preceding config instructions."""

    def __init__(
        self,
        inst_num: int,
        unit_type: str,
        run_num: int,
        run_params: Dict[str, str],
        configs: List[Tuple[str, Dict[str, str]]],
        coresyncs: List[Dict],
    ):
        self.inst_num = inst_num
        self.unit_type = unit_type
        self.run_num = run_num
        self.run_params = run_params
        self.configs = configs
        self.coresyncs = coresyncs
        self.deps: List[Tuple[str, int]] = []

    @property
    def node_id(self) -> str:
        return f"{self.unit_type}_{self.run_num}"


# ── log parser ───────────────────────────────────────────────────────────────

_LINE_RE = re.compile(r'\[RCore0\] LPU Inst Number:\s*(\d+)\s+(\w+):\s*(.*)')
_RUN_RE = re.compile(r'Run(LD|ST|MM|PVPU|RS|DMA)$')
_CFG_RE = re.compile(r'Config(LD|ST|MM|PVPU|RS|DMA)')


def _parse_kv(s: str) -> Dict[str, str]:
    return {m.group(1): m.group(2) for m in re.finditer(r'(\w+)=([^\s,]+)', s)}


def parse_log(path: Path) -> List[RunInst]:
    """Parse a lpu.log file and return run instructions in program order."""
    path = Path(path)
    pending_cfg: Dict[str, List] = defaultdict(list)
    pending_sync: Dict[int, List] = defaultdict(list)
    insts: List[RunInst] = []

    with open(path, errors='replace') as f:
        for line in f:
            m = _LINE_RE.match(line.strip())
            if not m:
                continue
            inst_num = int(m.group(1))
            name = m.group(2)
            params = _parse_kv(m.group(3))

            run_m = _RUN_RE.match(name)
            if run_m:
                ut = run_m.group(1)
                uid = UNIT_ID[ut]
                rn = int(params.get(f'Run{ut}_Num', 0))
                if rn == 0:
                    pending_cfg[ut].clear()
                    pending_sync[uid].clear()
                    continue
                insts.append(RunInst(
                    inst_num=inst_num,
                    unit_type=ut,
                    run_num=rn,
                    run_params=params,
                    configs=list(pending_cfg[ut]),
                    coresyncs=list(pending_sync[uid]),
                ))
                pending_cfg[ut].clear()
                pending_sync[uid].clear()
                continue

            cfg_m = _CFG_RE.match(name)
            if cfg_m:
                ut = cfg_m.group(1)
                pending_cfg[ut].append((name, params))
                continue

            if name == 'CoreSync':
                eid = int(params.get('executor', 0))
                pending_sync[eid].append({
                    'target':   int(params.get('target',   0)),
                    'executor': int(params.get('executor', 0)),
                    'count':    int(params.get('count',    0)),
                })

    return insts


# ── dependency graph ─────────────────────────────────────────────────────────

def build_deps(insts: List[RunInst]) -> None:
    """Fill inst.deps from CoreSync annotations.
    Skips count=0 and same-unit self-deps (latter is covered by implicit order).
    """
    for inst in insts:
        for cs in inst.coresyncs:
            target_id = cs['target']
            executor_id = cs['executor']
            count = cs['count']
            if count == 0:
                continue
            if target_id == executor_id:
                continue
            if target_id not in UNIT_MAP:
                continue
            inst.deps.append((UNIT_MAP[target_id], count))


def transitive_reduce(
    node_ids: List,
    preds: Dict,
    succs: Dict,
) -> Set[Tuple]:
    """Return the set of edges that are NOT redundant in the given DAG."""
    keep: Set[Tuple] = set()
    for u in node_ids:
        reachable_multi: Set = set()
        for v in list(succs[u]):
            visited: Set = set()
            stack = list(succs[v])
            while stack:
                w = stack.pop()
                if w in visited or w == u:
                    continue
                visited.add(w)
                reachable_multi.add(w)
                stack.extend(succs[w])
        for v in succs[u]:
            if v not in reachable_multi:
                keep.add((u, v))
    return keep


def _reduced_predecessors(
    insts: List[RunInst],
) -> Dict[Tuple[str, int], List[Tuple[str, int]]]:
    """(unit_type, run_num) -> list of predecessor keys, post transitive reduction.

    DAG combines implicit same-unit seq edges and explicit CoreSync edges
    (RunInst.deps, set by build_deps).
    """
    node_ids: List[Tuple[str, int]] = [(i.unit_type, i.run_num) for i in insts]
    preds: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {n: set() for n in node_ids}
    succs: Dict[Tuple[str, int], List[Tuple[str, int]]] = {n: [] for n in node_ids}

    def add_edge(src, dst):
        if src != dst and src in preds and dst in preds and src not in preds[dst]:
            preds[dst].add(src)
            succs[src].append(dst)

    by_unit: Dict[str, List[RunInst]] = defaultdict(list)
    for inst in insts:
        by_unit[inst.unit_type].append(inst)
    # Same-unit sequencing edges. Must be preserved through transitive
    # reduction: LD/ST FIFO contracts require the previous inst of that unit
    # to fully drain before the next config(), and an indirect path through
    # another unit (e.g. LD_1 → MM_X → LD_2) does NOT enforce that even
    # though it's logically transitively reachable.
    seq_edges: Set[Tuple[Tuple[str, int], Tuple[str, int]]] = set()
    for unit_insts in by_unit.values():
        s = sorted(unit_insts, key=lambda i: i.run_num)
        for prev, curr in zip(s, s[1:]):
            src = (prev.unit_type, prev.run_num)
            dst = (curr.unit_type, curr.run_num)
            seq_edges.add((src, dst))
            add_edge(src, dst)

    inst_idx = {(i.unit_type, i.run_num): i for i in insts}
    for inst in insts:
        for (ttype, count) in inst.deps:
            src = inst_idx.get((ttype, count))
            if src:
                add_edge((src.unit_type, src.run_num),
                         (inst.unit_type, inst.run_num))

    reduced = transitive_reduce(node_ids, preds, succs) | seq_edges

    result: Dict[Tuple[str, int], List[Tuple[str, int]]] = {n: [] for n in node_ids}
    for (src, dst) in reduced:
        result[dst].append(src)
    return result


# ── sim command builder ──────────────────────────────────────────────────────

def build_sim_commands(
    insts: List[RunInst],
) -> Tuple[List[Tuple[int, list, list]], Dict[int, Tuple[str, int, int]]]:
    """Translate RunInsts into a flat list of simulator groups.

    For each RunInst with a registered translator we:
      1. Compute predecessor group_ids from the reduced DAG
      2. Call translators.<unit>.translate(inst, gid_base, cross_lpu_pre_groups)
      3. Extend the flat group list

    Cross-LPU dependencies are carried via each tuple's pre_group list;
    intra-inst ordering stays in cmd_list via LEVEL.BARRIER items.

    Returns (commands, gid_to_meta) where gid_to_meta maps each gid to
    (unit_type, run_num, pos_in_inst). The viz uses pos_in_inst to merge
    same-role groups across RunInsts of the same unit (which the same-unit
    seq edges guarantee are time-disjoint).
    """
    translator_cache: Dict[str, object] = {}

    def get_translator(unit_type: str):
        if unit_type not in _TRANSLATOR_MODULES:
            return None
        if unit_type not in translator_cache:
            translator_cache[unit_type] = importlib.import_module(
                _TRANSLATOR_MODULES[unit_type]
            )
        return translator_cache[unit_type]

    reduced_preds = _reduced_predecessors(insts)
    lpu_to_groups: Dict[Tuple[str, int], List[int]] = {}
    all_groups: List[Tuple[int, list, list]] = []
    gid_to_meta: Dict[int, Tuple[str, int, int]] = {}
    gid_base = 0
    skipped: Dict[str, int] = defaultdict(int)

    for inst in insts:
        mod = get_translator(inst.unit_type)
        if mod is None:
            skipped[inst.unit_type] += 1
            continue

        cross_lpu_pre: List[int] = []
        for pred_key in reduced_preds.get((inst.unit_type, inst.run_num), []):
            cross_lpu_pre.extend(lpu_to_groups.get(pred_key, []))

        groups, gids, gid_base = mod.translate(
            inst, gid_base, cross_lpu_pre_groups=cross_lpu_pre,
        )
        all_groups.extend(groups)
        lpu_to_groups[(inst.unit_type, inst.run_num)] = gids
        for pos, gid in enumerate(gids):
            gid_to_meta[gid] = (inst.unit_type, inst.run_num, pos)

    if skipped:
        for ut, n in skipped.items():
            print(f'WARN: {n} {ut} inst(s) skipped (no translator)', file=sys.stderr)

    return all_groups, gid_to_meta


# ── end-to-end driver ────────────────────────────────────────────────────────

def run_sim_pipeline(log_path, config_yaml: str, silent: bool = True,
                     limit: int = None, profile: bool = False,
                     sim_verify: bool = False, viz_html: str = None,
                     status: bool = True):
    """End-to-end: parse log, translate to sim commands, configure and run sim.

    Args:
        log_path:    path to lpu.log
        config_yaml: sim yaml config path
        silent:      pass-through to sim()
        limit:       if set, only the first `limit` RunInsts are kept (any type)
        profile:     if True, sim() prints per-segment timing breakdown
        sim_verify:  if True, do not force SimConfig.ch=1 (required for LD path)
        viz_html:    if set, capture per-issue records and render HTML to this path
        status:      print phase markers (parse / deps / translate / sim / viz)
                     to stderr with elapsed wall time. Default True.
    """
    import time
    from sim import sim
    from tools import SimConfig

    t0 = time.perf_counter()
    def _say(msg):
        if status:
            print(f"[+{time.perf_counter()-t0:5.1f}s] {msg}", file=sys.stderr)

    log_path = Path(log_path)
    _say(f"parsing {log_path}")
    insts = parse_log(log_path)
    if limit is not None:
        insts = insts[:limit]
        _say(f"  parsed {len(insts)} RunInsts (limited from input)")
    else:
        _say(f"  parsed {len(insts)} RunInsts")

    _say("building dependency DAG")
    build_deps(insts)

    _say("translating to sim cmds")
    commands, gid_to_meta = build_sim_commands(insts)
    total_cmds = sum(len(g[2]) for g in commands)
    _say(f"  -> {len(commands)} sim groups, {total_cmds} cmds total")

    _say(f"loading sim config {config_yaml}")
    SimConfig.read_from_yaml(config_yaml)
    viz_records = [] if viz_html else None
    _say("running sim" + (" (capturing viz records)" if viz_html else ""))
    latency = sim(commands, silent=silent, profile=profile, sim_verify=sim_verify,
                  viz_records=viz_records)
    _say(f"  -> latency = {latency}")
    if viz_html:
        _say(f"rendering viz to {viz_html}")
        from visualize_log import from_runtime_records, render
        rows, _, _ = from_runtime_records(viz_records)
        render(rows, viz_html, gid_to_meta=gid_to_meta)
        _say(f"  -> done")
    return latency
