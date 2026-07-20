#!/usr/bin/env python3
"""LPU Instruction Dependency Visualizer.

Renders a parsed RunInst list as an interactive standalone HTML dependency
graph.  Parsing, build_deps and transitive-reduction come from
lpu_sim/pipeline.py.

Public entry points:
    make_html(insts, title, grouped=False, companion_href='')  -> str
    render(log_path, open_html=False)                          -> [Path, Path]
"""

from __future__ import annotations
import json, os, sys, textwrap
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple, Set

_LPU_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LPU_DIR not in sys.path:
    sys.path.insert(0, _LPU_DIR)

from pipeline import (  # noqa: E402
    RunInst, UNIT_MAP, UNIT_ORDER,
    parse_log, build_deps, transitive_reduce,
)


# ── viz-only constants ──────────────────────────────────────────────────────

UNIT_COLORS = {
    'LD':   '#4299E1',
    'ST':   '#48BB78',
    'MM':   '#F56565',
    'PVPU': '#ED8936',
    'RS':   '#9F7AEA',
    'DMA':  '#A0AEC0',
}


# ── viz-only graph helpers ──────────────────────────────────────────────────

def compute_groups(
    insts: List[RunInst],
) -> Tuple[List[List[RunInst]], Dict[str, int]]:
    """Group consecutive same-unit instructions sharing identical cross-unit
    incoming deps.  A new group starts whenever the dep-set changes or there
    is a gap in run_num.
    """
    by_unit: Dict[str, List[RunInst]] = defaultdict(list)
    for inst in insts:
        by_unit[inst.unit_type].append(inst)

    all_groups: List[List[RunInst]] = []
    inst_to_group: Dict[str, int] = {}

    for unit_type, unit_insts in by_unit.items():
        unit_insts_sorted = sorted(unit_insts, key=lambda x: x.run_num)

        def cross_key(inst: RunInst, ut=unit_type) -> frozenset:
            return frozenset(d for d in inst.deps if d[0] != ut)

        i = 0
        while i < len(unit_insts_sorted):
            key = cross_key(unit_insts_sorted[i])
            j = i + 1
            while (
                j < len(unit_insts_sorted)
                and unit_insts_sorted[j].run_num == unit_insts_sorted[j - 1].run_num + 1
                and cross_key(unit_insts_sorted[j]) == key
            ):
                j += 1
            group = unit_insts_sorted[i:j]
            idx = len(all_groups)
            all_groups.append(group)
            for inst in group:
                inst_to_group[inst.node_id] = idx
            i = j

    return all_groups, inst_to_group


def recompute_groups_after_reduction(
    insts: List[RunInst],
    groups: List[List[RunInst]],
    inst_to_group: Dict[str, int],
    reduced_edges: Set[Tuple[int, int]],
) -> Tuple[List[List[RunInst]], Dict[str, int]]:
    """After transitive reduction, merge same-unit groups whose cross-unit
    incoming/outgoing edges are covered by the chain.

    Merge conditions:
      1) same unit type, contiguous run_num
      2) in-edge-safe : cur's cross-unit preds ⊆ chain-first's cross-unit preds
      3) out-edge-safe: chain's cross-unit succs ⊆ cur's cross-unit succs
    """
    n = len(groups)

    g_in_cross: Dict[int, Set[int]] = {i: set() for i in range(n)}
    g_out_cross: Dict[int, Set[int]] = {i: set() for i in range(n)}

    for (src, dst) in reduced_edges:
        if src == dst:
            continue
        src_ut = groups[src][0].unit_type
        dst_ut = groups[dst][0].unit_type
        if src_ut != dst_ut:
            g_in_cross[dst].add(src)
            g_out_cross[src].add(dst)

    groups_by_unit: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        groups_by_unit[g[0].unit_type].append(idx)

    new_groups: List[List[RunInst]] = []
    new_inst_to_group: Dict[str, int] = {}

    for gidxs in groups_by_unit.values():
        if not gidxs:
            continue
        gidxs_sorted = sorted(gidxs, key=lambda idx: groups[idx][0].run_num)

        chains: List[List[int]] = []
        current_chain = [gidxs_sorted[0]]

        for i in range(1, len(gidxs_sorted)):
            prev_idx = current_chain[-1]
            curr_idx = gidxs_sorted[i]
            prev_g = groups[prev_idx]
            curr_g = groups[curr_idx]

            if curr_g[0].run_num != prev_g[-1].run_num + 1:
                chains.append(current_chain)
                current_chain = [curr_idx]
                continue

            chain_first_idx = current_chain[0]
            if not (g_in_cross[curr_idx] <= g_in_cross[chain_first_idx]):
                chains.append(current_chain)
                current_chain = [curr_idx]
                continue

            chain_out = set()
            for idx in current_chain:
                chain_out |= g_out_cross[idx]
            if not (chain_out <= g_out_cross[curr_idx]):
                chains.append(current_chain)
                current_chain = [curr_idx]
                continue

            current_chain.append(curr_idx)

        chains.append(current_chain)

        for chain in chains:
            merged_group: List[RunInst] = []
            for idx in chain:
                merged_group.extend(groups[idx])
            new_idx = len(new_groups)
            new_groups.append(merged_group)
            for inst in merged_group:
                new_inst_to_group[inst.node_id] = new_idx

    return new_groups, new_inst_to_group


def _kahn_levels(node_ids: List, preds: Dict, succs: Dict) -> Dict:
    """Longest-path (critical-path) leveling via Kahn BFS."""
    in_deg = {nid: len(preds[nid]) for nid in node_ids}
    levels = {}
    ready = [nid for nid in node_ids if in_deg[nid] == 0]

    while ready:
        nxt = []
        for nid in ready:
            lvl = max((levels[p] for p in preds[nid]), default=-1) + 1
            levels[nid] = lvl
            for succ in succs[nid]:
                in_deg[succ] -= 1
                if in_deg[succ] == 0:
                    nxt.append(succ)
        ready = nxt

    fallback = max(levels.values(), default=0) + 1
    for nid in node_ids:
        if nid not in levels:
            levels[nid] = fallback
    return levels


# ── vis.js data builders ────────────────────────────────────────────────────

def _build_ungrouped_vis(
    insts: List[RunInst],
    units_present: List[str],
    col_w: int,
    row_h: int,
):
    by_unit: Dict[str, List[RunInst]] = defaultdict(list)
    for inst in insts:
        by_unit[inst.unit_type].append(inst)

    inst_idx = {(i.unit_type, i.run_num): i for i in insts}
    node_ids = [i.node_id for i in insts]

    preds: Dict[str, Set[str]] = {nid: set() for nid in node_ids}
    succs: Dict[str, List[str]] = {nid: [] for nid in node_ids}

    def add_edge(src, dst):
        if src in preds and dst in preds and src not in preds[dst]:
            preds[dst].add(src)
            succs[src].append(dst)

    for unit_insts in by_unit.values():
        si = sorted(unit_insts, key=lambda i: i.run_num)
        for prev, curr in zip(si, si[1:]):
            add_edge(prev.node_id, curr.node_id)

    for inst in insts:
        for (ttype, count) in inst.deps:
            src = inst_idx.get((ttype, count))
            if src:
                add_edge(src.node_id, inst.node_id)

    levels = _kahn_levels(node_ids, preds, succs)
    reduced_edges = transitive_reduce(node_ids, preds, succs)

    nodes_js: List[dict] = []
    details: Dict[str, str] = {}
    for col_i, ut in enumerate(units_present):
        x = col_i * col_w
        for inst in sorted(by_unit[ut], key=lambda i: i.run_num):
            nid = inst.node_id
            color = UNIT_COLORS.get(ut, '#CBD5E0')
            nodes_js.append({
                'id': nid, 'label': nid, 'x': x,
                'y': levels.get(nid, 0) * row_h, 'fixed': True,
                'color': {'background': color, 'border': '#2D3748',
                          'highlight': {'background': '#FEFCBF', 'border': '#2D3748'}},
                'font': {'color': '#fff', 'size': 13, 'face': 'monospace'},
                'shape': 'box', 'title': nid,
            })
            details[nid] = _detail_html(inst)

    edges_js: List[dict] = []
    eid = 0
    for ut, unit_insts in by_unit.items():
        si = sorted(unit_insts, key=lambda i: i.run_num)
        for prev, curr in zip(si, si[1:]):
            if (prev.node_id, curr.node_id) not in reduced_edges:
                continue
            edges_js.append({
                'id': f'seq_{eid}', 'from': prev.node_id, 'to': curr.node_id,
                'arrows': 'to', 'dashes': True,
                'color': {'color': '#A0AEC0', 'opacity': 0.7},
                'width': 1, 'label': '', 'title': f'sequential ({ut})',
            })
            eid += 1
    for inst in insts:
        for (ttype, count) in inst.deps:
            src = inst_idx.get((ttype, count))
            if not src:
                continue
            if (src.node_id, inst.node_id) not in reduced_edges:
                continue
            edges_js.append({
                'id': f'dep_{eid}', 'from': src.node_id, 'to': inst.node_id,
                'arrows': 'to', 'dashes': False,
                'color': {'color': UNIT_COLORS.get(ttype, '#718096')},
                'width': 2, 'label': '',
                'title': f'CoreSync: {src.node_id} → {inst.node_id}',
            })
            eid += 1

    par: Dict[int, List[str]] = defaultdict(list)
    for nid, lvl in levels.items():
        par[lvl].append(nid)
    par_data = {str(k): sorted(v) for k, v in sorted(par.items())}
    max_level = max(levels.values(), default=0)

    return nodes_js, edges_js, details, par_data, max_level


def _build_grouped_vis(
    insts: List[RunInst],
    groups: List[List[RunInst]],
    inst_to_group: Dict[str, int],
    units_present: List[str],
    col_w: int,
    row_h: int,
):
    inst_idx = {(i.unit_type, i.run_num): i for i in insts}
    n = len(groups)

    def group_id(idx: int) -> str:
        g = groups[idx]
        first, last = g[0], g[-1]
        ut = first.unit_type
        return first.node_id if len(g) == 1 else f"{ut}_{first.run_num}~{last.run_num}"

    g_ids = [group_id(i) for i in range(n)]

    groups_by_unit: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        groups_by_unit[g[0].unit_type].append(idx)

    g_preds: Dict[int, Set[int]] = {i: set() for i in range(n)}
    g_succs: Dict[int, List[int]] = {i: [] for i in range(n)}

    def add_g_edge(src_i: int, dst_i: int):
        if src_i != dst_i and src_i not in g_preds[dst_i]:
            g_preds[dst_i].add(src_i)
            g_succs[src_i].append(dst_i)

    for unit_g_idxs in groups_by_unit.values():
        for a, b in zip(unit_g_idxs, unit_g_idxs[1:]):
            add_g_edge(a, b)
    for inst in insts:
        dst_g = inst_to_group[inst.node_id]
        for (ttype, count) in inst.deps:
            src_inst = inst_idx.get((ttype, count))
            if src_inst:
                add_g_edge(inst_to_group[src_inst.node_id], dst_g)

    g_reduced = transitive_reduce(list(range(n)), g_preds, g_succs)

    # Second-pass merge based on reduced deps.
    groups, inst_to_group = recompute_groups_after_reduction(
        insts, groups, inst_to_group, g_reduced
    )
    n = len(groups)
    g_ids = [group_id(i) for i in range(n)]

    groups_by_unit = defaultdict(list)
    for idx, g in enumerate(groups):
        groups_by_unit[g[0].unit_type].append(idx)

    g_preds = {i: set() for i in range(n)}
    g_succs = {i: [] for i in range(n)}
    for unit_g_idxs in groups_by_unit.values():
        for a, b in zip(unit_g_idxs, unit_g_idxs[1:]):
            add_g_edge(a, b)
    for inst in insts:
        dst_g = inst_to_group[inst.node_id]
        for (ttype, count) in inst.deps:
            src_inst = inst_idx.get((ttype, count))
            if src_inst:
                add_g_edge(inst_to_group[src_inst.node_id], dst_g)

    g_levels = _kahn_levels(list(range(n)), g_preds, g_succs)
    g_reduced = transitive_reduce(list(range(n)), g_preds, g_succs)

    unit_col = {ut: col_i for col_i, ut in enumerate(units_present)}
    nodes_js: List[dict] = []
    details: Dict[str, str] = {}

    for idx, g in enumerate(groups):
        gid = g_ids[idx]
        ut = g[0].unit_type
        is_multi = len(g) > 1
        color = UNIT_COLORS.get(ut, '#CBD5E0')
        nodes_js.append({
            'id': gid,
            'label': gid if not is_multi else f"{gid}\n×{len(g)}",
            'x': unit_col.get(ut, 0) * col_w,
            'y': g_levels.get(idx, 0) * row_h, 'fixed': True,
            'color': {'background': color, 'border': '#2D3748',
                      'highlight': {'background': '#FEFCBF', 'border': '#2D3748'}},
            'font': {'color': '#fff', 'size': 13, 'face': 'monospace'},
            'shape': 'box',
            'borderWidth': 2 if is_multi else 1,
            'title': gid,
        })
        details[gid] = _group_detail_html(g)

    edges_js: List[dict] = []
    eid = 0
    seen_dep: Set[Tuple[str, str]] = set()

    for ut, unit_g_idxs in groups_by_unit.items():
        for a, b in zip(unit_g_idxs, unit_g_idxs[1:]):
            if (a, b) not in g_reduced:
                continue
            edges_js.append({
                'id': f'seq_{eid}', 'from': g_ids[a], 'to': g_ids[b],
                'arrows': 'to', 'dashes': True,
                'color': {'color': '#A0AEC0', 'opacity': 0.7},
                'width': 1, 'label': '', 'title': f'sequential ({ut})',
            })
            eid += 1

    for inst in insts:
        dst_g_idx = inst_to_group[inst.node_id]
        for (ttype, count) in inst.deps:
            src_inst = inst_idx.get((ttype, count))
            if not src_inst:
                continue
            src_g_idx = inst_to_group[src_inst.node_id]
            if src_g_idx == dst_g_idx:
                continue
            key = (g_ids[src_g_idx], g_ids[dst_g_idx])
            if key in seen_dep:
                continue
            if (src_g_idx, dst_g_idx) not in g_reduced:
                continue
            seen_dep.add(key)
            edges_js.append({
                'id': f'dep_{eid}', 'from': key[0], 'to': key[1],
                'arrows': 'to', 'dashes': False,
                'color': {'color': UNIT_COLORS.get(ttype, '#718096')},
                'width': 2, 'label': '',
                'title': f'CoreSync: {key[0]} → {key[1]}',
            })
            eid += 1

    par: Dict[int, List[str]] = defaultdict(list)
    for idx, lvl in g_levels.items():
        par[lvl].append(g_ids[idx])
    par_data = {str(k): sorted(v) for k, v in sorted(par.items())}
    max_level = max(g_levels.values(), default=0)

    return nodes_js, edges_js, details, par_data, max_level


# ── detail HTML ─────────────────────────────────────────────────────────────

_DETAIL_STYLE = textwrap.dedent("""\
    .dt { width:100%; border-collapse:collapse; font-size:.81rem; }
    .dt td { padding:2px 6px; vertical-align:top; }
    .dt td:nth-child(2) { color:#4A5568; white-space:nowrap; padding-right:10px; }
    .dt code { background:#EDF2F7; padding:1px 4px; border-radius:3px; font-size:.8rem; }
    .dt hr { border:none; border-top:1px solid #E2E8F0; margin:5px 0; }
    .sect { font-weight:600; color:#2D3748; }
""")


def _detail_html(inst: RunInst) -> str:
    rows: List[str] = []

    def row(label: str, value: str, indent: bool = True):
        td = '<td></td>' if indent else ''
        rows.append(f'<tr>{td}<td>{label}</td><td><code>{value}</code></td></tr>')

    def section(title: str):
        rows.append(f'<tr><td colspan="3"><hr/><span class="sect">{title}</span></td></tr>')

    row('LPU Inst #', str(inst.inst_num), indent=False)
    section(f'Run{inst.unit_type}')
    for k, v in inst.run_params.items():
        row(k, v)
    for cfg_name, cfg_params in inst.configs:
        section(cfg_name)
        for k, v in cfg_params.items():
            row(k, v)
    if inst.coresyncs:
        section('CoreSync')
        for cs in inst.coresyncs:
            tname = UNIT_MAP.get(cs['target'], f"unit{cs['target']}")
            ename = UNIT_MAP.get(cs['executor'], f"unit{cs['executor']}")
            cnt = cs['count']
            msg = 'no constraint (count=0)' if cnt == 0 else f"wait for {tname}×{cnt}"
            rows.append(
                f'<tr><td></td><td>{ename} →</td><td><code>{msg}</code></td></tr>'
            )

    return f'<table class="dt">{"".join(rows)}</table>'


def _group_detail_html(members: List[RunInst]) -> str:
    if len(members) == 1:
        return _detail_html(members[0])

    rows: List[str] = []
    ut = members[0].unit_type
    rows.append(
        f'<tr><td colspan="3"><span class="sect">'
        f'Group {ut}_{members[0].run_num}∼{members[-1].run_num}'
        f' — {len(members)} instructions'
        f'</span></td></tr>'
    )
    for inst in members:
        rows.append(
            f'<tr><td colspan="3"><hr/>'
            f'<span class="sect">{inst.node_id}</span>'
            f'&nbsp;<span style="color:#718096;font-size:.75rem">LPU#{inst.inst_num}</span>'
            f'</td></tr>'
        )
        for k, v in inst.run_params.items():
            rows.append(f'<tr><td></td><td>{k}</td><td><code>{v}</code></td></tr>')
        for cfg_name, cfg_params in inst.configs:
            rows.append(
                f'<tr><td colspan="3" style="padding-top:3px">'
                f'<span style="font-weight:600;color:#553C9A">{cfg_name}</span></td></tr>'
            )
            for k, v in cfg_params.items():
                rows.append(f'<tr><td></td><td>{k}</td><td><code>{v}</code></td></tr>')
        if inst.coresyncs:
            rows.append(
                f'<tr><td colspan="3" style="padding-top:3px">'
                f'<span style="font-weight:600;color:#2B6CB0">CoreSync</span></td></tr>'
            )
            for cs in inst.coresyncs:
                tname = UNIT_MAP.get(cs['target'], f"unit{cs['target']}")
                ename = UNIT_MAP.get(cs['executor'], f"unit{cs['executor']}")
                cnt = cs['count']
                msg = 'no constraint' if cnt == 0 else f"wait for {tname}×{cnt}"
                rows.append(
                    f'<tr><td></td><td>{ename} →</td><td><code>{msg}</code></td></tr>'
                )

    return f'<table class="dt">{"".join(rows)}</table>'


# ── HTML generation ─────────────────────────────────────────────────────────

def make_html(
    insts: List[RunInst],
    title: str,
    grouped: bool = False,
    companion_href: str = '',
) -> str:
    if not insts:
        return f'<html><body><p>No run instructions found in {title}.</p></body></html>'

    by_unit: Dict[str, List[RunInst]] = defaultdict(list)
    for inst in insts:
        by_unit[inst.unit_type].append(inst)
    units_present = [u for u in UNIT_ORDER if u in by_unit]

    COL_W, ROW_H = 210, 80

    if grouped:
        grps_list, inst_to_grp = compute_groups(insts)
        nodes_js, edges_js, details, groups_data, max_level = _build_grouped_vis(
            insts, grps_list, inst_to_grp, units_present, COL_W, ROW_H
        )
        total_insts = len(nodes_js)
        total_deps = sum(1 for e in edges_js if not e['dashes'])
        inst_label = 'groups'
        view_badge = 'Grouped view'
        companion_label = '← Individual'
    else:
        nodes_js, edges_js, details, groups_data, max_level = _build_ungrouped_vis(
            insts, units_present, COL_W, ROW_H
        )
        total_insts = len(nodes_js)
        total_deps = sum(1 for e in edges_js if not e['dashes'])
        inst_label = 'instructions'
        view_badge = 'Individual view'
        companion_label = 'Grouped →'

    legend_items = [
        f'<span class="leg-item">'
        f'<span class="leg-box" style="background:{UNIT_COLORS.get(ut, "#CBD5E0")}"></span>{ut}</span>'
        for ut in units_present
    ]
    companion_btn = (
        f'<a class="btn companion" href="{companion_href}">{companion_label}</a>'
        if companion_href else ''
    )

    return _HTML_TEMPLATE.format(
        title=title,
        detail_style=_DETAIL_STYLE,
        legend_html=''.join(legend_items),
        total_insts=total_insts,
        inst_label=inst_label,
        total_deps=total_deps,
        max_level=max_level,
        view_badge=view_badge,
        companion_btn=companion_btn,
        nodes_json=json.dumps(nodes_js, indent=2, ensure_ascii=False),
        edges_json=json.dumps(edges_js, indent=2, ensure_ascii=False),
        details_json=json.dumps(details, ensure_ascii=False),
        groups_json=json.dumps(groups_data, ensure_ascii=False),
        colors_json=json.dumps(UNIT_COLORS, ensure_ascii=False),
    )


# ── convenience entry ───────────────────────────────────────────────────────

def render(log_path, open_html: bool = False) -> List[Path]:
    """Generate both ungrouped and grouped HTML viz for one lpu.log."""
    log_path = Path(log_path)
    insts = parse_log(log_path)
    build_deps(insts)

    case_name = log_path.parent.name
    out_u = log_path.parent / 'lpu_dep.html'
    out_g = log_path.parent / 'lpu_dep_grouped.html'

    out_u.write_text(
        make_html(insts, case_name, grouped=False, companion_href='lpu_dep_grouped.html'),
        encoding='utf-8',
    )
    out_g.write_text(
        make_html(insts, case_name, grouped=True, companion_href='lpu_dep.html'),
        encoding='utf-8',
    )

    if open_html:
        import webbrowser
        webbrowser.open(out_u.as_uri())

    return [out_u, out_g]


# ── HTML template ───────────────────────────────────────────────────────────

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LPU Dep · {title}</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
      background:#F7FAFC;color:#2D3748;display:flex;flex-direction:column;height:100vh;overflow:hidden}}
header{{background:#2D3748;color:#fff;padding:10px 16px;
        display:flex;align-items:center;gap:16px;flex-shrink:0}}
header h1{{font-size:1rem;font-weight:600;white-space:nowrap}}
.badge{{font-size:.72rem;padding:2px 8px;border-radius:10px;
        background:rgba(255,255,255,.15);color:#E2E8F0;white-space:nowrap}}
.stats{{font-size:.75rem;color:#A0AEC0;display:flex;gap:12px}}
.leg-row{{display:flex;gap:10px;flex-wrap:wrap;margin-left:auto}}
.leg-item{{display:flex;align-items:center;gap:4px;font-size:.78rem}}
.leg-box{{width:12px;height:12px;border-radius:2px;border:1px solid rgba(255,255,255,.3)}}
.toolbar{{background:#EDF2F7;border-bottom:1px solid #CBD5E0;
          padding:6px 16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;flex-shrink:0}}
.toolbar label{{font-size:.8rem;color:#4A5568;display:flex;align-items:center;gap:4px;cursor:pointer}}
.toolbar input[type=checkbox]{{cursor:pointer}}
.sep{{width:1px;height:16px;background:#CBD5E0;margin:0 2px}}
.btn{{padding:3px 10px;border-radius:4px;border:1px solid #CBD5E0;
      background:#fff;cursor:pointer;font-size:.78rem;color:#2D3748;text-decoration:none;
      display:inline-flex;align-items:center}}
.btn:hover{{background:#E2E8F0}}
.btn.companion{{background:#EBF4FF;border-color:#90CDF4;color:#2B6CB0}}
.btn.companion:hover{{background:#BEE3F8}}
.main{{display:flex;flex:1;min-height:0;overflow:hidden;position:relative}}
#mynetwork{{flex:1;min-height:0;background:#fff;cursor:default}}
#side{{width:260px;background:#fff;border-left:1px solid #E2E8F0;
       overflow-y:auto;flex-shrink:0;display:none;padding:14px}}
#side.open{{display:block}}
#side h2{{font-size:.88rem;font-weight:600;margin-bottom:6px}}
#side .hint{{font-size:.72rem;color:#718096;margin-bottom:10px;line-height:1.4}}
.grp{{margin-bottom:10px}}
.grp-title{{font-size:.72rem;color:#718096;margin-bottom:4px}}
.grp-chips{{display:flex;flex-wrap:wrap;gap:4px}}
.chip{{padding:2px 8px;border-radius:10px;font-size:.72rem;cursor:pointer;
       border:1px solid rgba(0,0,0,.12);color:#fff;transition:opacity .15s}}
.chip:hover{{opacity:.8}}
.ov{{display:none;position:fixed;inset:0;background:rgba(0,0,0,.4);
     z-index:300;justify-content:center;align-items:flex-start;padding-top:72px}}
.ov.on{{display:flex}}
.mbox{{background:#fff;border-radius:8px;width:500px;max-width:95vw;
       max-height:76vh;display:flex;flex-direction:column;
       box-shadow:0 20px 60px rgba(0,0,0,.25)}}
.mhdr{{padding:12px 16px;border-bottom:1px solid #E2E8F0;
       display:flex;justify-content:space-between;align-items:center}}
.mhdr h2{{font-size:.95rem}}
.mcls{{background:none;border:none;font-size:1.3rem;cursor:pointer;color:#718096;line-height:1}}
.mcls:hover{{color:#2D3748}}
.mbdy{{overflow-y:auto;padding:14px 16px;flex:1}}
{detail_style}
</style>
</head>
<body>
<header>
  <h1>LPU Dep · {title}</h1>
  <span class="badge">{view_badge}</span>
  <div class="stats">
    <span>{total_insts} {inst_label}</span>
    <span>{total_deps} cross-unit deps</span>
    <span>{max_level} critical-path depth</span>
  </div>
  <div class="leg-row">{legend_html}</div>
</header>
<div class="toolbar">
  <label><input type="checkbox" id="chk-seq" checked> Sequential</label>
  <label><input type="checkbox" id="chk-sync" checked> CoreSync deps</label>
  <div class="sep"></div>
  <button class="btn" onclick="network.fit()">Fit</button>
  <button class="btn" id="btn-groups" onclick="toggleSide()">Parallel Groups ▶</button>
  {companion_btn}
</div>
<div class="main">
  <div id="mynetwork"></div>
  <div id="side">
    <h2>Parallel Execution Groups</h2>
    <p class="hint">Instructions at the same level have no direct or transitive
      dependency between them — they can run concurrently.</p>
    <div id="grps"></div>
  </div>
</div>
<div class="ov" id="ov">
  <div class="mbox">
    <div class="mhdr">
      <h2 id="m-title">Detail</h2>
      <button class="mcls" onclick="closeModal()">×</button>
    </div>
    <div class="mbdy" id="m-body"></div>
  </div>
</div>
<script>
const NODES   = {nodes_json};
const EDGES   = {edges_json};
const DETAILS = {details_json};
const GROUPS  = {groups_json};
const COLORS  = {colors_json};

const nodesDS = new vis.DataSet(NODES);
const edgesDS = new vis.DataSet(EDGES);

const network = new vis.Network(
  document.getElementById('mynetwork'),
  {{ nodes: nodesDS, edges: edgesDS }},
  {{
    physics: {{ enabled: false }},
    interaction: {{ hover: true, tooltipDelay: 200, navigationButtons: true, keyboard: true }},
    edges: {{ smooth: {{ type: 'cubicBezier', forceDirection: 'none', roundness: 0.25 }} }},
  }}
);

network.on('click', p => {{ if (p.nodes.length) openModal(p.nodes[0]); }});

function applyEdgeFilters() {{
  const showSeq  = document.getElementById('chk-seq').checked;
  const showSync = document.getElementById('chk-sync').checked;
  edgesDS.get().forEach(e => {{
    edgesDS.update({{ id: e.id, hidden: e.dashes ? !showSeq : !showSync }});
  }});
}}
document.getElementById('chk-seq').addEventListener('change',  applyEdgeFilters);
document.getElementById('chk-sync').addEventListener('change', applyEdgeFilters);

function toggleSide() {{
  const s = document.getElementById('side');
  s.classList.toggle('open');
  document.getElementById('btn-groups').textContent =
    s.classList.contains('open') ? 'Parallel Groups ◀' : 'Parallel Groups ▶';
}}

(function buildGroups() {{
  const cont = document.getElementById('grps');
  Object.entries(GROUPS).forEach(([lvl, nids]) => {{
    const div = document.createElement('div');
    div.className = 'grp';
    div.innerHTML = `<div class="grp-title">Level ${{lvl}} — ${{nids.length}} node(s)</div>
                     <div class="grp-chips"></div>`;
    const chips = div.querySelector('.grp-chips');
    nids.forEach(nid => {{
      const ut = nid.split('_')[0];
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.textContent = nid;
      chip.style.background = COLORS[ut] || '#A0AEC0';
      chip.addEventListener('click', () => {{
        network.selectNodes([nid]);
        network.focus(nid, {{ scale: 1.6, animation: true }});
        openModal(nid);
      }});
      chips.appendChild(chip);
    }});
    cont.appendChild(div);
  }});
}})();

function openModal(nid) {{
  document.getElementById('m-title').textContent = nid;
  document.getElementById('m-body').innerHTML = DETAILS[nid] || '<p>No details found.</p>';
  document.getElementById('ov').classList.add('on');
}}
function closeModal() {{ document.getElementById('ov').classList.remove('on'); }}
document.getElementById('ov').addEventListener('click', e => {{
  if (e.target === document.getElementById('ov')) closeModal();
}});
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeModal(); }});
</script>
</body>
</html>
"""
