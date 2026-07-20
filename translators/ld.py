#!/usr/bin/env python3
"""LD (DRAM → SRAM) translator — stage 1: address expansion only.

LD direction: src = DRAM (global), dest = SRAM (local).
DRAM-side chunks are aligned to 256B (= 4 × 64B).

Field mapping (spec ← log):
  bypass       ← RunLD.bypass
  loc_addr     ← RunLD.dest_addr              (SRAM side)
  glb_addr     ← RunLD.src_addr               (DRAM side)
  len_1d       ← ConfigLDLoop.length1d        (actual len = len_1d + 1)
  loop_{1,2,3} ← ConfigLDLoop.loop{1,2,3}     (Ni = loop_i + 1)
  loc_strid_i  ← ConfigLDStride.dest_stride{i}
  glb_strid_i  ← ConfigLDStride.src_stride{i}
  ins_info     ← (not wired yet)
"""

from __future__ import annotations

import os, sys
from typing import List, Tuple

_LPU_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LPU_ROOT not in sys.path:
    sys.path.insert(0, _LPU_ROOT)

from translators._dma_common import (
    DMAConfig, Transfer1D, Chunk, _as_int,
    expand_3d_to_1d, split_by_dram_align, iter_chunks,
    chunk_64b_report, sram_banks_covered,
    summarize, run_demo,
)
from translators.ld_model import HwParams, map_ld
from translators.dram_addr import DramTopology, decode_dram_addr
from tools import LEVEL, OPTYPE  # noqa: E402

LD_DRAM_ALIGN = 256  # 4 × 64 B

# Backwards-compatible aliases.
LDConfig = DMAConfig
LDTransfer1D = Transfer1D
LDChunk = Chunk

# Per-atom defaults. Real timing is computed in sim/hw_system.py from
# SimConfig.dmc_burst_apox; col_len / write_count are kept in the inst tuple
# so a future translator can coalesce consecutive same-MC / same-SRAM-bank
# accesses into bursts.
COL_LEN_DEFAULT     = 1   # ld_read:  consecutive cols on the same MC bank
WRITE_COUNT_DEFAULT = 1   # ld_write: consecutive 32B writes to same (bank,sub,row)


def ld_config_from_run_inst(inst) -> DMAConfig:
    """Build an LDConfig from a pipeline.RunInst (unit_type == 'LD')."""
    run = inst.run_params
    cfg = {name: params for name, params in inst.configs}
    stride = cfg.get('ConfigLDStride', {})
    loop = cfg.get('ConfigLDLoop', {})

    return DMAConfig(
        bypass=_as_int(run.get('bypass', 0)),
        loc_addr=_as_int(run['dest_addr']),
        glb_addr=_as_int(run['src_addr']),
        len_1d=_as_int(loop['length1d']),
        loop_3=_as_int(loop['loop3']),
        loop_2=_as_int(loop['loop2']),
        loop_1=_as_int(loop['loop1']),
        loc_strid_3=_as_int(stride['dest_stride3']),
        glb_strid_3=_as_int(stride['src_stride3']),
        loc_strid_2=_as_int(stride['dest_stride2']),
        glb_strid_2=_as_int(stride['src_stride2']),
        loc_strid_1=_as_int(stride['dest_stride1']),
        glb_strid_1=_as_int(stride['src_stride1']),
    )


def iter_ld_chunks(cfg: DMAConfig):
    return iter_chunks(cfg, LD_DRAM_ALIGN)


# ── instruction-group translator ────────────────────────────────────────────

def _groups_per_ld(hw: HwParams) -> int:
    return 1 + hw.chans_per_line + hw.num_sram_banks


def translate(inst,
              group_id_base: int,
              cross_lpu_pre_groups: List[int] = None,
              hw: HwParams = None,
              topo: DramTopology = None,
              ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Translate one RunLD RunInst into (1 + chans_per_line + num_sram_banks) groups.

    Layout:
        group 0                     — ld_config (one cmd, sets FIFO writes_required)
        groups 1..chans_per_line    — ld_read, bucketed by chan_id
        groups chans_per_line+1..   — ld_write, bucketed by sram_bank
    Intra-LD dependency: groups 1..N all list group 0 as pre_group. The FIFO
    model handles all further ordering (admit-then-write, earliest_start_time).
    Cross-LPU preds attach to group 0 only; downstream inherits transitively.
    """
    hw = hw or HwParams()
    topo = topo or DramTopology()
    assert _groups_per_ld(hw) == 1 + 8 + 8, \
        'translator currently assumes 8 chans + 8 sram banks'  # soft reminder

    dmacfg = ld_config_from_run_inst(inst)
    plan = map_ld(dmacfg, hw)

    config_gid = group_id_base
    read_gids = [group_id_base + 1 + c for c in range(hw.chans_per_line)]
    write_gids = [group_id_base + 1 + hw.chans_per_line + b
                  for b in range(hw.num_sram_banks)]
    next_gid_base = group_id_base + _groups_per_ld(hw)

    # Group 0: single config cmd carrying writes_required.
    cfg_cmd = (LEVEL.LD, OPTYPE.ld_config,
               dict(plan['writes_required']))
    cfg_cmd_list = [cfg_cmd]

    # Buckets
    read_cmd_lists: List[list] = [[] for _ in range(hw.chans_per_line)]
    write_cmd_lists: List[list] = [[] for _ in range(hw.num_sram_banks)]

    from translators._dma_common import parse_mm_addr

    for L in plan['lines']:
        line_idx = L['idx']
        for r in L['dram_reads']:
            coord = decode_dram_addr(r.glb_addr, topo)
            read_cmd_lists[r.chan_id].append((
                LEVEL.LD, OPTYPE.ld_read,
                (coord.mc_group_id, coord.dmc_id, coord.mc_id,
                 coord.row_id, coord.col_id),
                line_idx, r.chan_id,
                COL_LEN_DEFAULT,
            ))
        for w in L['sram_writes']:
            bank, subbank, row = parse_mm_addr(w.sram_addr)
            assert bank == w.sram_bank, \
                f'bank mismatch {bank} vs {w.sram_bank} @ sram={w.sram_addr}'
            write_cmd_lists[w.sram_bank].append((
                LEVEL.LD, OPTYPE.ld_write,
                (bank, subbank, row),
                line_idx, tuple(w.chans_needed),
                WRITE_COUNT_DEFAULT,
            ))

    xpre = list(cross_lpu_pre_groups or [])
    groups: List[Tuple[int, list, list]] = []
    groups.append((config_gid, xpre, cfg_cmd_list))
    for c in range(hw.chans_per_line):
        groups.append((read_gids[c], [config_gid], read_cmd_lists[c]))
    for b in range(hw.num_sram_banks):
        groups.append((write_gids[b], [config_gid], write_cmd_lists[b]))

    return _compact_groups(groups, group_id_base)


def _compact_groups(groups: List[Tuple[int, list, list]],
                    group_id_base: int
                    ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Drop groups with empty cmd_list and renumber kept gids contiguously
    starting at `group_id_base`. Rewrites all pre_group entries via the
    old→new gid map (external/cross-LPU ids pass through unchanged)."""
    kept = [g for g in groups if g[2]]
    remap: dict = {old_gid: group_id_base + i
                   for i, (old_gid, _, _) in enumerate(kept)}

    out: List[Tuple[int, list, list]] = []
    for old_gid, pre, cmds in kept:
        new_pre = [remap.get(p, p) for p in pre]
        out.append((remap[old_gid], new_pre, cmds))

    new_gids = [remap[old_gid] for old_gid, _, _ in kept]
    next_gid_base = group_id_base + len(kept)
    return out, new_gids, next_gid_base


# ── demo / sanity test ──────────────────────────────────────────────────────

def _demo_translate(log_path: str, run_num: int = 1,
                    group_id_base: int = 100) -> None:
    from pipeline import parse_log

    insts = parse_log(log_path)
    inst = next(i for i in insts if i.unit_type == 'LD' and i.run_num == run_num)

    groups, gids, next_base = translate(inst, group_id_base, cross_lpu_pre_groups=[42, 43])
    print(f'=== translate(LD_{run_num}, base={group_id_base}) ===')
    print(f'  #groups={len(groups)}  gids={gids}  next_base={next_base}')

    # summarize each group
    for gid, pre, cmds in groups:
        kinds = {}
        for c in cmds:
            k = c[1]  # OPTYPE
            kinds[k] = kinds.get(k, 0) + 1
        kind_str = ', '.join(f'{k.name}×{v}' for k, v in kinds.items())
        print(f'  gid={gid:>4}  pre={pre}  #cmds={len(cmds):>4}  [{kind_str}]')

    # cross-check totals
    n_reads = sum(sum(1 for c in g[2] if c[1] == OPTYPE.ld_read)
                  for g in groups)
    n_writes = sum(sum(1 for c in g[2] if c[1] == OPTYPE.ld_write)
                   for g in groups)
    dmacfg = ld_config_from_run_inst(inst)
    plan = map_ld(dmacfg)
    expected_reads = sum(len(L['dram_reads']) for L in plan['lines'])
    expected_writes = sum(len(L['sram_writes']) for L in plan['lines'])
    print(f'  reads:  {n_reads} (expect {expected_reads}) '
          f'{"ok" if n_reads == expected_reads else "MISMATCH"}')
    print(f'  writes: {n_writes} (expect {expected_writes}) '
          f'{"ok" if n_writes == expected_writes else "MISMATCH"}')

    # verify pre_groups
    assert groups[0][1] == [42, 43], 'group 0 must carry cross-LPU preds'
    for g in groups[1:]:
        assert g[1] == [group_id_base], f'group {g[0]} must depend only on config'
    print('  pre_group wiring ok')


if __name__ == '__main__':
    default_log = ('kernels/Qwen3PrefillQuant_case03_03_11_32_57/'
                   'lpu_ld_only.log')
    log = sys.argv[1] if len(sys.argv) > 1 else default_log
    if len(sys.argv) > 2 and sys.argv[2] == 'translate':
        rns = [int(x) for x in sys.argv[3:]] if len(sys.argv) > 3 else [1, 6]
        for rn in rns:
            _demo_translate(log, rn)
    else:
        rns = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else [1, 2, 4, 6]
        run_demo(log, 'LD', rns, ld_config_from_run_inst, LD_DRAM_ALIGN)
