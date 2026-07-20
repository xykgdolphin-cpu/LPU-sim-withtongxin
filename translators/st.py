#!/usr/bin/env python3
"""ST (SRAM → DRAM) translator.

Inverse of LD: src = SRAM (local), dest = DRAM (global). DRAM-side chunks are
aligned to 64B (LD's 256B). Per-chunk plan comes from `translators/st_model.py`;
this file maps it onto sim instruction groups.

Group layout (5 per ST inst, plus an optional config):
    group 0                — st_config (one cmd, FIFO writes_required)
    groups 1, 2            — st_read bucketed by sram_bank parity (even / odd)
    groups 3, 4            — st_write bucketed by sub_chan_id (sub 0 / sub 1)

Field mapping (spec ← log):
  bypass       ← RunST.bypass
  loc_addr     ← RunST.src_addr               (SRAM side, reversed vs LD)
  glb_addr     ← RunST.dest_addr              (DRAM side, reversed vs LD)
  len_1d       ← ConfigSTLoop.length1d        (actual len = len_1d + 1)
  loop_{1,2,3} ← ConfigSTLoop.loop{1,2,3}     (Ni = loop_i + 1)
  loc_strid_i  ← ConfigSTStride.src_stride{i}    (reversed vs LD)
  glb_strid_i  ← ConfigSTStride.dest_stride{i}   (reversed vs LD)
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
from translators.st_model import StHwParams, map_st
from translators.dram_addr import DramTopology, decode_dram_addr
from tools import LEVEL, OPTYPE  # noqa: E402

ST_DRAM_ALIGN = 64

STConfig = DMAConfig
STTransfer1D = Transfer1D
STChunk = Chunk

# Per-atom defaults; real timing is computed in sim/hw_system.py from
# SimConfig.dmc_burst_apox.
READ_COUNT_DEFAULT = 1   # st_read:  consecutive 32B reads from same (bank,sub,row)
COL_LEN_DEFAULT    = 1   # st_write: consecutive cols on the same MC bank


def st_config_from_run_inst(inst) -> DMAConfig:
    """Build an STConfig from a pipeline.RunInst (unit_type == 'ST')."""
    run = inst.run_params
    cfg = {name: params for name, params in inst.configs}
    stride = cfg.get('ConfigSTStride', {})
    loop = cfg.get('ConfigSTLoop', {})

    return DMAConfig(
        bypass=_as_int(run.get('bypass', 0)),
        loc_addr=_as_int(run['src_addr']),
        glb_addr=_as_int(run['dest_addr']),
        len_1d=_as_int(loop['length1d']),
        loop_3=_as_int(loop['loop3']),
        loop_2=_as_int(loop['loop2']),
        loop_1=_as_int(loop['loop1']),
        loc_strid_3=_as_int(stride['src_stride3']),
        glb_strid_3=_as_int(stride['dest_stride3']),
        loc_strid_2=_as_int(stride['src_stride2']),
        glb_strid_2=_as_int(stride['dest_stride2']),
        loc_strid_1=_as_int(stride['src_stride1']),
        glb_strid_1=_as_int(stride['dest_stride1']),
    )


def iter_st_chunks(cfg: DMAConfig):
    return iter_chunks(cfg, ST_DRAM_ALIGN)


# ── instruction-group translator ────────────────────────────────────────────

# 1 config + 2 sram-read parity groups + 2 dram-write sub-chan groups.
GROUPS_PER_ST = 5


def translate(inst,
              group_id_base: int,
              cross_lpu_pre_groups: List[int] = None,
              hw: StHwParams = None,
              topo: DramTopology = None,
              ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Translate one RunST RunInst into 5 instruction groups."""
    hw = hw or StHwParams()
    topo = topo or DramTopology()

    dmacfg = st_config_from_run_inst(inst)
    plan = map_st(dmacfg, hw)

    config_gid = group_id_base
    read_gids = [group_id_base + 1, group_id_base + 2]   # even / odd bank parity
    write_gids = [group_id_base + 3, group_id_base + 4]  # sub-chan 0 / 1

    cfg_cmd = (LEVEL.ST, OPTYPE.st_config, dict(plan['writes_required']))
    cfg_cmd_list = [cfg_cmd]

    read_cmd_lists: List[list] = [[], []]   # [even, odd]
    write_cmd_lists: List[list] = [[], []]  # [sub0, sub1]

    from translators._dma_common import parse_mm_addr

    for L in plan['lines']:
        line_idx = L['idx']
        for r in L['sram_reads']:
            bank, subbank, row = parse_mm_addr(r.sram_addr)
            assert bank == r.sram_bank, \
                f'bank mismatch {bank} vs {r.sram_bank} @ sram={r.sram_addr}'
            parity = bank & 1
            read_cmd_lists[parity].append((
                LEVEL.ST, OPTYPE.st_read,
                (bank, subbank, row),
                line_idx, r.chan_id,
                READ_COUNT_DEFAULT,
            ))
        for w in L['dram_writes']:
            coord = decode_dram_addr(w.glb_addr, topo)
            write_cmd_lists[w.sub_chan_id].append((
                LEVEL.ST, OPTYPE.st_write,
                (coord.mc_group_id, coord.dmc_id, coord.mc_id,
                 coord.row_id, coord.col_id),
                line_idx, w.sub_chan_id,
                tuple(w.chans_needed),
                COL_LEN_DEFAULT,
            ))

    xpre = list(cross_lpu_pre_groups or [])
    groups: List[Tuple[int, list, list]] = []
    groups.append((config_gid, xpre, cfg_cmd_list))
    for parity in (0, 1):
        groups.append((read_gids[parity], [config_gid], read_cmd_lists[parity]))
    for sub in (0, 1):
        groups.append((write_gids[sub], [config_gid], write_cmd_lists[sub]))

    return _compact_groups(groups, group_id_base)


def _compact_groups(groups: List[Tuple[int, list, list]],
                    group_id_base: int
                    ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Drop empty groups + renumber kept gids contiguously from group_id_base."""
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
    inst = next(i for i in insts if i.unit_type == 'ST' and i.run_num == run_num)

    groups, gids, next_base = translate(inst, group_id_base, cross_lpu_pre_groups=[42, 43])
    print(f'=== translate(ST_{run_num}, base={group_id_base}) ===')
    print(f'  #groups={len(groups)}  gids={gids}  next_base={next_base}')

    for gid, pre, cmds in groups:
        kinds = {}
        for c in cmds:
            k = c[1]
            kinds[k] = kinds.get(k, 0) + 1
        kind_str = ', '.join(f'{k.name}×{v}' for k, v in kinds.items())
        print(f'  gid={gid:>4}  pre={pre}  #cmds={len(cmds):>4}  [{kind_str}]')

    n_reads = sum(sum(1 for c in g[2] if c[1] == OPTYPE.st_read)
                  for g in groups)
    n_writes = sum(sum(1 for c in g[2] if c[1] == OPTYPE.st_write)
                   for g in groups)
    dmacfg = st_config_from_run_inst(inst)
    plan = map_st(dmacfg)
    expected_reads = sum(len(L['sram_reads']) for L in plan['lines'])
    expected_writes = sum(len(L['dram_writes']) for L in plan['lines'])
    print(f'  reads:  {n_reads} (expect {expected_reads}) '
          f'{"ok" if n_reads == expected_reads else "MISMATCH"}')
    print(f'  writes: {n_writes} (expect {expected_writes}) '
          f'{"ok" if n_writes == expected_writes else "MISMATCH"}')

    assert groups[0][1] == [42, 43], 'group 0 must carry cross-LPU preds'
    for g in groups[1:]:
        assert g[1] == [group_id_base], f'group {g[0]} must depend only on config'
    print('  pre_group wiring ok')


if __name__ == '__main__':
    default_log = ('kernels/Qwen3PrefillQuant_case03_03_11_32_57/'
                   'lpu_st_only.log')
    log = sys.argv[1] if len(sys.argv) > 1 else default_log
    if len(sys.argv) > 2 and sys.argv[2] == 'translate':
        rns = [int(x) for x in sys.argv[3:]] if len(sys.argv) > 3 else [1, 2, 3]
        for rn in rns:
            _demo_translate(log, rn)
    else:
        rns = [int(x) for x in sys.argv[2:]] if len(sys.argv) > 2 else [1, 2, 3, 4]
        run_demo(log, 'ST', rns, st_config_from_run_inst, ST_DRAM_ALIGN)
