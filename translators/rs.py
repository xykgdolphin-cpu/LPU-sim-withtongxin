#!/usr/bin/env python3
"""Reshape (RS) instruction translator.

Takes one RunRS RunInst and emits 3 simulator instruction groups:

    Group 0 (config): rs_config sets up the ReshapeFIFO for this RunRS's
                      data type (P, drain_count, capacity per row).
    Group 1 (input):  rs_read instructions, one per (bm, bk, i) row of input
                      tile — each is a 256b SRAM read that admits 1 element
                      into every active row of the ReshapeFIFO.
    Group 2 (output): rs_write instructions, one per (bm, bk, i) row of the
                      transposed output tile — each drains drain_count
                      elements from one ReshapeFIFO row.

Group 1 / 2 carry the cross_lpu_pre_groups indirectly via Group 0; they
themselves depend only on the config group. Tile pipelining (reads of tile
N+1 overlapping with writes of tile N) emerges naturally from the
ReshapeFIFO's capacity + drain-gate timing — no explicit dependency wiring.

Address generation is inlined from sram_addr_calculator1.py (RSConfig +
RSPortCalculator). The reshape unit only touches SRAM (no DRAM); its
internal FIFO + transpose array timing is captured by ReshapeFIFO's two
corrections (staggered slot release on drain + last_drain + P read gate).

See doc/reshape/integration.md for the full design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from tools.share import LEVEL, OPTYPE, SimConfig
from translators._dma_common import parse_mm_addr


# ── RS hardware constants (inlined from sram_addr_calculator1.py) ────────────

RS_DATA_TYPE_BIT8  = 0
RS_DATA_TYPE_BIT16 = 1
RS_TILE_M_8BIT  = 32
RS_TILE_K_8BIT  = 32
RS_TILE_M_16BIT = 16
RS_TILE_K_16BIT = 32
RS_ADDR_ALIGN   = 32

# SRAM port occupation per rs_read / rs_write is sourced from SimConfig.rs_cycle
# at translate-time (so yaml overrides apply). RS is SRAM-resident; this is
# NOT a DRAM-side parameter (no relation to dmc_burst_apox).


# ── RSConfig + helpers (inlined) ─────────────────────────────────────────────

@dataclass
class RSConfig:
    config_num: int = 0
    k: int = 0
    m: int = 0
    data_type: int = 0
    src_addr: int = 0
    dest_addr: int = 0
    bypass: int = 0
    tile_k: int = RS_TILE_K_8BIT
    tile_m: int = RS_TILE_M_8BIT

    def compute_tiles(self) -> 'RSConfig':
        if self.data_type == RS_DATA_TYPE_BIT8:
            self.tile_k = RS_TILE_K_8BIT
            self.tile_m = RS_TILE_M_8BIT
        elif self.data_type == RS_DATA_TYPE_BIT16:
            self.tile_k = RS_TILE_K_16BIT
            self.tile_m = RS_TILE_M_16BIT
        else:
            raise ValueError(f'invalid RS data_type: {self.data_type}')
        return self

    def k_size(self) -> int:
        """Byte length of one row in the source matrix."""
        if self.data_type == RS_DATA_TYPE_BIT16:
            return self.k * 2
        return self.k


# ── RunInst → RSConfig adapter ───────────────────────────────────────────────

def _int(s) -> int:
    if isinstance(s, int):
        return s
    s = str(s).strip()
    if s.startswith('0x') or s.startswith('0X'):
        return int(s, 16)
    return int(s)


def rs_config_from_run_inst(inst) -> RSConfig:
    """Build an RSConfig from a parse_log RunInst (unit_type == 'RS').

    The ConfigRSShape config carries K, M, data_type (K/M are encoded as
    actual-1 in the instruction stream, matching the cmodel's +1 decode).
    The RunRS run params carry src_addr / dest_addr. The instruction-format
    log has no bypass field; default to 0 (cmodel sets bypass via rs2.bit[0]
    but instruction logs don't expose it).
    """
    cfg = RSConfig()
    rp = inst.run_params

    cfg.src_addr  = _int(rp['src_addr'])
    cfg.dest_addr = _int(rp['dest_addr'])
    cfg.bypass    = _int(rp.get('bypass', 0))

    for cfg_name, p in inst.configs:
        if cfg_name == 'ConfigRSShape':
            cfg.config_num = _int(p.get('ConfigRSShape_Num', 0))
            cfg.k = _int(p['K']) + 1
            cfg.m = _int(p['M']) + 1
            cfg.data_type = _int(p['data_type'])

    return cfg.compute_tiles()


# ── FIFO sizing per data type ────────────────────────────────────────────────

def _fifo_params(data_type: int) -> Tuple[int, Tuple[int, ...]]:
    """Return (P, capacity_per_row) for the ReshapeFIFO of this data type.

    8-bit: P=32 active rows; physical FIFO row i holds 2+i bytes; array
           contributes P=32 slots → abstract capacity P + 2 + i elements.
    16-bit: only even physical rows active (P=16); FIFO[2i] = 2+2i bytes
           = 1+i 16-bit elements; array contributes P=16 slots → abstract
           capacity P + 1 + i elements.
    """
    if data_type == RS_DATA_TYPE_BIT8:
        P = 32
        cap = tuple(P + 2 + i for i in range(P))
    elif data_type == RS_DATA_TYPE_BIT16:
        P = 16
        cap = tuple(P + 1 + i for i in range(P))
    else:
        raise ValueError(f'invalid RS data_type: {data_type}')
    return P, cap


# ── address iteration ────────────────────────────────────────────────────────

# Each rs_read / rs_write inst corresponds to ONE bank-granularity SRAM access.
# SRAM access decoding (parse_mm_addr) ignores the low 5 bits of the address,
# so unaligned writes within the same 32B chunk land on the same (bank, sub,
# row) tuple and serialize through UnifiedMem RR. Translator does NOT assert
# 32B alignment: the cmodel's check_inst FATAL on src/dest_addr (commented out
# in source) protects only the base; per-row addresses can land on 16B-half
# boundaries when m/k aren't 32-aligned (e.g., Qwen3 RS uses m=16 BIT8 → 16B
# output writes at 0x...10 / 0x...20 / ...).


def _iter_read_addrs(cfg: RSConfig):
    """Yield (bank, sub, row) per input row read. Mirrors lpu_rs.cpp
    run_start() outer (bm, bk) loop and inner i-row loop."""
    k_size = cfg.k_size()
    for bm in range(0, cfg.m, cfg.tile_m):
        for bk in range(0, k_size, cfg.tile_k):
            tile_m_cur = min(cfg.tile_m, cfg.m - bm)
            for i in range(tile_m_cur):
                addr = cfg.src_addr + (bm + i) * k_size + bk
                yield parse_mm_addr(addr)


def _iter_write_addrs(cfg: RSConfig):
    """Yield (bank, sub, row, row_id_in_fifo, drain_count) per output row write.

    row_id_in_fifo is the i index within the current tile (0..num_rows-1),
    which is the ReshapeFIFO row to drain.

    drain_count is the number of ELEMENTS popped from the FIFO row for this
    output write -- equals tile_m_cur (BIT8) or tile_m_cur (BIT16, in 16-bit
    elements), reflecting the actual output row width when m doesn't fill a
    full tile_m slice.
    """
    k_size = cfg.k_size()
    for bm in range(0, cfg.m, cfg.tile_m):
        for bk in range(0, k_size, cfg.tile_k):
            tile_m_cur = min(cfg.tile_m, cfg.m - bm)
            tile_k_cur = min(cfg.tile_k, k_size - bk)
            if cfg.data_type == RS_DATA_TYPE_BIT8:
                num_rows = tile_k_cur
            else:
                num_rows = tile_k_cur // 2
            for i in range(num_rows):
                if cfg.data_type == RS_DATA_TYPE_BIT8:
                    offset = (bk + i) * cfg.m + bm
                else:
                    offset = (bk // 2 + i) * (cfg.m * 2) + bm * 2
                addr = cfg.dest_addr + offset
                bank, sub, row = parse_mm_addr(addr)
                yield bank, sub, row, i, tile_m_cur


# ── main entry ───────────────────────────────────────────────────────────────

def translate(inst,
              group_id_base: int,
              cross_lpu_pre_groups: Optional[List[int]] = None,
              ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Translate one RunRS RunInst into simulator groups.

    Returns (groups, gids, next_group_id_base), with empty cmd_lists
    compacted out.
    """
    cfg = rs_config_from_run_inst(inst)
    if cfg.bypass:
        return [], [], group_id_base

    P, capacity_per_row = _fifo_params(cfg.data_type)

    config_gid = group_id_base
    read_gid   = group_id_base + 1
    write_gid  = group_id_base + 2

    # Group 0 — rs_config: reset ReshapeFIFO for this data type / capacity.
    config_cmd = (LEVEL.RS, OPTYPE.rs_config, P, P, capacity_per_row)
    config_group = (config_gid, list(cross_lpu_pre_groups or []), [config_cmd])

    rs_cycle = SimConfig.rs_cycle   # snapshot once per translate (yaml-override)

    # Group 1 — rs_read (input). One inst per input tile row.
    read_cmds = []
    for bank, sub, row in _iter_read_addrs(cfg):
        read_cmds.append((LEVEL.RS, OPTYPE.rs_read,
                          (bank, sub, row), rs_cycle))
    read_group = (read_gid, [config_gid], read_cmds)

    # Group 2 — rs_write (output). One inst per output tile row. drain_count
    # is tile_m_cur for that tile (= cfg.m at the only boundary tile when
    # m < tile_m; = tile_m for interior tiles).
    write_cmds = []
    for bank, sub, row, row_id_in_fifo, drain_count in _iter_write_addrs(cfg):
        write_cmds.append((LEVEL.RS, OPTYPE.rs_write,
                           (bank, sub, row), row_id_in_fifo,
                           drain_count, rs_cycle))
    write_group = (write_gid, [config_gid], write_cmds)

    return _compact_groups([config_group, read_group, write_group],
                            group_id_base)


# ── compact: drop empty groups, remap gids, filter dead pre_group refs ───────

def _compact_groups(groups: List[Tuple[int, list, list]],
                     group_id_base: int
                     ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Same semantics as translators/pvpu.py::_compact_groups.
      - kept local gid    → remapped to new id
      - dropped local gid → reference removed
      - external gid      → passthrough
      - self-reference    → removed
    pre_group is de-duped while preserving original order.
    """
    n_total = len(groups)
    local_range_end = group_id_base + n_total

    kept = [g for g in groups if g[2]]
    remap: Dict[int, int] = {old_gid: group_id_base + i
                              for i, (old_gid, _, _) in enumerate(kept)}

    out: List[Tuple[int, list, list]] = []
    for old_gid, pre, cmds in kept:
        new_gid = remap[old_gid]
        seen = set()
        new_pre = []
        for p in pre:
            if p in remap:
                np_ = remap[p]
            elif group_id_base <= p < local_range_end:
                continue
            else:
                np_ = p
            if np_ == new_gid or np_ in seen:
                continue
            seen.add(np_)
            new_pre.append(np_)
        out.append((new_gid, new_pre, cmds))

    new_gids = [remap[old_gid] for old_gid, _, _ in kept]
    next_gid_base = group_id_base + len(kept)
    return out, new_gids, next_gid_base
