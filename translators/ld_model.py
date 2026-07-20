#!/usr/bin/env python3
"""LD address mapping — DRAM 32B reads + SRAM 32B-bank writes per chunk.

Pipeline split (per user direction):
  translators/ld_model.py  — address dependency generation (this file)
  sim/fifo.py              — time-aware FIFO simulation model

This module stays purely combinational: given an `LDChunk` (or whole LDConfig)
plus `HwParams`, produce the `DramRead` / `SramWrite` lists used to drive the
sim model. Nothing here is event-driven; nothing is hard-coded — all sizes go
through `HwParams`.
"""

from __future__ import annotations

import os, sys
_LPU_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LPU_ROOT not in sys.path:
    sys.path.insert(0, _LPU_ROOT)

from dataclasses import dataclass
from typing import Dict, List, Tuple

from translators._dma_common import Chunk, DMAConfig, iter_chunks


# ── Hardware parameters ─────────────────────────────────────────────────────

@dataclass(frozen=True)
class HwParams:
    chan_bytes: int = 32           # one DRAM 32B channel
    chans_per_line: int = 8        # 32B chans per 256B DRAM line
    bank_bytes: int = 32           # SRAM bank width
    num_sram_banks: int = 8        # number of SRAM banks
    fifo_capacity_lines: int = 16  # FIFO depth in 256B lines

    @property
    def line_bytes(self) -> int:
        return self.chan_bytes * self.chans_per_line


# ── Per-32B atoms ───────────────────────────────────────────────────────────

@dataclass
class DramRead:
    """One 32B read from DRAM into the FIFO."""
    line_idx: int       # which 256B line (LD-local)
    chan_id: int        # which 32B chan within the line (0..chans_per_line-1)
    glb_addr: int       # 32B-aligned DRAM byte address


@dataclass
class SramWrite:
    """One 32B write from FIFO into an SRAM bank slot."""
    line_idx: int                 # source 256B line
    chans_needed: Tuple[int, ...] # which DRAM chans of that line must be ready
    sram_bank: int
    sram_addr: int                # 32B-aligned SRAM byte address
    valid_offset: int             # first valid byte within the 32B slot
    valid_length: int             # number of valid bytes


# ── Address mapping ─────────────────────────────────────────────────────────

def map_chunk(chunk: Chunk, line_idx: int,
              hw: HwParams = HwParams()
              ) -> Tuple[List[DramRead], List[SramWrite]]:
    """Translate one LDChunk into DRAM 32B reads + SRAM 32B-bank writes.

    Each chunk is contained in a single `line_bytes`-aligned DRAM line
    (guaranteed by `_dma_common.split_by_dram_align`). Each SRAM 32B-bank
    write may pull from one OR two DRAM chans depending on (glb-loc) offset
    — both cases are spelled out in `chans_needed`.

    When loc%bank_bytes != 0 and the chunk fully covers a 256B DRAM line, the
    SRAM range spans `chans_per_line + 1` bank slots; the first/last slots
    share a bank id but live on different rows, so they are emitted as two
    independent writes.
    """
    chan_bytes = hw.chan_bytes
    bank_bytes = hw.bank_bytes
    line_bytes = hw.line_bytes
    num_banks = hw.num_sram_banks

    line_base = (chunk.glb_addr // line_bytes) * line_bytes
    end_glb = chunk.glb_addr + chunk.length - 1
    if (end_glb // line_bytes) * line_bytes != line_base:
        raise ValueError(f'chunk crosses {line_bytes}B DRAM line: {chunk}')

    chan_lo = (chunk.glb_addr - line_base) // chan_bytes
    chan_hi = (end_glb - line_base) // chan_bytes
    dram_reads = [
        DramRead(line_idx=line_idx, chan_id=c,
                 glb_addr=line_base + c * chan_bytes)
        for c in range(chan_lo, chan_hi + 1)
    ]

    word_lo = chunk.loc_addr // bank_bytes
    word_hi = (chunk.loc_addr + chunk.length - 1) // bank_bytes
    sram_writes: List[SramWrite] = []
    for w in range(word_lo, word_hi + 1):
        s_lo = max(chunk.loc_addr, w * bank_bytes)
        s_hi = min(chunk.loc_addr + chunk.length, (w + 1) * bank_bytes)
        g_lo = s_lo - chunk.loc_addr + chunk.glb_addr
        g_hi = s_hi - chunk.loc_addr + chunk.glb_addr
        c_lo = (g_lo - line_base) // chan_bytes
        c_hi = (g_hi - 1 - line_base) // chan_bytes
        sram_writes.append(SramWrite(
            line_idx=line_idx,
            chans_needed=tuple(range(c_lo, c_hi + 1)),
            sram_bank=w % num_banks,
            sram_addr=w * bank_bytes,
            valid_offset=s_lo - w * bank_bytes,
            valid_length=s_hi - s_lo,
        ))
    return dram_reads, sram_writes


def map_ld(cfg: DMAConfig, hw: HwParams = HwParams()) -> dict:
    """Plan a whole LD: per-line dram_reads / sram_writes + writes_required."""
    chunks = iter_chunks(cfg, hw.line_bytes)
    lines = []
    writes_required: Dict[int, int] = {}
    for idx, ch in enumerate(chunks):
        dr, sw = map_chunk(ch, idx, hw)
        lines.append({
            'idx': idx, 'chunk': ch,
            'dram_reads': dr, 'sram_writes': sw,
        })
        writes_required[idx] = len(sw)
    return {'lines': lines, 'writes_required': writes_required}


# ── demo ────────────────────────────────────────────────────────────────────

def _demo_one_chunk(log_path: str, run_num: int, line_idx: int = 0) -> None:
    from pipeline import parse_log
    from translators.ld import ld_config_from_run_inst

    insts = parse_log(log_path)
    inst = next(i for i in insts if i.unit_type == 'LD' and i.run_num == run_num)
    cfg = ld_config_from_run_inst(inst)
    hw = HwParams()
    plan = map_ld(cfg, hw)

    print(f'=== LD_{run_num}  line {line_idx}  hw={hw} ===')
    print(f'  total lines={len(plan["lines"])}')
    sample = plan['lines'][line_idx]
    ch = sample['chunk']
    print(f'  chunk: glb={ch.glb_addr} (mod32={ch.glb_addr%32})  '
          f'loc={ch.loc_addr} (mod32={ch.loc_addr%32})  len={ch.length}')
    print(f'    DRAM reads ({len(sample["dram_reads"])}):')
    for r in sample['dram_reads']:
        print(f'      chan={r.chan_id}  glb={r.glb_addr}')
    print(f'    SRAM writes ({len(sample["sram_writes"])}):')
    for w in sample['sram_writes']:
        print(f'      bank={w.sram_bank}  sram={w.sram_addr}  '
              f'chans_needed={list(w.chans_needed)}  '
              f'valid=[{w.valid_offset}, +{w.valid_length})')


if __name__ == '__main__':
    default_log = ('kernels/Qwen3PrefillQuant_case03_03_11_32_57/'
                   'lpu_ld_only.log')
    log = sys.argv[1] if len(sys.argv) > 1 else default_log
    _demo_one_chunk(log, 1, 0)   # 252B head chunk
    _demo_one_chunk(log, 1, 1)   # 256B body chunk: 8+1 SRAM writes (bank 7 dup)
    _demo_one_chunk(log, 6, 0)   # 192B chunk: chans 0..6 only
