#!/usr/bin/env python3
"""ST address mapping — SRAM 32B-bank reads + DRAM 32B sub-chan writes per chunk.

Mirror of `translators/ld_model.py` with producer/consumer axes swapped:
  - LD: 1 DRAM read (producer) per chan, 1+ SRAM writes (consumer) per bank-word
  - ST: 1+ SRAM reads (producer) per bank-word, 1 DRAM write (consumer) per sub-chan

`chan_id == sram_bank` so the FIFO keeps `chans_per_line == 8` (uniform with LD).
A 64B-aligned ST chunk touches at most 3 consecutive bank-words (word `w` →
bank `w & 7`), all distinct; cross-chunk reuse is fine because each chunk
gets its own `line_idx`.

Address-side only: nothing here is event-driven. The time-aware FIFO model
is `sim/fifo.py:DramSramFifo`; the simulator wires it up in
`sim/hw_system.py`'s ST branch.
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
class StHwParams:
    chan_bytes: int = 32           # one DRAM 32B sub-chan
    chans_per_line: int = 8        # FIFO chan_id space (== sram_bank space)
    bank_bytes: int = 32           # SRAM bank width
    num_sram_banks: int = 8
    fifo_capacity_lines: int = 16

    @property
    def line_bytes(self) -> int:
        # ST DRAM line = 2 sub-chans = 64 B
        return self.chan_bytes * 2


# ── Per-32B atoms ───────────────────────────────────────────────────────────

@dataclass
class SramRead:
    """One 32B read from SRAM into the FIFO."""
    line_idx: int                  # which 64B ST line
    chan_id: int                   # FIFO chan_id == sram_bank
    sram_bank: int
    sram_addr: int                 # 32B-aligned SRAM byte address
    valid_offset: int              # first valid byte within the 32B slot
    valid_length: int              # number of valid bytes


@dataclass
class DramWrite:
    """One 32B write from FIFO into a DRAM sub-chan."""
    line_idx: int
    sub_chan_id: int               # 0 (lower 32B) or 1 (upper 32B)
    chans_needed: Tuple[int, ...]  # sram_bank ids whose source range covers this sub-chan
    glb_addr: int                  # 32B-aligned DRAM byte address


# ── Address mapping ─────────────────────────────────────────────────────────

def map_st_chunk(chunk: Chunk, line_idx: int,
                 hw: StHwParams = StHwParams()
                 ) -> Tuple[List[SramRead], List[DramWrite]]:
    """Translate one ST chunk into SRAM 32B-bank reads + DRAM 32B-subchan writes.

    Each chunk is contained in a single 64B-aligned DRAM line (guaranteed by
    `_dma_common.split_by_dram_align(..., 64)`). Each DRAM 32B sub-chan write
    may pull from one OR two SRAM bank-reads depending on (loc-glb) offset —
    `chans_needed` lists the sram_bank ids contributing.
    """
    chan_bytes = hw.chan_bytes
    bank_bytes = hw.bank_bytes
    line_bytes = hw.line_bytes
    num_banks = hw.num_sram_banks

    line_base = (chunk.glb_addr // line_bytes) * line_bytes
    end_glb = chunk.glb_addr + chunk.length - 1
    if (end_glb // line_bytes) * line_bytes != line_base:
        raise ValueError(f'chunk crosses {line_bytes}B DRAM line: {chunk}')

    # SRAM reads (producer): one per bank-word touched.
    word_lo = chunk.loc_addr // bank_bytes
    word_hi = (chunk.loc_addr + chunk.length - 1) // bank_bytes
    sram_reads: List[SramRead] = []
    for w in range(word_lo, word_hi + 1):
        s_lo = max(chunk.loc_addr, w * bank_bytes)
        s_hi = min(chunk.loc_addr + chunk.length, (w + 1) * bank_bytes)
        bank = w % num_banks
        sram_reads.append(SramRead(
            line_idx=line_idx,
            chan_id=bank,
            sram_bank=bank,
            sram_addr=w * bank_bytes,
            valid_offset=s_lo - w * bank_bytes,
            valid_length=s_hi - s_lo,
        ))

    # DRAM writes (consumer): one per 32B sub-chan touched.
    sub_lo = (chunk.glb_addr - line_base) // chan_bytes
    sub_hi = (end_glb - line_base) // chan_bytes
    dram_writes: List[DramWrite] = []
    for sub in range(sub_lo, sub_hi + 1):
        sub_glb_lo = max(chunk.glb_addr, line_base + sub * chan_bytes)
        sub_glb_hi = min(chunk.glb_addr + chunk.length, line_base + (sub + 1) * chan_bytes)
        sub_loc_lo = sub_glb_lo - chunk.glb_addr + chunk.loc_addr
        sub_loc_hi = sub_glb_hi - chunk.glb_addr + chunk.loc_addr
        w_lo = sub_loc_lo // bank_bytes
        w_hi = (sub_loc_hi - 1) // bank_bytes
        chans_needed = tuple(sorted({w % num_banks for w in range(w_lo, w_hi + 1)}))
        dram_writes.append(DramWrite(
            line_idx=line_idx,
            sub_chan_id=sub,
            chans_needed=chans_needed,
            glb_addr=line_base + sub * chan_bytes,
        ))
    return sram_reads, dram_writes


def map_st(cfg: DMAConfig, hw: StHwParams = StHwParams()) -> dict:
    """Plan a whole ST: per-line sram_reads / dram_writes + writes_required."""
    chunks = iter_chunks(cfg, hw.line_bytes)
    lines = []
    writes_required: Dict[int, int] = {}
    for idx, ch in enumerate(chunks):
        sr, dw = map_st_chunk(ch, idx, hw)
        lines.append({
            'idx': idx, 'chunk': ch,
            'sram_reads': sr, 'dram_writes': dw,
        })
        writes_required[idx] = len(dw)
    return {'lines': lines, 'writes_required': writes_required}


# ── demo ────────────────────────────────────────────────────────────────────

def _demo_one_chunk(log_path: str, run_num: int, line_idx: int = 0) -> None:
    from pipeline import parse_log
    from translators.st import st_config_from_run_inst

    insts = parse_log(log_path)
    inst = next(i for i in insts if i.unit_type == 'ST' and i.run_num == run_num)
    cfg = st_config_from_run_inst(inst)
    hw = StHwParams()
    plan = map_st(cfg, hw)

    print(f'=== ST_{run_num}  line {line_idx}  hw={hw} ===')
    print(f'  total lines={len(plan["lines"])}')
    sample = plan['lines'][line_idx]
    ch = sample['chunk']
    print(f'  chunk: glb={ch.glb_addr} (mod32={ch.glb_addr%32})  '
          f'loc={ch.loc_addr} (mod32={ch.loc_addr%32})  len={ch.length}')
    print(f'    SRAM reads ({len(sample["sram_reads"])}):')
    for r in sample['sram_reads']:
        print(f'      bank={r.sram_bank} (chan={r.chan_id})  sram={r.sram_addr}  '
              f'valid=[{r.valid_offset}, +{r.valid_length})')
    print(f'    DRAM writes ({len(sample["dram_writes"])}):')
    for w in sample['dram_writes']:
        print(f'      sub_chan={w.sub_chan_id}  glb={w.glb_addr}  '
              f'chans_needed={list(w.chans_needed)}')


if __name__ == '__main__':
    default_log = ('kernels/Qwen3PrefillQuant_case03_03_11_32_57/'
                   'lpu_st_only.log')
    log = sys.argv[1] if len(sys.argv) > 1 else default_log
    _demo_one_chunk(log, 1, 0)
    _demo_one_chunk(log, 2, 0)
    _demo_one_chunk(log, 3, 0)
