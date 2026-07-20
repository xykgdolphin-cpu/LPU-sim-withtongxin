#!/usr/bin/env python3
"""Shared helpers for LD/ST translators.

LD and ST have identical 3D-loop semantics; they differ only in:
  - which direction is "global" (DRAM) vs "local" (SRAM)
  - which DRAM-side byte alignment is required for chunk splitting

Once the per-inst fields are normalized into a `DMAConfig` (fields already
named `glb_*` / `loc_*`), all downstream logic — 3D→1D expansion, DRAM-aligned
chunking, 64B crossing report, SRAM bank coverage — is direction-neutral.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List


# ── SRAM address decoding (see __old_mm_port/parse_addr.py:L10-L15) ─────────
#   [4:0]   word (32B)
#   [7:5]   bank
#   [17:8]  row
#   [19:18] subbank
SRAM_BANK_SHIFT    = 5      # [7:5]
SRAM_BANK_MASK     = 0x7
SRAM_ROW_SHIFT     = 8      # [17:8]
SRAM_ROW_MASK      = 0x3FF
SRAM_SUBBANK_SHIFT = 18     # [19:18]
SRAM_SUBBANK_MASK  = 0x3
SRAM_WORD_BYTES    = 1 << SRAM_BANK_SHIFT  # 32B per bank-word


def parse_mm_addr(addr: int):
    """Extract (bank, subbank, row) from a byte-level SRAM address."""
    bank    = (addr >> SRAM_BANK_SHIFT)    & SRAM_BANK_MASK
    row     = (addr >> SRAM_ROW_SHIFT)     & SRAM_ROW_MASK
    subbank = (addr >> SRAM_SUBBANK_SHIFT) & SRAM_SUBBANK_MASK
    return bank, subbank, row


@dataclass
class DMAConfig:
    """Normalized LD/ST config — field names match the user-facing spec.

    glb_* is always the DRAM side; loc_* is always the SRAM side, regardless
    of whether the hardware instruction calls them src or dest.
    """
    bypass: int
    loc_addr: int
    glb_addr: int
    len_1d: int
    loop_3: int
    loop_2: int
    loop_1: int
    loc_strid_3: int
    glb_strid_3: int
    loc_strid_2: int
    glb_strid_2: int
    loc_strid_1: int
    glb_strid_1: int

    @property
    def N1(self) -> int: return self.loop_1 + 1
    @property
    def N2(self) -> int: return self.loop_2 + 1
    @property
    def N3(self) -> int: return self.loop_3 + 1
    @property
    def length(self) -> int: return self.len_1d + 1


@dataclass
class Transfer1D:
    k3: int
    k2: int
    k1: int
    glb_addr: int
    loc_addr: int
    length: int


@dataclass
class Chunk:
    """One DRAM-aligned sub-transfer; local addr passively follows."""
    k3: int
    k2: int
    k1: int
    chunk_idx: int
    glb_addr: int
    loc_addr: int
    length: int


def _as_int(s) -> int:
    s = str(s)
    return int(s, 16) if s.lower().startswith('0x') else int(s)


# ── Step 1: 3D → 1D ─────────────────────────────────────────────────────────

def expand_3d_to_1d(cfg: DMAConfig) -> List[Transfer1D]:
    out: List[Transfer1D] = []
    length = cfg.length
    for k3 in range(cfg.N3):
        for k2 in range(cfg.N2):
            for k1 in range(cfg.N1):
                glb = (cfg.glb_addr
                       + k1 * cfg.glb_strid_1
                       + k2 * cfg.glb_strid_2
                       + k3 * cfg.glb_strid_3)
                loc = (cfg.loc_addr
                       + k1 * cfg.loc_strid_1
                       + k2 * cfg.loc_strid_2
                       + k3 * cfg.loc_strid_3)
                out.append(Transfer1D(k3, k2, k1, glb, loc, length))
    return out


# ── Step 2: DRAM-align split ────────────────────────────────────────────────

def split_by_dram_align(t: Transfer1D, align: int) -> List[Chunk]:
    """Slice one 1D transfer so each chunk's glb span stays within a single
    `align`-byte DRAM block. Local (SRAM) addr passively follows the split."""
    chunks: List[Chunk] = []
    remaining = t.length
    glb = t.glb_addr
    loc = t.loc_addr
    idx = 0
    while remaining > 0:
        next_boundary = (glb // align + 1) * align
        chunk_len = min(remaining, next_boundary - glb)
        chunks.append(Chunk(t.k3, t.k2, t.k1, idx, glb, loc, chunk_len))
        glb += chunk_len
        loc += chunk_len
        remaining -= chunk_len
        idx += 1
    return chunks


def iter_chunks(cfg: DMAConfig, dram_align: int) -> List[Chunk]:
    out: List[Chunk] = []
    for t in expand_3d_to_1d(cfg):
        out.extend(split_by_dram_align(t, dram_align))
    return out


# ── Analysis ────────────────────────────────────────────────────────────────

def _crossings_within(start: int, length: int, boundary: int) -> List[int]:
    """Byte offsets in [1, length) where start+off is a multiple of boundary."""
    if length <= 0:
        return []
    first = (boundary - start % boundary) % boundary
    if first == 0:
        first = boundary
    return list(range(first, length, boundary))


def sram_banks_covered(loc_addr: int, length: int) -> List[int]:
    """Sorted list of SRAM bank ids (0..7) touched by [loc_addr, loc_addr+length)."""
    if length <= 0:
        return []
    first_word = loc_addr >> SRAM_BANK_SHIFT
    last_word = (loc_addr + length - 1) >> SRAM_BANK_SHIFT
    return sorted({w & SRAM_BANK_MASK for w in range(first_word, last_word + 1)})


def chunk_64b_report(c: Chunk) -> dict:
    """DRAM-side vs SRAM-side 64B crossings + SRAM banks covered."""
    glb_cross = _crossings_within(c.glb_addr, c.length, 64)
    loc_cross = _crossings_within(c.loc_addr, c.length, 64)
    return {
        'glb_mod64': c.glb_addr % 64,
        'loc_mod64': c.loc_addr % 64,
        'glb_crossings': glb_cross,
        'loc_crossings': loc_cross,
        'aligned': glb_cross == loc_cross,
        'sram_banks': sram_banks_covered(c.loc_addr, c.length),
    }


# ── Reporting ───────────────────────────────────────────────────────────────

def summarize(cfg: DMAConfig, transfers: List[Transfer1D], chunks: List[Chunk],
              dram_align: int, max_t: int = 3, max_c: int = 6) -> None:
    print(f'  cfg:  bypass={cfg.bypass}  length={cfg.length}  '
          f'N(3,2,1)=({cfg.N3},{cfg.N2},{cfg.N1})')
    print(f'        glb_addr={cfg.glb_addr}  loc_addr={cfg.loc_addr}')
    print(f'        glb_strid(1,2,3)=({cfg.glb_strid_1},{cfg.glb_strid_2},{cfg.glb_strid_3})')
    print(f'        loc_strid(1,2,3)=({cfg.loc_strid_1},{cfg.loc_strid_2},{cfg.loc_strid_3})')

    print(f'  1D transfers: {len(transfers)}  (first {min(max_t, len(transfers))} shown)')
    for t in transfers[:max_t]:
        print(f'    (k3,k2,k1)=({t.k3},{t.k2},{t.k1})  '
              f'glb={t.glb_addr}  loc={t.loc_addr}  len={t.length}')

    n_aligned = sum(1 for c in chunks if chunk_64b_report(c)['aligned'])
    print(f'  DRAM-aligned chunks (align={dram_align}B): {len(chunks)}  '
          f'(64B crossings DRAM==SRAM: {n_aligned}/{len(chunks)})'
          f'  (first {min(max_c, len(chunks))} shown)')
    for c in chunks[:max_c]:
        r = chunk_64b_report(c)
        tag = 'aligned' if r['aligned'] else 'MISALIGNED'
        print(f'    [{c.k3},{c.k2},{c.k1}#{c.chunk_idx}]  '
              f'glb={c.glb_addr} (mod{dram_align}={c.glb_addr % dram_align}, '
              f'mod64={r["glb_mod64"]})  '
              f'loc={c.loc_addr} (mod64={r["loc_mod64"]})  len={c.length}')
        print(f'        64B cross DRAM@{r["glb_crossings"]}  '
              f'SRAM@{r["loc_crossings"]}  ({tag})')
        print(f'        SRAM banks covered: {r["sram_banks"]}')


def run_demo(log_path: str, unit_type: str, run_nums: Iterable[int],
             config_builder, dram_align: int) -> None:
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    lpu_root = os.path.dirname(here)
    if lpu_root not in sys.path:
        sys.path.insert(0, lpu_root)
    from pipeline import parse_log

    insts = parse_log(log_path)
    by_key = {(i.unit_type, i.run_num): i for i in insts}
    for rn in run_nums:
        inst = by_key.get((unit_type, rn))
        print(f'=== {unit_type}_{rn} ===')
        if inst is None:
            print('  (not found)'); continue
        cfg = config_builder(inst)
        ts = expand_3d_to_1d(cfg)
        cs = iter_chunks(cfg, dram_align)
        summarize(cfg, ts, cs, dram_align)
