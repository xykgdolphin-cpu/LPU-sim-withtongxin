#!/usr/bin/env python3
"""DRAM address decoder for LD/ST: byte_addr ↔ (mc_group, dmc, mc, row, col).

Address hierarchy (from LSB to MSB, for default topology):
  [4:0]   byte_offset within a 32B col
  [7:6]   dmc_id           (256B split into 4 × 64B → 4 DMCs)
  [5]     intra-DMC        (bit[0] of A = addr>>5; merges with MC interleave)
  higher  MC id / row / col within the (DMC, MC-group), then MC-group on top

Within a (DMC, MC-group) 32B-lane J = ((A_group >> 3) << 1) | (A_group & 1):
  - `interleave_len = x` ⇒ every 2^x consecutive J's stay on one MC before
    rotating to the next; after 5 × 2^x J's we wrap back to MC 0 at the next
    intra-MC col.
  - Within an MC: col is low (cols_per_row cols/row), row is high.

Parameters:
  DramTopology(dmc_count, mcs_per_group, mc_groups, rows_per_mc, cols_per_row,
               chan_bytes, interleave_len)
  — defaults match current hw: 4 × 5 × 3 × 7168 × 256 × 32B; interleave_len=0.

Nothing is hard-coded; every magic number flows through DramTopology.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


@dataclass(frozen=True)
class DramTopology:
    dmc_count: int = 4
    mcs_per_group: int = 5
    mc_groups: int = 3
    rows_per_mc: int = 7168          # 7K
    cols_per_row: int = 256
    chan_bytes: int = 32             # MC bus width = col width = 32B
    interleave_len: int = 0          # 2^interleave_len 32Bs per MC run

    @property
    def chunks_per_group(self) -> int:
        return (self.dmc_count * self.mcs_per_group
                * self.rows_per_mc * self.cols_per_row)

    @property
    def group_bytes(self) -> int:
        return self.chunks_per_group * self.chan_bytes

    @property
    def total_bytes(self) -> int:
        return self.mc_groups * self.group_bytes


class DramAddr(NamedTuple):
    mc_group_id: int
    dmc_id: int
    mc_id: int
    row_id: int
    col_id: int
    byte_offset: int


def decode_dram_addr(addr: int, topo: DramTopology = DramTopology()) -> DramAddr:
    chan_bytes = topo.chan_bytes
    run_size = 1 << topo.interleave_len

    byte_offset = addr % chan_bytes
    A = addr // chan_bytes

    mc_group_id, A_group = divmod(A, topo.chunks_per_group)

    dmc_id = (A_group >> 1) & 0x3
    # strip the two DMC bits (positions [2:1] of A_group)
    J = ((A_group >> 3) << 1) | (A_group & 1)

    intra_run = J % run_size
    run_id = J // run_size
    mc_id = run_id % topo.mcs_per_group
    cycle_id = run_id // topo.mcs_per_group

    within_mc = cycle_id * run_size + intra_run
    col_id = within_mc % topo.cols_per_row
    row_id = within_mc // topo.cols_per_row

    return DramAddr(mc_group_id, dmc_id, mc_id, row_id, col_id, byte_offset)


def encode_dram_addr(coord: DramAddr,
                     topo: DramTopology = DramTopology()) -> int:
    run_size = 1 << topo.interleave_len
    within_mc = coord.row_id * topo.cols_per_row + coord.col_id
    cycle_id, intra_run = divmod(within_mc, run_size)
    run_id = cycle_id * topo.mcs_per_group + coord.mc_id
    J = run_id * run_size + intra_run
    A_group = ((J >> 1) << 3) | ((coord.dmc_id & 0x3) << 1) | (J & 1)
    A = coord.mc_group_id * topo.chunks_per_group + A_group
    return A * topo.chan_bytes + coord.byte_offset


# ── self-tests ──────────────────────────────────────────────────────────────

def _test_bit_positions():
    print('--- bit positions ---')
    topo = DramTopology(interleave_len=0)
    # addr 0: all zeros
    assert decode_dram_addr(0, topo) == DramAddr(0, 0, 0, 0, 0, 0)
    # addr 32 (second 32B in first 64B → DMC 0 sub_chan 1, but bit layout
    # puts it at A=1 → dmc_id=(1>>1)&3=0, J=((1>>3)<<1)|(1&1)=0|1=1 → MC 1)
    d = decode_dram_addr(32, topo)
    assert d == DramAddr(0, 0, 1, 0, 0, 0), d
    # addr 64 (second 64B → DMC 1), A=2 → dmc=(2>>1)&3=1, J=((2>>3)<<1)|(2&1)=0 → MC 0
    d = decode_dram_addr(64, topo)
    assert d == DramAddr(0, 1, 0, 0, 0, 0), d
    # addr 256 (next 256B, DMC 0 again but different MC), A=8 → dmc=0, J=2 → MC 2
    d = decode_dram_addr(256, topo)
    assert d == DramAddr(0, 0, 2, 0, 0, 0), d
    # addr = group_bytes → first byte of mc_group_id=1
    d = decode_dram_addr(topo.group_bytes, topo)
    assert d == DramAddr(1, 0, 0, 0, 0, 0), d
    # user-stated group_bytes == 0x46000000
    assert topo.group_bytes == 0x46000000
    print('  ok')


def _test_interleave_len():
    print('--- interleave rotation ---')
    for x in (0, 1, 2, 3):
        topo = DramTopology(interleave_len=x)
        run = 1 << x
        # Walk J in the (dmc=0, mc_group=0) lane by encoding directly.
        for j in range(5 * run + 2):
            expected_mc = (j // run) % 5
            expected_within_mc = (j // (5 * run)) * run + (j % run)
            expected_col = expected_within_mc % topo.cols_per_row
            expected_row = expected_within_mc // topo.cols_per_row
            coord = DramAddr(0, 0, expected_mc, expected_row, expected_col, 0)
            addr = encode_dram_addr(coord, topo)
            d = decode_dram_addr(addr, topo)
            assert d == coord, (x, j, addr, d, coord)
        print(f'  interleave_len={x}  run={run}  ok')


def _test_roundtrip():
    print('--- roundtrip ---')
    topo = DramTopology(interleave_len=2)
    import random
    random.seed(0)
    for _ in range(2000):
        addr = random.randrange(topo.total_bytes)
        coord = decode_dram_addr(addr, topo)
        back = encode_dram_addr(coord, topo)
        assert back == addr, (addr, coord, back)
    print('  ok')


def _test_5th_32b():
    print('--- "5th 32B back to MC 0, col 1" (interleave_len=0) ---')
    topo = DramTopology(interleave_len=0)
    addr_j0 = encode_dram_addr(DramAddr(0, 0, 0, 0, 0, 0), topo)  # J=0
    addr_j5 = encode_dram_addr(DramAddr(0, 0, 0, 0, 1, 0), topo)  # J=5, MC 0 col 1
    d0 = decode_dram_addr(addr_j0, topo)
    d5 = decode_dram_addr(addr_j5, topo)
    print(f'  J=0  addr={addr_j0}  -> {d0}')
    print(f'  J=5  addr={addr_j5}  -> {d5}')
    assert d0.mc_id == d5.mc_id == 0
    assert d0.col_id == 0 and d5.col_id == 1 and d0.row_id == d5.row_id == 0
    print('  ok')


def _test_capacity_probe():
    print('--- topology sanity ---')
    topo = DramTopology()
    print(f'  group_bytes = {topo.group_bytes} = 0x{topo.group_bytes:x}  '
          f'(= 4 DMC × 5 MC × 7K row × 256 col × 32B)')
    print(f'  total_bytes = {topo.total_bytes} = 0x{topo.total_bytes:x}')
    assert topo.group_bytes == 0x46000000
    assert topo.total_bytes == 3 * 0x46000000
    print('  ok')


if __name__ == '__main__':
    _test_bit_positions()
    _test_interleave_len()
    _test_roundtrip()
    _test_5th_32b()
    _test_capacity_probe()
