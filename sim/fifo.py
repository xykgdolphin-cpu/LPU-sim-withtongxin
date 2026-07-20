#!/usr/bin/env python3
"""Time-aware DRAM→SRAM FIFO for event-driven LD/ST simulation.

Used by the simulator to model the FIFO between DMC reads and SRAM bank
writes. Address-side mapping (DramRead / SramWrite generation) lives in
`translators/ld_model.py`; this file focuses on temporal semantics:

  - admit() carries a `complete_time` — when the 32B chan actually lands
  - earliest_start_time() returns the time the SRAM-side write can begin,
    or None if some required chan hasn't arrived yet
  - write() carries a `complete_time` — when this write finishes draining

Lifecycle: `config({line_idx: writes_required, ...})` registers a new LD's
lines and asserts the FIFO is empty (i.e., the prior LD has fully drained
its declared writes). There is no end_ld / cross-LD reuse — the upper
instruction stream guarantees ordering between LDs, and each config() is
treated as a fresh start.

Invariant the FIFO relies on: every chan needed by some sram_write of a
line is admitted before that write fires (enforced by earliest_start_time).
Therefore, by the time writes_remaining hits 0 for a line, ALL chans
referenced by any of its writes have been admitted — and that union must
equal the full set of dram_reads for the line, otherwise we'd have orphan
DRAM reads (i.e., bytes pulled from DRAM that no SRAM bank ever consumes).
If this invariant breaks at runtime, the bug is upstream in map_ld /
dep analysis, NOT in the FIFO model.

Keys are plain `int` line indices; line numbering resets per LD.

Hardware sizing (capacity_lines, chans_per_line) is supplied at construction
time — nothing is hard-coded.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple


class DramSramFifo:
    def __init__(self, capacity_lines: int, chans_per_line: int):
        if capacity_lines <= 0 or chans_per_line <= 0:
            raise ValueError('capacity_lines / chans_per_line must be > 0')
        self.capacity_lines = capacity_lines
        self.chans_per_line = chans_per_line
        # admitted lines:  idx -> {chan_times: dict[chan_id, t], writes_remaining: int}
        self._lines: Dict[int, dict] = {}
        # registered but not yet admitted
        self._pending_writes: Dict[int, int] = {}
        # In-order admission cursor: monotonically scans through configured
        # line indices in sorted order. self._next_pending always equals
        # self._pending_keys[self._cursor] if still in range, else None.
        self._pending_keys: List[int] = []
        self._cursor: int = 0
        self._next_pending: Optional[int] = None

        # Per-slot capacity release-times. FIFO order: front = oldest-freed slot,
        # back = newest-freed. A new line admit pops the front to claim that
        # slot; that slot's release_time becomes a lower bound on the line's
        # earliest start. An eviction (last write of a line completes) appends
        # the complete_time to the back. Initially capacity_lines zeros — all
        # slots immediately available at cycle 0.
        self._release_times: Deque[int] = deque([0] * capacity_lines)
        # Reservations cached so repeated can_admit() calls for the same line
        # (e.g. across sim iterations or per-chan check_inst) stay idempotent:
        # the first call pops a slot and caches its release_time here; admit()
        # later commits the reservation. The reservation is consumed on the
        # first admit(line, ...). Persistent until consumed (the inst queue
        # guarantees every cmd is eventually issued).
        self._reserved: Dict[int, int] = {}

    # ── lifecycle ──
    def config(self, writes_required: Dict[int, int]) -> None:
        """Register the active LD's writes_required per line_idx.

        Asserts the FIFO is fully drained from the previous LD (no admitted
        lines, no pending registrations). Raises RuntimeError if not — that
        signals a contract break: either writes_required was overstated, or
        some line wasn't fully consumed before the next LD's config().
        """
        if self._lines or self._pending_writes:
            raise RuntimeError(
                'previous LD did not fully drain: '
                f'in_fifo={sorted(self._lines)} pending={sorted(self._pending_writes)}'
            )
        for idx, n in writes_required.items():
            if n <= 0:
                raise ValueError(f'writes_required must be > 0; got {n} for line {idx}')
            self._pending_writes[idx] = n
        self._pending_keys = sorted(self._pending_writes.keys())
        self._cursor = 0
        self._next_pending = (self._pending_keys[0]
                              if self._pending_keys else None)

    # ── DRAM read side ──
    def can_admit(self, line_idx: int) -> float:
        """Earliest time this line can be admitted (or further chans of an
        already-admitted line can fire); math.inf if it cannot.

        The slot's release_time stays the binding lower-bound for EVERY chan
        admit of the same line, not just the first one. Lifecycle:
          - 1st call for a new line   : pop a slot, cache in self._reserved
          - subsequent calls pre-admit: return cached value
          - calls post-admit          : return self._lines[line_idx]['slot_time']
          - on eviction (last write)  : self._lines entry is deleted, slot_time
                                        is dropped along with it
        Returns:
          int >= 0    — reservation time (use it in sync_point via max())
          math.inf    — not configured / earlier line still pending / no slot
        """
        if line_idx in self._lines:
            return self._lines[line_idx]['slot_time']
        if line_idx in self._reserved:
            return self._reserved[line_idx]
        if line_idx not in self._pending_writes:
            return math.inf
        if line_idx != self._next_pending:
            return math.inf
        if not self._release_times:
            return math.inf
        slot_time = self._release_times.popleft()
        self._reserved[line_idx] = slot_time
        return slot_time

    def admit(self, line_idx: int, chan_id: int, complete_time: int) -> None:
        """Record arrival of one 32B chan with its completion time. On first
        chan of a new line, commits the slot reservation cached by can_admit
        (or auto-reserves now) into self._lines[line]['slot_time']. Raises if
        the chan is re-admitted."""
        if not 0 <= chan_id < self.chans_per_line:
            raise ValueError(f'chan_id {chan_id} out of range')
        if complete_time < 0:
            raise ValueError('complete_time must be >= 0')
        if line_idx not in self._lines:
            if line_idx not in self._reserved:
                t = self.can_admit(line_idx)
                if t == math.inf:
                    raise RuntimeError(f'FIFO full, cannot admit line {line_idx}')
            if line_idx not in self._pending_writes:
                raise ValueError(f'line {line_idx} not configured (or already evicted)')
            slot_time = self._reserved.pop(line_idx)
            self._lines[line_idx] = {
                'chan_times': {},
                'writes_remaining': self._pending_writes.pop(line_idx),
                'slot_time': slot_time,
            }
            self._cursor += 1
            self._next_pending = (self._pending_keys[self._cursor]
                                  if self._cursor < len(self._pending_keys)
                                  else None)
        line = self._lines[line_idx]
        if chan_id in line['chan_times']:
            raise ValueError(f'chan {chan_id} of line {line_idx} already admitted')
        line['chan_times'][chan_id] = complete_time

    # ── SRAM write side ──
    def earliest_start_time(self, line_idx: int,
                            chans_needed: Iterable[int]) -> Optional[int]:
        """Earliest time the SRAM write can start.
          - None  -> some required chan hasn't been admitted yet
          - int   -> max(complete_time) across required chans (0 if no deps)
        """
        line = self._lines.get(line_idx)
        if line is None:
            return None
        chan_times = line['chan_times']
        latest = 0
        saw_any = False
        for c in chans_needed:
            t = chan_times.get(c)
            if t is None:
                return None
            if not saw_any or t > latest:
                latest = t
            saw_any = True
        return latest

    def write(self, line_idx: int, complete_time: int
              ) -> Tuple[bool, Optional[int]]:
        """Consume one SRAM-write credit at `complete_time`.
        Returns (evicted, evict_time): if last write, evict and return
        (True, complete_time); otherwise (False, None). On eviction, the
        slot's release time (= complete_time) is appended to the back of
        the capacity-release queue so a subsequent line can claim it.
        """
        if complete_time < 0:
            raise ValueError('complete_time must be >= 0')
        line = self._lines.get(line_idx)
        if line is None:
            raise RuntimeError(f'no line {line_idx} in FIFO')
        rem = line['writes_remaining'] - 1
        if rem <= 0:
            del self._lines[line_idx]
            self._release_times.append(complete_time)
            return True, complete_time
        line['writes_remaining'] = rem
        return False, None

    # ── observability ──
    def occupancy(self) -> int:
        return len(self._lines)

    def keys(self) -> List[int]:
        return sorted(self._lines.keys())

    def state(self, line_idx: int):
        line = self._lines.get(line_idx)
        if line is None:
            return None
        return {
            'chan_times': dict(line['chan_times']),
            'writes_remaining': line['writes_remaining'],
        }


# ── ReshapeFIFO ─────────────────────────────────────────────────────────────


class ReshapeFIFO:
    """All-row write + per-row drain abstract FIFO for the reshape unit.

    Unifies the physical FIFO (capacity 2+i bytes per row) + transpose array
    (P slots per row) into one abstract per-row FIFO. The FIFO->array internal
    1-cycle/element drain is modeled by two complementary mechanisms:

      A. Write side -- on read(row_id), append P staggered release times
         (T, T+1, ..., T+P-1) to the back of the row's slot deque. This caps
         the rate at which freed slots become writable again after a drain.

      B. Read side -- can_read = max(P-th element data time, last_drain + P).
         The array row must be fully refilled (P cycles at 1/cycle) before
         the next drain, even if the abstract FIFO has the data queued.

    Every rs_read writes ONE element to EACH active row simultaneously; every
    rs_write drains drain_count elements from ONE row. Inactive rows
    (16-bit mode disables odd physical rows) are not tracked.
    """

    def __init__(self):
        self._num_active = 0
        self._drain_count = 0           # default; can be overridden per read()
        self._row_data: List[Deque[int]] = []
        self._row_slot: List[Deque[int]] = []
        self._last_drain: List[int] = []
        self._last_drain_count: List[int] = []
        self._write_reserved: Optional[int] = None

    # ── lifecycle ──
    def config(self, num_active_rows: int, drain_count: int,
               capacity_per_row: Sequence[int]) -> None:
        """Reset for a new RunRS. Asserts the FIFO is fully drained from the
        prior RunRS (every row's data queue empty).

        drain_count is the *default* drain size for this RunRS. Callers may
        pass a smaller count to read()/can_read() at boundary tiles when
        tile_m_cur < tile_m (e.g., when m < tile_m for BIT8 mode)."""
        if num_active_rows <= 0 or drain_count <= 0:
            raise ValueError('num_active_rows / drain_count must be > 0')
        if len(capacity_per_row) != num_active_rows:
            raise ValueError(
                f'capacity_per_row length {len(capacity_per_row)} != '
                f'num_active_rows {num_active_rows}'
            )
        for i in range(self._num_active):
            if self._row_data[i]:
                raise RuntimeError(
                    f'previous RunRS did not fully drain row {i}: '
                    f'{len(self._row_data[i])} elements remain'
                )
        self._num_active = num_active_rows
        self._drain_count = drain_count
        self._row_data = [deque() for _ in range(num_active_rows)]
        self._row_slot = [deque([0] * capacity_per_row[i])
                          for i in range(num_active_rows)]
        self._last_drain = [0] * num_active_rows
        self._last_drain_count = [0] * num_active_rows
        self._write_reserved = None

    # ── input side ──
    def can_write_all(self) -> float:
        """Earliest time the next "write to every active row" can fire.
        = max over active rows of slot_release[i].front()
        Returns math.inf if any active row has no free slot.
        Idempotent: cached until write_all() commits."""
        if self._write_reserved is not None:
            return self._write_reserved
        max_t = 0
        for i in range(self._num_active):
            slot = self._row_slot[i]
            if not slot:
                return math.inf
            t = slot[0]
            if t > max_t:
                max_t = t
        self._write_reserved = max_t
        return max_t

    def write_all(self, complete_time: int) -> None:
        """Commit one write-to-all-rows at complete_time. Pops the front slot
        from each active row's slot deque and appends complete_time to its
        data deque. Clears the reservation cache."""
        if complete_time < 0:
            raise ValueError('complete_time must be >= 0')
        if self._write_reserved is None:
            # auto-reserve: still need to verify capacity now
            t = self.can_write_all()
            if t == math.inf:
                raise RuntimeError('cannot write_all: some row is full')
        for i in range(self._num_active):
            self._row_slot[i].popleft()
            self._row_data[i].append(complete_time)
        self._write_reserved = None

    # ── output side ──
    def can_read(self, row_id: int, drain_count: Optional[int] = None) -> float:
        """Earliest time row_id can drain `drain_count` elements (default = the
        FIFO's configured drain_count). `drain_count` may be smaller at
        boundary tiles when tile_m_cur < tile_m.

        = max(row_data[row_id][drain_count - 1],
              last_drain[row_id] + last_drain_count[row_id])
        Returns math.inf if fewer than drain_count elements queued."""
        if drain_count is None:
            drain_count = self._drain_count
        if drain_count <= 0:
            raise ValueError(f'drain_count must be > 0, got {drain_count}')
        if not 0 <= row_id < self._num_active:
            raise ValueError(f'row_id {row_id} out of range [0, {self._num_active})')
        data = self._row_data[row_id]
        if len(data) < drain_count:
            return math.inf
        last_elem_time = data[drain_count - 1]
        # Correction B uses the PREVIOUS drain's count -- that's how many array
        # slots need refilling at 1/cycle before the next drain can fire.
        gate_time = self._last_drain[row_id] + self._last_drain_count[row_id]
        return max(last_elem_time, gate_time)

    def read(self, row_id: int, complete_time: int,
             drain_count: Optional[int] = None) -> None:
        """Drain `drain_count` elements from row_id at complete_time.

        Pop the first `drain_count` elements from row_data[row_id]. Update
        last_drain + last_drain_count. Append [complete_time, complete_time + 1,
        ..., complete_time + drain_count - 1] to slot_release[row_id]
        (staggered, per correction A)."""
        if drain_count is None:
            drain_count = self._drain_count
        if drain_count <= 0:
            raise ValueError(f'drain_count must be > 0, got {drain_count}')
        if not 0 <= row_id < self._num_active:
            raise ValueError(f'row_id {row_id} out of range [0, {self._num_active})')
        if complete_time < 0:
            raise ValueError('complete_time must be >= 0')
        data = self._row_data[row_id]
        if len(data) < drain_count:
            raise RuntimeError(
                f'row {row_id} only has {len(data)} elements, need {drain_count}'
            )
        for _ in range(drain_count):
            data.popleft()
        self._last_drain[row_id] = complete_time
        self._last_drain_count[row_id] = drain_count
        slot = self._row_slot[row_id]
        for j in range(drain_count):
            slot.append(complete_time + j)

    # ── observability ──
    def occupancy(self) -> int:
        return sum(len(d) for d in self._row_data)

    def num_active_rows(self) -> int:
        return self._num_active

    def drain_count(self) -> int:
        return self._drain_count


# ── self-tests ──────────────────────────────────────────────────────────────

def _basic_timing_test():
    print('--- basic timing ---')
    fifo = DramSramFifo(capacity_lines=2, chans_per_line=4)
    fifo.config({0: 2})

    fifo.admit(0, 0, complete_time=10)
    fifo.admit(0, 1, complete_time=15)

    assert fifo.earliest_start_time(0, [0]) == 10
    assert fifo.earliest_start_time(0, [1]) == 15
    assert fifo.earliest_start_time(0, [0, 1]) == 15
    assert fifo.earliest_start_time(0, [2]) is None  # chan 2 not admitted

    fifo.admit(0, 2, complete_time=8)   # later admit call, earlier timestamp
    assert fifo.earliest_start_time(0, [0, 2]) == 10   # max(10, 8) = 10

    evicted, t_evict = fifo.write(0, complete_time=20)
    assert (evicted, t_evict) == (False, None)
    evicted, t_evict = fifo.write(0, complete_time=25)
    assert (evicted, t_evict) == (True, 25)
    assert fifo.occupancy() == 0
    print('  ok')


def _capacity_and_drain_test():
    print('--- capacity drain across lines ---')
    fifo = DramSramFifo(capacity_lines=2, chans_per_line=2)
    fifo.config({0: 1, 1: 1, 2: 1})

    fifo.admit(0, 0, 1)
    fifo.admit(1, 0, 2)
    assert fifo.occupancy() == 2
    assert fifo.can_admit(2) == math.inf      # FIFO full
    fifo.write(0, complete_time=3)            # evicts line 0
    assert fifo.can_admit(2) < math.inf       # capacity restored, slot release_time = 3
    fifo.admit(2, 0, 4)
    fifo.write(1, complete_time=5)
    fifo.write(2, complete_time=6)
    assert fifo.occupancy() == 0
    print('  ok')


def _config_requires_drain_test():
    print('--- config asserts drain ---')
    fifo = DramSramFifo(capacity_lines=2, chans_per_line=2)
    fifo.config({0: 2})
    fifo.admit(0, 0, 1)
    fifo.write(0, 2)                # only 1/2 writes done — line still in FIFO

    try:
        fifo.config({0: 1})
        raise AssertionError('expected RuntimeError')
    except RuntimeError as e:
        assert 'previous LD did not fully drain' in str(e)
    # After fully draining we can re-config
    fifo.write(0, 3)
    fifo.config({0: 1})
    print('  ok')


def _integrate_with_translator():
    """Run every LD in the lpu_ld_only.log through map_ld + DramSramFifo,
    using a synthetic schedule (each chan completes at 1000*line+chan)."""
    print('--- integrated map_ld → fifo schedule ---')
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline import parse_log
    from translators.ld import ld_config_from_run_inst
    from translators.ld_model import map_ld, HwParams

    log = ('kernels/Qwen3PrefillQuant_case03_03_11_32_57/'
           'lpu_ld_only.log')
    insts = parse_log(log)
    ld_insts = [i for i in insts if i.unit_type == 'LD']
    hw = HwParams(fifo_capacity_lines=4)
    fifo = DramSramFifo(capacity_lines=hw.fifo_capacity_lines,
                        chans_per_line=hw.chans_per_line)

    bad = 0
    for inst in ld_insts:
        plan = map_ld(ld_config_from_run_inst(inst), hw)
        fifo.config(plan['writes_required'])
        for L in plan['lines']:
            idx = L['idx']
            for r in L['dram_reads']:
                fifo.admit(idx, r.chan_id, complete_time=1000 * idx + r.chan_id)
            for w in L['sram_writes']:
                t_start = fifo.earliest_start_time(idx, w.chans_needed)
                if t_start is None:
                    bad += 1
                    continue
                fifo.write(idx, complete_time=t_start + 1)
    print(f'  {len(ld_insts)} LDs scheduled  earliest_start_failures={bad}  '
          f'final occupancy={fifo.occupancy()}')
    assert bad == 0
    assert fifo.occupancy() == 0
    print('  ok')


def _reshape_fifo_basic_test():
    print('--- reshape FIFO basic (8-bit, P=4 mini config) ---')
    # Mini config for clarity: 4 active rows, drain_count=4,
    # capacity per row = P + 2 + i = 6, 7, 8, 9
    P = 4
    fifo = ReshapeFIFO()
    fifo.config(num_active_rows=P, drain_count=P,
                capacity_per_row=[P + 2 + i for i in range(P)])

    # Write P elements per row: P writes, all rows now have P data
    for t in range(P):
        slot = fifo.can_write_all()
        assert slot == 0, f'write {t} expected slot 0, got {slot}'
        fifo.write_all(complete_time=t + 1)
    assert fifo.occupancy() == P * P

    # Each row now has P writes at times 1..P. The P-th element (index P-1)
    # has time P. can_read should return max(P, 0 + P) = P for every row.
    for r in range(P):
        assert fifo.can_read(r) == P, f'row {r}: {fifo.can_read(r)} != {P}'

    # Drain row 0 at time 100.
    fifo.read(0, complete_time=100)
    assert len(fifo._row_data[0]) == 0
    assert fifo._last_drain[0] == 100

    # Correction A check: after drain at T=100, the P newly-freed slots in
    # row 0's slot deque (at the back) should have release times 100..103.
    slot = fifo._row_slot[0]
    # Front entries (still 0s from initial cap = P+2) were popped P times
    # during the writes above. Initial cap=6, popped 4 times -> 2 left.
    # Then we appended [100, 101, 102, 103]. So the back 4 entries are these.
    back_slice = list(slot)[-P:]
    assert back_slice == [100, 101, 102, 103], f'slot back: {back_slice}'
    print('  ok')


def _reshape_fifo_correction_b_test():
    print('--- reshape FIFO correction B (consecutive drain gating) ---')
    # Single-row config with capacity exactly P, so the initial zero slots
    # are fully consumed in Round 1 and Round 2 writes hit the staggered
    # slot release times from the prior drain.
    P = 4
    fifo = ReshapeFIFO()
    fifo.config(num_active_rows=1, drain_count=P, capacity_per_row=[P])

    # Round 1: write P elements at times 1..P (all slot fronts = 0).
    for t in range(P):
        assert fifo.can_write_all() == 0
        fifo.write_all(complete_time=t + 1)
    assert fifo.can_read(0) == P                  # data ready at time P

    # Drain at T1 = P + 10 (SRAM stall: drain later than ready).
    T1 = P + 10
    fifo.read(0, complete_time=T1)
    assert fifo._last_drain[0] == T1
    # Slot deque now = [T1, T1+1, ..., T1+P-1] (staggered release).

    # Round 2: write P times paced at the staggered slot release rate.
    # j-th write sees slot_t = T1 + j; data_times become T1..T1+P-1.
    for j in range(P):
        slot_t = fifo.can_write_all()
        assert slot_t == T1 + j, f'round 2 write {j}: slot={slot_t} expected {T1 + j}'
        fifo.write_all(complete_time=slot_t)

    # 2nd drain check: P-th element data time = T1 + P - 1.
    # Gate = last_drain + P = T1 + P. So max = T1 + P.
    # Correction B dominates: gate > data_time by 1.
    assert fifo.can_read(0) == T1 + P, \
        f'correction B: got {fifo.can_read(0)}, expected {T1 + P}'
    print('  ok')


def _reshape_fifo_capacity_test():
    print('--- reshape FIFO capacity limit ---')
    P = 2
    # cap = [P+2+0, P+2+1] = [4, 5]
    fifo = ReshapeFIFO()
    fifo.config(num_active_rows=P, drain_count=P,
                capacity_per_row=[P + 2, P + 3])

    # Row 0 has capacity 4 -> can write 4 times before saturation.
    for t in range(4):
        assert fifo.can_write_all() == 0
        fifo.write_all(complete_time=t + 1)
    # Row 0 slot deque is now empty -> 5th write blocked.
    assert fifo.can_write_all() == math.inf

    # Drain row 0 to free slots.
    fifo.read(0, complete_time=100)
    # After drain, row 0 has P=2 elements popped from data, P=2 staggered
    # slots appended (100, 101) on top of the remaining 1 slot from row 0's
    # capacity that wasn't popped during the 4 writes... actually all 4
    # initial slots were popped, so row 0 slot deque was empty; now it has
    # exactly [100, 101]. Row 1 still has 5-4 = 1 initial slot (0) at front.
    # can_write_all sees row 0 front = 100, row 1 front = 0 -> max = 100.
    assert fifo.can_write_all() == 100
    print('  ok')


def _reshape_fifo_drain_assert_test():
    print('--- reshape FIFO drain assertion across configs ---')
    P = 2
    fifo = ReshapeFIFO()
    fifo.config(num_active_rows=P, drain_count=P, capacity_per_row=[4, 5])

    fifo.write_all(complete_time=1)
    # Now row data has 1 element each -- can't drain yet (need 2)
    assert fifo.can_read(0) == math.inf
    # Try to re-config with stuff still in FIFO -> should fail.
    try:
        fifo.config(num_active_rows=P, drain_count=P, capacity_per_row=[4, 5])
        raise AssertionError('expected RuntimeError on non-drained re-config')
    except RuntimeError as e:
        assert 'previous RunRS did not fully drain' in str(e)
    print('  ok')


if __name__ == '__main__':
    _basic_timing_test()
    _capacity_and_drain_test()
    _config_requires_drain_test()
    _reshape_fifo_basic_test()
    _reshape_fifo_correction_b_test()
    _reshape_fifo_capacity_test()
    _reshape_fifo_drain_assert_test()
    _integrate_with_translator()



