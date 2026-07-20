#!/usr/bin/env python3
"""MM instruction translator.

Takes one RunMM RunInst and produces 10 simulator instruction groups:
    8 read groups  — 4 calculator channels × 2 adjacent banks (even / even+1)
    1 write group
    1 mm compute group

The per-tile / per-cycle layout and the ping-pong + BARRIER handshaking mirror
lpu_sim/testsim.py:L110-L242.  BARRIER is used only for intra-MM dependencies
(read→mm→write fine-grained ordering).  Cross-LPU dependencies are expressed via
the pre_group list (the 2nd element of each sim tuple, see testsim.py:L267-271).

MMConfig + MMPortCalculator (address generation + compute-cycle estimation) are
defined in this file directly; the standalone log-replay tool in
lpu_sim/hw_model.py is a separate codepath and not part of the sim pipeline.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from translators._dma_common import parse_mm_addr
from tools import LEVEL, OPTYPE


# ── MM hardware constants (match lpu_sim/testsim.py) ────────────────────────
READ_CHANNEL_NUM = 8           # 4 calculator channels × 2 adjacent banks each
WRITE_CHANNEL_NUM = 1
BANK_PER_READ_CHANNEL = 2
PING_PONG_CYCLE = 3
CYCLE_PER_ACCESS = 1

GROUPS_PER_MM = READ_CHANNEL_NUM + WRITE_CHANNEL_NUM + 1   # 8 + 1 + 1


# ── MM port-buffer widths and data type encodings (match lpu_mm.cpp) ────────
MM_A_ADDR_CHANNEL_NUM     = 1
MM_B_ADDR_CHANNEL_NUM     = 4
MM_A_BUFFER_WRITE_WIDTH   = 64
MM_B_BUFFER_WRITE_WIDTH   = 64
MM_META_READ_WIDTH        = 64
MM_WGT_SCALE_READ_WIDTH   = 64
MM_WRITE_WIDTH            = 64
MM_QUANT_SCALE_READ_SIZE  = 32

MM_DATA_TYPE_UINT4 = 0
MM_DATA_TYPE_INT8  = 1
MM_DATA_TYPE_UINT8 = 2
MM_DATA_TYPE_FP16  = 3
MM_DATA_TYPE_INT16 = 5
MM_DATA_TYPE_FP4   = 6
MM_DATA_TYPE_FP8   = 7
MM_DATA_TYPE_BF16  = 8

MM_WGT_QUANT_PER_CHN = 0


# ── MMConfig ────────────────────────────────────────────────────────────────

@dataclass
class MMConfig:
    config_num: int = 0
    input_act_type: int = 0
    input_weights_type: int = 0
    output_type: int = 0
    output_en: bool = False
    relu_en: bool = False
    bias_en: bool = False
    max_en: bool = False
    sparse_mode: int = 0
    read_mode: int = 0
    weight_quant_mode: int = 0
    weight_group_num: int = 0

    m: int = 0
    n: int = 0
    k: int = 0
    batch: int = 0

    act_start_addr: int = 0
    weights_start_addr: int = 0
    out_addr: int = 0
    bypass: int = 0
    act_scale_start_addr: int = 0
    weights_scale_start_addr: int = 0
    weights_zero_point_start_addr: int = 0
    out_scale_addr: int = 0
    bias_start_addr: int = 0
    out_max_addr: int = 0
    sparse_idx_addr: int = 0

    src_act_stride: int = 0
    src_weights_stride: int = 0
    dst_stride: int = 0
    weights_scale_stride: int = 0
    weights_zero_point_stride: int = 0
    sparse_idx_stride: int = 0

    tile_m: int = 16
    tile_n: int = 64
    tile_k: int = 256
    tile_ka: int = 256
    tile_kb: int = 256
    mm_ka: int = 0
    mm_kb: int = 0
    weights_group_count: int = 0

    def compute_tiles(self):
        # Keep the tuple order aligned with lpu_mm.cpp decision logic:
        #   (input_weights_type, input_act_type)
        key = (self.input_weights_type, self.input_act_type)

        if key in ((MM_DATA_TYPE_UINT4, MM_DATA_TYPE_INT8),
                   (MM_DATA_TYPE_FP4, MM_DATA_TYPE_FP8)):
            # w4a8 / fp4-fp8
            self.tile_m = 16; self.tile_n = 64; self.tile_k = 512
            self.tile_ka = self.tile_k
            self.tile_kb = self.tile_k // 2
        elif key in ((MM_DATA_TYPE_INT8, MM_DATA_TYPE_INT8),
                     (MM_DATA_TYPE_INT8, MM_DATA_TYPE_UINT8),
                     (MM_DATA_TYPE_FP8, MM_DATA_TYPE_FP8)):
            # w8a8 / fp8-fp8
            self.tile_m = 16; self.tile_n = 64; self.tile_k = 256
            self.tile_ka = self.tile_k
            self.tile_kb = self.tile_k
        elif key == (MM_DATA_TYPE_FP16, MM_DATA_TYPE_FP16):
            # w16a16
            self.tile_m = 16; self.tile_n = 32; self.tile_k = 128
            self.tile_ka = self.tile_k * 2
            self.tile_kb = self.tile_k * 2
        elif key == (MM_DATA_TYPE_UINT4, MM_DATA_TYPE_INT16):
            # w4a16
            self.tile_m = 8; self.tile_n = 64; self.tile_k = 256
            self.tile_ka = self.tile_k * 2
            self.tile_kb = self.tile_k // 2
        else:
            self.tile_m = 16; self.tile_n = 64; self.tile_k = 256
            self.tile_ka = 256; self.tile_kb = 256

        self.mm_ka = self.k
        self.mm_kb = self.k

        # 4-bit weights are packed, so the B-side logical byte count is halved.
        if self.input_weights_type in (MM_DATA_TYPE_UINT4, MM_DATA_TYPE_FP4):
            self.mm_kb = math.ceil(self.k / 2.0)

        # fp16-fp16 uses 2 bytes on both A/B logical streams.
        if key == (MM_DATA_TYPE_FP16, MM_DATA_TYPE_FP16):
            self.mm_ka = self.k * 2
            self.mm_kb = self.k * 2

        # sparse
        if self.sparse_mode in (2, 4):
            self.tile_ka *= 2
            self.mm_kb = math.ceil(self.k / 2.0)

        # weights_group_count
        if self.weight_group_num != 0:
            self.weights_group_count = math.ceil(self.k / self.weight_group_num)

        if self.weight_quant_mode == MM_WGT_QUANT_PER_CHN:
            self.weight_group_num = self.k
            self.weights_group_count = 1

        return self


# ── MMPortCalculator ────────────────────────────────────────────────────────

class MMPortCalculator:
    """Generate cycle-organized MM port activity for one RunMM instruction."""

    def __init__(self, cfg: MMConfig, inst_num: int = 0):
        self.c = cfg
        self.inst_num = inst_num

    def _iter_tiles(self):
        c = self.c
        for bz in range(c.batch):
            for bm in range(0, c.m, c.tile_m):
                for bn in range(0, c.n, c.tile_n):
                    yield bz, bm, bn

    def _iter_k_tiles(self):
        c = self.c
        total_k_tiles = max(
            math.ceil(c.mm_kb / c.tile_kb) if c.tile_kb > 0 else 0,
            math.ceil(c.mm_ka / c.tile_ka) if c.tile_ka > 0 else 0,
            math.ceil(c.k / c.tile_k) if c.tile_k > 0 else 0,
        )
        for bk_idx in range(total_k_tiles):
            yield bk_idx, bk_idx * c.tile_ka, bk_idx * c.tile_kb, bk_idx * c.tile_k

    def _logical_tile_k(self, bk_meta):
        c = self.c
        return max(0, min(c.tile_k, c.k - bk_meta))

    def _tile_mn(self, bm, bn):
        c = self.c
        return min(c.tile_m, c.m - bm), min(c.tile_n, c.n - bn)

    def _safe_group_num(self, tile_k):
        c = self.c
        if c.weight_group_num and c.weight_group_num > 0:
            return c.weight_group_num
        return tile_k if tile_k > 0 else 1

    # ── Read address generation ────────────────────────────────────────────
    # A PORT 0: activation
    def generate_a_reads(self, bz, bm, bk_a):
        c = self.c
        tile_k = min(c.tile_ka, c.mm_ka - bk_a)
        tile_m = min(c.tile_m, c.m - bm)
        addrs = []
        for row in range(0, tile_m, MM_A_ADDR_CHANNEL_NUM):
            for col in range(0, tile_k, MM_A_BUFFER_WRITE_WIDTH):
                addr = (
                    c.act_start_addr
                    + bz * c.m * c.src_act_stride
                    + (bm + row) * c.src_act_stride
                    + bk_a + col
                )
                addrs.append(addr)
        return addrs

    # A PORT 1: meta (act_scale, quant_scale, bias, w_zero)
    def generate_meta_reads(self, bz, bm, bn, bk_meta):
        c = self.c
        tile_m = min(c.tile_m, c.m - bm)
        tile_n = min(c.tile_n, c.n - bn)
        tile_k = min(c.tile_k, c.k - bk_meta)
        addrs = []

        # 1) act_scale: every K tile, unless FP16 input act
        if c.input_act_type != MM_DATA_TYPE_FP16:
            act_scale_size = tile_m * 4
            for i in range(0, act_scale_size, MM_META_READ_WIDTH):
                addr = c.act_scale_start_addr + bz * c.m * 4 + bm * 4 + i
                addrs.append(addr)

        # 2) out_scale / quant_scale: only when bk == 0 and output is quantized
        if c.output_type not in (MM_DATA_TYPE_FP16, MM_DATA_TYPE_BF16) and bk_meta == 0:
            quant_scale_size = tile_m * 2
            for i in range(0, quant_scale_size, MM_QUANT_SCALE_READ_SIZE):
                addr = c.out_scale_addr + bz * c.m * 2 + bm * 2 + i
                addrs.append(addr)

        # 3) bias: every K tile when enabled
        if c.bias_en:
            bias_size = tile_n * 2
            for i in range(0, bias_size, MM_META_READ_WIDTH):
                addr = c.bias_start_addr + bz * c.n * 2 + bn * 2 + i
                addrs.append(addr)

        # 4) w_zero: UINT4 only, one 32B read per group
        if c.input_weights_type == MM_DATA_TYPE_UINT4:
            weight_group_num = self._safe_group_num(tile_k)
            group_num = math.ceil(tile_k / weight_group_num) if tile_k > 0 else 0
            base = (
                c.weights_zero_point_start_addr
                + bz * c.weights_group_count * c.weights_zero_point_stride
                + (bk_meta // weight_group_num) * c.weights_zero_point_stride
                + bn // 2
            )
            for gi in range(group_num):
                addrs.append(base + gi * c.weights_zero_point_stride)

        return addrs

    # A PORT 2/3: weight scales, paired per request
    def generate_wgt_scale_reads(self, bz, bn, bk_meta):
        c = self.c
        if c.input_weights_type == MM_DATA_TYPE_FP16:
            return [], []

        tile_n = min(c.tile_n, c.n - bn)
        tile_k = min(c.tile_k, c.k - bk_meta)
        weight_group_num = self._safe_group_num(tile_k)
        group_num = math.ceil(tile_k / weight_group_num) if tile_k > 0 else 0
        port2_addrs = []
        port3_addrs = []

        base = (
            c.weights_scale_start_addr
            + bz * c.weights_group_count * c.weights_scale_stride
            + (bk_meta // weight_group_num) * c.weights_scale_stride
            + bn * 2
        )

        for gi in range(group_num):
            for j in range(0, tile_n, MM_WGT_SCALE_READ_WIDTH):
                # lpu_mm.cpp: start_addr + i * stride + j * sizeof(uint16_t) + c * 64
                port2_addrs.append(base + gi * c.weights_scale_stride + j * 2 + 0 * MM_WGT_SCALE_READ_WIDTH)
                port3_addrs.append(base + gi * c.weights_scale_stride + j * 2 + 1 * MM_WGT_SCALE_READ_WIDTH)

        return port2_addrs, port3_addrs

    # B PORT 0-3: weights
    def generate_b_reads(self, bz, bn, bk_b):
        c = self.c
        tile_k = min(c.tile_kb, c.mm_kb - bk_b)
        tile_n = min(c.tile_n, c.n - bn)
        cycles = []
        for row in range(0, tile_n, MM_B_ADDR_CHANNEL_NUM):
            total_row = min(tile_n - row, MM_B_ADDR_CHANNEL_NUM)
            for col in range(0, tile_k, MM_B_BUFFER_WRITE_WIDTH):
                port_addrs = []
                for i in range(MM_B_ADDR_CHANNEL_NUM):
                    if i < total_row:
                        addr = (
                            c.weights_start_addr
                            + bz * c.n * c.src_weights_stride
                            + (bn + row + i) * c.src_weights_stride
                            + bk_b + col
                        )
                        port_addrs.append(addr)
                    else:
                        port_addrs.append(None)
                cycles.append(tuple(port_addrs))
        return cycles

    # Write port
    def generate_write_addrs(self, bz, bm, bn):
        c = self.c
        tile_m = min(c.tile_m, c.m - bm)
        tile_n = min(c.tile_n, c.n - bn)
        out_type_size = 2 if c.output_type in (MM_DATA_TYPE_FP16, MM_DATA_TYPE_INT16, MM_DATA_TYPE_BF16) else 1
        tile_n_size = tile_n * out_type_size
        start_addr = c.out_addr + bz * c.m * c.dst_stride + bm * c.dst_stride + bn * out_type_size
        addrs = []
        for m in range(tile_m):
            for n in range(0, tile_n_size, MM_WRITE_WIDTH):
                addrs.append(start_addr + m * c.dst_stride + n)
        return addrs

    # ── Compute cycle estimation ───────────────────────────────────────────
    def compute_cycles_for_tile(self, tile_m, tile_n, tile_k):
        c = self.c
        if tile_m <= 0 or tile_n <= 0 or tile_k <= 0:
            return 0

        # Per-tile cycle = ceil(tile_k/pK) * ceil(tile_n/pN) * ceil(tile_m/pM).
        # (pM, pK, pN) is the hardware MAC parallelism for the given precision.
        key = (c.input_weights_type, c.input_act_type)

        # w4a16: pK=32, pN=8
        if key == (MM_DATA_TYPE_UINT4, MM_DATA_TYPE_INT16):
            return math.ceil(tile_k / 32) * math.ceil(tile_n / 8) * math.ceil(tile_m / 2)

        # w16a16 (FP16×FP16): pK=32, pN=4 — half BW vs int8 on both K and N.
        if key == (MM_DATA_TYPE_FP16, MM_DATA_TYPE_FP16):
            return math.ceil(tile_k / 32) * math.ceil(tile_n / 4) * math.ceil(tile_m / 2)

        # w4a8 / fp4-fp8 / w8a8 / fp8-fp8: pK=64, pN=8
        if key in {
            (MM_DATA_TYPE_UINT4, MM_DATA_TYPE_INT8),
            (MM_DATA_TYPE_FP4, MM_DATA_TYPE_FP8),
            (MM_DATA_TYPE_INT8, MM_DATA_TYPE_INT8),
            (MM_DATA_TYPE_INT8, MM_DATA_TYPE_UINT8),
            (MM_DATA_TYPE_FP8, MM_DATA_TYPE_FP8),
        }:
            return math.ceil(tile_k / 64) * math.ceil(tile_n / 8) * math.ceil(tile_m / 2)

        # Conservative fallback for modes not explicitly covered above.
        return math.ceil(tile_k / 64) * math.ceil(tile_n / 8) * math.ceil(tile_m / 2)

    # ── Cycle assembly ─────────────────────────────────────────────────────
    def _build_read_cycles_for_k_sub(self, bz, bm, bn, bk_a, bk_b, bk_meta):
        """Read cycles for one K sub-tile of one output tile.

        B reads come first (they trigger A/meta/wscale via b_buffer_read_end_trigger_),
        then A / meta / wscale run in parallel and we model their per-cycle launch
        as index-wise overlap.
        """
        c = self.c
        cycles = []

        if bk_b < c.mm_kb:
            for b0, b1, b2, b3 in self.generate_b_reads(bz, bn, bk_b):
                cycles.append({
                    'A0': None, 'A1': None, 'A2': None, 'A3': None,
                    'B0': b0, 'B1': b1, 'B2': b2, 'B3': b3,
                })

        a0_reads = self.generate_a_reads(bz, bm, bk_a) if bk_a < c.mm_ka else []
        a1_reads = self.generate_meta_reads(bz, bm, bn, bk_meta) if bk_meta < c.k else []
        a2_reads, a3_reads = self.generate_wgt_scale_reads(bz, bn, bk_meta) if bk_meta < c.k else ([], [])

        overlap_cycles = max(len(a0_reads), len(a1_reads), len(a2_reads), len(a3_reads))
        for i in range(overlap_cycles):
            cycles.append({
                'A0': a0_reads[i] if i < len(a0_reads) else None,
                'A1': a1_reads[i] if i < len(a1_reads) else None,
                'A2': a2_reads[i] if i < len(a2_reads) else None,
                'A3': a3_reads[i] if i < len(a3_reads) else None,
                'B0': None, 'B1': None, 'B2': None, 'B3': None,
            })

        return cycles

    def build_tiles(self):
        """Per (output × K-sub-tile) data — one entry per ping-pong round.

        Each output tile is split into K sub-tiles; each K sub-tile is its own
        ping-pong unit (reads → mm → optionally writes).  Writes only happen on
        the LAST K sub-tile of each output tile, since MM accumulates the whole
        K dimension before producing the output.

        Returns a list where each element is:
            {
              'bz', 'bm', 'bn': output-tile indices,
              'k_idx':          K sub-tile index within the output tile,
              'read_cycles':    [{'A0'..'A3','B0'..'B3'}, ...] for this K sub-tile,
              'write_addrs':    [] except on the last K sub-tile of each output tile,
              'compute_cycles': compute cycles for this K sub-tile only,
            }
        """
        c = self.c
        tiles = []
        k_subs = list(self._iter_k_tiles())
        last_k_idx = len(k_subs) - 1

        for bz, bm, bn in self._iter_tiles():
            tile_m, tile_n = self._tile_mn(bm, bn)
            for k_idx, (_, bk_a, bk_b, bk_meta) in enumerate(k_subs):
                read_cycles = self._build_read_cycles_for_k_sub(
                    bz, bm, bn, bk_a, bk_b, bk_meta
                )

                if bk_meta < c.k:
                    tile_k = self._logical_tile_k(bk_meta)
                    compute_cycles = self.compute_cycles_for_tile(tile_m, tile_n, tile_k)
                else:
                    compute_cycles = 0

                write_addrs = (
                    self.generate_write_addrs(bz, bm, bn)
                    if k_idx == last_k_idx else []
                )

                tiles.append({
                    'bz': bz, 'bm': bm, 'bn': bn,
                    'k_idx': k_idx,
                    'read_cycles': read_cycles,
                    'write_addrs': write_addrs,
                    'compute_cycles': compute_cycles,
                })
        return tiles


# ── RunInst → MMConfig adapter ──────────────────────────────────────────────

_WEIGHT_GROUP_NUM_DECODE = {0: 64, 1: 128, 2: 256}


def _int(s: str) -> int:
    """Parse a possibly-hex decimal string to int."""
    s = s.strip()
    if s.startswith('0x') or s.startswith('0X'):
        return int(s, 16)
    return int(s)


def mm_config_from_run_inst(inst) -> MMConfig:
    """Build an MMConfig from a parse_log RunInst.

    The RunInst already has the preceding Config* blocks attached
    (via parse_log's pending_cfg dict), so no extra log scan is required.
    Instruction-format shape fields are 0-indexed counts; lpu_mm.cpp decodes
    them as raw + 1, which we replicate here.
    """
    cfg = MMConfig()

    rp = inst.run_params
    cfg.act_start_addr = _int(rp['act_start_addr'])
    cfg.weights_start_addr = _int(rp['weights_start_addr'])
    cfg.out_addr = _int(rp['out_addr'])
    cfg.bypass = int(rp['bypass'])
    cfg.act_scale_start_addr = _int(rp['act_scale_start_addr'])
    cfg.weights_scale_start_addr = _int(rp['weights_scale_start_addr'])

    for cfg_name, p in inst.configs:
        if cfg_name == 'ConfigMMBasic':
            cfg.config_num = int(p['ConfigMMBasic_Num'])
            cfg.input_act_type = int(p['input_act_type'])
            cfg.input_weights_type = int(p['input_weight_type'])
            cfg.output_type = int(p['output_type'])
            cfg.output_en = bool(int(p['output_en']))
            cfg.relu_en = bool(int(p['relu_en']))
            cfg.bias_en = bool(int(p['bias_en']))
            cfg.max_en = bool(int(p['max_en']))
            cfg.sparse_mode = int(p['sparse_mode'])
            cfg.read_mode = int(p['read_mode'])
            cfg.weight_quant_mode = int(p['weight_quant_mode'])
            raw_wg = int(p['weight_group_num'])
            cfg.weight_group_num = _WEIGHT_GROUP_NUM_DECODE.get(raw_wg, raw_wg)
        elif cfg_name == 'ConfigMMShape':
            cfg.m = int(p['M']) + 1
            cfg.n = int(p['N']) + 1
            cfg.k = int(p['K']) + 1
            cfg.batch = int(p['Batch']) + 1
        elif cfg_name == 'ConfigMMAddr':
            cfg.weights_zero_point_start_addr = _int(p['weights_zero_point_start_addr'])
            cfg.out_scale_addr = _int(p['out_scale_addr'])
            cfg.bias_start_addr = _int(p['bias_start_addr'])
            cfg.out_max_addr = _int(p['out_max_addr'])
            cfg.sparse_idx_addr = _int(p['sparse_idx_addr'])
        elif cfg_name == 'ConfigMMStride':
            cfg.src_act_stride = int(p['src_act_stride'])
            cfg.src_weights_stride = int(p['src_weights_stride'])
            cfg.dst_stride = int(p['dst_stride'])
            cfg.weights_scale_stride = int(p['weights_scale_stride'])
            cfg.weights_zero_point_stride = int(p['weights_zero_point_stride'])
            cfg.sparse_idx_stride = int(p['sparse_idx_stride'])

    cfg.compute_tiles()
    return cfg


# ── tile addresses → testsim channel layout ─────────────────────────────────

def _tiles_to_channel_addrs(tiles: List[dict]):
    """Convert calculator tiles → testsim-style (read_addr_list, write_addr_list, compute_cycles).

    read_addr_list  shape: [READ_CHANNEL_NUM][num_tiles][cycles_per_tile]
    write_addr_list shape: [WRITE_CHANNEL_NUM][num_tiles][cycles_per_tile]
    compute_cycles  length: num_tiles

    Each cycle tuple is (bank_id, sub_bank_id, row_id, cycle).
    """
    num_tiles = len(tiles)

    read_addr_list: List[List[List[tuple]]] = [
        [[] for _ in range(num_tiles)] for _ in range(READ_CHANNEL_NUM)
    ]
    write_addr_list: List[List[List[tuple]]] = [
        [[] for _ in range(num_tiles)] for _ in range(WRITE_CHANNEL_NUM)
    ]
    compute_cycles: List[int] = [0] * num_tiles

    for tile_id, tile in enumerate(tiles):
        compute_cycles[tile_id] = tile['compute_cycles']

        # Reads: for each cycle, each calculator channel c (0..3) has at most
        # one active address across A{c}/B{c}.  The channel drives two adjacent
        # banks simultaneously — the even-numbered one and its +1 odd partner.
        # Expand each calculator channel c into testsim channels (2c, 2c+1):
        # ch 2c always carries the even bank, ch 2c+1 always the odd bank, so
        # the sim's bank_id%2 == read_channel%2 assertion holds regardless of
        # whether the raw address's decoded bank happened to be even or odd.
        for cyc in tile['read_cycles']:
            for logical_c in range(4):
                addr = cyc[f'A{logical_c}']
                if addr is None:
                    addr = cyc[f'B{logical_c}']
                if addr is None:
                    continue
                bank, subbank, row = parse_mm_addr(addr)
                even_bank = bank & ~1
                odd_bank = even_bank + 1
                ch_even = logical_c * BANK_PER_READ_CHANNEL + 0
                ch_odd = logical_c * BANK_PER_READ_CHANNEL + 1
                read_addr_list[ch_even][tile_id].append(
                    (even_bank, subbank, row, CYCLE_PER_ACCESS)
                )
                read_addr_list[ch_odd][tile_id].append(
                    (odd_bank, subbank, row, CYCLE_PER_ACCESS)
                )

        for w_addr in tile['write_addrs']:
            bank, subbank, row = parse_mm_addr(w_addr)
            write_addr_list[0][tile_id].append(
                (bank, subbank, row, CYCLE_PER_ACCESS)
            )

    return read_addr_list, write_addr_list, compute_cycles


# ── translator ──────────────────────────────────────────────────────────────

def translate(inst,
              group_id_base: int,
              cross_lpu_pre_groups: List[int] = None,
              ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Translate one RunMM RunInst into 10 simulator command groups.

    Args:
        inst: RunInst from lpu_dep_viz.parse_log.
        group_id_base: first group_id to allocate.
        cross_lpu_pre_groups: predecessor LPU-inst group_ids to attach as
            pre_group dependencies on every emitted group. These are the ids
            produced for previous RunInsts that this one depends on.

    Returns:
        groups: list of (group_id, pre_group, cmd_list) tuples.
            - pre_group is a fresh list containing the cross-LPU ids
              (currently MM has no intra-inst group-level deps, so that's all).
            - cmd_list carries the intra-MM ping-pong BARRIERs.
        group_ids: [read_ch0..7, write_ch0, mm] ids allocated here.
        next_group_id_base: group_id_base + GROUPS_PER_MM.
    """
    cfg = mm_config_from_run_inst(inst)

    tiles = MMPortCalculator(cfg, inst_num=inst.run_num).build_tiles()
    read_addr_list, write_addr_list, compute_cycles = _tiles_to_channel_addrs(tiles)
    num_tiles = len(tiles)

    read_group_id = [group_id_base + i for i in range(READ_CHANNEL_NUM)]
    write_group_id = [group_id_base + READ_CHANNEL_NUM + i for i in range(WRITE_CHANNEL_NUM)]
    mm_group_id = group_id_base + READ_CHANNEL_NUM + WRITE_CHANNEL_NUM

    # Per-group "position of last issued cmd" counters used by the BARRIER
    # mechanism. Matches inst_queue.py: after K cmds issued, count == K-1.
    read_cmd_count: Dict[int, int] = {gid: -1 for gid in read_group_id}
    write_cmd_count: Dict[int, int] = {gid: -1 for gid in write_group_id}
    mm_cmd_count: Dict[int, int] = {mm_group_id: -1}

    read_cmd_list: List[list] = [[] for _ in range(READ_CHANNEL_NUM)]
    write_cmd_list: List[list] = [[] for _ in range(WRITE_CHANNEL_NUM)]
    mm_cmd_list: list = []

    read_ping_pong = PING_PONG_CYCLE - 1
    write_ping_pong = 0
    last_mm_2_read_barrier: Dict[int, Dict[int, int] | None] = {
        i: None for i in range(PING_PONG_CYCLE)
    }
    last_write_2_mm_barrier: Dict[int, Dict[int, int] | None] = {
        i: None for i in range(PING_PONG_CYCLE)
    }

    for tile_id in range(num_tiles):
        tile_has_reads = sum(len(read_addr_list[c][tile_id])
                             for c in range(READ_CHANNEL_NUM)) > 0
        tile_has_writes = sum(len(write_addr_list[c][tile_id])
                              for c in range(WRITE_CHANNEL_NUM)) > 0

        if tile_has_reads:
            read_ping_pong = (read_ping_pong + 1) % PING_PONG_CYCLE

        # Step 1: reads. BARRIER waits for the mm that previously used this
        # ping-pong slot, so the buffer is free to be refilled.
        if last_mm_2_read_barrier[read_ping_pong] is not None:
            barrier = (LEVEL.BARRIER, last_mm_2_read_barrier[read_ping_pong])
            for c in range(READ_CHANNEL_NUM):
                read_cmd_list[c].append(barrier)
        for c in range(READ_CHANNEL_NUM):
            for bank_id, sub_bank_id, row_id, cyc in read_addr_list[c][tile_id]:
                read_cmd_list[c].append((
                    LEVEL.MM, OPTYPE.mm_read,
                    bank_id, sub_bank_id, row_id,
                    c, read_ping_pong, cyc,
                ))
            read_cmd_count[read_group_id[c]] += len(read_addr_list[c][tile_id])

        # Step 2: mm compute. BARRIER waits for reads of this tile and — if
        # this tile writes — for the previous write at the same write pingpong.
        if last_write_2_mm_barrier[write_ping_pong] is not None and tile_has_writes:
            barrier = (LEVEL.BARRIER, {
                **read_cmd_count.copy(),
                **last_write_2_mm_barrier[write_ping_pong].copy(),
            })
        else:
            barrier = (LEVEL.BARRIER, read_cmd_count.copy())
        mm_cmd_list.append(barrier)
        mm_cmd_list.append((
            LEVEL.MM, OPTYPE.mm,
            read_ping_pong, write_ping_pong,
            compute_cycles[tile_id],
        ))
        mm_cmd_count[mm_group_id] += 1
        last_mm_2_read_barrier[read_ping_pong] = mm_cmd_count.copy()

        # Step 3: writes. Each write BARRIER waits for the mm that produced it.
        if tile_has_writes:
            for c in range(WRITE_CHANNEL_NUM):
                if not write_addr_list[c][tile_id]:
                    continue
                write_cmd_list[c].append((LEVEL.BARRIER, mm_cmd_count.copy()))
                for bank_id, sub_bank_id, row_id, cyc in write_addr_list[c][tile_id]:
                    write_cmd_list[c].append((
                        LEVEL.MM, OPTYPE.mm_write,
                        bank_id, sub_bank_id, row_id,
                        c, write_ping_pong, cyc,
                    ))
                write_cmd_count[write_group_id[c]] += len(write_addr_list[c][tile_id])
            last_write_2_mm_barrier[write_ping_pong] = write_cmd_count.copy()
            write_ping_pong = (write_ping_pong + 1) % PING_PONG_CYCLE

    # Each emitted group's pre_group list starts fresh with the cross-LPU ids.
    # MM has no intra-inst group-level deps (inter-group ordering is already
    # handled by the BARRIER stream in each cmd_list).
    xpre = list(cross_lpu_pre_groups or [])

    groups: List[Tuple[int, list, list]] = []
    for c in range(READ_CHANNEL_NUM):
        groups.append((read_group_id[c], list(xpre), read_cmd_list[c]))
    for c in range(WRITE_CHANNEL_NUM):
        groups.append((write_group_id[c], list(xpre), write_cmd_list[c]))
    groups.append((mm_group_id, list(xpre), mm_cmd_list))

    group_ids = read_group_id + write_group_id + [mm_group_id]
    return groups, group_ids, group_id_base + GROUPS_PER_MM
