#!/usr/bin/env python3
"""PVPU instruction translator.

Takes one RunPVPU RunInst and emits a sequence of simulator instruction groups
modelling the multi-stage PVPU pipeline:

    stage 0:
        prelude            — pvpu_config_fifo + pvpu_delay_acc (noop)
        input groups       — pvpu_in_write  (2 per active read port, bucketed
                              by SRAM bank parity:  A-even / A-odd / B-even / B-odd)
        compute group      — pvpu_compute   (one per row)
        output groups (opt)— pvpu_out_read  (2 buckets by SRAM bank parity)
    stage 1:
        prelude            — pvpu_config_fifo + pvpu_delay_acc (compute|output)
        ...

PVPUStage + PVPUPortCalculator are inlined from sram_addr_calculator_pvpuv4.py
to avoid sys.path manipulation. Latency values come from lpu_sim/doc/pvpu/latency.md.

Group dependency wiring (matches doc/pvpu/integration.md):
  - prelude's pre_group = [all prev-stage group gids]   (cross-LPU for stage 0)
  - every input / compute / output group in stage N    depends only on stage N's prelude
  - stage N+1's prelude    depends on every group of stage N

Empty cmd_lists are dropped by _compact_groups at the end.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from tools import LEVEL, OPTYPE
from translators._dma_common import parse_mm_addr


# ── Constants (mirrored from cmodel / latency.md / lpu_pvpu.cpp) ──────────────

UNIMEM_ADDR_ALIGN      = 64
UNIMEM_BANK_NUM        = 8
UNIMEM_SUB_BANK_WIDTH  = 32

PVPU_TILE_FP16 = 32
PVPU_TILE_FP32 = 64

PVPU_INPUT_A_TYPE_FP16 = 3
PVPU_INPUT_A_TYPE_FP32 = 7
PVPU_INPUT_A_TYPE_BF16 = 8

MM_DATA_TYPE_INT16 = 5

PVPU_OP_PROGRAM = 0;  PVPU_OP_ADD = 1;  PVPU_OP_SUB = 2;  PVPU_OP_MULT = 3
PVPU_OP_DIV = 4;      PVPU_OP_EXP = 5;  PVPU_OP_CONVERT = 6; PVPU_OP_MAX = 7
PVPU_OP_ABS_MAX = 8;  PVPU_OP_ACC = 9;  PVPU_OP_SIGMOID = 10; PVPU_OP_SILU = 11
PVPU_OP_GELU = 12;    PVPU_OP_LAYERNORM = 13; PVPU_OP_RMSNORM = 14
PVPU_OP_SAFE_SOFTMAX = 15; PVPU_OP_ATTENTION_SOFTMAX = 16; PVPU_OP_TOPK = 18
PVPU_OP_LEAKY_RELU = 19

PVPU_OPCODE_NAMES = {
    0: 'PROGRAM', 1: 'ADD', 2: 'SUB', 3: 'MULT', 4: 'DIV', 5: 'EXP',
    6: 'CONVERT', 7: 'MAX', 8: 'ABS_MAX', 9: 'ACC', 10: 'SIGMOID',
    11: 'SILU', 12: 'GELU', 13: 'LAYERNORM', 14: 'RMSNORM',
    15: 'SAFE_SOFTMAX', 16: 'ATTENTION_SOFTMAX', 18: 'TOPK', 19: 'LEAKY_RELU',
}

PVPU_UNARY_OPS = {
    PVPU_OP_ACC, PVPU_OP_MAX, PVPU_OP_ABS_MAX, PVPU_OP_EXP, PVPU_OP_CONVERT,
    PVPU_OP_SAFE_SOFTMAX, PVPU_OP_ATTENTION_SOFTMAX, PVPU_OP_LAYERNORM,
    PVPU_OP_RMSNORM, PVPU_OP_GELU, PVPU_OP_SILU, PVPU_OP_SIGMOID,
    PVPU_OP_LEAKY_RELU, PVPU_OP_TOPK,
}

PVPU_MULTI_STEP_OPS = {PVPU_OP_RMSNORM, PVPU_OP_LAYERNORM, PVPU_OP_GELU,
                       PVPU_OP_SAFE_SOFTMAX}

PVPU_QUANT_TYPE_DYNAMIC = 2


# ── PVPUConfig (parsed/derived per RunPVPU) ──────────────────────────────────

@dataclass
class PVPUConfig:
    config_num: int = 0
    input_a_addr: int = 0
    input_a_stride: int = 0
    input_b_addr: int = 0
    input_b_stride: int = 0
    output_addr: int = 0
    output_stride: int = 0
    in_max_addr: int = 0
    out_scale_addr: int = 0
    lut_addr: int = 0
    static_quant_param: int = 0
    tmp_addr: int = 0
    acc_add_param: int = 0
    batch: int = 0
    k: int = 0
    opcode: int = 0
    input_type: int = 0
    output_type: int = 0
    batch_param_en: int = 0
    rope_swap_en: int = 0
    quant_mode: int = 0
    bypass: int = 0
    out_scale_type: int = 0
    tile_k: int = 32
    input_a_size: int = 0
    need_read_b: bool = False
    tmp_stride: int = 0
    topk: int = 0
    reduce_cfg: int = 0
    reduce_out: int = 0

    def compute_params(self):
        if self.input_type == PVPU_INPUT_A_TYPE_FP16:
            self.tile_k = PVPU_TILE_FP16
        elif self.input_type == PVPU_INPUT_A_TYPE_FP32:
            self.tile_k = PVPU_TILE_FP32
        elif self.input_type == PVPU_INPUT_A_TYPE_BF16:
            self.tile_k = PVPU_TILE_FP16
        else:
            self.tile_k = PVPU_TILE_FP16

        if self.input_type in (PVPU_INPUT_A_TYPE_FP16, PVPU_INPUT_A_TYPE_BF16):
            self.input_a_size = self.k * 2
        elif self.input_type == PVPU_INPUT_A_TYPE_FP32:
            self.input_a_size = self.k * 4
        else:
            self.input_a_size = self.k * 2

        self.need_read_b = self.opcode not in PVPU_UNARY_OPS

        if (self.input_a_stride % UNIMEM_ADDR_ALIGN == 0 and
                self.input_b_stride % UNIMEM_ADDR_ALIGN == 0 and
                self.output_stride % UNIMEM_ADDR_ALIGN == 0):
            self.tmp_stride = (self.k * 4 + UNIMEM_ADDR_ALIGN - 1) & ~(UNIMEM_ADDR_ALIGN - 1)
        else:
            self.tmp_stride = self.k * 4
        return self

    @property
    def opcode_name(self):
        return PVPU_OPCODE_NAMES.get(self.opcode, f'UNKNOWN({self.opcode})')


# ── PVPUStage (one logical pipeline stage) ────────────────────────────────────

@dataclass
class PVPUStage:
    label: str
    rows: list                  # list of {'A': addr|None, 'B': addr|None, 'W': addr|None}
    latency_tag: str = ''
    latency: Optional[int] = None


# ── PVPUPortCalculator (inlined from sram_addr_calculator_pvpuv4.py) ──────────

class PVPUPortCalculator:
    REDUCE_OPS = {PVPU_OP_ABS_MAX, PVPU_OP_ACC, PVPU_OP_MAX, PVPU_OP_TOPK}

    # Launch latency (启动延时 new), cycles. Source: lpu_sim/doc/pvpu/latency.md.
    # Ops absent from the source table are treated as gaps (None) and emit a warn.
    STAGE_LATENCIES = {
        'add':                23,
        'sub':                23,
        'mult':               23,
        'convert0':           23,
        'convert1':           59,
        'silu':               40,
        'gelu0':              22,
        'gelu1':              71,
        'rmsnorm0':           45,
        'rmsnorm1':           64,
        'softmax0':           23,
        'softmax1':           56,
        'softmax2':           56,
        'dynamic_quant_main': 59,
        'dynamic_quant_scale': 0,
        # gaps
        'div':                None,
        'exp':                None,
        'sigmoid':            None,
        'leaky_relu':         None,
        'max':                None,
        'abs_max':            None,
        'acc':                None,
        'layernorm_pp':       None,
        'layernorm':          None,
        'attention_softmax_main':      None,
        'attention_softmax_out_scale': None,
        'topk_main':                   None,
        'topk_eob':                    None,
        'program_main':                23,    # PROGRAM 与 MULT 同启动延时
        'program_reduce_out':          None,
        'prefetch':                    None,
    }

    _QUANTIZED_OUTPUT_TYPES = {1, 2, 5, 7}   # INT8, UINT8, INT16, FP8

    _MAIN_PASS_TAG = {
        PVPU_OP_ADD:        'add',
        PVPU_OP_SUB:        'sub',
        PVPU_OP_MULT:       'mult',
        PVPU_OP_DIV:        'div',
        PVPU_OP_EXP:        'exp',
        PVPU_OP_SIGMOID:    'sigmoid',
        PVPU_OP_SILU:       'silu',
        PVPU_OP_LEAKY_RELU: 'leaky_relu',
        PVPU_OP_MAX:        'max',
        PVPU_OP_ABS_MAX:    'abs_max',
        PVPU_OP_ACC:        'acc',
    }

    def __init__(self, cfg: PVPUConfig, inst_num: int = 0):
        self.c = cfg
        self.inst_num = inst_num

    # ── geometry helpers ──
    @staticmethod
    def _next_boundary(value: int, align: int) -> int:
        rem = value % align
        return value + (align if rem == 0 else (align - rem))

    @classmethod
    def _window_to_boundary(cls, addr: int, align: int) -> int:
        return cls._next_boundary(addr, align) - addr

    @staticmethod
    def _dtype_size(dtype: int) -> int:
        if dtype == PVPU_INPUT_A_TYPE_FP32:
            return 4
        if dtype in (PVPU_INPUT_A_TYPE_FP16, PVPU_INPUT_A_TYPE_BF16, MM_DATA_TYPE_INT16):
            return 2
        return 1

    def _logical_input_size(self) -> int:
        return self.c.input_a_size

    def _tmp_size(self) -> int:
        return self.c.k * 4

    def _tile_limit(self, _a_source: str) -> int:
        return self.c.tile_k

    def _addr_for_source(self, source: str, bz: int, bk: int) -> int:
        c = self.c
        if source == 'input':
            return c.input_a_addr + bz * c.input_a_stride + bk
        if source == 'b_input':
            return c.input_b_addr + bz * c.input_b_stride + bk
        if source == 'tmp':
            return c.tmp_addr + bz * c.tmp_stride + bk
        raise ValueError(f'unknown source: {source}')

    def _split_request_addrs(self, addr: int, size: int) -> List[Tuple[int, int]]:
        """Split into chunks at the 256B (= 8 sub-banks × 32B) boundary.

        Returns list of (chunk_addr, chunk_size) tuples. Each chunk corresponds
        to a single SRAM access request (cmodel: one StReqReadUnimem with
        addr+data_size). For data_size ≤ 32B, the request hits one sub-bank
        (= 1 lane); for 32 < data_size ≤ 256B, it spans adjacent sub-banks
        contiguously starting from addr (= 2 or more lanes).
        """
        if size <= 0:
            return []
        boundary = UNIMEM_BANK_NUM * UNIMEM_SUB_BANK_WIDTH
        first = min(self._window_to_boundary(addr, boundary), size)
        out = [(addr, first)]
        if first < size:
            out.append((addr + first, size - first))
        return out

    @staticmethod
    def _zip_port_addrs(a_chunks: List[Tuple[int, int]],
                        b_chunks: List[Tuple[int, int]],
                        w_chunks: List[Tuple[int, int]]) -> List[dict]:
        """Pack per-port (addr, size) chunk lists into row dicts.

        Each row carries:
          - A / B / W:           byte address (None if no activity)
          - A_size / B_size / W_size: bytes covered by that request
                                       (0 if None; 32 = 1 sub-bank/lane,
                                        64 = 2 adjacent sub-banks/lanes)

        Downstream (translator) uses *_size to decide whether to emit 1 or 2
        sub-port instructions per row.
        """
        rows = []
        n = max(len(a_chunks), len(b_chunks), len(w_chunks))
        for i in range(n):
            ra = a_chunks[i] if i < len(a_chunks) else None
            rb = b_chunks[i] if i < len(b_chunks) else None
            rw = w_chunks[i] if i < len(w_chunks) else None
            rows.append({
                'A':      ra[0] if ra else None,
                'A_size': ra[1] if ra else 0,
                'B':      rb[0] if rb else None,
                'B_size': rb[1] if rb else 0,
                'W':      rw[0] if rw else None,
                'W_size': rw[1] if rw else 0,
            })
        return rows

    # ── stage-state helpers (mirror cmodel set_*_rw_type) ──
    def _initial_state(self) -> dict:
        c = self.c
        need_read_b = c.opcode not in PVPU_UNARY_OPS
        need_write = True
        write_tmp = False
        write_data_type = c.output_type

        if c.opcode in PVPU_MULTI_STEP_OPS or c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC:
            need_write = False

        if (c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC
                and c.opcode not in self.REDUCE_OPS
                and c.opcode not in PVPU_MULTI_STEP_OPS):
            write_tmp = True

        if c.opcode == PVPU_OP_ATTENTION_SOFTMAX:
            need_write = True
            need_read_b = False
            write_tmp = False

        return {
            'read_data_type': c.input_type,
            'write_data_type': write_data_type,
            'need_write': need_write,
            'need_read_b': need_read_b,
            'write_tmp': write_tmp,
        }

    def _last_step_state(self, need_read_b: bool,
                         read_data_type: Optional[int] = None) -> dict:
        c = self.c
        return {
            'read_data_type': c.input_type if read_data_type is None else read_data_type,
            'write_data_type': PVPU_INPUT_A_TYPE_FP32 if c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC else c.output_type,
            'need_write': True,
            'need_read_b': need_read_b,
            'write_tmp': c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC,
        }

    def _safe_softmax_state(self) -> dict:
        return {
            'read_data_type': self.c.input_type,
            'write_data_type': PVPU_INPUT_A_TYPE_FP32,
            'need_write': True,
            'need_read_b': False,
            'write_tmp': True,
        }

    def _quant_state(self, prev_state: dict) -> dict:
        return {
            'read_data_type': PVPU_INPUT_A_TYPE_FP32,
            'write_data_type': self.c.output_type,
            'need_write': True,
            'need_read_b': False,
            'write_tmp': prev_state['write_tmp'],
        }

    def _state_write_target(self, state: dict) -> Tuple[int, int, int]:
        c = self.c
        if c.opcode in (PVPU_OP_MAX, PVPU_OP_ABS_MAX, PVPU_OP_ACC):
            return c.out_scale_addr, 4, PVPU_INPUT_A_TYPE_FP32
        if c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC and c.opcode != PVPU_OP_ATTENTION_SOFTMAX:
            return c.tmp_addr, c.tmp_stride, PVPU_INPUT_A_TYPE_FP32
        return c.output_addr, c.output_stride, state['write_data_type']

    def _tile_k(self, bz: int, bk: int, a_source: str, state: dict) -> int:
        a_addr = self._addr_for_source('tmp' if a_source == 'tmp' else 'input', bz, bk)
        a_size = self._window_to_boundary(a_addr, UNIMEM_ADDR_ALIGN)

        b_size = UNIMEM_ADDR_ALIGN
        if state['need_read_b']:
            b_addr = self._addr_for_source('b_input', bz, bk)
            b_size = self._window_to_boundary(b_addr, UNIMEM_ADDR_ALIGN)

        input_size = min(a_size, b_size)
        output_size = UNIMEM_ADDR_ALIGN

        if state['need_write'] and self.c.opcode not in (PVPU_OP_ACC, PVPU_OP_ABS_MAX, PVPU_OP_MAX):
            out_base, out_stride, out_dtype = self._state_write_target(state)
            in_size = self._dtype_size(state['read_data_type'])
            out_size = self._dtype_size(out_dtype)
            out_offset = (bk // in_size) * out_size
            out_addr = out_base + bz * out_stride + out_offset
            out_window = self._window_to_boundary(out_addr, UNIMEM_ADDR_ALIGN)
            output_size = (out_window // out_size) * in_size

        return min(input_size, output_size, self._tile_limit(a_source))

    def _write_reqs_from_state(self, bz: int, bk: int, tile_k: int,
                                state: dict) -> List[int]:
        if not state['need_write']:
            return []
        base, stride, out_dtype = self._state_write_target(state)
        in_size = self._dtype_size(state['read_data_type'])
        out_size = self._dtype_size(out_dtype)
        write_offset = (bk // in_size) * out_size
        write_size = (tile_k // in_size) * out_size
        if write_size <= 0:
            return []
        return self._split_request_addrs(base + bz * stride + write_offset, write_size)

    def _write_reqs_dynamic_quant(self, bz: int, bk: int,
                                    tile_k: int) -> List[int]:
        in_size = self._dtype_size(PVPU_INPUT_A_TYPE_FP32)
        out_size = self._dtype_size(self.c.output_type)
        write_offset = (bk // in_size) * out_size
        write_size = (tile_k // in_size) * out_size
        if write_size <= 0:
            return []
        addr = self.c.output_addr + bz * self.c.output_stride + write_offset
        return self._split_request_addrs(addr, write_size)

    def _out_scale_write_rows(self) -> List[dict]:
        rows = []
        size = self._dtype_size(self.c.out_scale_type)
        if size <= 0:
            return rows
        for bz in range(self.c.batch):
            addr = self.c.out_scale_addr + bz * size
            rows.extend(self._zip_port_addrs(
                [], [], self._split_request_addrs(addr, size)))
        return rows

    def _emit_stage(self, a_source: str, total_size: int, state: dict,
                    write_mode: Optional[str] = None) -> List[dict]:
        rows = []
        for bz in range(self.c.batch):
            bk = 0
            while bk < total_size:
                tile_k = self._tile_k(bz, bk, a_source, state)
                tile_k = min(tile_k, total_size - bk)
                if tile_k <= 0:
                    break

                a_addr = self._addr_for_source(
                    'tmp' if a_source == 'tmp' else 'input', bz, bk)
                a_reqs = self._split_request_addrs(a_addr, tile_k)
                b_reqs = []
                if state['need_read_b']:
                    b_reqs = self._split_request_addrs(
                        self._addr_for_source('b_input', bz, bk), tile_k)

                w_reqs = []
                if write_mode == 'state':
                    w_reqs = self._write_reqs_from_state(bz, bk, tile_k, state)
                elif write_mode == 'dynamic_quant':
                    w_reqs = self._write_reqs_dynamic_quant(bz, bk, tile_k)

                rows.extend(self._zip_port_addrs(a_reqs, b_reqs, w_reqs))
                bk += tile_k
        return rows

    def _emit_attention_max_prefetch_rows(self) -> List[dict]:
        rows = []
        read_size = self.c.batch * 4
        bk = 0
        while bk < read_size:
            tile_k = min(self.c.tile_k, read_size - bk)
            rows.extend(self._zip_port_addrs(
                self._split_request_addrs(self.c.in_max_addr + bk, tile_k),
                [], []))
            bk += tile_k
        return rows

    def _emit_program_batch_params_prefetch_rows(self) -> List[dict]:
        read_size = self.c.batch * 4
        return self._zip_port_addrs(
            self._split_request_addrs(self.c.in_max_addr, read_size), [], [])

    def _emit_topk_output_rows(self) -> List[dict]:
        rows: List[dict] = []
        c = self.c
        val_size = c.topk * self._dtype_size(c.input_type)
        idx_size = c.topk * 4
        val_offset = 0
        idx_offset = 0
        for _ in range(c.batch):
            if val_size > 0:
                rows.extend(self._zip_port_addrs(
                    [], [], self._split_request_addrs(c.output_addr + val_offset, val_size)))
                val_offset += val_size
            if idx_size > 0:
                rows.extend(self._zip_port_addrs(
                    [], [], self._split_request_addrs(c.out_scale_addr + idx_offset, idx_size)))
                idx_offset += idx_size
        return rows

    def _emit_reduce_out_write_rows(self) -> List[dict]:
        rows: List[dict] = []
        for bz in range(self.c.batch):
            addr = self.c.out_scale_addr + bz * 4
            rows.extend(self._zip_port_addrs(
                [], [], self._split_request_addrs(addr, 4)))
        return rows

    def _convert_tag(self) -> str:
        c = self.c
        if c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC:
            return 'convert0'
        if c.output_type in self._QUANTIZED_OUTPUT_TYPES:
            return 'convert1'
        return 'convert0'

    def _make_stage(self, label: str, rows: list, tag: str = '') -> PVPUStage:
        return PVPUStage(label=label, rows=rows, latency_tag=tag,
                         latency=self.STAGE_LATENCIES.get(tag))

    def build_stages(self) -> List[PVPUStage]:
        c = self.c
        if c.bypass:
            return [self._make_stage('bypass: no SRAM activity', [], '')]

        initial = self._initial_state()
        stages: List[PVPUStage] = []

        if c.opcode == PVPU_OP_ATTENTION_SOFTMAX:
            stages.append(self._make_stage(
                'Prefetch per-batch max from in_max_addr',
                self._emit_attention_max_prefetch_rows(),
                'prefetch'))
            stages.append(self._make_stage(
                'Main pass: exp(a - max) + Σexp + write output',
                self._emit_stage('input', self._logical_input_size(), initial,
                                  write_mode='state'),
                'attention_softmax_main'))
            if c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC:
                stages.append(self._make_stage(
                    'End-of-op: write per-batch scale to out_scale_addr',
                    self._out_scale_write_rows(),
                    'attention_softmax_out_scale'))
            return stages

        if c.opcode == PVPU_OP_TOPK:
            topk_initial = dict(initial)
            topk_initial['need_write'] = False
            stages.append(self._make_stage(
                'Streaming read; accumulate top-k heap (no per-tile write)',
                self._emit_stage('input', self._logical_input_size(), topk_initial),
                'topk_main'))
            stages.append(self._make_stage(
                f'End-of-batch: write topk values + indices '
                f'(topk={c.topk}, 2 writes / batch)',
                self._emit_topk_output_rows(),
                'topk_eob'))
            return stages

        if c.opcode == PVPU_OP_PROGRAM and c.batch_param_en:
            stages.append(self._make_stage(
                'Prefetch per-batch params from in_max_addr',
                self._emit_program_batch_params_prefetch_rows(),
                'prefetch'))

        program_reduce_out = (c.opcode == PVPU_OP_PROGRAM and c.reduce_out)

        if program_reduce_out:
            main_state = dict(initial)
            main_state['need_write'] = False
            main_write_mode = None
        else:
            main_state = initial
            main_write_mode = 'state' if initial['need_write'] else None

        if c.opcode == PVPU_OP_PROGRAM:
            main_tag = 'program_main'
        elif c.opcode == PVPU_OP_RMSNORM:
            main_tag = 'rmsnorm0'
        elif c.opcode == PVPU_OP_LAYERNORM:
            main_tag = 'layernorm_pp'
        elif c.opcode == PVPU_OP_GELU:
            main_tag = 'gelu0'
        elif c.opcode == PVPU_OP_SAFE_SOFTMAX:
            main_tag = 'softmax0'
        elif c.opcode == PVPU_OP_CONVERT:
            main_tag = self._convert_tag()
        else:
            main_tag = self._MAIN_PASS_TAG.get(c.opcode, '')

        stages.append(self._make_stage(
            f'Main pass ({PVPU_OPCODE_NAMES.get(c.opcode, c.opcode)})',
            self._emit_stage('input', self._logical_input_size(), main_state,
                              write_mode=main_write_mode),
            main_tag))
        prev_state = main_state

        if c.opcode == PVPU_OP_RMSNORM:
            prev_state = self._last_step_state(True)
            stages.append(self._make_stage(
                'Pass 2/2: read a + γ, normalize, write output',
                self._emit_stage('input', self._logical_input_size(), prev_state,
                                  write_mode='state'),
                'rmsnorm1'))
        elif c.opcode == PVPU_OP_LAYERNORM:
            stages.append(self._make_stage(
                'Pass 2/3: read a, accumulate variance',
                self._emit_stage('input', self._logical_input_size(), initial),
                'layernorm_pp'))
            prev_state = self._last_step_state(True)
            stages.append(self._make_stage(
                'Pass 3/3: read a + γ, normalize, write output',
                self._emit_stage('input', self._logical_input_size(), prev_state,
                                  write_mode='state'),
                'layernorm'))
        elif c.opcode == PVPU_OP_GELU:
            prev_state = self._last_step_state(False)
            stages.append(self._make_stage(
                'Pass 2/2: read a, x · sigmoid(...), write output',
                self._emit_stage('input', self._logical_input_size(), prev_state,
                                  write_mode='state'),
                'gelu1'))
        elif c.opcode == PVPU_OP_SAFE_SOFTMAX:
            prev_state = self._safe_softmax_state()
            stages.append(self._make_stage(
                'Pass 2/3: read a, exp(a-max), write FP32 tmp',
                self._emit_stage('input', self._logical_input_size(), prev_state,
                                  write_mode='state'),
                'softmax1'))
            prev_state = self._last_step_state(False,
                                                 read_data_type=PVPU_INPUT_A_TYPE_FP32)
            stages.append(self._make_stage(
                'Pass 3/3: read tmp, ÷Σexp, write output',
                self._emit_stage('tmp', self._tmp_size(), prev_state,
                                  write_mode='state'),
                'softmax2'))

        if program_reduce_out:
            stages.append(self._make_stage(
                'PROGRAM reduce_out: write fp32 per batch to out_scale_addr',
                self._emit_reduce_out_write_rows(),
                'program_reduce_out'))

        if c.quant_mode == PVPU_QUANT_TYPE_DYNAMIC and c.opcode not in (
                PVPU_OP_ATTENTION_SOFTMAX, PVPU_OP_TOPK):
            quant_state = self._quant_state(prev_state)
            stages.append(self._make_stage(
                'Dynamic quant step 1: read tmp, quantize, write output',
                self._emit_stage('tmp', self._tmp_size(), quant_state,
                                  write_mode='dynamic_quant'),
                'dynamic_quant_main'))
            stages.append(self._make_stage(
                'Dynamic quant step 2: write per-batch scale to out_scale_addr',
                self._out_scale_write_rows(),
                'dynamic_quant_scale'))

        return stages


# ── RunInst → PVPUConfig adapter ──────────────────────────────────────────────

def _int(s) -> int:
    if isinstance(s, int):
        return s
    s = str(s).strip()
    if s.startswith('0x') or s.startswith('0X'):
        return int(s, 16)
    return int(s)


def pvpu_config_from_run_inst(inst) -> PVPUConfig:
    """Build a PVPUConfig from a parse_log RunInst (unit_type == 'PVPU')."""
    cfg = PVPUConfig()
    rp = inst.run_params

    # Run-time params (RunPVPU: tmp_addr, acc_add_param, batch, k, opcode, ...).
    cfg.tmp_addr        = _int(rp['tmp_addr'])
    cfg.acc_add_param   = _int(rp.get('acc_add_param', 0))
    cfg.batch           = _int(rp['batch']) + 1
    cfg.k               = _int(rp['k']) + 1
    cfg.opcode          = _int(rp['opcode'])
    cfg.input_type      = _int(rp['input_type'])
    cfg.output_type     = _int(rp['output_type'])
    cfg.batch_param_en  = _int(rp.get('batch_param_en', 0))
    cfg.rope_swap_en    = _int(rp.get('rope_swap_en', 0))
    cfg.quant_mode      = _int(rp.get('quant_mode', 0))
    cfg.bypass          = _int(rp.get('bypass', 0))
    cfg.out_scale_type  = _int(rp.get('out_scale_type', 0))
    cfg.topk            = _int(rp.get('topk', 0))

    last_reduce_cfg = 0
    for cfg_name, p in inst.configs:
        if cfg_name == 'ConfigPVPUStrideAddr':
            cfg.input_a_addr   = _int(p['input_a_addr'])
            cfg.input_a_stride = _int(p['input_a_stride'])
            cfg.input_b_addr   = _int(p['input_b_addr'])
            cfg.input_b_stride = _int(p['input_b_stride'])
            cfg.output_addr    = _int(p['output_addr'])
            cfg.output_stride  = _int(p['output_stride'])
        elif cfg_name == 'ConfigPVPUScaleAddr':
            cfg.in_max_addr         = _int(p['in_max_addr'])
            cfg.out_scale_addr      = _int(p['out_scale_addr'])
            cfg.lut_addr            = _int(p['lut_addr'])
            cfg.static_quant_param  = _int(p.get('static_quant_param', 0))
        elif cfg_name == 'ConfigPVPUReduce':
            last_reduce_cfg = _int(p.get('reduce_cfg', 0))
    cfg.reduce_cfg = last_reduce_cfg
    cfg.reduce_out = (last_reduce_cfg >> 8) & 0xF

    cfg.compute_params()
    return cfg


# ── group structure: per-stage emission ──────────────────────────────────────

# Lane encoding (must match HW_system check_inst pvpu_in_write dispatch):
#   lane 0 = port A, even bank
#   lane 1 = port A, odd bank
#   lane 2 = port B, even bank
#   lane 3 = port B, odd bank
_LANE_A_EVEN = 0
_LANE_A_ODD  = 1
_LANE_B_EVEN = 2
_LANE_B_ODD  = 3

# Sub-bank width in bytes. A read/write covering ≤ this much occupies a single
# sub-bank → 1 physical lane; covering >this much spans adjacent sub-banks
# → 2 lanes (matches cmodel read_unimem's data_size dispatch).
_LANE_BYTES = 32


def _classify_row(row: dict) -> Tuple[bool, bool, bool]:
    """Return (has_a, has_b, has_w) for a calculator row."""
    return (row['A'] is not None,
            row['B'] is not None,
            row['W'] is not None)


def _stage_io_summary(stage: PVPUStage) -> Tuple[bool, bool, bool]:
    """(any_a, any_b, any_w) across all rows."""
    any_a = any_b = any_w = False
    for row in stage.rows:
        a, b, w = _classify_row(row)
        any_a = any_a or a
        any_b = any_b or b
        any_w = any_w or w
    return any_a, any_b, any_w


def _emit_pvpu_in_writes_for_row(line_idx: int, row: dict,
                                   buckets: List[list]) -> List[int]:
    """Append pvpu_in_write insts for one calculator row into the per-group
    buckets and return the list of active lane_ids this row touched.

    Per-row lane count is decided by the row's *_size:
      - size ≤ 32B  : 1 sub-bank → 1 lane. Always routed through the
                      EVEN sub-port (lane 0 for port A, lane 2 for port B)
                      so consecutive 32B accesses serialize on a single
                      physical sub-port (the actual SRAM bank is selected
                      by bank-enable on that sub-port).
      - size > 32B  : 2 adjacent sub-banks → 2 lanes (even + odd of the
                      bank pair); both sub-ports active in parallel.
    """
    active: List[int] = []
    if row['A'] is not None:
        bank, sub, row_id = parse_mm_addr(row['A'])
        if row.get('A_size', _LANE_BYTES) <= _LANE_BYTES:
            # 1-lane mode: pin to the even sub-port (lane 0). bank may be
            # even OR odd; the sub-port drives whichever bank via bank-enable.
            buckets[_LANE_A_EVEN].append((LEVEL.PVPU, OPTYPE.pvpu_in_write,
                                  (bank, sub, row_id), line_idx, _LANE_A_EVEN, 1))
            active.append(_LANE_A_EVEN)
        else:
            even_bank = bank & ~1
            odd_bank  = even_bank + 1
            buckets[0].append((LEVEL.PVPU, OPTYPE.pvpu_in_write,
                                (even_bank, sub, row_id), line_idx, _LANE_A_EVEN, 1))
            buckets[1].append((LEVEL.PVPU, OPTYPE.pvpu_in_write,
                                (odd_bank,  sub, row_id), line_idx, _LANE_A_ODD,  1))
            active.extend([_LANE_A_EVEN, _LANE_A_ODD])
    if row['B'] is not None:
        bank, sub, row_id = parse_mm_addr(row['B'])
        if row.get('B_size', _LANE_BYTES) <= _LANE_BYTES:
            # 1-lane mode: pin to port B's even sub-port (lane 2).
            buckets[_LANE_B_EVEN].append((LEVEL.PVPU, OPTYPE.pvpu_in_write,
                                  (bank, sub, row_id), line_idx, _LANE_B_EVEN, 1))
            active.append(_LANE_B_EVEN)
        else:
            even_bank = bank & ~1
            odd_bank  = even_bank + 1
            buckets[2].append((LEVEL.PVPU, OPTYPE.pvpu_in_write,
                                (even_bank, sub, row_id), line_idx, _LANE_B_EVEN, 1))
            buckets[3].append((LEVEL.PVPU, OPTYPE.pvpu_in_write,
                                (odd_bank,  sub, row_id), line_idx, _LANE_B_ODD,  1))
            active.extend([_LANE_B_EVEN, _LANE_B_ODD])
    return active


def _emit_pvpu_out_reads_for_row(line_idx: int, row: dict,
                                   buckets: List[list]) -> List[int]:
    """Append pvpu_out_read insts for one calculator row into the per-group
    buckets and return the list of active output lane_ids touched.

    Per-row lane count mirrors the read side:
      - W_size ≤ 32B : 1 output lane. Always lane 0 (even sub-port) so
                       consecutive small writes serialize on one sub-port.
      - W_size > 32B : 2 output lanes (even + odd).
    """
    if row['W'] is None:
        return []
    bank, sub, row_id = parse_mm_addr(row['W'])
    active: List[int] = []
    if row.get('W_size', _LANE_BYTES) <= _LANE_BYTES:
        # 1-lane mode: pin to even sub-port (lane 0).
        buckets[0].append((LEVEL.PVPU, OPTYPE.pvpu_out_read,
                              (bank, sub, row_id), line_idx, 0, 1))
        active.append(0)
    else:
        even_bank = bank & ~1
        odd_bank  = even_bank + 1
        buckets[0].append((LEVEL.PVPU, OPTYPE.pvpu_out_read,
                            (even_bank, sub, row_id), line_idx, 0, 1))
        buckets[1].append((LEVEL.PVPU, OPTYPE.pvpu_out_read,
                            (odd_bank,  sub, row_id), line_idx, 1, 1))
        active.extend([0, 1])
    return active


def _build_stage_groups(stage: PVPUStage,
                         stage_idx: int,
                         prev_stage_gids: List[int],
                         prev_had_output: bool,
                         group_id_base: int,
                         groups: List[Tuple[int, list, list]],
                         warn_seen: set,
                         ) -> Tuple[List[int], bool]:
    """Append all groups for one stage. Returns (this_stage_gids, this_had_output)."""
    any_a, any_b, any_w = _stage_io_summary(stage)
    has_input_overall  = any_a or any_b
    has_output_overall = any_w
    # `in_lane_mask` will be derived below from the actual per-row emissions
    # (set of lanes that any row touches). For 1-lane mode this is e.g.
    # (T, F, F, F) for A-only FP16; for 2-lane mode (T, T, T, T) for A+B FP32.
    in_lanes_used: set = set()

    # Per-stage line counters (separate for input / output FIFOs).
    in_lines  = {}    # row_idx -> in_line_idx
    out_lines = {}    # row_idx -> out_line_idx
    in_line_counter  = 0
    out_line_counter = 0
    # writes_required per output FIFO line: equals the number of lanes
    # admitted into that line (1 for 32B-class rows, 2 for 64B-class rows).
    # Filled below as each output row is emitted.
    out_writes_required_per_line: Dict[int, int] = {}

    in_buckets:  List[list] = [[], [], [], []]   # A-even, A-odd, B-even, B-odd
    out_buckets: List[list] = [[], []]           # even, odd
    compute_cmds: list = []

    # Latency lookup: None means table gap → emit warn once + treat as 0.
    latency = stage.latency
    if latency is None and stage.latency_tag and stage.latency_tag not in warn_seen:
        print(f'WARN: PVPU stage tag {stage.latency_tag!r} has no latency in '
              f'STAGE_LATENCIES (treating as 0)', file=sys.stderr)
        warn_seen.add(stage.latency_tag)
        latency = 0
    elif latency is None:
        latency = 0

    for row_idx, row in enumerate(stage.rows):
        has_a, has_b, has_w = _classify_row(row)
        if not (has_a or has_b or has_w):
            continue
        row_has_input  = has_a or has_b
        row_has_output = has_w

        in_line  = None
        out_line = None
        # Per-row active lanes — comes from the row's *_size:
        # FP16/BF16-style rows touch 1 lane per port, FP32-style 2 lanes.
        # Compute waits on exactly these input lanes via
        # input_fifo.earliest_start_time, and admits exactly these output lanes
        # into output_fifo.
        in_active:  List[int] = []
        out_active: List[int] = []
        if row_has_input:
            in_line  = in_line_counter
            in_line_counter += 1
            in_lines[row_idx] = in_line
            in_active = _emit_pvpu_in_writes_for_row(in_line, row, in_buckets)
            in_lanes_used.update(in_active)
        if row_has_output:
            out_line = out_line_counter
            out_line_counter += 1
            out_lines[row_idx] = out_line
            out_active = _emit_pvpu_out_reads_for_row(out_line, row, out_buckets)
            # writes_required for this output FIFO line = lane count consumed.
            out_writes_required_per_line[out_line] = len(out_active)

        compute_cmds.append((
            LEVEL.PVPU, OPTYPE.pvpu_compute,
            in_line, out_line, row_has_input, row_has_output,
            latency, tuple(in_active), tuple(out_active), 1,
        ))

    # writes_required dicts: each in_line is consumed once by compute,
    # each out_line is consumed by `len(out_active_lanes)` pvpu_out_read calls
    # (1 for 32B-class rows, 2 for 64B-class rows).
    in_writes_required: Dict[int, int] = {i: 1 for i in range(in_line_counter)}
    out_writes_required: Optional[Dict[int, int]] = (
        dict(out_writes_required_per_line) if out_writes_required_per_line else None
    )

    # in_lane_mask reflects which physical sub-ports are ever used by this
    # stage (not just which logical ports). For FP16 1-lane mode, port A uses
    # only lane 0 → mask[1] = False (so the FIFO doesn't reserve an idle lane).
    in_lane_mask = tuple(lane in in_lanes_used for lane in range(4))

    # Determine delay_acc mode for THIS stage's prelude:
    #   stage 0          : noop
    #   prev had output  : 'output' (wait for prev pvpu_out_read finish)
    #   prev had no out  : 'compute' (wait for prev compute's output_appear)
    if stage_idx == 0:
        delay_mode = 'noop'
    elif prev_had_output:
        delay_mode = 'output'
    else:
        delay_mode = 'compute'

    # 1. prelude group
    prelude_gid = group_id_base + len(groups)
    prelude_cmds = [
        (LEVEL.PVPU, OPTYPE.pvpu_config_fifo,
         in_writes_required, in_lane_mask,
         out_writes_required, has_output_overall),
        (LEVEL.PVPU, OPTYPE.pvpu_delay_acc, delay_mode),
    ]
    groups.append((prelude_gid, list(prev_stage_gids), prelude_cmds))

    this_stage_gids = [prelude_gid]

    # 2. input groups (up to 4)
    for cmds in in_buckets:
        gid = group_id_base + len(groups)
        groups.append((gid, [prelude_gid], cmds))
        this_stage_gids.append(gid)

    # 3. compute group (1, even if compute_cmds is empty — _compact will drop)
    compute_gid = group_id_base + len(groups)
    groups.append((compute_gid, [prelude_gid], compute_cmds))
    this_stage_gids.append(compute_gid)

    # 4. output groups (up to 2)
    for cmds in out_buckets:
        gid = group_id_base + len(groups)
        groups.append((gid, [prelude_gid], cmds))
        this_stage_gids.append(gid)

    return this_stage_gids, has_output_overall


def _compact_groups(groups: List[Tuple[int, list, list]],
                     group_id_base: int
                     ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Drop empty cmd_list groups; renumber kept gids contiguously starting at
    group_id_base; rewrite all pre_group entries via the old→new map.

    pre_group filtering rules (more aggressive than LD/ST translators because
    PVPU stages have many empty in/out buckets that get dropped):
      - kept local gid     → remapped to new id
      - dropped local gid  → reference removed (its successors don't need to wait
                              for an empty group)
      - external gid       → passed through unchanged (cross-LPU dep)
      - self-reference     → removed
    Result pre_group is also de-duped while preserving original order.

    A gid is "local" if it falls in the original allocation range
    [group_id_base, group_id_base + n_total_before_compact).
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
                np = remap[p]
            elif group_id_base <= p < local_range_end:
                # local gid that was dropped — skip
                continue
            else:
                np = p  # external (cross-LPU) — passthrough
            if np == new_gid or np in seen:
                continue
            seen.add(np)
            new_pre.append(np)
        out.append((new_gid, new_pre, cmds))

    new_gids = [remap[old_gid] for old_gid, _, _ in kept]
    next_gid_base = group_id_base + len(kept)
    return out, new_gids, next_gid_base


# ── translator entry point ────────────────────────────────────────────────────

def translate(inst,
              group_id_base: int,
              cross_lpu_pre_groups: Optional[List[int]] = None,
              ) -> Tuple[List[Tuple[int, list, list]], List[int], int]:
    """Translate one RunPVPU RunInst into simulator command groups.

    Args:
        inst: RunInst from pipeline.parse_log (unit_type == 'PVPU').
        group_id_base: first gid to allocate.
        cross_lpu_pre_groups: cross-LPU predecessor gids; attached to stage 0's
            prelude only (subsequent stages' preludes depend on the prior stage's
            groups).

    Returns:
        (groups, gids, next_group_id_base), with empty cmd_lists compacted out.
    """
    cfg = pvpu_config_from_run_inst(inst)
    calc = PVPUPortCalculator(cfg, inst_num=inst.run_num)
    stages = calc.build_stages()

    groups: List[Tuple[int, list, list]] = []
    prev_stage_gids: List[int] = list(cross_lpu_pre_groups or [])
    prev_had_output: bool = False
    warn_seen: set = set()

    for stage_idx, stage in enumerate(stages):
        this_gids, this_had_output = _build_stage_groups(
            stage, stage_idx, prev_stage_gids, prev_had_output,
            group_id_base, groups, warn_seen,
        )
        prev_stage_gids = this_gids
        prev_had_output = this_had_output

    return _compact_groups(groups, group_id_base)
