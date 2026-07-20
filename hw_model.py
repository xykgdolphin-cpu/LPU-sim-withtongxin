#!/usr/bin/env python3
"""
LPU MM/PVPU SRAM Address Calculator

Parses LPU qemu log files and calculates physical SRAM addresses for each
RunMM / RunPVPU instruction.  Output format matches port_output.log:

  MM module:
    [A PORT 0] addr=XXX              — activation read
    [A PORT 1] addr=XXX              — meta read (act_scale / quant_scale / bias / w_zero)
    [A PORT 2] addr=XXX              — wgt_scale channel 0
    [A PORT 3] addr=XXX              — wgt_scale channel 1
    [B PORT 0] addr=XXX, size=64     — weight read port 0
    [B PORT 1] addr=XXX, size=64     — weight read port 1
    [B PORT 2] addr=XXX, size=64     — weight read port 2
    [B PORT 3] addr=XXX, size=64     — weight read port 3

  PVPU module:
    [PVPU A PORT] addr=XXX
    [PVPU B PORT] addr=XXX
"""

import math
import re
import sys
import contextlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union
from collections import defaultdict


# ──────────────────────────  Hardware constants  ──────────────────────────
MM_A_ADDR_CHANNEL_NUM = 1
MM_B_ADDR_CHANNEL_NUM = 4
MM_A_BUFFER_WRITE_WIDTH = 64
MM_B_BUFFER_WRITE_WIDTH = 64
MM_A_BUFFER_BANK_NUM = 2
MM_B_BUFFER_BANK_NUM = 8
MM_META_READ_WIDTH = 64
MM_WGT_SCALE_READ_WIDTH = 64
MM_WRITE_WIDTH = 64
MM_QUANT_SCALE_READ_SIZE = 32
MM_W_SCALE_BANK_NUM = 2

# SRAM address field layout (shared with lpu_sim/mm_port/parse_addr.py)
#   [4:0]   word (32B)
#   [7:5]   bank     — default even; the paired read channel picks the bank+1 odd bank
#   [17:8]  row
#   [19:18] subbank
MM_ADDR_BANK_SHIFT = 5
MM_ADDR_BANK_MASK = 0x7
MM_ADDR_ROW_SHIFT = 8
MM_ADDR_ROW_MASK = 0x3FF
MM_ADDR_SUBBANK_SHIFT = 18
MM_ADDR_SUBBANK_MASK = 0x3


def parse_mm_addr(addr: int) -> Tuple[int, int, int]:
    """Extract (bank, subbank, row) from a byte-level SRAM address."""
    bank = (addr >> MM_ADDR_BANK_SHIFT) & MM_ADDR_BANK_MASK
    row = (addr >> MM_ADDR_ROW_SHIFT) & MM_ADDR_ROW_MASK
    subbank = (addr >> MM_ADDR_SUBBANK_SHIFT) & MM_ADDR_SUBBANK_MASK
    return bank, subbank, row

# Data types
MM_DATA_TYPE_UINT4 = 0
MM_DATA_TYPE_INT8 = 1
MM_DATA_TYPE_UINT8 = 2
MM_DATA_TYPE_FP16 = 3
MM_DATA_TYPE_BF16 = 8
MM_DATA_TYPE_INT16 = 5
MM_DATA_TYPE_FP4 = 6
MM_DATA_TYPE_FP8 = 7

MM_SPARSE_TYPE_NONE = 0
MM_WGT_QUANT_PER_CHN = 0
MM_WGT_QUANT_PER_GRP = 1

# PVPU
PVPU_TILE_FP16 = 32
PVPU_TILE_FP32 = 64
UNIMEM_ADDR_ALIGN = 64

PVPU_INPUT_A_TYPE_FP16 = 3
PVPU_INPUT_A_TYPE_FP32 = 7
PVPU_INPUT_A_TYPE_BF16 = 8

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

PVPU_MULTI_STEP_OPS = {PVPU_OP_RMSNORM, PVPU_OP_LAYERNORM, PVPU_OP_GELU, PVPU_OP_SAFE_SOFTMAX}

PVPU_QUANT_TYPE_DYNAMIC = 2


# ──────────────────────────  Data classes  ──────────────────────────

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

    @property
    def is_multi_step(self):
        return self.opcode in PVPU_MULTI_STEP_OPS

    @property
    def has_dynamic_quant(self):
        return self.quant_mode == PVPU_QUANT_TYPE_DYNAMIC


# ──────────────────────────  Log parser  ──────────────────────────

class LPULogParser:
    """Parses qemu_output.log for MM / PVPU config + run instructions."""

    PAT_MM_BASIC = re.compile(
        r'mm_input_act_type_: (\d+), mm_input_weights_type_: (\d+), '
        r'mm_output_type_: (\d+), mm_output_en_: (\d+), mm_relu_en_: (\d+), '
        r'mm_bias_en_: (\d+), mm_max_en_: (\d+), mm_sparse_mode_: (\d+), '
        r'mm_read_mode_: (\d+), mm_weights_quant_mode_: (\d+), '
        r'mm_weights_group_num_: (\d+)')

    PAT_MM_SHAPE = re.compile(
        r'mm_m_: (\d+), mm_k_: (\d+), mm_n_: (\d+), mm_batch_: (\d+)')

    PAT_MM_ADDR2 = re.compile(
        r'mm_weights_zero_point_start_addr_: (\d+), '
        r'mm_out_scale_addr: (\d+), mm_bias_start_addr_: (\d+), '
        r'mm_out_max_addr_: (\d+), mm_sparse_idx_addr_: (\d+)')

    PAT_MM_STRIDE = re.compile(
        r'mm_src_act_stride_: (\d+), mm_src_weights_stride_: (\d+), '
        r'mm_dst_stride_: (\d+), mm_weights_scale_stride_: (\d+), '
        r'mm_weights_zero_point_stride_: (\d+), mm_sparse_idx_stride_: (\d+)')

    PAT_MM_RUN = re.compile(
        r'mm_act_start_addr_: (\d+), mm_weights_start_addr_: (\d+), '
        r'mm_out_addr_: (\d+), mm_bypass_: (\d+), '
        r'mm_act_scale_start_addr_: (\d+), mm_weights_scale_start_addr_: (\d+)')

    # ConfigMMBasic / Shape / Addr / Stride / RunMM (instruction-format parsing)
    PAT_CONFIG_MM_BASIC = re.compile(
        r'ConfigMMBasic: ConfigMMBasic_Num=(\d+), '
        r'input_act_type=(\d+), input_weight_type=(\d+), output_type=(\d+), '
        r'output_en=(\d+), relu_en=(\d+), bias_en=(\d+), max_en=(\d+), '
        r'sparse_mode=(\d+), read_mode=(\d+), weight_quant_mode=(\d+), weight_group_num=(\d+)')

    PAT_CONFIG_MM_SHAPE = re.compile(
        r'ConfigMMShape: ConfigMMShape_Num=(\d+), M=(\d+), N=(\d+), K=(\d+), Batch=(\d+)')

    PAT_CONFIG_MM_ADDR = re.compile(
        r'ConfigMMAddr: ConfigMMAddr_Num=(\d+), '
        r'weights_zero_point_start_addr=(0x[0-9a-f]+), out_scale_addr=(0x[0-9a-f]+), '
        r'bias_start_addr=(0x[0-9a-f]+), out_max_addr=(0x[0-9a-f]+), '
        r'sparse_idx_addr=(0x[0-9a-f]+)')

    PAT_CONFIG_MM_STRIDE = re.compile(
        r'ConfigMMStride: ConfigMMStride_Num=(\d+), '
        r'src_act_stride=(\d+), src_weights_stride=(\d+), dst_stride=(\d+), '
        r'weights_scale_stride=(\d+), weights_zero_point_stride=(\d+), '
        r'sparse_idx_stride=(\d+)')

    PAT_RUN_MM = re.compile(
        r'RunMM: RunMM_Num=(\d+),\s+act_start_addr=(0x[0-9a-f]+), weights_start_addr=(0x[0-9a-f]+), '
        r'out_addr=(0x[0-9a-f]+), bypass=(\d+), '
        r'act_scale_start_addr=(0x[0-9a-f]+), weights_scale_start_addr=(0x[0-9a-f]+)')

    # PVPU instruction patterns
    PAT_PVPU_STRIDE_ADDR = re.compile(
        r'CONFIG_PVPU_ADDR_STRIDE: input_a_addr_: (\d+), input_a_stride_: (\d+), '
        r'input_b_addr_: (\d+), input_b_stride_: (\d+), '
        r'output_addr_: (\d+), output_stride_: (\d+)')

    PAT_PVPU_SCALE_ADDR = re.compile(
        r'CONFIG_PVPU_SCALE_ADDR: in_max_addr_: (\d+), out_scale_addr_: (\d+), '
        r'lut_addr_: (\d+), static_quant_param_: (\d+)')

    PAT_PVPU_RUN = re.compile(
        r'pvpu_inst_process: tmp_addr_: (\d+), lut_addr_: \d+, '
        r'batch_: (\d+), k_: (\d+), opcode_: (\d+), acc_add_param_: (\d+), '
        r'input_type_: (\d+), output_type_: (\d+), '
        r'quant_model_: (\d+), bypass_: (\d+), '
        r'batch_param_enable_: (\d+), rope_swap_en_: (\d+), '
        r'out_scale_type_: (\d+)')

    # Also match instruction-style PVPU patterns
    PAT_CONFIG_PVPU_STRIDE_ADDR = re.compile(
        r'ConfigPVPUStrideAddr: ConfigPVPUStrideAddr_Num=(\d+), '
        r'input_a_addr=(0x[0-9a-f]+), input_a_stride=(\d+), '
        r'input_b_addr=(0x[0-9a-f]+), input_b_stride=(\d+), '
        r'output_addr=(0x[0-9a-f]+), output_stride=(\d+)')

    PAT_CONFIG_PVPU_SCALE_ADDR = re.compile(
        r'ConfigPVPUScaleAddr: ConfigPVPUScaleAddr_Num=(\d+), '
        r'in_max_addr=(0x[0-9a-f]+), out_scale_addr=(0x[0-9a-f]+), '
        r'lut_addr=(0x[0-9a-f]+), static_quant_param=(\d+)')

    PAT_RUN_PVPU = re.compile(
        r'RunPVPU: RunPVPU_Num=(\d+),\s+'
        r'tmp_addr=(0x[0-9a-f]+), acc_add_param=(\d+), '
        r'batch=(\d+), k=(\d+), opcode=(\d+)\s*\([^)]*\), '
        r'input_type=(\d+), output_type=(\d+), '
        r'batch_param_en=(\d+), rope_swap_en=(\d+), '
        r'quant_mode=(\d+), bypass=(\d+), out_scale_type=(\d+)')

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.mm_instructions: List[Tuple[int, MMConfig]] = []
        self.pvpu_instructions: List[Tuple[int, PVPUConfig]] = []
        self.instruction_stream: List[Tuple[str, int, Union[MMConfig, PVPUConfig]]] = []

    def parse(self):
        print(f"Parsing log file: {self.log_path}", file=sys.stderr)
        with open(self.log_path, 'r') as f:
            lines = f.readlines()

        mm_cfg: Optional[MMConfig] = None
        mm_inst_idx = 0

        pvpu_cfg: Optional[PVPUConfig] = None
        pvpu_inst_idx = 0

        for line in lines:
            # ── MM: raw log format (qemu_output.log) ──
            m = self.PAT_MM_BASIC.search(line)
            if m:
                mm_cfg = MMConfig()
                mm_cfg.input_act_type = int(m.group(1))
                mm_cfg.input_weights_type = int(m.group(2))
                mm_cfg.output_type = int(m.group(3))
                mm_cfg.output_en = bool(int(m.group(4)))
                mm_cfg.relu_en = bool(int(m.group(5)))
                mm_cfg.bias_en = bool(int(m.group(6)))
                mm_cfg.max_en = bool(int(m.group(7)))
                mm_cfg.sparse_mode = int(m.group(8))
                mm_cfg.read_mode = int(m.group(9))
                mm_cfg.weight_quant_mode = int(m.group(10))
                mm_cfg.weight_group_num = int(m.group(11))
                continue

            m = self.PAT_MM_SHAPE.search(line)
            if m and mm_cfg:
                mm_cfg.m = int(m.group(1))
                mm_cfg.k = int(m.group(2))
                mm_cfg.n = int(m.group(3))
                mm_cfg.batch = int(m.group(4))
                continue

            m = self.PAT_MM_ADDR2.search(line)
            if m and mm_cfg:
                mm_cfg.weights_zero_point_start_addr = int(m.group(1))
                mm_cfg.out_scale_addr = int(m.group(2))
                mm_cfg.bias_start_addr = int(m.group(3))
                mm_cfg.out_max_addr = int(m.group(4))
                mm_cfg.sparse_idx_addr = int(m.group(5))
                continue

            m = self.PAT_MM_STRIDE.search(line)
            if m and mm_cfg:
                mm_cfg.src_act_stride = int(m.group(1))
                mm_cfg.src_weights_stride = int(m.group(2))
                mm_cfg.dst_stride = int(m.group(3))
                mm_cfg.weights_scale_stride = int(m.group(4))
                mm_cfg.weights_zero_point_stride = int(m.group(5))
                mm_cfg.sparse_idx_stride = int(m.group(6))
                continue

            m = self.PAT_MM_RUN.search(line)
            if m and mm_cfg:
                mm_cfg.act_start_addr = int(m.group(1))
                mm_cfg.weights_start_addr = int(m.group(2))
                mm_cfg.out_addr = int(m.group(3))
                mm_cfg.bypass = int(m.group(4))
                mm_cfg.act_scale_start_addr = int(m.group(5))
                mm_cfg.weights_scale_start_addr = int(m.group(6))
                mm_cfg.compute_tiles()
                self.mm_instructions.append((mm_inst_idx, mm_cfg))
                self.instruction_stream.append(('MM', mm_inst_idx, mm_cfg))
                mm_inst_idx += 1
                mm_cfg = None
                continue

            # ── MM: instruction-format (from inst log) ──
            m = self.PAT_CONFIG_MM_BASIC.search(line)
            if m:
                cfg_num = int(m.group(1))
                mm_cfg = MMConfig(config_num=cfg_num)
                mm_cfg.input_act_type = int(m.group(2))
                mm_cfg.input_weights_type = int(m.group(3))
                mm_cfg.output_type = int(m.group(4))
                mm_cfg.output_en = bool(int(m.group(5)))
                mm_cfg.relu_en = bool(int(m.group(6)))
                mm_cfg.bias_en = bool(int(m.group(7)))
                mm_cfg.max_en = bool(int(m.group(8)))
                mm_cfg.sparse_mode = int(m.group(9))
                mm_cfg.read_mode = int(m.group(10))
                mm_cfg.weight_quant_mode = int(m.group(11))
                # Instruction-format logs carry the encoded weights_group field (0/1/2),
                # while lpu_mm.cpp decodes it to 64/128/256 before use.
                raw_weight_group = int(m.group(12))
                mm_cfg.weight_group_num = {0: 64, 1: 128, 2: 256}.get(raw_weight_group, raw_weight_group)
                continue

            m = self.PAT_CONFIG_MM_SHAPE.search(line)
            if m and mm_cfg:
                mm_cfg.m = int(m.group(2)) + 1
                mm_cfg.n = int(m.group(3)) + 1
                mm_cfg.k = int(m.group(4)) + 1
                mm_cfg.batch = int(m.group(5)) + 1
                continue

            m = self.PAT_CONFIG_MM_ADDR.search(line)
            if m and mm_cfg:
                mm_cfg.weights_zero_point_start_addr = int(m.group(2), 16)
                mm_cfg.out_scale_addr = int(m.group(3), 16)
                mm_cfg.bias_start_addr = int(m.group(4), 16)
                mm_cfg.out_max_addr = int(m.group(5), 16)
                mm_cfg.sparse_idx_addr = int(m.group(6), 16)
                continue

            m = self.PAT_CONFIG_MM_STRIDE.search(line)
            if m and mm_cfg:
                mm_cfg.src_act_stride = int(m.group(2))
                mm_cfg.src_weights_stride = int(m.group(3))
                mm_cfg.dst_stride = int(m.group(4))
                mm_cfg.weights_scale_stride = int(m.group(5))
                mm_cfg.weights_zero_point_stride = int(m.group(6))
                mm_cfg.sparse_idx_stride = int(m.group(7))
                continue

            m = self.PAT_RUN_MM.search(line)
            if m and mm_cfg:
                inst_num = int(m.group(1))
                mm_cfg.act_start_addr = int(m.group(2), 16)
                mm_cfg.weights_start_addr = int(m.group(3), 16)
                mm_cfg.out_addr = int(m.group(4), 16)
                mm_cfg.bypass = int(m.group(5))
                mm_cfg.act_scale_start_addr = int(m.group(6), 16)
                mm_cfg.weights_scale_start_addr = int(m.group(7), 16)
                mm_cfg.compute_tiles()
                self.mm_instructions.append((inst_num, mm_cfg))
                self.instruction_stream.append(('MM', inst_num, mm_cfg))
                mm_cfg = None
                continue

            # ── PVPU: raw log format ──
            m = self.PAT_PVPU_STRIDE_ADDR.search(line)
            if m:
                pvpu_cfg = PVPUConfig()
                pvpu_cfg.input_a_addr = int(m.group(1))
                pvpu_cfg.input_a_stride = int(m.group(2))
                pvpu_cfg.input_b_addr = int(m.group(3))
                pvpu_cfg.input_b_stride = int(m.group(4))
                pvpu_cfg.output_addr = int(m.group(5))
                pvpu_cfg.output_stride = int(m.group(6))
                continue

            m = self.PAT_PVPU_SCALE_ADDR.search(line)
            if m and pvpu_cfg:
                pvpu_cfg.in_max_addr = int(m.group(1))
                pvpu_cfg.out_scale_addr = int(m.group(2))
                pvpu_cfg.lut_addr = int(m.group(3))
                pvpu_cfg.static_quant_param = int(m.group(4))
                continue

            m = self.PAT_PVPU_RUN.search(line)
            if m and pvpu_cfg:
                pvpu_cfg.tmp_addr = int(m.group(1))
                pvpu_cfg.batch = int(m.group(2)) + 1
                pvpu_cfg.k = int(m.group(3)) + 1
                pvpu_cfg.opcode = int(m.group(4))
                pvpu_cfg.acc_add_param = int(m.group(5))
                pvpu_cfg.input_type = int(m.group(6))
                pvpu_cfg.output_type = int(m.group(7))
                pvpu_cfg.quant_mode = int(m.group(8))
                pvpu_cfg.bypass = int(m.group(9))
                pvpu_cfg.batch_param_en = int(m.group(10))
                pvpu_cfg.rope_swap_en = int(m.group(11))
                pvpu_cfg.out_scale_type = int(m.group(12))
                pvpu_cfg.compute_params()
                self.pvpu_instructions.append((pvpu_inst_idx, pvpu_cfg))
                self.instruction_stream.append(('PVPU', pvpu_inst_idx, pvpu_cfg))
                pvpu_inst_idx += 1
                pvpu_cfg = None
                continue

            # ── PVPU: instruction-format ──
            m = self.PAT_CONFIG_PVPU_STRIDE_ADDR.search(line)
            if m:
                cfg_num = int(m.group(1))
                pvpu_cfg = PVPUConfig(config_num=cfg_num)
                pvpu_cfg.input_a_addr = int(m.group(2), 16)
                pvpu_cfg.input_a_stride = int(m.group(3))
                pvpu_cfg.input_b_addr = int(m.group(4), 16)
                pvpu_cfg.input_b_stride = int(m.group(5))
                pvpu_cfg.output_addr = int(m.group(6), 16)
                pvpu_cfg.output_stride = int(m.group(7))
                continue

            m = self.PAT_CONFIG_PVPU_SCALE_ADDR.search(line)
            if m and pvpu_cfg:
                pvpu_cfg.in_max_addr = int(m.group(2), 16)
                pvpu_cfg.out_scale_addr = int(m.group(3), 16)
                pvpu_cfg.lut_addr = int(m.group(4), 16)
                pvpu_cfg.static_quant_param = int(m.group(5))
                continue

            m = self.PAT_RUN_PVPU.search(line)
            if m and pvpu_cfg:
                inst_num = int(m.group(1))
                pvpu_cfg.tmp_addr = int(m.group(2), 16)
                pvpu_cfg.acc_add_param = int(m.group(3))
                pvpu_cfg.batch = int(m.group(4)) + 1
                pvpu_cfg.k = int(m.group(5)) + 1
                pvpu_cfg.opcode = int(m.group(6))
                pvpu_cfg.input_type = int(m.group(7))
                pvpu_cfg.output_type = int(m.group(8))
                pvpu_cfg.batch_param_en = int(m.group(9))
                pvpu_cfg.rope_swap_en = int(m.group(10))
                pvpu_cfg.quant_mode = int(m.group(11))
                pvpu_cfg.bypass = int(m.group(12))
                pvpu_cfg.out_scale_type = int(m.group(13))
                pvpu_cfg.compute_params()
                self.pvpu_instructions.append((inst_num, pvpu_cfg))
                self.instruction_stream.append(('PVPU', inst_num, pvpu_cfg))
                pvpu_cfg = None
                continue

        print(f"Found {len(self.mm_instructions)} RunMM instructions", file=sys.stderr)
        print(f"Found {len(self.pvpu_instructions)} RunPVPU instructions", file=sys.stderr)
        print(f"Found {len(self.instruction_stream)} total run instructions in log order", file=sys.stderr)


# ──────────────────────────  MM Address Calculator  ──────────────────────────

class MMPortCalculator:
    """Generate cycle-organized MM port activity for one RunMM instruction."""

    def __init__(self, cfg: MMConfig, inst_num: int = 0):
        self.c = cfg
        self.inst_num = inst_num

    # ── Basic helpers ──────────────────────────────────────────────────────
    def _idle(self):
        return '-'

    def _fmt(self, value):
        if value is None:
            return self._idle()
        return str(value)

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

        # These formulas mirror the user's requested abstraction for MM compute.
        if c.input_weights_type == MM_DATA_TYPE_UINT4 and c.input_act_type == MM_DATA_TYPE_INT16:
            return math.ceil(tile_k / 32) * math.ceil(tile_n / 8) * math.ceil(tile_m / 2)

        if (c.input_weights_type, c.input_act_type) in {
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

    def _build_read_cycles_for_tile(self, bz, bm, bn):
        """Read cycles for one output tile, all K sub-tiles concatenated."""
        cycles = []
        for _, bk_a, bk_b, bk_meta in self._iter_k_tiles():
            cycles.extend(self._build_read_cycles_for_k_sub(bz, bm, bn, bk_a, bk_b, bk_meta))
        return cycles

    def _compute_cycles_for_output_tile(self, bm, bn):
        """Sum compute_cycles_for_tile across all K sub-tiles for one output tile."""
        c = self.c
        tile_m, tile_n = self._tile_mn(bm, bn)
        total = 0
        for _, _, _, bk_meta in self._iter_k_tiles():
            if bk_meta >= c.k:
                continue
            tile_k = self._logical_tile_k(bk_meta)
            total += self.compute_cycles_for_tile(tile_m, tile_n, tile_k)
        return total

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

    def build_read_cycles(self):
        cycles = []
        for bz, bm, bn in self._iter_tiles():
            cycles.extend(self._build_read_cycles_for_tile(bz, bm, bn))
        return cycles

    def build_compute_cycles(self):
        total = 0
        for bz, bm, bn in self._iter_tiles():
            total += self._compute_cycles_for_output_tile(bm, bn)
        return total

    def build_write_cycles(self):
        cycles = []
        for bz, bm, bn in self._iter_tiles():
            cycles.extend(self.generate_write_addrs(bz, bm, bn))
        return cycles

    # ── Output ─────────────────────────────────────────────────────────────
    def run(self):
        read_cycles = self.build_read_cycles()
        compute_cycles = self.build_compute_cycles()
        write_cycles = self.build_write_cycles()

        print(f"=== RunMM #{self.inst_num}: Read Phase ({len(read_cycles)} cycles) ===")
        for idx, cyc in enumerate(read_cycles):
            print(
                f"Cycle {idx}: "
                f"A0={self._fmt(cyc['A0'])}  A1={self._fmt(cyc['A1'])}  "
                f"A2={self._fmt(cyc['A2'])}  A3={self._fmt(cyc['A3'])}  "
                f"B0={self._fmt(cyc['B0'])}  B1={self._fmt(cyc['B1'])}  "
                f"B2={self._fmt(cyc['B2'])}  B3={self._fmt(cyc['B3'])}"
            )

        print()
        print(f"=== RunMM #{self.inst_num}: Compute Phase ({compute_cycles} cycles) ===")
        print()

        print(f"=== RunMM #{self.inst_num}: Write Phase ({len(write_cycles)} cycles) ===")
        for idx, addr in enumerate(write_cycles):
            print(f"Cycle {idx}: W={addr}")

        print(file=sys.stderr)
        print(f"--- MM Summary #{self.inst_num} ---", file=sys.stderr)
        print(f"  Read cycles   : {len(read_cycles)}", file=sys.stderr)
        print(f"  Compute cycles: {compute_cycles}", file=sys.stderr)
        print(f"  Write cycles  : {len(write_cycles)}", file=sys.stderr)


# ──────────────────────────  PVPU Address Calculator  ──────────────────────────


class PVPUPortCalculator:
    """Generate cycle-organized PVPU port activity for one RunPVPU instruction."""

    def __init__(self, cfg: PVPUConfig, inst_num: int = 0):
        self.c = cfg
        self.inst_num = inst_num

    def _fmt(self, value):
        return '-' if value is None else str(value)

    def _align_up(self, v, a):
        return (v + a - 1) & ~(a - 1)

    def _tile_k_for_pair(self, a_addr, b_addr, is_tmp=False):
        cfg = self.c
        tile_k_const = PVPU_TILE_FP32 if is_tmp else cfg.tile_k

        a_align = self._align_up(a_addr, UNIMEM_ADDR_ALIGN)
        a_sz = a_align - a_addr
        if a_sz == 0:
            a_sz = UNIMEM_ADDR_ALIGN

        if b_addr is None:
            return min(a_sz, tile_k_const)

        b_align = self._align_up(b_addr, UNIMEM_ADDR_ALIGN)
        b_sz = b_align - b_addr
        if b_sz == 0:
            b_sz = UNIMEM_ADDR_ALIGN

        return min(a_sz, b_sz, tile_k_const)

    def _stage_cycles(self, a_base=None, a_stride=0, a_total=0, b_base=None, b_stride=0, b_total=0, *, is_tmp_a=False):
        cfg = self.c
        cycles = []
        total = max(a_total, b_total)
        if total <= 0:
            return cycles

        for bz in range(cfg.batch):
            bk = 0
            while bk < total:
                a_addr = None
                b_addr = None

                if a_base is not None and bk < a_total:
                    a_addr = a_base + bz * a_stride + bk
                if b_base is not None and bk < b_total:
                    b_addr = b_base + bz * b_stride + bk

                if a_addr is None and b_addr is None:
                    break

                step = self._tile_k_for_pair(a_addr if a_addr is not None else b_addr, b_addr if a_addr is not None else None, is_tmp=is_tmp_a)
                remain_candidates = []
                if a_addr is not None:
                    remain_candidates.append(a_total - bk)
                if b_addr is not None:
                    remain_candidates.append(b_total - bk)
                if not remain_candidates:
                    break
                step = min(step, *remain_candidates)
                if step <= 0:
                    break

                cycles.append({'A': a_addr, 'B': b_addr})
                bk += step

        return cycles

    def build_cycles(self):
        cfg = self.c
        if cfg.bypass:
            return []

        a_addr = cfg.input_a_addr
        a_stride = cfg.input_a_stride
        a_size = cfg.input_a_size
        b_addr = cfg.input_b_addr
        b_stride = cfg.input_b_stride
        tmp_addr = cfg.tmp_addr
        tmp_stride = cfg.tmp_stride
        tmp_size = cfg.k * 4

        stages = []
        op = cfg.opcode

        if op == PVPU_OP_RMSNORM:
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(a_addr, a_stride, a_size, b_addr, b_stride, a_size))
        elif op == PVPU_OP_LAYERNORM:
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(a_addr, a_stride, a_size, b_addr, b_stride, a_size))
        elif op == PVPU_OP_GELU:
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
        elif op == PVPU_OP_SAFE_SOFTMAX:
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(a_addr, a_stride, a_size))
            stages.append(self._stage_cycles(tmp_addr, tmp_stride, tmp_size, is_tmp_a=True))
        else:
            stages.append(self._stage_cycles(a_addr, a_stride, a_size, b_addr if cfg.need_read_b else None, b_stride, a_size if cfg.need_read_b else 0))

        if cfg.has_dynamic_quant and op not in (PVPU_OP_ATTENTION_SOFTMAX, PVPU_OP_TOPK, PVPU_OP_SAFE_SOFTMAX):
            stages.append(self._stage_cycles(tmp_addr, tmp_stride, tmp_size, is_tmp_a=True))

        cycles = []
        for stage in stages:
            cycles.extend(stage)
        return cycles

    def run(self):
        cycles = self.build_cycles()
        print(f"# === RunPVPU #{self.inst_num} {self.c.opcode_name} batch={self.c.batch} k={self.c.k} ===")
        print(f"#   input_a_addr={self.c.input_a_addr} input_b_addr={self.c.input_b_addr} output_addr={self.c.output_addr}")
        print(f"#   input_a_stride={self.c.input_a_stride} input_b_stride={self.c.input_b_stride} output_stride={self.c.output_stride}")
        print(f"#   input_type={self.c.input_type} output_type={self.c.output_type} quant_mode={self.c.quant_mode} bypass={self.c.bypass}")
        print()
        print(f"=== RunPVPU #{self.inst_num}: Read Phase ({len(cycles)} cycles) ===")
        for idx, cyc in enumerate(cycles):
            print(f"Cycle {idx}: A={self._fmt(cyc['A'])}  B={self._fmt(cyc['B'])}")
        print()


# ──────────────────────────  Main  ──────────────────────────

def emit_mm(inst_num: int, cfg: MMConfig):
    print(f"# === RunMM #{inst_num} M={cfg.m} N={cfg.n} K={cfg.k} Batch={cfg.batch} ===")
    print(f"#   act_type={cfg.input_act_type} wgt_type={cfg.input_weights_type} out_type={cfg.output_type}")
    print(f"#   act_addr={cfg.act_start_addr} wgt_addr={cfg.weights_start_addr} out_addr={cfg.out_addr}")
    print(f"#   tile_m={cfg.tile_m} tile_n={cfg.tile_n} tile_ka={cfg.tile_ka} tile_kb={cfg.tile_kb} tile_k={cfg.tile_k}")
    print(f"#   mm_ka={cfg.mm_ka} mm_kb={cfg.mm_kb}")
    print()
    MMPortCalculator(cfg, inst_num=inst_num).run()
    print()


def main():
    if len(sys.argv) < 2:
        print("Usage: python sram_addr_calculator_cycle.py <lpu_qemu.log> [output_file]", file=sys.stderr)
        sys.exit(1)

    log_path = sys.argv[1]
    parser = LPULogParser(log_path)
    parser.parse()

    out_path = sys.argv[2] if len(sys.argv) >= 3 else None
    out_ctx = open(out_path, 'w') if out_path else contextlib.nullcontext(sys.stdout)

    with out_ctx as out_fp:
        with contextlib.redirect_stdout(out_fp):
            if not parser.instruction_stream:
                print("No RunMM or RunPVPU instructions found in log file", file=sys.stderr)
                sys.exit(1)

            for kind, inst_num, cfg in parser.instruction_stream:
                if kind == 'MM':
                    emit_mm(inst_num, cfg)
                else:
                    PVPUPortCalculator(cfg, inst_num=inst_num).run()


if __name__ == "__main__":
    main()
