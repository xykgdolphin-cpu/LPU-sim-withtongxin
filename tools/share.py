from functools import reduce
import numpy as np

"""
1. SimConfig: 记录config的静态类
"""
import yaml
class SimConfig:
    # 功耗统计信息
    act_num = 0
    rd_num = 0
    wr_num = 0
    pre_num = 0
    compute_num = 0
    act_cycle = 0
    idle_cycle = 0
    verify = False
    bus_type = 8
    # ── LPU v2 LD path ─────────────────────────────────────────────────
    # Timing: DMC outbound bus / SRAM write occupation per 32B (LPU-internal
    # high-freq domain). Distinct from burst_apox (external DRAM DQ).
    dmc_burst_apox = 1
    # Topology: defaults match the LPU v2 reference (3*4*5 = 60 MCs).
    # Consumed by sim/hw_system.py to size ld_fifo / dmc_buses / ch mapping.
    ld_fifo_capacity_lines = 16
    ld_chans_per_line      = 8
    ld_dmc_count           = 4
    ld_mcs_per_group       = 5
    ld_mc_groups           = 3
    # ── LPU v2 ST path ─────────────────────────────────────────────────
    # ST writes 64B per chunk; per-chunk SRAM source touches 1-3 banks
    # (each becomes one st_read in the FIFO). chan_id == sram_bank, so
    # chans_per_line stays at 8 to keep the FIFO labelling uniform with LD.
    # The DMC bus is modelled as a single shared 1-DMC × 2-sub-chan pair
    # in HW_system.st_dmc_buses (sized by code, not yaml).
    st_fifo_capacity_lines = 16
    st_chans_per_line      = 8
    # ── LPU v2 PVPU path ───────────────────────────────────────────────
    # Two DramSramFifo instances: input (4 lanes max = A even/odd + B even/odd)
    # and output (2 lanes = even/odd). One compute unit countdown. Per-stage
    # launch latency from lpu_sim/doc/pvpu/latency.md is carried in each
    # pvpu_compute inst; II = 1 cycle (full pipeline).
    pvpu_in_fifo_lines   = 16
    pvpu_out_fifo_lines  = 16
    pvpu_in_chans        = 4   # max lanes (A even, A odd, B even, B odd)
    pvpu_out_chans       = 2   # output port lanes (even, odd)
    # PVPU compute II (cycles per pvpu_compute issue). Used by HW_system to
    # advance pvpu_unit. Default 1 = fully pipelined per cmodel.
    pvpu_compute_ii      = 1
    # ── LPU v2 RS path ─────────────────────────────────────────────────
    # Reshape unit is purely SRAM-resident; FIFO geometry (P, capacity_per_row)
    # is derived from data type in translators/rs.py. The only knob is the
    # SRAM port occupation per rs_read / rs_write inst.
    rs_cycle             = 1
    # ── Unified SRAM topology ──────────────────────────────────────────
    # UnifiedMemory dimensions consumed by sim/hw_system.py at HW_system init.
    sram_bank_num        = 8
    sram_sub_bank_num    = 4
    sram_row_num         = 1024
    # ── MM unit topology ───────────────────────────────────────────────
    # Counts consumed by sim/hw_system.py to size mm_read/write_buffer arrays.
    mm_ping_pong_level     = 3
    mm_read_channel_count  = 8   # 4 channels × 2 (ping-pong A/B)
    mm_write_channel_count = 1
    @classmethod
    def read_from_yaml(cls, yaml_file):
        with open(yaml_file, 'r') as file:
            data = yaml.safe_load(file)
            for key, value in data.items():
                setattr(cls, key, value)
            if 'pu_lat' in data.keys():
                setattr(cls, 'pu_lat', int(max(data['pu_lat'], data['tCCDL'], data['BL']/cls.bus_type)))
            else:
                setattr(cls, 'pu_lat', int(max(data['tCCDL'], data['BL']/cls.bus_type)))
        # prepare other timing parameters
        cls.burst_apox = int(cls.BL/cls.bus_type)
        cls.col_change_apox = max(cls.tCCDL, cls.burst_apox)
        cls.read_row_change_apox = cls.tRCDRD + cls.tRP + cls.burst_apox + max(cls.tRTPL-cls.tCCDL, 0)
        cls.read_to_write_row_change_apox = cls.tRCDWR + cls.tRP + cls.burst_apox + max(cls.tRTPL-cls.tCCDL, 0)
        cls.write_row_change_apox = cls.tRCDWR + cls.tRP + cls.tWR + cls.WL + cls.burst_apox
        cls.write_to_read_row_change_apox = cls.tRCDRD + cls.tRP + cls.tWR + cls.WL + cls.burst_apox
        cls.read_to_write_apox = cls.RL + cls.burst_apox + cls.tRTRS - cls.WL - cls.col_change_apox
        cls.write_to_read_apox = cls.WL + cls.burst_apox + cls.tWTRL - cls.col_change_apox

    @classmethod
    def calculate_energy(cls):
        # dynamic power
        pu_num = cls.de_pu[0]
        cls.tRC = cls.tRAS + cls.tRP
        act_energy_inc = cls.VDD * (cls.IDD0 * cls.tRC - (cls.IDD3N * cls.tRAS + cls.IDD2N * cls.tRP)) * cls.de
        read_energy_inc = cls.VDD * (cls.IDD4R - cls.IDD3N) * cls.burst_apox * cls.de
        write_energy_inc = cls.VDD * (cls.IDD4W - cls.IDD3N) * cls.burst_apox * cls.de
        act_stb_energy_inc = cls.VDD * cls.IDD3N * cls.de
        # pre_stb_energy_inc = cls.VDD * cls.IDD2N * cls.de
        dynamic_energy = cls.act_num * act_energy_inc + cls.rd_num * read_energy_inc + cls.wr_num * write_energy_inc # in dynamic energy, we have already consider pu num in the count of different commands
        static_energy = cls.act_cycle * act_stb_energy_inc * pu_num # in static energy, we only count the bank activated cycles, we need to multiply the bank num (which = pu_num, considering that a PU is attached to each bank)
        pu_energy = cls.pu_energy * cls.compute_num
        total_energy = (dynamic_energy + static_energy + pu_energy) * cls.tCK * cls.ch
        return total_energy
    
    @classmethod
    def reset_energy(cls):
        cls.act_num = 0
        cls.rd_num = 0
        cls.wr_num = 0
        cls.pre_num = 0
        cls.compute_num = 0
        cls.act_cycle = 0
        cls.idle_cycle = 0

"""
2. HW_info for compiler
"""
class HW_info:
    def __init__(self, require_power_of_2):
        self.row_num = SimConfig.ro
        self.col_num = SimConfig.co
        self.channel_num = SimConfig.ch
        self.rank_num = SimConfig.ra
        self.device_num = SimConfig.de
        self.bank_num = SimConfig.ba * SimConfig.bg
        # device_pu_num = SimConfig.de_pu
        # self.simd = int(SimConfig.co_w / SimConfig.data_pr)
        self.de_pu_num_list = SimConfig.de_pu
        self.limit_div_to_power_of_two = require_power_of_2

    def powerof2(self, x):
        if self.limit_div_to_power_of_two:
            return x != 0 and ((x & (x - 1)) == 0)
        else:
            return True

    def get_div_id(self, index, div):
        assert len(index) == len(div)
        id = index[0]
        for i in range(len(index)-1):
            id = id * div[i+1] + index[i+1]
        return id
    
    def get_div_index(self, id, div):
        index = []
        for i in range(len(div)-1, -1, -1):
            index.append(id % div[i])
            id = id // div[i]
        return index[::-1]

"""
3. inst format
"""
from enum import Enum
# LEVEL, OPTYPE, ch_id, ra_id, de_id
class LEVEL(Enum):
    DE = 1
    RA = 2
    CH = 3
    SYS = 4
    BARRIER = 5 # inst_group_id, inst_id # 编号为这个的指令执行完之后才能继续
    MM = 6
    LD = 7
    ST = 8
    PVPU = 9
    RS = 10

class OPTYPE(Enum):
    # level 1,2,3
    pu = 1 # ch_id, ra_id, de_id, pu:(num, mask), op1:(bank, row_id, col_offset), op2:(bank, row_id, col_offset)
    reg2buf = 2 # ch_id, ra_id, de_id, pu:(num, (mask), group), buffer_slot
    buf2reg = 3 # ch_id, ra_id, de_id, pu:(num, (mask), group), buffer_slot
    buf2bk = 4 # ch_id, ra_id, de_id, pu:(num, (mask), group), op1:(bank, row_id, col_offset), op2:(bank, row_id, col_offset)
    bk2buf = 5 # 占用Bus，只允许一个Bank向
    bk2gb = 6
    gb2bk = 7
    # level 4
    host_read = 1
    host_write = 2
    host_write_device_buffer = 3
    host_read_device_buffer = 4
    host_write_pu_inbuf = 5
    host_read_mac_reg = 6
    host_write_mac_reg = 7
    host_read_rank_pu_reg = 8
    host_write_rank_pu_reg = 9
    # # Barrier
    # barrier = 1 # inst_group_id, inst_id # 编号为这个的指令执行完之后才能继续
    # MM
    mm_read = 1 # bank_id, sub_bank_id, row_id (SRAM Info), read_channel, pingpong_group(0,1,2) (MM Info), cycle
    mm = 2 # read_pingpong_group (0,1,2), write_pingpong_group (0,1,2), cycle
    mm_write = 3 # bank_id, sub_bank_id, row_id (SRAM Info), read_channel, pingpong_group(0,1,2) (MM Info), cycle
    # LD
    ld_config = 1  # writes_required (dict[line_idx->int])
    ld_read   = 2  # (mc_group_id, dmc_id, mc_id, row_id, col_id), line_idx, chan_id, col_len
    ld_write  = 3  # (bank_id, sub_bank_id, row_id), line_idx, chans_needed (tuple), write_count
    # ST (op codes 1/2/3 reused — distinguished by inst[0] == LEVEL.ST)
    st_config = 1  # writes_required (dict[line_idx->int])
    st_read   = 2  # (bank_id, sub_bank_id, row_id), line_idx, chan_id (=sram_bank), read_count
    st_write  = 3  # (mc_group_id, dmc_id, mc_id, row_id, col_id), line_idx, sub_chan_id, chans_needed (tuple), col_len
    # PVPU (op codes reused — distinguished by inst[0] == LEVEL.PVPU)
    pvpu_config_fifo = 1  # in_writes_required (dict[line_idx->int]),
                          # in_lane_mask (tuple of bool length 4),
                          # out_writes_required (dict[line_idx->int] or None),
                          # out_active (bool)
    pvpu_in_write    = 2  # (bank_id, sub_bank_id, row_id), line_idx, lane_id, cycle
                          #   SRAM-resident; `cycle` is the SRAM sub-bank
                          #   occupation count (typically 1 per 256b access).
                          #   Does NOT use dmc_burst_apox (DRAM-side timing).
    pvpu_compute     = 3  # in_line_idx_or_None, out_line_idx_or_None,
                          #   has_input (bool), has_output (bool),
                          #   latency (int), active_lanes (tuple), cycle (=1)
                          # has_input=False is the "tail-write" mode used by stages
                          # like dynamic_quant_scale / topk_eob — compute admits
                          # output_fifo without consuming input_fifo.
    pvpu_out_read    = 4  # (bank_id, sub_bank_id, row_id), line_idx, lane_id, cycle
                          #   SRAM-resident; same `cycle` semantics as pvpu_in_write.
    pvpu_delay_acc   = 5  # mode ('noop' | 'compute' | 'output')
    # RS (op codes 1/2/3 reused — distinguished by inst[0] == LEVEL.RS)
    # Reshape unit: matrix transpose between SRAM regions, no DRAM involvement.
    # Per-row abstract FIFO (sim/fifo.py::ReshapeFIFO) absorbs both the physical
    # FIFO (capacity 2+i bytes) and the transpose array (P slots) per row.
    rs_config = 1  # (num_active_rows, drain_count, fifo_caps_per_row_tuple)
                   #   drain_count here is the *default* (tile_m of the data type);
                   #   per-write drain_count may be smaller at boundary tiles.
    rs_read   = 2  # (bank_id, sub_bank_id, row_id), cycle
                   #   1 SRAM read (256b=32B), triggers rs_fifo.write_all
    rs_write  = 3  # (bank_id, sub_bank_id, row_id), row_id_in_fifo,
                   #   drain_count, cycle
                   #   1 SRAM write, triggers rs_fifo.read(row_id_in_fifo,
                   #   ..., drain_count). drain_count = tile_m_cur of the
                   #   tile this row belongs to.


# Tools Functions
mul = lambda x: reduce(lambda x,y:x*y,x)

"""
4. Basic Resource: 实现基本的占用和倒计时逻辑
bus / PU / Bank / Buffer的基类
"""
class Resource:
    def __init__(self, numpy_object, index):
        # self.tick = 0
        self.occupy = False
        self.numpy_object = numpy_object
        self.index = index
    def check_state(self):
        # if self.occupy:
        #     return self.numpy_object[self.index]
        # else:
        #     return 0
        return self.numpy_object[self.index]
    def set_state(self, countdown, delay=0):
        # print(f"{self.numpy_object}, {self.index}")
        # assert not self.occupy
        assert delay >= self.numpy_object[self.index], "delay: %d, countdown: %d" % (delay, self.numpy_object[self.index])
        # self.occupy = True
        self.numpy_object[self.index] = countdown

class IndependentResource:
    def __init__(self, info):
        self.occupy = False
        self.countdown = 0
        self.info = info
    def check_state(self):
        return self.countdown
    def set_state(self, countdown, delay=0):
        assert delay >= self.countdown, "delay: %d, countdown: %d" % (delay, self.countdown)
        self.countdown = countdown

def dict_to_obj(d):
    """
    将字典递归转化为对象，使其可以通过.访问属性。
    """
    if isinstance(d, dict):
        # 创建一个简单的对象
        class DictObj:
            def __init__(self, d):
                for k, v in d.items():
                    setattr(self, k, dict_to_obj(v))
            def __repr__(self):
                return f"{self.__class__.__name__}({self.__dict__})"
        return DictObj(d)
    elif isinstance(d, list):
        return [dict_to_obj(i) for i in d]
    else:
        return d


"""
test code
"""
if __name__ == '__main__':
    print(OPTYPE.sys2pu.value)
    print(LEVEL.SYS)
    assert OPTYPE.host_read.value == 1
