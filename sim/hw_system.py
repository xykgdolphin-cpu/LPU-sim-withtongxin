from tools import *
from sim.channel import *
from math import inf
from sim.unifiedmem import *
from sim.fifo import DramSramFifo, ReshapeFIFO
import numpy as np

class HW_system:
        
    def __init__(self, bankstate, resource_state):
        
        self.host = None
        self.channels = []
        self.channel_dqs = []
        self.PCIe = None # NOTE: 似乎较为高带宽，是否需要对占用sim的更细致一点
        self.last_cmd_info = {}
        # self.bankstate = bankstate
        # divide
        state_len = resource_state.shape[0] - SimConfig.ch
        state_len_per_channel = state_len // SimConfig.ch
        # init DRAM channels
        for channel_id in range(SimConfig.ch):
            self.channels.append(Channel(channel_id, bankstate, resource_state[SimConfig.ch+state_len_per_channel*channel_id:SimConfig.ch+state_len_per_channel*(channel_id+1)]))
            self.channel_dqs.append(Resource(resource_state[0:SimConfig.ch], channel_id))
        """
        init unified memory
        """
        self.unified_memory = UnifiedMemory(
            SimConfig.sram_bank_num,
            SimConfig.sram_sub_bank_num,
            SimConfig.sram_row_num,
        )
        """
        init mm
        """
        mm_ping_pong_level = SimConfig.mm_ping_pong_level
        mm_read_channel    = SimConfig.mm_read_channel_count
        mm_write_channel   = SimConfig.mm_write_channel_count
        # NOTE: 暂时使用简单的方法
        self.mm_unit = 0
        self.mm_read_buffer = np.zeros((mm_ping_pong_level, mm_read_channel), dtype=np.int64)
        self.mm_read_channel = np.zeros(mm_read_channel, dtype=np.int64)
        self.mm_write_buffer = np.zeros((mm_ping_pong_level, mm_write_channel), dtype=np.int64)
        self.mm_write_channel = np.zeros(mm_write_channel, dtype=np.int64)
        """
        init LD path
        """
        # DRAM→SRAM FIFO (single instance, drained between LDs)
        self.ld_fifo = DramSramFifo(
            capacity_lines=SimConfig.ld_fifo_capacity_lines,
            chans_per_line=SimConfig.ld_chans_per_line,
        )
        # DMC outbound buses: 2 per DMC (one per 32B sub-chan)
        self.dmc_buses = np.zeros((SimConfig.ld_dmc_count, 2), dtype=np.int64)
        # SRAM write ports (one per bank): mirror PVPU sub-port model so that
        # multiple ld_write to different sub-banks of the same bank serialize
        # at the physical bank's write port instead of all firing in the same
        # cycle via UnifiedMem RR (which only arbitrates per-subBank).
        self.ld_write_ports = np.zeros(self.unified_memory.bank_num, dtype=np.int64)
        """
        init ST path
        """
        # SRAM→DRAM FIFO (separate instance from LD; chan_id == sram_bank)
        self.st_fifo = DramSramFifo(
            capacity_lines=SimConfig.st_fifo_capacity_lines,
            chans_per_line=SimConfig.st_chans_per_line,
        )
        # ST DMC bus: shared 1-DMC × 2-sub-chan pair regardless of which
        # physical DMC the addressed bank lives on.
        self.st_dmc_buses = np.zeros(2, dtype=np.int64)
        # SRAM read ports (one per bank-parity = ST translator's bucket key):
        # serializes ST reads of the same parity even when they target
        # different sub-banks.
        self.st_read_ports = np.zeros(2, dtype=np.int64)
        """
        init PVPU path
        """
        # Two FIFOs: input (≤4 lanes from up to 2 read ports) and output (2 lanes).
        # config()'d per stage by pvpu_config_fifo.
        self.pvpu_input_fifo  = DramSramFifo(
            capacity_lines=SimConfig.pvpu_in_fifo_lines,
            chans_per_line=SimConfig.pvpu_in_chans,
        )
        self.pvpu_output_fifo = DramSramFifo(
            capacity_lines=SimConfig.pvpu_out_fifo_lines,
            chans_per_line=SimConfig.pvpu_out_chans,
        )
        # Single compute unit (II=1). pvpu_compute occupies it for 1 cycle.
        self.pvpu_unit                = 0
        # Physical sub-port resources: each PVPU port has 2 sub-ports
        # (even / odd bank), each can issue at most 1 read/write per cycle.
        # 4 input sub-ports (A-even, A-odd, B-even, B-odd) + 2 output (even, odd).
        # Indexed by lane_id, same encoding as pvpu_in_write / pvpu_out_read.
        self.pvpu_in_ports            = np.zeros(SimConfig.pvpu_in_chans, dtype=np.int64)
        self.pvpu_out_ports           = np.zeros(SimConfig.pvpu_out_chans, dtype=np.int64)
        # Per-stage floor on input-FIFO admit times (set by pvpu_delay_acc).
        self.pvpu_in_floor            = 0
        # Active input lane mask (4 bools), set by pvpu_config_fifo.
        self.pvpu_in_lane_mask        = (True, True, False, False)
        # Whether current stage's compute admits into output FIFO.
        self.pvpu_out_active          = True
        # Running accumulators consumed by pvpu_delay_acc:
        #   compute_appear = max(sync + latency) over the current stage's pvpu_compute
        #   out_read_finish = max(finish) over the current stage's pvpu_out_read
        # Both reset to 0 by pvpu_delay_acc after it consumes them.
        self.pvpu_last_compute_appear  = 0
        self.pvpu_last_out_read_finish = 0
        """

        """

        # ── Reshape (RS) ───────────────────────────────────────────────────
        # ReshapeFIFO unifies the physical 32-row FIFO + 32-slot transpose
        # array per row into one abstract per-row FIFO. Reconfigured per
        # RunRS via rs_config (data type → P=32 or 16, capacity per row).
        # The FIFO->array 1-cycle/element drain is captured by staggered
        # slot release on read (correction A) + last_drain + P read gate
        # (correction B). See doc/reshape/integration.md.
        self.rs_fifo                  = ReshapeFIFO()
        # Single SRAM read port (256b / cycle) and single write port.
        # Each rs_read/rs_write occupies its port for `cycle` cycles
        # (carried per-inst; typically 1 for full 256b transactions).
        self.rs_in_port_countdown     = 0
        self.rs_out_port_countdown    = 0

    @staticmethod
    def _mc_to_dram_bank(mc_group_id, dmc_id, mc_id):
        """(mc_group, dmc, mc) → (ch, ra=0, de=0, bank=0). See doc/architecture.md."""
        ch = (mc_group_id * (SimConfig.ld_dmc_count * SimConfig.ld_mcs_per_group)
              + dmc_id * SimConfig.ld_mcs_per_group + mc_id)
        return ch, 0, 0, 0
    
    def check_inst(self, inst, inst_group):
        # 筛选Opcode，若与HW_system侧资源无关则下发给channel
        if inst[0] == LEVEL.SYS:
            if inst[1] == OPTYPE.host_read:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                bank_id = inst[5]
                row_id = inst[6]
                col_offset = inst[7]
                col_num = inst[8]
                auto_precharge = inst[9]
                # dram banks involved
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                # find sync point
                sync_point = 0
                for device_id in device_list:
                    bank_sync_point = sum(self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].banks[bank_id]\
                            .check_inst(row_id, write=False)) + SimConfig.RL
                    device_inner_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.check_state()
                    device_outer_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].check_state()
                    sync_point = max(sync_point, bank_sync_point,\
                                      device_inner_bus_sync_point, device_outer_bus_sync_point)
                # device inner bus / device outer bus / rank bus (same to device bus, ignore) / channel bus
                sync_point = max(sync_point, self.channel_dqs[ch_id].check_state())
                # find issue point
                issue_time = inf
                for device_id in device_list:
                    bank_issue_time = sync_point - self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].banks[bank_id]\
                            .check_inst(row_id, write=False)[1] - SimConfig.RL
                    issue_time = min(issue_time, bank_issue_time)
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            elif inst[1] == OPTYPE.host_write:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                bank_mask = inst[5]
                row_id = inst[6]
                col_offset = inst[7]
                col_num = inst[8]
                auto_precharge = inst[9]
                # dram banks involved
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                bank_list = [i for i in range(SimConfig.ba*SimConfig.bg) if bank_mask[i]]
                # find sync point
                sync_point = 0
                for device_id in device_list:
                    bank_sync_point = 0
                    for bank_id in bank_list:
                        bank_sync_point = max(bank_sync_point, \
                                              sum(self.channels[ch_id].ranks[ra_id] \
                                                .devices[device_id].banks[bank_id] \
                                                    .check_inst(row_id, write=True)) + SimConfig.WL)
                    device_inner_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.check_state()
                    device_outer_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].check_state()
                    sync_point = max(sync_point, bank_sync_point,\
                                      device_inner_bus_sync_point, device_outer_bus_sync_point)
                # device inner bus / device outer bus / rank bus (same to device bus, ignore) / channel bus
                sync_point = max(sync_point, self.channel_dqs[ch_id].check_state())
                # TODO: PCIe occupation
                # find issue point
                issue_time = inf
                for device_id in device_list:
                    bank_issue_time = inf
                    for bank_id in bank_list:
                        bank_issue_time = min(bank_issue_time, \
                                              sync_point - self.channels[ch_id].ranks[ra_id]\
                                                .devices[device_id].banks[bank_id]\
                                                    .check_inst(row_id, write=True)[1] - SimConfig.WL)
                    issue_time = min(issue_time, bank_issue_time)
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            elif inst[1] == OPTYPE.host_write_device_buffer:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                buffer_addr = inst[5]
                col_num = inst[6]
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                # find sync point
                sync_point = 0
                for device_id in device_list:
                    # device buffer write after burst
                    device_buffer_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].buffer.check_state() - SimConfig.burst_apox
                    # device inner bus / device outer bus / rank bus (same to device bus, ignore) / channel bus
                    device_inner_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.check_state()
                    device_outer_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].check_state()
                    sync_point = max(sync_point, device_buffer_sync_point, device_inner_bus_sync_point, device_outer_bus_sync_point)
                sync_point = max(sync_point, self.channel_dqs[ch_id].check_state())
                # find issue point
                issue_time = sync_point
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            elif inst[1] == OPTYPE.host_read_device_buffer:
                pass
            elif inst[1] == OPTYPE.host_write_pu_inbuf:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                pu_mask = inst[5]
                col_offset = inst[6]
                col_num = inst[7]
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                pu_list = [i for i in range(len(pu_mask)) if pu_mask[i]]
                # find sync point
                sync_point = 0
                for device_id in device_list:
                    pu_sync_point = 0
                    for pu_id in pu_list:
                        pu_sync_point = max(pu_sync_point, self.channels[ch_id].ranks[ra_id]\
                            .devices[device_id].pu[pu_id].check_state() - SimConfig.burst_apox)
                    # device inner bus / device outer bus / rank bus (same to device bus, ignore) / channel bus
                    device_inner_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.check_state()
                    device_outer_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].check_state()
                    sync_point = max(sync_point, pu_sync_point, device_inner_bus_sync_point, device_outer_bus_sync_point)
                sync_point = max(sync_point, self.channel_dqs[ch_id].check_state())
                # find issue point
                issue_time = sync_point
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            elif inst[1] in [OPTYPE.host_read_mac_reg, OPTYPE.host_write_mac_reg]:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                pu_mask = inst[5]
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                pu_list = [i for i in range(len(pu_mask)) if pu_mask[i]]
                
                # TODO: 结果 Register的 Host Read 是否能把总线带宽用满？check if the read can fit in 1 host read
                # 由于我们现在考虑的是比较大的结果 Buffer，可能暂时不会出现单个数据的读出
                # assert SimConfig.co_w >= SimConfig.ba * SimConfig.bg * SimConfig.data_pr
                
                # find sync point
                sync_point = 0
                for device_id in device_list:
                    pu_sync_point = 0
                    for pu_id in pu_list:
                        # 由于reg很小，故而没有读出延迟
                        pu_sync_point = max(pu_sync_point, self.channels[ch_id].ranks[ra_id]\
                            .devices[device_id].pu[pu_id].check_state())
                    # device inner bus / device outer bus / rank bus (same to device bus, ignore) / channel bus
                    device_inner_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.check_state()
                    device_outer_bus_sync_point = self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].check_state()
                    sync_point = max(sync_point, pu_sync_point, device_inner_bus_sync_point, device_outer_bus_sync_point)
                sync_point = max(sync_point, self.channel_dqs[ch_id].check_state())
                # find issue point
                issue_time = sync_point
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            elif inst[1] in [OPTYPE.host_read_rank_pu_reg, OPTYPE.host_write_rank_pu_reg]:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                rank_pu_mask = inst[4]
                # pu_mask = inst[5]
                rank_pu_list = [i for i in range(SimConfig.ra_pu) if rank_pu_mask[i]]
                # pu_list = [i for i in range(len(pu_mask)) if pu_mask[i]]
                # check if the read can fit in 1 host read
                # assert SimConfig.co_w >= SimConfig.ba * SimConfig.bg * SimConfig.data_pr
                # find sync point
                sync_point = 0
                for rank_pu_id in rank_pu_list:
                    sync_point = max(sync_point, self.channels[ch_id].ranks[ra_id]\
                                        .pu[rank_pu_id].check_state()) # 假设有专用的链接到channel bus上
                    # sync_point = max(sync_point, pu_sync_point)
                sync_point = max(sync_point, self.channel_dqs[ch_id].check_state())
                # find issue point
                issue_time = sync_point
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            # elif inst[1] == OPTYPE.host_write_mac_reg:
            # temporary implement
            else:
                raise Exception("unknown inst type")
        elif inst[0] == LEVEL.MM:
            if inst[1] == OPTYPE.mm_read:
                _, _, bank_id, sub_bank_id, row_id, read_channel, pingpong_group, cycle = inst
                # 奇偶 bank 校验
                assert bank_id % 2 == read_channel % 2, "bank_id: %d, sub_bank_id: %d" % (bank_id, sub_bank_id)
                # read channel = 4 * 2
                level1_source = read_channel // 2 # TODO: make it more general
                level0_source = 0 # mm read
                # 占用 read channel / read buffer
                request_time = max(
                    self.mm_read_channel[read_channel],
                    self.mm_read_buffer[pingpong_group][read_channel]
                )
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time, level0_source, level1_source
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
            elif inst[1] == OPTYPE.mm:
                read_pingpong_group = inst[2]
                write_pingpong_group = inst[3]
                cycle = inst[4]
                sync_point = max(
                    np.max(self.mm_read_buffer[read_pingpong_group][:]),
                    np.max(self.mm_write_buffer[write_pingpong_group][:]),
                    self.mm_unit
                )
                issue_time = sync_point
                self.last_cmd_info[inst_group] = sync_point
                return issue_time
            elif inst[1] == OPTYPE.mm_write:
                _, _, bank_id, sub_bank_id, row_id, write_channel, pingpong_group, cycle = inst
                level0_source = 1 # mm write
                request_time = max(
                    self.mm_write_channel[write_channel],
                    self.mm_write_buffer[pingpong_group][write_channel]
                )
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time, level0_source
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
        elif inst[0] == LEVEL.LD:
            if inst[1] == OPTYPE.ld_config:
                # No resource constraint; only assert FIFO is drained at issue.
                self.last_cmd_info[inst_group] = 0
                return 0
            elif inst[1] == OPTYPE.ld_read:
                _, _, dram_addr, line_idx, chan_id, col_len = inst
                mc_group_id, dmc_id, mc_id, row_id, col_id = dram_addr
                # FIFO slot release time. inf → no slot free, stall.
                slot_time = self.ld_fifo.can_admit(line_idx)
                if slot_time == inf:
                    return inf
                ch_id, ra_id, de_id, bank_id = self._mc_to_dram_bank(
                    mc_group_id, dmc_id, mc_id)
                bank = self.channels[ch_id].ranks[ra_id]\
                    .devices[de_id].banks[bank_id]
                bank_first, bank_following = bank.check_inst(row_id, write=False)
                sub = chan_id & 1
                sync_point = max(
                    bank_first + bank_following + SimConfig.RL,
                    self.dmc_buses[dmc_id][sub],
                    slot_time,
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point - bank_following - SimConfig.RL
            elif inst[1] == OPTYPE.ld_write:
                _, _, sram_addr, line_idx, chans_needed, write_count = inst
                bank_id, sub_bank_id, row_id = sram_addr
                fifo_ready = self.ld_fifo.earliest_start_time(line_idx, chans_needed)
                if fifo_ready is None:
                    return inf
                # Per-bank physical write port: serialize same-bank writes even
                # when they target different sub-banks.
                request_time = max(fifo_ready, int(self.ld_write_ports[bank_id]))
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time,
                    2,    # level0: ld
                    0,    # level1: single-source
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
        elif inst[0] == LEVEL.ST:
            if inst[1] == OPTYPE.st_config:
                self.last_cmd_info[inst_group] = 0
                return 0
            elif inst[1] == OPTYPE.st_read:
                _, _, sram_addr, line_idx, chan_id, read_count = inst
                bank_id, sub_bank_id, row_id = sram_addr
                # FIFO slot release time on the producer side (SRAM read).
                slot_time = self.st_fifo.can_admit(line_idx)
                if slot_time == inf:
                    return inf
                # Per-parity physical read port (matches ST translator's
                # bucket key — bank & 1).
                port_time = int(self.st_read_ports[bank_id & 1])
                sync_point_um = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, port_time,
                    3,    # level0: st
                    0,    # level1: single-source
                )
                sync_point = max(sync_point_um, slot_time)
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
            elif inst[1] == OPTYPE.st_write:
                _, _, dram_addr, line_idx, sub_chan_id, chans_needed, col_len = inst
                mc_group_id, dmc_id, mc_id, row_id, col_id = dram_addr
                fifo_ready = self.st_fifo.earliest_start_time(line_idx, chans_needed)
                if fifo_ready is None:
                    return inf
                ch_id, ra_id, de_id, bank_id = self._mc_to_dram_bank(
                    mc_group_id, dmc_id, mc_id)
                bank = self.channels[ch_id].ranks[ra_id]\
                    .devices[de_id].banks[bank_id]
                bank_first, bank_following = bank.check_inst(row_id, write=True)
                sync_point = max(
                    bank_first + bank_following + SimConfig.WL,
                    self.st_dmc_buses[sub_chan_id],
                    fifo_ready,
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point - bank_following - SimConfig.WL
        elif inst[0] == LEVEL.PVPU:
            if inst[1] == OPTYPE.pvpu_config_fifo:
                # No resource constraint. Real work happens in issue_inst.
                self.last_cmd_info[inst_group] = 0
                return 0
            elif inst[1] == OPTYPE.pvpu_delay_acc:
                # Pure bookkeeping; no resource constraint.
                self.last_cmd_info[inst_group] = 0
                return 0
            elif inst[1] == OPTYPE.pvpu_in_write:
                _, _, sram_addr, line_idx, lane_id, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                # FIFO admit slot release time. inf → no slot, stall.
                slot_time = self.pvpu_input_fifo.can_admit(line_idx)
                if slot_time == inf:
                    return inf
                # Inter-stage delay floor (set by previous stage's pvpu_delay_acc).
                slot_time = max(slot_time, self.pvpu_in_floor)
                # Physical sub-port: this lane can't start before its previous
                # write on the same lane finishes. Fold into request_time so the
                # UnifiedMem RR sees the actual fire time.
                request_time = max(slot_time, int(self.pvpu_in_ports[lane_id]))
                # Source = pvpu rd1 (port A) or pvpu rd2 (port B).
                # Lane 0/1 → port A, lane 2/3 → port B.
                level0_source = 4 if lane_id < 2 else 5
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time,
                    level0_source, 0,
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
            elif inst[1] == OPTYPE.pvpu_compute:
                (_, _, in_line, out_line, has_input, has_output, latency,
                 active_in_lanes, _active_out_lanes, _cycle) = inst
                if has_input:
                    in_ready = self.pvpu_input_fifo.earliest_start_time(
                        in_line, active_in_lanes)
                    if in_ready is None:
                        return inf
                else:
                    # "Tail-write" stages (dynamic_quant_scale, topk_eob, ...) skip
                    # the input FIFO; use the inter-stage delay floor instead.
                    in_ready = self.pvpu_in_floor
                sync_point = max(in_ready, self.pvpu_unit)
                # If this compute admits output, also check the output FIFO has
                # slot by sync + latency.
                if has_output:
                    slot_time = self.pvpu_output_fifo.can_admit(out_line)
                    if slot_time == inf:
                        return inf
                    sync_point = max(sync_point, slot_time - latency)
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
            elif inst[1] == OPTYPE.pvpu_out_read:
                _, _, sram_addr, line_idx, lane_id, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                fifo_ready = self.pvpu_output_fifo.earliest_start_time(
                    line_idx, [lane_id])
                if fifo_ready is None:
                    return inf
                # Physical sub-port (out even / odd): serialize same-lane reads.
                request_time = max(fifo_ready, int(self.pvpu_out_ports[lane_id]))
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time,
                    6,    # level0: pvpu wr 1
                    0,
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
        elif inst[0] == LEVEL.RS:
            if inst[1] == OPTYPE.rs_config:
                # No resource constraint. Real work in issue_inst.
                self.last_cmd_info[inst_group] = 0
                return 0
            elif inst[1] == OPTYPE.rs_read:
                _, _, sram_addr, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                # Need a free slot in EVERY active row of the ReshapeFIFO.
                fifo_slot = self.rs_fifo.can_write_all()
                if fifo_slot == inf:
                    return inf
                # Serialize with prior rs_read via the input port countdown.
                request_time = max(fifo_slot, self.rs_in_port_countdown)
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time,
                    7,    # level0: rs rd
                    0,
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
            elif inst[1] == OPTYPE.rs_write:
                _, _, sram_addr, row_id_in_fifo, drain_count, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                # Row must have `drain_count` elements queued AND
                # last_drain + last_drain_count cycles must have elapsed
                # (correction B). inf → stall.
                fifo_ready = self.rs_fifo.can_read(row_id_in_fifo, drain_count)
                if fifo_ready == inf:
                    return inf
                # Serialize with prior rs_write via the output port countdown.
                request_time = max(fifo_ready, self.rs_out_port_countdown)
                sync_point = self.unified_memory.check_state(
                    bank_id, sub_bank_id, row_id, request_time,
                    8,    # level0: rs wr
                    0,
                )
                self.last_cmd_info[inst_group] = sync_point
                return sync_point
        else:
            channel_id = inst[2]
            issue_lat = self.channels[channel_id].check_inst(inst, inst_group)
            return issue_lat
        
    def check_win(self, inst, inst_group):
        # 筛选Opcode，若与HW_system侧资源无关则下发给channel
        if inst[0] == LEVEL.MM:
            if inst[1] == OPTYPE.mm_read:
                _, _, bank_id, sub_bank_id, row_id, read_channel, pingpong_group, cycle = inst
                level1_source = read_channel // 2 # TODO: make it more general
                level0_source = 0 # mm read
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id, level0_source, level1_source
                )
            elif inst[1] == OPTYPE.mm:
                return True
            elif inst[1] == OPTYPE.mm_write:
                _, _, bank_id, sub_bank_id, row_id, write_channel, pingpong_group, cycle = inst
                level0_source = 1 # mm write
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id, level0_source
                )
        elif inst[0] == LEVEL.LD:
            # ld_config / ld_read 不参与 UnifiedMem RR（FIFO/DMC 总线非仲裁资源）
            if inst[1] in (OPTYPE.ld_config, OPTYPE.ld_read):
                return True
            elif inst[1] == OPTYPE.ld_write:
                _, _, sram_addr, line_idx, chans_needed, write_count = inst
                bank_id, sub_bank_id, row_id = sram_addr
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id,
                    2,    # level0: ld
                    0,    # level1: single-source
                )
        elif inst[0] == LEVEL.ST:
            # st_config / st_write 不参与 UnifiedMem RR（FIFO/DRAM-bank 非仲裁资源）
            if inst[1] in (OPTYPE.st_config, OPTYPE.st_write):
                return True
            elif inst[1] == OPTYPE.st_read:
                _, _, sram_addr, line_idx, chan_id, read_count = inst
                bank_id, sub_bank_id, row_id = sram_addr
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id,
                    3,    # level0: st
                    0,    # level1: single-source
                )
        elif inst[0] == LEVEL.PVPU:
            # config_fifo / delay_acc / compute do not touch UnifiedMem RR.
            if inst[1] in (OPTYPE.pvpu_config_fifo,
                           OPTYPE.pvpu_delay_acc,
                           OPTYPE.pvpu_compute):
                return True
            elif inst[1] == OPTYPE.pvpu_in_write:
                _, _, sram_addr, line_idx, lane_id, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                level0_source = 4 if lane_id < 2 else 5  # pvpu rd1 / rd2
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id, level0_source, 0,
                )
            elif inst[1] == OPTYPE.pvpu_out_read:
                _, _, sram_addr, line_idx, lane_id, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id,
                    6,    # level0: pvpu wr 1
                    0,
                )
        elif inst[0] == LEVEL.RS:
            if inst[1] == OPTYPE.rs_config:
                return True
            elif inst[1] == OPTYPE.rs_read:
                _, _, sram_addr, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id,
                    7,    # level0: rs rd
                    0,
                )
            elif inst[1] == OPTYPE.rs_write:
                _, _, sram_addr, _row_id_in_fifo, _drain_count, _cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                return self.unified_memory.check_win(
                    bank_id, sub_bank_id, row_id,
                    8,    # level0: rs wr
                    0,
                )
        else:
            raise Exception("unknown inst type")
        
    def issue_inst(self, inst, inst_group):
        if inst[0] == LEVEL.SYS:
            if inst[1] == OPTYPE.host_read:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                bank_id = inst[5]
                row_id = inst[6]
                col_offset = inst[7]
                col_num = inst[8]
                auto_precharge = inst[9]
                # dram banks involved
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                # find sync point
                sync_point = self.last_cmd_info[inst_group]
                bank_first_read = sync_point - SimConfig.RL
                bank_last_read = bank_first_read + (col_num - 1) * max(SimConfig.tCCDL, SimConfig.burst_apox)
                bus_start = sync_point
                bus_end = bus_start + (col_num - 1) * max(SimConfig.tCCDL, SimConfig.burst_apox) + SimConfig.burst_apox
                for device_id in device_list:
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].banks[bank_id]\
                            .issue_inst(bank_last_read, row_id, col_offset, col_num, auto_precharge, write=False)
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.set_state(bus_end, bus_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].set_state(bus_end, bus_start)
                self.channel_dqs[ch_id].set_state(bus_end, bus_start)
            elif inst[1] == OPTYPE.host_write:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                bank_mask = inst[5]
                row_id = inst[6]
                col_offset = inst[7]
                col_num = inst[8]
                auto_precharge = inst[9]
                # dram banks involved
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                bank_list = [i for i in range(SimConfig.ba*SimConfig.bg) if bank_mask[i]]
                # find sync point
                sync_point = self.last_cmd_info[inst_group]
                bank_first_write = sync_point - SimConfig.WL
                bank_last_write = bank_first_write + (col_num - 1) * max(SimConfig.tCCDL, SimConfig.burst_apox)
                bus_start = sync_point
                bus_end = bus_start + (col_num - 1) * max(SimConfig.tCCDL, SimConfig.burst_apox) + SimConfig.burst_apox
                for device_id in device_list:
                    for bank_id in bank_list:
                        self.channels[ch_id].ranks[ra_id]\
                            .devices[device_id].banks[bank_id]\
                                .issue_inst(bank_last_write, row_id, col_offset, col_num, auto_precharge, write=True)
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.set_state(bus_end, bus_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].set_state(bus_end, bus_start)
                self.channel_dqs[ch_id].set_state(bus_end, bus_start)
            elif inst[1] == OPTYPE.host_write_device_buffer:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                buffer_addr = inst[5]
                col_num = inst[6]
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                # issue
                sync_point = self.last_cmd_info[inst_group]
                bus_start = sync_point
                # bus_end = bus_start + (col_num - 1) * max(SimConfig.tCCDL, SimConfig.burst_apox) + SimConfig.burst_apox
                bus_end = bus_start + (col_num - 1) * SimConfig.burst_apox + SimConfig.burst_apox
                buffer_start = sync_point + SimConfig.burst_apox
                # buffer_end = buffer_start + (col_num - 1) * max(SimConfig.tCCDL, SimConfig.burst_apox) + SimConfig.de_gb_wl
                buffer_end = buffer_start + (col_num - 1) * SimConfig.burst_apox + SimConfig.de_gb_wl                
                # device buffer write
                for device_id in device_list:
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].buffer.set_state(buffer_end, buffer_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.set_state(bus_end, bus_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].set_state(bus_end, bus_start)
                # channel dq
                self.channel_dqs[ch_id].set_state(bus_end, bus_start)
            elif inst[1] == OPTYPE.host_read_device_buffer:
                pass
            elif inst[1] == OPTYPE.host_write_pu_inbuf:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                pu_mask = inst[5]
                col_offset = inst[6]
                col_num = inst[7]
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                pu_list = [i for i in range(len(pu_mask)) if pu_mask[i]]
                # sync_point
                sync_point = self.last_cmd_info[inst_group]
                bus_start = sync_point
                bus_end = bus_start + (col_num - 1) * SimConfig.burst_apox + SimConfig.burst_apox
                pu_start = sync_point + SimConfig.burst_apox
                pu_end = pu_start + (col_num - 1) * SimConfig.burst_apox + SimConfig.de_pu_bf_wl
                for device_id in device_list:
                    for pu_id in pu_list:
                        self.channels[ch_id].ranks[ra_id]\
                            .devices[device_id].pu[pu_id].set_state(pu_end, pu_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.set_state(bus_end, bus_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].set_state(bus_end, bus_start)
                self.channel_dqs[ch_id].set_state(bus_end, bus_start)
            elif inst[1] in [OPTYPE.host_read_mac_reg, OPTYPE.host_write_mac_reg]:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                device_mask = inst[4]
                pu_mask = inst[5]
                device_list = [i for i in range(SimConfig.de) if device_mask[i]]
                pu_list = [i for i in range(len(pu_mask)) if pu_mask[i]]
                # sync_point
                sync_point = self.last_cmd_info[inst_group]
                bus_start = sync_point
                bus_end = bus_start + SimConfig.burst_apox
                pu_start = sync_point
                pu_end = pu_start + SimConfig.burst_apox
                # issue
                for device_id in device_list:
                    for pu_id in pu_list:
                        self.channels[ch_id].ranks[ra_id]\
                            .devices[device_id].pu[pu_id].set_state(pu_end, pu_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .devices[device_id].bus.set_state(bus_end, bus_start)
                    self.channels[ch_id].ranks[ra_id]\
                        .device_buses[device_id].set_state(bus_end, bus_start)
                self.channel_dqs[ch_id].set_state(bus_end, bus_start)
            elif inst[1] in [OPTYPE.host_read_rank_pu_reg, OPTYPE.host_write_rank_pu_reg]:
                # decode
                ch_id = inst[2]
                ra_id = inst[3]
                rank_pu_mask = inst[4]
                # pu_mask = inst[5]
                rank_pu_list = [i for i in range(SimConfig.ra_pu) if rank_pu_mask[i]]
                # pu_list = [i for i in range(len(pu_mask)) if pu_mask[i]]
                # check if the read can fit in 1 host read
                # sync_point
                sync_point = self.last_cmd_info[inst_group]
                bus_start = sync_point
                bus_end = bus_start + SimConfig.burst_apox
                pu_start = sync_point
                pu_end = pu_start + SimConfig.burst_apox
                # issue
                for rank_pu_id in rank_pu_list:
                    self.channels[ch_id].ranks[ra_id]\
                        .pu[rank_pu_id].set_state(pu_end, pu_start)
                self.channel_dqs[ch_id].set_state(bus_end, bus_start)
            else:
                raise Exception("unknown inst type")
        elif inst[0] == LEVEL.MM:
            if inst[1] == OPTYPE.mm_read:
                _, _, bank_id, sub_bank_id, row_id, read_channel, pingpong_group, cycle = inst
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle
                level1_source = read_channel // 2 # TODO: make it more general
                level0_source = 0 # mm read
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point, 
                    level0_source, sync_point, level1_source
                )
                self.mm_read_channel[read_channel] = finish_point
                self.mm_read_buffer[pingpong_group][read_channel] = finish_point

            elif inst[1] == OPTYPE.mm:
                read_pingpong_group = inst[2]
                write_pingpong_group = inst[3]
                cycle = inst[4]
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle
                self.mm_unit = finish_point
                self.mm_read_buffer[read_pingpong_group][:] = finish_point
                self.mm_write_buffer[write_pingpong_group][:] = finish_point

            elif inst[1] == OPTYPE.mm_write:
                _, _, bank_id, sub_bank_id, row_id, write_channel, pingpong_group, cycle = inst
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle
                level0_source = 1 # mm write
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    level0_source, sync_point
                )
                self.mm_write_channel[write_channel] = finish_point
                self.mm_write_buffer[pingpong_group][write_channel] = finish_point
        elif inst[0] == LEVEL.LD:
            if inst[1] == OPTYPE.ld_config:
                # inst[2] is writes_required dict; asserts FIFO is drained.
                self.ld_fifo.config(inst[2])
            elif inst[1] == OPTYPE.ld_read:
                _, _, dram_addr, line_idx, chan_id, col_len = inst
                mc_group_id, dmc_id, mc_id, row_id, col_id = dram_addr
                sync_point = self.last_cmd_info[inst_group]
                # 内部 DRAM bank 时序：用既有 burst_apox / tCCDL
                Δ_int = max(SimConfig.tCCDL, SimConfig.burst_apox)
                bank_last_read = sync_point - SimConfig.RL + (col_len - 1) * Δ_int
                # 外部 DMC bus 占用：用 dmc_burst_apox
                Δ_bus = max(SimConfig.tCCDL, SimConfig.dmc_burst_apox)
                bus_start = sync_point
                bus_end = bus_start + (col_len - 1) * Δ_bus + SimConfig.dmc_burst_apox
                ch_id, ra_id, de_id, bank_id = self._mc_to_dram_bank(
                    mc_group_id, dmc_id, mc_id)
                bank = self.channels[ch_id].ranks[ra_id]\
                    .devices[de_id].banks[bank_id]
                bank.issue_inst(bank_last_read, row_id, col_id, col_len,
                                auto_precharge=False, write=False)
                sub = chan_id & 1
                self.dmc_buses[dmc_id][sub] = bus_end
                self.ld_fifo.admit(line_idx, chan_id, bus_end)
            elif inst[1] == OPTYPE.ld_write:
                _, _, sram_addr, line_idx, chans_needed, write_count = inst
                bank_id, sub_bank_id, row_id = sram_addr
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + SimConfig.dmc_burst_apox * write_count
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    2,            # level0: ld
                    sync_point,
                    0,            # level1: single-source
                )
                self.ld_fifo.write(line_idx, finish_point)
                # Hold the physical per-bank write port until this write finishes.
                self.ld_write_ports[bank_id] = finish_point
        elif inst[0] == LEVEL.ST:
            if inst[1] == OPTYPE.st_config:
                # asserts FIFO is drained from previous ST
                self.st_fifo.config(inst[2])
            elif inst[1] == OPTYPE.st_read:
                _, _, sram_addr, line_idx, chan_id, read_count = inst
                bank_id, sub_bank_id, row_id = sram_addr
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + SimConfig.dmc_burst_apox * read_count
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    3,            # level0: st
                    sync_point,
                    0,            # level1: single-source
                )
                self.st_fifo.admit(line_idx, chan_id, finish_point)
                # Hold the physical per-parity read port until this read finishes.
                self.st_read_ports[bank_id & 1] = finish_point
            elif inst[1] == OPTYPE.st_write:
                _, _, dram_addr, line_idx, sub_chan_id, chans_needed, col_len = inst
                mc_group_id, dmc_id, mc_id, row_id, col_id = dram_addr
                sync_point = self.last_cmd_info[inst_group]
                # 内部 DRAM bank 时序：burst_apox / tCCDL（同 host_write）
                bank_first_write = sync_point - SimConfig.WL
                Δ_int = max(SimConfig.tCCDL, SimConfig.burst_apox)
                bank_last_write = bank_first_write + (col_len - 1) * Δ_int
                # 外部 DMC bus 占用：dmc_burst_apox
                Δ_bus = max(SimConfig.tCCDL, SimConfig.dmc_burst_apox)
                bus_start = sync_point
                bus_end = bus_start + (col_len - 1) * Δ_bus + SimConfig.dmc_burst_apox
                ch_id, ra_id, de_id, bank_id = self._mc_to_dram_bank(
                    mc_group_id, dmc_id, mc_id)
                bank = self.channels[ch_id].ranks[ra_id]\
                    .devices[de_id].banks[bank_id]
                bank.issue_inst(bank_last_write, row_id, col_id, col_len,
                                auto_precharge=False, write=True)
                self.st_dmc_buses[sub_chan_id] = bus_end
                self.st_fifo.write(line_idx, bus_end)
        elif inst[0] == LEVEL.PVPU:
            if inst[1] == OPTYPE.pvpu_config_fifo:
                # Re-init both FIFOs and per-stage state. asserts prior stage
                # has fully drained its declared writes from both FIFOs.
                _, _, in_wr, in_lane_mask, out_wr, out_active = inst
                self.pvpu_input_fifo.config(in_wr)
                if out_wr is not None:
                    self.pvpu_output_fifo.config(out_wr)
                self.pvpu_in_lane_mask = tuple(in_lane_mask)
                self.pvpu_out_active = bool(out_active)
            elif inst[1] == OPTYPE.pvpu_delay_acc:
                # Inter-stage floor: lift input FIFO's earliest admit time so
                # next stage's reads can't start before the previous stage's
                # output is ready (either as the post-pipeline output_appear
                # time for in-place stages, or as the SRAM-resident time for
                # tmp-write stages).
                mode = inst[2]
                if mode == 'noop':
                    self.pvpu_in_floor = 0
                elif mode == 'compute':
                    self.pvpu_in_floor = self.pvpu_last_compute_appear
                elif mode == 'output':
                    self.pvpu_in_floor = self.pvpu_last_out_read_finish
                else:
                    raise ValueError(f'unknown pvpu_delay_acc mode: {mode}')
                # Reset accumulators for the next stage.
                self.pvpu_last_compute_appear  = 0
                self.pvpu_last_out_read_finish = 0
            elif inst[1] == OPTYPE.pvpu_in_write:
                _, _, sram_addr, line_idx, lane_id, cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle   # SRAM-resident, no DRAM
                level0_source = 4 if lane_id < 2 else 5
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    level0_source, sync_point, 0,
                )
                你好=1
                self.pvpu_input_fifo.admit(line_idx, lane_id, finish_point)
                # Hold the physical sub-port until this write finishes.
                self.pvpu_in_ports[lane_id] = finish_point
            elif inst[1] == OPTYPE.pvpu_compute:
                (_, _, in_line, out_line, has_input, has_output, latency,
                 _active_in_lanes, active_out_lanes, _cycle) = inst
                sync_point = self.last_cmd_info[inst_group]
                compute_finish = sync_point + SimConfig.pvpu_compute_ii
                output_appear  = sync_point + latency
                # Consume one credit on the input FIFO line (if consuming).
                if has_input:
                    self.pvpu_input_fifo.write(in_line, compute_finish)
                # Admit only the lanes this row actually produced — for FP16
                # 32B-class output that's 1 lane, for FP32 64B-class output
                # that's 2 lanes. Matches what pvpu_out_read will drain.
                if has_output:
                    for lane in active_out_lanes:
                        self.pvpu_output_fifo.admit(out_line, lane, output_appear)
                self.pvpu_unit = compute_finish
                # Accumulate for next stage's delay_acc(mode='compute').
                if output_appear > self.pvpu_last_compute_appear:
                    self.pvpu_last_compute_appear = output_appear
            elif inst[1] == OPTYPE.pvpu_out_read:
                _, _, sram_addr, line_idx, lane_id, cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle   # SRAM-resident, no DRAM
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    6,            # level0: pvpu wr 1
                    sync_point, 0,
                )
                self.pvpu_output_fifo.write(line_idx, finish_point)
                # Hold the physical sub-port until this read finishes.
                self.pvpu_out_ports[lane_id] = finish_point
                # Accumulate for next stage's delay_acc(mode='output').
                if finish_point > self.pvpu_last_out_read_finish:
                    self.pvpu_last_out_read_finish = finish_point
        elif inst[0] == LEVEL.RS:
            if inst[1] == OPTYPE.rs_config:
                _, _, num_active_rows, drain_count, capacity_per_row = inst
                self.rs_fifo.config(num_active_rows, drain_count, capacity_per_row)
            elif inst[1] == OPTYPE.rs_read:
                _, _, sram_addr, cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    7,    # level0: rs rd
                    sync_point,
                    0,
                )
                # Commit: input port held until finish + admit to all rows.
                self.rs_in_port_countdown = finish_point
                self.rs_fifo.write_all(finish_point)
            elif inst[1] == OPTYPE.rs_write:
                _, _, sram_addr, row_id_in_fifo, drain_count, cycle = inst
                bank_id, sub_bank_id, row_id = sram_addr
                sync_point = self.last_cmd_info[inst_group]
                finish_point = sync_point + cycle
                self.unified_memory.set_state(
                    bank_id, sub_bank_id, row_id, finish_point,
                    8,    # level0: rs wr
                    sync_point,
                    0,
                )
                # Commit: output port held until finish + drain row.
                self.rs_out_port_countdown = finish_point
                self.rs_fifo.read(row_id_in_fifo, finish_point, drain_count)
        else:
            channel_id = inst[2]
            self.channels[channel_id].issue_inst(inst, inst_group)
    def get_latency(self):
        return max(
            self.unified_memory.get_latency(),
            np.max(self.mm_read_channel[:]),
            np.max(self.mm_write_channel[:]),
            np.max(self.mm_read_buffer[:]),
            np.max(self.mm_write_buffer[:]),
            self.mm_unit,
            int(np.max(self.dmc_buses)),
            int(np.max(self.st_dmc_buses)),
            int(np.max(self.ld_write_ports)),
            int(np.max(self.st_read_ports)),
            self.pvpu_unit,
            int(np.max(self.pvpu_in_ports)),
            int(np.max(self.pvpu_out_ports)),
            self.rs_in_port_countdown,
            self.rs_out_port_countdown,
        )
