from sim import sim
from tools import *

"""
test sim code
"""

# # test commands
# test_command_0 = [
# #   0. MAC, Global buffer + DRAM, op1.bank = op2.bank, op2 row > 0
# #    op-level   op-type         ch_id,  ra_id,  de_id,  pu:(num, mask),                 op1:(bank, row_id, col_offset), op2:,       col_num,auto_precharge
#     (LEVEL.DE,  OPTYPE.pu,      0,      0,      0,     (8, [True for _ in range(8)]),   (0, 0, 0),                      (1, 0, 0),  64,     False),
#     (LEVEL.DE,  OPTYPE.pu,      0,      0,      0,     (16, [True for _ in range(16)]), (0, 1, 0),                      (0, 1, 0),  64,     True), # NOTE: op2 row > 0 -> global buffer
# #   1. PU reg <-> local buffer
# #    op-level   op-type         ch_id,  ra_id,  de_id,  pu:(num, mask),                 buffer_addr
#     (LEVEL.DE,  OPTYPE.reg2buf, 0,      0,      0,     (16, [True for _ in range(16)]), 0),
#     (LEVEL.DE,  OPTYPE.buf2reg, 0,      0,      0,     (16, [True for _ in range(16)]), 1),
# #   2. local buffer (output) <-> bank
# #    op-level   op-type         ch_id,  ra_id,  de_id,  pu:(num, mask),                 op:(bank, row_id, col_offset), (is_input, buf_addr, col_len), auto_precharge
#     (LEVEL.DE,  OPTYPE.buf2bk,  0,      0,      0,     (8, [True for _ in range(8)]),   (0, 1, 0),                     (False, 0, 0),                 False         ),
#     (LEVEL.DE,  OPTYPE.bk2buf,  0,      0,      0,     (16, [True for _ in range(16)]), (0, 1, 32),                    (False, 0, 0),                 True          ),
# #   3. bank -> local buffer (input), require is_input = True
# #   op-level   op-type         ch_id,  ra_id,  de_id,  pu:(num, mask),                  op:(bank, row_id, col_offset), (is_input, buf_addr, col_len), auto_precharge
#     (LEVEL.DE,  OPTYPE.bk2buf,  0,      0,      0,     (16, [True for _ in range(16)]), (0, 1, 0),                     (True, 0, 64),                 False         ),
# #   4. MAC, Local buffer + DRAM, op1.bank = op2.bank
# #    op-level   op-type         ch_id,  ra_id,  de_id,  pu:(num, mask),                 op1:(bank, row_id, col_offset), op2:,       col_num,    auto_precharge
#     (LEVEL.DE,  OPTYPE.pu,      0,      0,      0,     (16, [True for _ in range(16)]), (0, 1, 0),                      (0, 0, 0),  64,         True), # NOTE: op2 row == 0 -> local input buffer
# #   5. bank <-> global buffer
# #    op-level   op-type         ch_id,  ra_id,  de_id,  bank_id / bank mask,        op:(row_id, col_offset),    gb_col_offset   col_num, auto_precharge
#     (LEVEL.DE,  OPTYPE.bk2gb,   0,      0,      0,      0,                          (1, 0),                     0,              32,      True),
#     (LEVEL.DE,  OPTYPE.gb2bk,   0,      0,      0,     [True for _ in range(16)],   (2, 0),                     0,              32,      True),

# ]

# # test rank level instruction
# test_command_2 = [
# #   some RA-level pu command, what about PIM, but PIM need to keep all the data in SRAM
# #   op-level    op-type         ch_id,  ra_id,  pu:(num, mask),                 op1:(device, bank, row_id, col_offset), op2:,           col_num,    auto_precharge
#     (LEVEL.RA,  OPTYPE.pu,      0,      0,      (4, [True for _ in range(4)]),  (0, 0, 0, 0),                           (1, 0, 0, 0),   15,         False),
#     (LEVEL.RA,  OPTYPE.pu,      0,      0,      (4, [True for _ in range(4)]),  (0, 0, 0, 0),                           (1, 0, 0, 0),   15,         True),
# ]

# # test Host Read / Write Command
# test_command_3 = [
# #   1. Host read bank
# #   op-level    op-type                 ch_id,      ra_id,      device_mask
#     (LEVEL.SYS, OPTYPE.host_read,       0,          0,          [True for _ in range(8)],
# #   bank_id,                            row_id,     col_offset, col_num,    auto_precharge
#     1,                                  0,          0,          64,         False),

# #   2. Host write bank
# #   op-level    op-type                 ch_id,      ra_id,      device_mask
#     (LEVEL.SYS, OPTYPE.host_write,      0,          0,          [True for _ in range(8)],
# #   bank_mask,                          row_id,     col_offset, col_num,    auto_precharge
#     [True for _ in range(16)],          0,          0,          64,         True),

# #   3. host write device buffer
# #   op-level    op-type                 ch_id,      ra_id,      device_mask
#     (LEVEL.SYS, OPTYPE.host_write_device_buffer, 0, 0,          [True for _ in range(8)],
# #   buffer_addr,col_num
#     0,          64    ),

# # #   4. host read device buffer
# # #   op-level   op-type                 ch_id,      ra_id,      device_mask
# #     (LEVEL.SYS, OPTYPE.host_read_device_buffer, 0, 0,          [True for _ in range(8)],
# # #   buffer_addr,col_num
# #     0,          64    ),

# #  5. host write pu in buffer, allow broadcast
# #   op-level   op-type                 ch_id,      ra_id,      device_mask
#     (LEVEL.SYS, OPTYPE.host_write_pu_inbuf, 0, 0,          [True for _ in range(8)],
# #   pu_mask,                     col_offset, col_num
#     [True for _ in range(16)],   0,          64),

# #  6. host read pu reg
# #   op-level   op-type                 ch_id,      ra_id,      device_mask
#     (LEVEL.SYS, OPTYPE.host_read_mac_reg,   0,     0,          [True for _ in range(8)],
# #   pu_mask,                      
#     [True for _ in range(16)]),

# #  7. host write pu reg
# #   op-level   op-type                 ch_id,      ra_id,      device_mask
#     (LEVEL.SYS, OPTYPE.host_write_mac_reg, 0,      0,          [True for _ in range(8)],
# #   (pu_num, pu_mask)
#     [True for _ in range(16)]),

# #8. op-level   op-type          ch_id,  ra_id,  rank_pu_mask,                
#     (LEVEL.SYS, OPTYPE.host_read_rank_pu_reg, 0, 0, [True for _ in range(4)]),
# #9. op-level   op-type          ch_id,  ra_id,  rank_pu_mask,
#     (LEVEL.SYS, OPTYPE.host_write_rank_pu_reg, 0, 0, [True for _ in range(4)]),
# ]

# SimConfig.read_from_yaml('./config/testsim.yaml')

# lat = sim([ # dependency: 0 <- 1 <- 2
#     (0, [], test_command_2),
#     (1, [], test_command_3),
#     (2, [], test_command_0),
# ], silent=False)

# test_command_sequential = [
#     # op-level  op-type         bank_id,    sub_bank_id,    row_id, read_channel,   pingpong_group, cycle
#     (LEVEL.MM,  OPTYPE.mm_read, 0,          0,              0,      0,              0,              10   ),
#     # op-level  op-type         read_pingpong_group, write_pingpong_group, cycle
#     (LEVEL.MM,  OPTYPE.mm,      0,                   0,                    10   ),
#     # op-level  op-type         bank_id,    sub_bank_id,    row_id, write_channel,  pingpong_group, cycle
#     (LEVEL.MM,  OPTYPE.mm_write, 0,          0,              0,      0,              0,              10   ),
# ]

# test MM Command
read_channel_num = 8
write_channel_num = 1
group_id_base = 0
compute_cycle = 64

# create addr list example
read_addr_list = [] # channnel, pingpong-turn
write_addr_list = [] # channnel, pingpong-turn
example_tile_num = 15
bank_per_read_channel = 2
# create read addr list
for channel in range(read_channel_num):
    read_addr_list.append([])
    for tile_id in range(example_tile_num):
        read_addr_list[channel].append([])
        # addr format: bank_id, sub_bank_id, row_id, cycle
        for bank_id in [0, 2, 4, 6] * 16:
            real_bank_id = bank_id + channel % bank_per_read_channel
            read_addr_list[channel][tile_id].append((real_bank_id, 2, 0, 1))
        if channel in [6,7]:
            for bank_id in [0, 2, 4, 6]:
                real_bank_id = bank_id + channel % bank_per_read_channel
                read_addr_list[channel][tile_id].append((real_bank_id, 0, 0, 1))
# create write addr list
for channel in range(write_channel_num):
    write_addr_list.append([])
    for tile_id in range(example_tile_num):
        write_addr_list[channel].append([])
        if tile_id % 2 == 0:
            for bank_id in [0, 2, 4, 6] * 16:
                write_addr_list[channel][tile_id].append((bank_id, 2, 0, 1))

# define cmd list id
read_group_id = [group_id_base + i for i in range(read_channel_num)]
write_group_id = [group_id_base + len(read_group_id) + i for i in range(write_channel_num)]
mm_group_id = group_id_base + len(read_group_id) + len(write_group_id)
new_group_id_base = mm_group_id + 1

# for barrier maintainance
read_cmd_count = {i: -1 for i in read_group_id}
write_cmd_count = {i: -1 for i in write_group_id}
mm_cmd_count = {mm_group_id: -1}

# define cmd list
read_cmd_list = [[] for _ in range(read_channel_num)]
write_cmd_list = [[] for _ in range(write_channel_num)]
mm_cmd_list = []

# create cmd list
ping_pong_cycle = 3
read_ping_pong = ping_pong_cycle - 1
write_ping_pong = 0

# maintain backward barrier
last_mm_2_read_barrier = {i: None for i in range(ping_pong_cycle)}
last_write_2_mm_barrier = {i: None for i in range(ping_pong_cycle)}

for tile_id in range(example_tile_num):
    # if tile_id == 0:
    #     read_ping_pong = 0
    #     write_ping_pong = 0
    # else:
    if sum(
        [len(read_addr_list[read_channel][tile_id]) 
        for read_channel in range(read_channel_num)]
    ) > 0:
        read_ping_pong = (read_ping_pong + 1) % ping_pong_cycle
        
    # step 1: read
    if last_mm_2_read_barrier[read_ping_pong] != None:
        barrier = (LEVEL.BARRIER, last_mm_2_read_barrier[read_ping_pong])
        for read_channel in range(read_channel_num):
            read_cmd_list[read_channel].append(barrier)
    for read_channel in range(read_channel_num):
        for read_addr in read_addr_list[read_channel][tile_id]:
            # addr format: bank_id, sub_bank_id, row_id, cycle
            read_cmd_list[read_channel].append(
                (LEVEL.MM, 
                OPTYPE.mm_read, 
                read_addr[0], 
                read_addr[1], 
                read_addr[2], 
                read_channel,
                read_ping_pong,
                read_addr[3], )
            )
        read_cmd_count[read_group_id[read_channel]] += len(read_addr_list[read_channel][tile_id])
    # step 2: mm
    # print(read_cmd_count)
    # print(last_write_2_mm_barrier[write_ping_pong])
    if last_write_2_mm_barrier[write_ping_pong] != None and sum(
        [len(write_addr_list[write_channel][tile_id]) 
        for write_channel in range(write_channel_num)]
    ) > 0:
        barrier = (LEVEL.BARRIER, 
        {**read_cmd_count.copy(), **last_write_2_mm_barrier[write_ping_pong].copy()})
        # print("expand", {**read_cmd_count.copy(), **last_write_2_mm_barrier[write_ping_pong]})
        # 这里的可优化空间是 write 不一定每次都有，因此有些依赖是没有必要的
    else:
        barrier = (LEVEL.BARRIER, read_cmd_count.copy())
    mm_cmd_list.append(barrier)
    mm_cmd_list.append(
        (LEVEL.MM, 
        OPTYPE.mm, 
        read_ping_pong, 
        write_ping_pong, 
        compute_cycle)
    )
    mm_cmd_count[mm_group_id] += 1
    last_mm_2_read_barrier[read_ping_pong] = mm_cmd_count.copy()
    # step 3: write
    for write_channel in range(write_channel_num):
        if len(write_addr_list[write_channel][tile_id]) > 0:
            barrier = (LEVEL.BARRIER, mm_cmd_count.copy())
            write_cmd_list[write_channel].append(barrier)
            for write_addr in write_addr_list[write_channel][tile_id]:
                write_cmd_list[write_channel].append(
                    (LEVEL.MM, 
                    OPTYPE.mm_write, 
                    write_addr[0], 
                    write_addr[1], 
                    write_addr[2], 
                    write_channel, write_ping_pong, write_addr[3]
                    )
                )
            write_cmd_count[write_group_id[write_channel]] += len(write_addr_list[write_channel][tile_id])
    if sum(
        [len(write_addr_list[write_channel][tile_id]) 
        for write_channel in range(write_channel_num)]
    ) > 0:
        last_write_2_mm_barrier[write_ping_pong] = write_cmd_count.copy()
        write_ping_pong = (write_ping_pong + 1) % ping_pong_cycle



# write / read 分别计数 pingpong-turn
# 目前的 example，一个 turn 里面读 64 周期的 B，其中两个通道额外读

# add read command
# for read_channel in range(read_channel_num):
#     for odd_even in range(bank_per_read_channel):
#         for repeat_times in range(16):
#             pingpong_group = (repeat_times // 4) % 3
#             for bank in [0, 2, 4, 6]:
#                 bank_id = bank + odd_even
#                 test_commands[read_channel * bank_per_read_channel + odd_even].append(
#                     (LEVEL.MM,  OPTYPE.mm_read, bank_id, 2, 0, read_channel * bank_per_read_channel + odd_even, pingpong_group, 1)
#                 )

SimConfig.read_from_yaml('./config/testsim.yaml')

print(read_cmd_list)
print(mm_cmd_list)
print(write_cmd_list)


lat = sim(
    [(read_group_id[read_channel], [], read_cmd_list[read_channel]) for read_channel in range(read_channel_num)] + 
    [(write_group_id[write_channel], [], write_cmd_list[write_channel]) for write_channel in range(write_channel_num)] +
    [(mm_group_id, [], mm_cmd_list)],
    silent=False)

print(f"latency: {lat}")