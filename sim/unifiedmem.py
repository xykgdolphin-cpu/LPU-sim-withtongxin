from tools.share import IndependentResource
import math

class subBank(IndependentResource):
    def __init__(self, bank_id, sub_bank_id, row_num):
        super().__init__({
            "bank_id": bank_id,
            "sub_bank_id": sub_bank_id,
            "row_num": row_num
        })
        self.bank_id = bank_id
        self.sub_bank_id = sub_bank_id
        self.row_num = row_num
        # 最基本的假设，同一时间每个细分的 source 只可能存在一个请求，因此可以用 source 来标识请求
        # level 0 rr: 9 source
        #   [0] mm rd
        # + [1] mm wr
        # + [2] ld
        # + [3] st
        # + [4] pvpu rd 1
        # + [5] pvpu rd 2
        # + [6] pvpu wr 1
        # + [7] rs rd
        # + [8] rs wr
        self.all_rr_ptr = -1
        self.all_request_bitmap = 0
        # level 1 rr
        #   mm read: 4 source
        self.mm_read_rr_ptr = -1
        self.mm_read_request_bitmap = 0
        #   ld: 4 source
        self.ld_rr_ptr = -1
        self.ld_request_bitmap = 0
        # 
        self.rr_time = math.inf # 仲裁发生的时间
        self.__winner_cache__ = None # 缓存获胜的 source
    
    def rr_grant(self, req_mask, rr_ptr, taken_mask = 0):
        # 屏蔽 rr_ptr 之前的位width
        # 有效请求屏蔽 req_mask
        effective_request_mask = req_mask & ~taken_mask
        upper = effective_request_mask >> (rr_ptr + 1)
        if upper:
            offset = (upper & -upper).bit_length() - 1
            return rr_ptr + 1 + offset
        # wrap around
        lower_mask = effective_request_mask & ((1 << (rr_ptr + 1)) - 1)
        if lower_mask:
            offset = (lower_mask & -lower_mask).bit_length() - 1
            return offset
        return None  # 无请求

    def __compute_winner__(self):
        level0_winner = self.rr_grant(self.all_request_bitmap, self.all_rr_ptr)
        if level0_winner == 0:
            level1_winner = self.rr_grant(self.mm_read_request_bitmap, self.mm_read_rr_ptr)
        elif level0_winner == 2:
            level1_winner = self.rr_grant(self.ld_request_bitmap, self.ld_rr_ptr)
        else: level1_winner = 0
        self.__winner_cache__ = (level0_winner, level1_winner)


    def add_rr_request(self, level0_source, level1_source=0):
        self.all_request_bitmap |= 1 << level0_source
        if level0_source == 0: # mm read
            self.mm_read_request_bitmap |= 1 << level1_source
        elif level0_source == 2: # ld
            self.ld_request_bitmap |= 1 << level1_source
    
    def reset_rr_request(self, level0_source, level1_source=0):
        self.all_request_bitmap = 1 << level0_source
        if level0_source == 0: # mm read
            self.mm_read_request_bitmap = 1 << level1_source
        else:
            self.mm_read_request_bitmap = 0
        if level0_source == 2: # ld
            self.ld_request_bitmap = 1 << level1_source
        else:
            self.ld_request_bitmap = 0

    # step 1
    def check_state(self, request_time, level0_source, level1_source=0):
        # if level0_source == 1:
        #     print(f"mm write request_time: {request_time}, level0_source: {level0_source}, level1_source: {level1_source}")
        free_time = self.countdown
        if request_time < self.rr_time: # 可能产生 rr 的更新
            if self.rr_time > free_time: # 确实会产生更新
                self.reset_rr_request(level0_source, level1_source)
                self.rr_time = max(request_time, free_time)
            else: # free time 更早的请求也必须等到 free time
                self.add_rr_request(level0_source, level1_source)
        elif request_time == self.rr_time:
            self.add_rr_request(level0_source, level1_source)
        # 最后一种情况下，这个请求没法参与 rr 过程，因此不处理
        return max(request_time, free_time)

    # step 2
    def check_win(self, level0_source, level1_source=0):
        if self.__winner_cache__ is None:
            self.__compute_winner__()
        return self.__winner_cache__ == (level0_source, level1_source)

    # step 3
    def set_state(self, countdown, level0_source, delay=0, level1_source=0):
        # print(self.all_request_bitmap, self.all_rr_ptr)
        # print(f"set_state: countdown: {countdown}, level0_source: {level0_source}, level1_source: {level1_source}")
        # reset winner cache
        self.__winner_cache__ = None
        # update ptr
        self.all_rr_ptr = level0_source
        if level0_source == 0:
            self.mm_read_rr_ptr = level1_source
        elif level0_source == 2:
            self.ld_rr_ptr = level1_source
        # reset request bitmap
        self.all_request_bitmap = 0
        self.mm_read_request_bitmap = 0
        self.ld_request_bitmap = 0
        # reset rr time
        self.rr_time = math.inf
        self.countdown = countdown

class UnifiedMemory:
    def __init__(self, bank_num, sub_bank_num, row_num):
        self.sram = []
        self.sub_bank_num = sub_bank_num
        self.bank_num = bank_num
        self.row_num = row_num
        for bank_id in range(bank_num):
            for sub_bank_id in range(sub_bank_num):
                self.sram.append(subBank(bank_id, sub_bank_id, row_num))
    def check_state(self, bank_id, sub_bank_id, row_id, request_time, level0_source, level1_source=0):
        assert row_id < self.row_num, "row_id: %d, row_num: %d" % (row_id, self.row_num)
        assert bank_id < self.bank_num, "bank_id: %d, bank_num: %d" % (bank_id, self.bank_num)
        assert sub_bank_id < self.sub_bank_num, "sub_bank_id: %d, sub_bank_num: %d" % (sub_bank_id, self.sub_bank_num)
        index = bank_id * self.sub_bank_num + sub_bank_id
        return self.sram[index].check_state(request_time, level0_source, level1_source)
    def check_win(self, bank_id, sub_bank_id, row_id, level0_source, level1_source=0):
        assert row_id < self.row_num, "row_id: %d, row_num: %d" % (row_id, self.row_num)
        assert bank_id < self.bank_num, "bank_id: %d, bank_num: %d" % (bank_id, self.bank_num)
        assert sub_bank_id < self.sub_bank_num, "sub_bank_id: %d, sub_bank_num: %d" % (sub_bank_id, self.sub_bank_num)
        index = bank_id * self.sub_bank_num + sub_bank_id
        return self.sram[index].check_win(level0_source, level1_source)
    def set_state(self, bank_id, sub_bank_id, row_id, countdown, level0_source, delay=0, level1_source=0):
        assert row_id < self.row_num, "row_id: %d, row_num: %d" % (row_id, self.row_num)
        assert bank_id < self.bank_num, "bank_id: %d, bank_num: %d" % (bank_id, self.bank_num)
        assert sub_bank_id < self.sub_bank_num, "sub_bank_id: %d, sub_bank_num: %d" % (sub_bank_id, self.sub_bank_num)
        index = bank_id * self.sub_bank_num + sub_bank_id
        self.sram[index].set_state(countdown, level0_source, delay, level1_source)
    def get_latency(self):
        return max(
            [x.countdown for x in self.sram]
        )