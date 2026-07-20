from hw_info import HW_Info
DEBUG = True

import math

from utils.time import LPUV2_RV64_TIME_RECORD, TIME_SLICE, safe_assign, NS_PER_MS

class LPUV2_MM:
    def __init__(
        self,
        hw_info: HW_Info,
    ):
        # 记录时间
        self.current_time = 0
        self.time_slices = []

        # 通过lpu一个cycle能够拿到的数据量推算算力，因为算力和单次获取的数据量一定是挂钩的
        ## 一个地址存储的元素数量，CONV默认输入是int8或者uint8，所以这里可以直接除8
        self.int_parallel_m = hw_info.get_mm_int_parallel_m()
        self.int_parallel_k = hw_info.get_mm_int_parallel_k()
        self.int_parallel_n = hw_info.get_mm_int_parallel_n()

        # 时钟单位是MHZ
        self.clk_freq_mhz = hw_info.get_mm_clk_freq()
        
        # 计算典型w8a8算力，再多乘2用作乘法加运算
        # 因为时钟单位是Mhz，所以这个值单位是是Mop/s = Kop / ms

        """
        # 算力单位改成Kop/ns, ms太大了, 所以后面再除以10的六次方
        """
        
        # self.computility = self.clk_freq_mhz * self.int_parallel_m * self.int_parallel_k * self.int_parallel_n * 2
        self.computility = (self.clk_freq_mhz * self.int_parallel_m * self.int_parallel_k * self.int_parallel_n * 2) / NS_PER_MS

        """
        # CONV time计算相关参数
        """
        # stride
        self.stride_h = None
        self.stride_w = None

        # kernel的shape
        self.kernel_h = None
        self.kernel_w = None

        # img的shape
        self.left_border = None
        self.right_border = None
        self.top_border = None
        self.bottom_border = None

        self.ic = None # input channels
        self.oc = None # output channels

        """
        # MM time计算相关参数
        """
        # w8a16的情况，算力下降一半，fp16的情况算力下降4倍
        self.input_act_type = None
        self.input_weight_type = None

        # MMshape
        self.M = None
        self.N = None
        self.K = None
        self.Batch = None

    """
    # MM-CONV的3条config，和run指令
    """
    def ConfigCONVBasic(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        if DEBUG:
            print("Inst ", inst['name'])
        
        # 暂时不考虑dilation参数的影响
        self.stridel_h = inst['param']['stride_h'] + 1
        self.stridel_w = inst['param']['stride_w'] + 1

        self.kernel_h = inst['param']['kernel_h'] + 1
        self.kernel_w = inst['param']['kernel_w'] + 1

        self.left_border   = inst['param']['left_border']   + 1
        self.right_border  = inst['param']['right_border']  + 1
        self.top_border    = inst['param']['top_border']    + 1
        self.bottom_border = inst['param']['bottom_border'] + 1

        self.ic = inst['param']['ic'] + 1
        self.oc = inst['param']['oc'] + 1

    def ConfigCONVPost(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        if DEBUG:
            print("Inst ", inst['name'])
        return self.current_time

    def ConfigCONVUnalign(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        if DEBUG:
            print("Inst ", inst['name'])
        return self.current_time

    def RunCONV(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        if DEBUG:
            print("Inst ", inst['name'])
        
        
        # 检查参数有没有被配置
        assert self.kernel_h is not None
        assert self.kernel_w is not None

        assert self.left_border   is not None
        assert self.right_border  is not None
        assert self.top_border    is not None
        assert self.bottom_border is not None

        assert self.ic is not None
        assert self.oc is not None

        # 计算总计算量, 公式是 OPs=输出尺寸×卷积核参数量×2(乘加各算一次)
        input_img_width  = self.right_border - self.left_border
        input_img_height = self.top_border - self.bottom_border
        assert input_img_width > 0
        assert input_img_height > 0

        divisor = self.stride_h * self.stride_w
        one_kernel_computation = self.kernel_h * self.kernel_w * self.ic * 2
        all_computation = (one_kernel_computation * input_img_width * input_img_height * self.oc) 
        all_computation = math.ceil(all_computation / divisor)

        # 将单位换算成K，因为算力的单位是Kop/ms
        all_computation_K = all_computation / 1000

        # 总计算量除以算力
        # 算力单位改成Kop/ns
        # time_ms = all_computation_K / self.computility
        time_ns = all_computation_K / self.computility

        """
        # 记录时间
        """
        # 获取当前ST id
        RunMM_Num = inst['param']['RunMM_Num']

        # 添加time slice
        # self.time_slices.append(TIME_SLICE(self.current_time, self.current_time + time_ms))
        time_slice = TIME_SLICE(self.current_time, self.current_time + time_ns)
        safe_assign(self.time_slices, RunMM_Num, time_slice)
        time_record.time_list.append(time_slice)

        # 更新current_time
        self.current_time = self.current_time + time_ns

        return self.current_time


    """
    # MM-MM的5条config和run指令
    """
    def ConfigMMBasic(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        self.input_act_type = inst['param']['input_act_type']
        self.input_weight_type = inst['param']['input_weight_type']
        return self.current_time

    def ConfigMMShape(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        self.M = inst['param']['M'] + 1
        self.K = inst['param']['K'] + 1
        self.N = inst['param']['N'] + 1
        self.Batch = inst['param']['Batch'] + 1
        return self.current_time

    def ConfigMMAddr(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        return self.current_time

    def ConfigMMStride(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        return self.current_time
    
        
    def RunMM(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
        # 检查参数有没有被配置
        assert self.input_act_type is not None
        assert self.input_weight_type is not None

        assert self.M  is not None
        assert self.K  is not None
        assert self.N  is not None
        assert self.Batch is not None
        
        computility = self.computility

        parall_2_64_8_input_dtype = [
    (1, 0),
    (2, 6),
]

if (self.input_act_dtype, self.winput_weight_dtype) in parall_2_64_8_input_dtype:


class MM_config:
    def __init__(self, input_act_dtype, input_weight_dtype):
        self.pM, self.pK, self.pN, self.tile_M, self.tile_K, self.tile_N = self.get_MM_config(input_act_dtype, input_weight_dtype)

    def get_MM_config(self, act_dtype, wgt_dtype):
        # w4a8  
        if (act_dtype == 1) and (wgt_dtype == 0) or (act_dtype == 2) and (wgt_dtype == 6):
            pM, pK, pN = 2, 64, 8
            if M == 0:
                tile_M, tile_K, tile_N = 1, 512, 64
            else:
                tile_M, tile_K, tile_N = 16, 512, 64
        # w8a8
        elif (act_dtype == 1) and (wgt_dtype == 1) or (act_dtype == 4) and (wgt_dtype == 1) or (act_dtype == 2) and (wgt_dtype == 2):
            pM, pK, pN = 2, 64, 8
            if M == 0:
                tile_M, tile_K, tile_N = 1, 256, 64
            else:
                tile_M, tile_K, tile_N = 16, 256, 64
        # w4a16  
        elif (act_dtype == 5) and (wgt_dtype == 0):
            pM, pK, pN = 2, 32, 8
            if M == 0:
                tile_M, tile_K, tile_N = 1, 256, 64
            else:
                tile_M, tile_K, tile_N = 8, 256, 64
        # fp16
        elif (act_dtype == 3) and (wgt_dtype == 3):
            pM, pK, pN = 2, 32, 4
            if M == 0:
                tile_M, tile_K, tile_N = 1, 256, 32
            else:
                tile_M, tile_K, tile_N = 16, 128, 32
        else:
            raise ValueError(f"Unsupported dtype combination: act={act_dtype}, wgt={wgt_dtype}")
        
        return (pM, pK, pN),(tile_M, tile_K, tile_N)
    
    def calc_MM_cycles(self, M, N, K):
        # tile 数
        num_tile_M = math.ceil(M / self.tile_M)
        num_tile_K = math.ceil(K / self.tile_K)
        num_tile_N = math.ceil(N / self.tile_N)
        total_tile_cycles = num_tile_M * num_tile_K * num_tile_N
    
        # 每个 tile 内 cycle
        cycle_per_tile = (
            math.ceil(self.tile_M / self.pM) *
            math.ceil(self.tile_K / self.pK) *
            math.ceil(self.tile_N / self.pN)
        )

        total_cycles = total_tile_cycles * cycle_per_tile
        return total_cycles, total_tile_cycles, cycle_per_tile
    



# def simulate_tile(M_tile, K_tile, N_tile, act_dtype, wgt_dtype, out_dtype="int8"):
# mm_config = MM_config(input_act_dtype, input_weight_dtype)
# pM, pK, pN = mm_config.pM, mm_config.pK, mm_config.pN
# # 硬件带宽 (bit/cycle) 
# BW_B = 2048   # B 矩阵带宽
# BW_A = 512    # A 矩阵带宽
# BW_META = 1024
# BW_C_fp16 = 8 * 16
# BW_C_int8 = 8 * 8
# if act_dtype in (1, 2, 4):   # int8 系列
#         bits_A = 8
#     elif act_dtype == 5:         # int16
#         bits_A = 16
#     elif act_dtype == 3:         # fp16
#         bits_A = 16
#     else:
#         bits_A = 8

#     if wgt_dtype == 0:           # uint4
#         bits_B = 4
#     elif wgt_dtype in (1, 2, 6): # int8 系列
#         bits_B = 8
#     elif wgt_dtype == 3:         # fp16
#         bits_B = 16
#     else:
#         bits_B = 8

#     bits_C = 16 if out_dtype == "fp16" else 8



 

        # 计算总计算量, 公式是 OPs=输出尺寸×卷积核参数量×2(乘加各算一次)
        all_computation = self.M * self.K * self.N * self.Batch * 2

        # 将单位换算成K，因为算力的单位是Kop/ms
        all_computation_K = all_computation / 1000

        # 总计算量除以算力
        # 算力单位改成Kop/ns
        # time_ms = all_computation_K / self.computility
        time_ns = all_computation_K / self.computility

        
        """
        # 记录时间
        """
        # 获取当前ST id
        RunMM_Num = inst['param']['RunMM_Num']

        # 添加time slice
        # self.time_slices.append(TIME_SLICE(self.current_time, self.current_time + time_ms))
        time_slice = TIME_SLICE(self.current_time, self.current_time + time_ns, 2)
        safe_assign(self.time_slices, RunMM_Num, time_slice)
        time_record.time_list.append(time_slice)

        # 更新current_time
        self.current_time = self.current_time + time_ns

        return self.current_time


    # def RunMM(self, inst: dict, time_record: LPUV2_RV64_TIME_RECORD):
    #     # 检查参数有没有被配置
    #     assert self.input_act_type is not None
    #     assert self.input_weight_type is not None

    #     assert self.M  is not None
    #     assert self.K  is not None
    #     assert self.N  is not None
    #     assert self.Batch is not None

    #     computility = self.computility

    #     # 检查是否有特殊的量化组合
    #     # 0：uint4； 1：int8； 2：fp8； 3：fp16； 4：uint8； 5：int16； 6：fp4； 
    #     # w4a16
    #     if (self.input_act_type == 5) and (self.input_weight_type == 0):
    #         computility = computility / 2

    #     # fp16
    #     elif (self.input_act_type == 5) and (self.input_weight_type == 0):
    #         computility = computility / 4

    #     else:
    #         pass

    #     # 计算总计算量, 公式是 OPs=输出尺寸×卷积核参数量×2(乘加各算一次)
    #     all_computation = self.M * self.K * self.N * self.Batch * 2

    #     # 将单位换算成K，因为算力的单位是Kop/ms
    #     all_computation_K = all_computation / 1000

    #     # 总计算量除以算力
    #     # 算力单位改成Kop/ns
    #     # time_ms = all_computation_K / self.computility
    #     time_ns = all_computation_K / self.computility

        
    #     """
    #     # 记录时间
    #     """
    #     # 获取当前ST id
    #     RunMM_Num = inst['param']['RunMM_Num']

    #     # 添加time slice
    #     # self.time_slices.append(TIME_SLICE(self.current_time, self.current_time + time_ms))
    #     time_slice = TIME_SLICE(self.current_time, self.current_time + time_ns, 2)
    #     safe_assign(self.time_slices, RunMM_Num, time_slice)
    #     time_record.time_list.append(time_slice)

    #     # 更新current_time
    #     self.current_time = self.current_time + time_ns

    #     return self.current_time