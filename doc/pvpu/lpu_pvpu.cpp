#include <cstdint>
#include <cstring>
#include <numeric>
#include <algorithm>
#include <sys/stat.h>
#include <filesystem>
#include "glog/logging.h"
#include "lpu_common_def.h"
#include "lpu_inst_def.h"
#include "lpu_time.h"
#include "lpu_inst_utils.h"
#include "lpu_pvpu.h"
#include "lpu_float32.h"
#include "lpu_float16.h"
#include "lpu_bfloat16.h"
#include "dwpl_float16.h"
#include "lpu_float_acc.h"
#include "dummy_meta_buffer.h"
#include "dummy_dram.h"
#include "lpu_numeric_ops.h"
#include "pvpu_float32.h"
#include "pvpu_topk.h"

LPUPVPU::LPUPVPU(sc_module_name name) : LPUBaseModule(name) {
    SC_THREAD(inst_recv);
    sensitive << clk_.pos();

    // SC_THREAD(run_start);
    // sensitive << run_start_trigger_;

    SC_THREAD(write_unimem);

    SC_THREAD(read_a);
    sensitive << read_a_trigger_;

    SC_THREAD(read_b);
    sensitive << read_b_trigger_;

    SC_THREAD(read_tmp);
    sensitive << read_tmp_trigger_;

    unary_op_list_ = {
        PVPU_OP_ACC,
        PVPU_OP_MAX,
        PVPU_OP_ABS_MAX,
        PVPU_OP_EXP,
        PVPU_OP_CONVERT,
        PVPU_OP_SAFE_SOFTMAX,
        PVPU_OP_ATTENTION_SOFTMAX,
        PVPU_OP_LAYERNORM,
        PVPU_OP_RMSNORM,
        PVPU_OP_GELU,
        PVPU_OP_SILU,
        PVPU_OP_LUT,
        PVPU_OP_SIGMOID,
        PVPU_OP_LEAKY_RELU,
        PVPU_OP_TOPK,
    };

    multi_step_op_list_ = {
        PVPU_OP_RMSNORM,
        PVPU_OP_LAYERNORM,
        PVPU_OP_GELU,
        PVPU_OP_SAFE_SOFTMAX
    };

    reduce_op_list_ = {
        PVPU_OP_ABS_MAX,
        PVPU_OP_ACC,
        PVPU_OP_MAX,
        PVPU_OP_TOPK
    };
}

void LPUPVPU::check_pvpu_inst() {
    if (input_a_addr_ % UNIMEM_ADDR_ALIGN != 0) {
        LOG(FATAL) << "input_a_addr_ is not aligned";
    }

    if (input_b_addr_ % UNIMEM_ADDR_ALIGN != 0) {
        LOG(FATAL) << "input_b_addr_ is not aligned";
    }

    if (output_addr_ % UNIMEM_ADDR_ALIGN != 0) {
        LOG(FATAL) << "output_addr_ is not aligned";
    }
}

void LPUPVPU::set_last_step_rw_type(bool need_rd_b) {
    need_write_ = true;
    if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
        write_data_type_ = output_type_;
        write_tmp_ = false;
    } else {
        write_data_type_ = PVPU_OUTPUT_TYPE_FP32;
        write_tmp_ = true;
    }

    need_read_b_ = need_rd_b;

    LOG(INFO) << "set_last_step_rw_type: need_write_: " << need_write_ << ", need_read_b_: " << need_read_b_ << ", write_data_type_: " << (uint32_t)write_data_type_;
}

void LPUPVPU::set_safe_softmax_rw_type() {
    need_write_ = true;
    write_data_type_ = PVPU_OUTPUT_TYPE_FP32;
    write_tmp_ = true;
    need_read_b_ = false;

    LOG(INFO) << "set_safe_softmax_rw_type: need_write_: " << need_write_ << ", need_read_b_: " << need_read_b_ << ", write_data_type_: " << (uint32_t)write_data_type_ << ", write_tmp_: " << write_tmp_;
}

void LPUPVPU::set_quant_rw_type() {
    read_data_type_ = PVPU_INPUT_A_TYPE_FP32;
    write_data_type_ = output_type_;
    need_write_ = true;
    need_read_b_ = false;

    LOG(INFO) << "set_quant_rw_type: need_write_: " << need_write_ << ", need_read_b_: " << need_read_b_ << ", write_data_type_: " << (uint32_t)write_data_type_;
}

void LPUPVPU::set_unimem_data_type() {
    
    read_data_type_ = input_type_;
    write_data_type_ = output_type_;

    need_write_ = true;
    need_read_b_ = true;
    write_tmp_ = false;

    if(std::find(unary_op_list_.begin(), unary_op_list_.end(), opcode_) != unary_op_list_.end()) {
        need_read_b_ = false;
    }

    if(std::find(multi_step_op_list_.begin(), multi_step_op_list_.end(), opcode_) != multi_step_op_list_.end() || quant_model_ == PVPU_QUANT_TYPE_DYNAMIC) {
        need_write_ = false;
    }
    else if (quant_model_ == PVPU_QUANT_TYPE_DYNAMIC && std::find(reduce_op_list_.begin(), reduce_op_list_.end(), opcode_) == reduce_op_list_.end()) {
        write_data_type_ = PVPU_OUTPUT_TYPE_FP32;
    }

    if (quant_model_ == PVPU_QUANT_TYPE_DYNAMIC && 
        std::find(reduce_op_list_.begin(), reduce_op_list_.end(), opcode_) == reduce_op_list_.end() && 
        std::find(multi_step_op_list_.begin(), multi_step_op_list_.end(), opcode_) == multi_step_op_list_.end()) {
        write_tmp_ = true;
    }

    if(opcode_ == PVPU_OP_ATTENTION_SOFTMAX) {
        need_write_ = true;
        need_read_b_ = false;
        write_tmp_ = false;
    }

    LOG(INFO) << "set_unimem_data_type: read_data_type_: " << (uint32_t)read_data_type_ << ", write_data_type_: " << (uint32_t)write_data_type_ << ", need_write_: "
        << need_write_ << ", need_read_b_: " << need_read_b_ << ", write_tmp_: " << write_tmp_;
}

bool LPUPVPU::is_reduce_out() {
    return reduce_out_ != 0 && opcode_ == PVPU_OP_PROGRAM;
}

uint32_t LPUPVPU::get_pvpu_tile_k(uint32_t bz, uint32_t read_offset, bool is_tmp_reader) {
    
    uint32_t read_a_addr = input_a_addr_ + bz * input_a_stride_ + read_offset;
    uint32_t read_a_addr_align = LPU::align_up(read_a_addr, UNIMEM_ADDR_ALIGN);
    uint32_t read_a_size = read_a_addr_align - read_a_addr;
    // LOG(INFO) << "read_a_addr[" << bz << "]: " << read_a_addr << " read_a_addr_align: "  << read_a_addr_align << " read_a_size: "  << read_a_size  << " read_offset: " << read_offset << " is_tmp_reader: " << is_tmp_reader;

    uint32_t read_b_size = UNIMEM_ADDR_ALIGN;
    
    if(need_read_b_) {
        uint32_t read_b_addr = input_b_addr_ + bz * input_b_stride_ + read_offset;
        uint32_t read_b_addr_align = LPU::align_up(read_b_addr, UNIMEM_ADDR_ALIGN);
        read_b_size = read_b_addr_align - read_b_addr;

        // LOG(INFO) << "read_b_addr: " << read_b_addr << " read_b_addr_align: "  << read_b_addr_align << " read_b_size: " << read_b_size;
    }

    if(is_tmp_reader) {
        // todo tmp addr上需不需要对齐
        read_a_addr = tmp_addr_ + bz * k_ * sizeof(float) + read_offset;
        read_a_addr_align = LPU::align_up(read_a_addr, UNIMEM_ADDR_ALIGN);
        read_a_size = read_a_addr_align - read_a_addr;

        // LOG(INFO) << "read_a_addr: " << read_a_addr << " read_a_addr_align: "  << read_a_addr_align << " read_a_size: "  << read_a_size;
    }

    LPU_ASSERT(read_a_size <= UNIMEM_ADDR_ALIGN);

    uint32_t input_size = std::min(read_a_size, read_b_size);

    uint32_t input_type_size = LPU::get_pvpu_input_size(1, read_data_type_);
    uint32_t output_type_size = LPU::get_pvpu_out_size(1, write_data_type_);

    uint32_t output_size = UNIMEM_ADDR_ALIGN;
    if(need_write_ && !is_reduce_out() && 
        opcode_ != PVPU_OP_ACC &&
        opcode_ != PVPU_OP_ABS_MAX &&
        opcode_ != PVPU_OP_MAX) {
        uint32_t addr = 0;
        uint32_t output_stride = 0;
        if(write_tmp_) {
            addr = tmp_addr_;
            output_stride = tmp_stride_;
        } else {
            addr = output_addr_;
            output_stride = output_stride_;
        }
        uint32_t output_offset = read_offset / input_type_size * output_type_size;
        uint32_t output_addr = addr + bz * output_stride + output_offset;
        uint32_t output_addr_align = LPU::align_up(output_addr, UNIMEM_ADDR_ALIGN);

        // 由输出地址限定的size
        output_size = (output_addr_align - output_addr) / output_type_size * input_type_size;

        // LOG(INFO) << "output_addr[" << bz << "]: "  << output_addr << " output_addr_align: " << output_addr_align << " output_size: "  << output_size << " read_offset: " << read_offset << " write_tmp_: " << write_tmp_;
    }

    uint32_t tile_k = std::min(std::min(input_size, output_size), tile_k_);

    LPU_ASSERT(input_size != 0);
    LPU_ASSERT(output_size != 0);

    // LOG(INFO) << "tile_k[" << bz << "]: " << tile_k << " input_size: " << input_size << " output_size: " << output_size << " tile_k_: " << tile_k_;

    return tile_k;
}

void LPUPVPU::config_before_run() {
    if(input_type_ == PVPU_INPUT_A_TYPE_FP16) {
        tile_k_ = PVPU_TILE_FP16;
    } else if(input_type_ == PVPU_INPUT_A_TYPE_FP32) {
        tile_k_ = PVPU_TILE_FP32;
    } else if(input_type_ == PVPU_INPUT_A_TYPE_BF16) {
        tile_k_ = PVPU_TILE_FP16;
    } else {
        LOG(FATAL) << "Unsupported input type: " << input_type_;
    }

    tile_tmp_k_ = PVPU_TILE_FP32;

    if (input_a_stride_ % UNIMEM_ADDR_ALIGN == 0 && 
        input_b_stride_ % UNIMEM_ADDR_ALIGN == 0 &&
        output_stride_ % UNIMEM_ADDR_ALIGN == 0) {
        tmp_stride_ = (k_ * sizeof(float) + UNIMEM_ADDR_ALIGN - 1) & ~(UNIMEM_ADDR_ALIGN - 1);
    } else {
        tmp_stride_ = k_ * sizeof(float);
    }
}

void LPUPVPU::config_dwpl_before_run() {
    if(dwpl_input_act_type_ == DWPL_TYPE_INT8) {
        tile_k_ = PVPU_TILE_INT8;
    } else if(dwpl_input_act_type_ == DWPL_TYPE_UINT8) {
        tile_k_ = PVPU_TILE_UINT8;
    } else {
        LOG(FATAL) << "Unsupported input type: " << input_type_;
    }

    tile_tmp_k_ = PVPU_TILE_FP32;
}

void LPUPVPU::inst_process(const RecvInst& inst) {
    LPU::check_inst_type(inst, INST_TYPE_PVPU);

    uint32_t inst_sub_type = LPU::get_inst_sub_type(inst);
    LOG(INFO) << "pvpu_inst_process: inst_sub_type: " << inst_sub_type << ", time: " << sc_time_stamp();

    if(LPU::is_pvpu_run_inst(inst)) {
        LOG(INFO) << "pvpu_inst_process: run_inst: " << inst.req_id << ", time: " << sc_time_stamp();

        tmp_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32);
        acc_add_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32)};

        batch_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 16) + 1;
        k_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 16, 16) + 1;
        opcode_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 8);
        input_type_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 40, 8);
        output_type_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 48, 8);
        batch_param_enable_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 56, 8);

        rope_swap_en_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 8) & 0x1;
        quant_model_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 8, 8);
        bypass_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 16, 8);
        out_scale_type_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 24, 8);
        topk_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 8);

        LOG(WARNING) << "pvpu_inst_process: " << "tmp_addr_: " << tmp_addr_ << ", " << "lut_addr_: " << lut_addr_ << ", "
                    << "batch_: " << (uint32_t)batch_ << ", " << "k_: " << (uint32_t)k_ << ", " << "opcode_: " << (uint32_t)opcode_ << ", " << "acc_add_param_: " << acc_add_param_.get_bits() << ", "
                    << "input_type_: " << (uint32_t)input_type_ << ", " << "output_type_: " << (uint32_t)output_type_ << ", " 
                    << "quant_model_: " << (uint32_t)quant_model_ << ", " << "bypass_: " << (uint32_t)bypass_ << ", " << "batch_param_enable_: " << (uint32_t)batch_param_enable_ << ", "
                    << "rope_swap_en_: " << (uint32_t)rope_swap_en_ << ", " << "out_scale_type_: " << (uint32_t)out_scale_type_ << ", " << "topk_: " << (uint32_t)topk_ << ", time: " << sc_time_stamp();

        // check_pvpu_inst();

        set_mult0_cfg(mult0_cfg_);
        set_mult1_cfg(mult1_cfg_);
        set_div_cfg(div_cfg_);
        set_exp_cfg(exp_cfg_);
        set_reduce_cfg(reduce_cfg_);

        config_before_run();

        clear_verify_data();

        set_unimem_data_type();
        
        pvpu_run_ = true;

        batch_a_ = batch_;
        batch_b_ = batch_;

        inst_run(inst);
        return;
    }

    if(LPU::is_dwpl_run_inst(inst)) {
        LOG(INFO) << "pvpu_inst_process: dwpl_run_inst: " << inst.req_id << ", time: " << sc_time_stamp();
        
        dwpl_act_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        dwpl_weight_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

        dwpl_output_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        dwpl_bias_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

        dwpl_quant_scale_addr_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        dwpl_bypass_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 8) & GET_BIT_MASK(1);
        dwpl_scale_a_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 40, 8) & GET_BIT_MASK(8);
        dwpl_scale_b_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 48, 16) & GET_BIT_MASK(9);

        dwpl_scale_b_ = (int32_t)((int32_t)(dwpl_scale_b_ << 23) >> 23);

        pvpu_run_ = false;

        LOG(WARNING) << "pvpu_inst_process: " << "dwpl_act_start_addr_: " << (uint32_t)dwpl_act_start_addr_ << ", " << "dwpl_weight_start_addr_: " << (uint32_t)dwpl_weight_start_addr_ << ", "
                     << "dwpl_output_addr_: " << (uint32_t)dwpl_output_addr_ << ", " << "dwpl_bias_addr_: " << (uint32_t)dwpl_bias_addr_ << ", " << "dwpl_quant_scale_addr_: " << (uint32_t)dwpl_quant_scale_addr_ << ", "
                     << "dwpl_bypass_: " << (uint32_t)dwpl_bypass_ << ", " << "dwpl_scale_a_: " << (uint32_t)dwpl_scale_a_ << ", " << "dwpl_scale_b_: " << (uint32_t)dwpl_scale_b_ << ", time: " << sc_time_stamp();

        config_dwpl_before_run();

        clear_verify_data();

        batch_a_ = batch_;
        batch_b_ = batch_;

        inst_run(inst);
        return;
    }

    switch (inst_sub_type) {
        case CONFIG_PVPU_CALC_PARAM:
            mult0_mult_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32)};
            mult0_add_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32)};

            div_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32)};
            div_add_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32)};

            mult1_mult_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32)};
            mult1_add_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 32)};

            LOG(WARNING) << "pvpu_inst_process: CONFIG_PVPU_CALC_PARAM: mult0_mult_param_: " << mult0_mult_param_.get_bits() << ", " 
                        << "mult0_add_param_: " << (uint32_t)mult0_add_param_.get_bits() << ", "  << "div_param_: " << (uint32_t)div_param_.get_bits() << ", " 
                        << "div_add_param_: " << (uint32_t)div_add_param_.get_bits() << ", " << "mult1_mult_param_: " << (uint32_t)mult1_mult_param_.get_bits() << ", " 
                        << "mult1_add_param_: " << (uint32_t)mult1_add_param_.get_bits() << ", time: " << sc_time_stamp();
            break;

        case CONFIG_PVPU_REDUCE:
            exp_add_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32)};
            mult0_cfg_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 8);
            mult1_cfg_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 40, 8);
            exp_cfg_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 48, 8);
            div_cfg_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 56, 8);

            reduce_cfg_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 16);


            LOG(WARNING) << "pvpu_inst_process: CONFIG_PVPU_REDUCE: exp_add_param_: " << exp_add_param_.get_bits() << ", " 
                        << "mult0_cfg_: " << (uint32_t)mult0_cfg_ << ", mult1_cfg_: " << (uint32_t)mult1_cfg_ << ", exp_cfg_: " << (uint32_t)exp_cfg_ << ", " 
                        << "div_cfg_: " << (uint32_t)div_cfg_ << ", reduce_cfg_: " << (uint32_t)reduce_cfg_ << ", time: " << sc_time_stamp();

            break;
        case CONFIG_PVPU_SCALE_ADDR:
            in_max_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32);
            out_scale_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32);

            lut_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32);
            static_quant_param_ = PVPUFloat32{(uint32_t)GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32)};

            LOG(WARNING) << "pvpu_inst_process: CONFIG_PVPU_SCALE_ADDR: in_max_addr_: " << (uint32_t)in_max_addr_ << ", out_scale_addr_: " << (uint32_t)out_scale_addr_ << ", "
                                                         << "lut_addr_: " << (uint32_t)lut_addr_ << ", static_quant_param_: " << static_quant_param_.get_bits() << ", time: " << sc_time_stamp();
            
            break;

        case CONFIG_PVPU_ADDR_STRIDE:
            input_a_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32);
            input_a_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32);

            input_b_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32);
            input_b_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32);

            output_addr_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32);
            output_stride_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 32);

            LOG(WARNING) << "pvpu_inst_process: CONFIG_PVPU_ADDR_STRIDE: input_a_addr_: " << (uint32_t)input_a_addr_ << ", input_a_stride_: " << (uint32_t)input_a_stride_ << ", "
                                                         << "input_b_addr_: " << (uint32_t)input_b_addr_ << ", input_b_stride_: " << (uint32_t)input_b_stride_ << ", " 
                                                         << "output_addr_: " << (uint32_t)output_addr_ << ", output_stride_: " << (uint32_t)output_stride_ << ", time: " << sc_time_stamp();
            break;

        case CONFIG_DWPL_BASIC:
            dwpl_relu_en_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 8) & GET_BIT_MASK(1);
            dwpl_input_act_type_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 8, 8) & GET_BIT_MASK(3);
            dwpl_input_b_type_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 16, 8) & GET_BIT_MASK(3);
            dwpl_output_type_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 24, 8) & GET_BIT_MASK(3);
            dwpl_quant_scale_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 16);

            dwpl_bias_en_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 8) & GET_BIT_MASK(1);
            dwpl_quant_per_channel_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 8, 8) & GET_BIT_MASK(1);
            dwpl_opcode_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 16, 8) & GET_BIT_MASK(5);
            dwpl_pad_value_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 24, 8);
            dwpl_dst_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32) & GET_BIT_MASK(13);

            LOG(WARNING) << "pvpu_inst_process: CONFIG_DWPL_BASIC: dwpl_relu_en_ " << (uint32_t)dwpl_relu_en_ << ", " << "dwpl_input_act_type_ " << (uint32_t)dwpl_input_act_type_ << ", " 
                    << "dwpl_input_b_type_ " << (uint32_t)dwpl_input_b_type_ << ", " << "dwpl_output_type_ " << (uint32_t)dwpl_output_type_ << ", " << "dwpl_quant_scale_ " << (uint32_t)dwpl_quant_scale_ << ", " << "dwpl_bias_en_ " << (uint32_t)dwpl_bias_en_ << ", " 
                    << "dwpl_quant_per_channel_ " << (uint32_t)dwpl_quant_per_channel_ << ", " << "dwpl_opcode_ " << (uint32_t)dwpl_opcode_ << ", " << "dwpl_pad_value_ " << (uint32_t)dwpl_pad_value_ << ", " << "dwpl_dst_stride_ " << (uint32_t)dwpl_dst_stride_ << ", time: " << sc_time_stamp();
            break;
        case CONFIG_DWPL_SHAPE:
            dwpl_kernel_h_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 8) & GET_BIT_MASK(4)) + 1;
            dwpl_kernel_w_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 8, 8) & GET_BIT_MASK(4)) + 1;
            dwpl_stride_h_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 16, 8) & GET_BIT_MASK(4)) + 1;
            dwpl_stride_w_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 24, 8) & GET_BIT_MASK(4)) + 1;
            dwpl_top_border_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 8) & GET_BIT_MASK(4);
            dwpl_left_border_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 40, 8) & GET_BIT_MASK(4);
            dwpl_ic_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 48, 16) & GET_BIT_MASK(12)) + 1;

            dwpl_bottom_border_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 16) & GET_BIT_MASK(14);
            dwpl_right_border_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 16, 16) & GET_BIT_MASK(14);
            dwpl_ofmp_h_ = (GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 16) & GET_BIT_MASK(14)) + 1;
            dwpl_ofmp_w_ = (GET_VAL_FROM_BIT(inst.req_data.rs2, 48, 16) & GET_BIT_MASK(14)) + 1;

            dwpl_wgt_stride_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32) & GET_BIT_MASK(13);
            dwpl_src_stride_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 32) & GET_BIT_MASK(13);

            LOG(WARNING) << "pvpu_inst_process: CONFIG_DWPL_SHAPE: dwpl_kernel_h_ " << (uint32_t)dwpl_kernel_h_ << ", dwpl_kernel_w_ " << (uint32_t)dwpl_kernel_w_ << ", " 
                        << "dwpl_stride_h_ " << (uint32_t)dwpl_stride_h_ << ", dwpl_stride_w_ " << (uint32_t)dwpl_stride_w_ << ", " 
                        << "dwpl_top_border_ " << (uint32_t)dwpl_top_border_ << ", dwpl_left_border_ " << (uint32_t)dwpl_left_border_ << ", " 
                        << "dwpl_bottom_border_ " << (uint32_t)dwpl_bottom_border_ << ", dwpl_right_border_ " << (uint32_t)dwpl_right_border_ << ", " 
                        << "dwpl_ofmp_h_ " << (uint32_t)dwpl_ofmp_h_ << ", dwpl_ofmp_w_ " << (uint32_t)dwpl_ofmp_w_ << ", " 
                        << "dwpl_wgt_stride_ " << (uint32_t)dwpl_wgt_stride_ << ", dwpl_src_stride_ " << (uint32_t)dwpl_src_stride_ << ", dwpl_ic_ " << (uint32_t)dwpl_ic_ << ", time: " << sc_time_stamp();
            break;
        default:
            LOG(FATAL) << "Unsupported pvpu instruction sub type: " << inst_sub_type;
    }
}

void LPUPVPU::run_start() {
    while (true) {
        wait(run_start_trigger_);
        LOG(INFO) << "pvpu_run_start: " << sc_time_stamp();

        if (pvpu_run_) {
            if (!bypass_) {
                read_a_trigger_.notify();
                if (std::find(unary_op_list_.begin(), unary_op_list_.end(), opcode_) == unary_op_list_.end()) {
                    read_b_trigger_.notify();
                }

                pvpu_op_process();
            } else {
                LOG(INFO) << "pvpu_run_start: bypass, time: " << sc_time_stamp();
            }
        } else {
            if (!dwpl_bypass_) {
                read_a_trigger_.notify();
                if (dwpl_opcode_ == DWPL_OP_ELTWISE_ADD || dwpl_opcode_ == DWPL_OP_ELTWISE_MUL || dwpl_opcode_ == DWPL_OP_DWCONV) {
                    read_b_trigger_.notify();
                }

                dwpl_op_process();
            } else {
                LOG(INFO) << "pvpu_run_start: dwpl_bypass, time: " << sc_time_stamp();
            }
        }

        run_end_trigger_.notify();
    }
}

void LPUPVPU::read_a() {
    while (true) {
        wait(read_a_trigger_);
        LOG(INFO) << "pvpu_read_a: " << sc_time_stamp();

        // 读取 max, 由mm计算
        if (opcode_ == PVPU_OP_ATTENTION_SOFTMAX) {
            max_value_vec_.resize(batch_a_);

            std::vector<uint8_t> max_value_data(batch_a_ * sizeof(uint32_t), 0);
            
            uint32_t read_size = batch_a_ * sizeof(uint32_t);

            for (uint32_t bk = 0; bk < read_size; bk += tile_k_) {
                uint32_t tile_k = std::min(tile_k_, read_size - bk);

                StPVPUTileData tile_data = read_unimem(in_max_addr_ + bk, tile_k, true);

                if (bk == read_size - tile_k) {
                    tile_data.is_last_tile = true;
                } else {
                    tile_data.is_last_tile = false;
                }

                memcpy(max_value_data.data() + bk, tile_data.data.data(), tile_k);
            }

            uint32_t* max_value_data_ptr = (uint32_t*)max_value_data.data();
            for (uint32_t i = 0; i < batch_a_; i++) {
                max_value_vec_[i] = PVPUFloat32{(uint32_t)max_value_data_ptr[i]};
                LOG(INFO) << "pvpu_read_a: max_value_vec_[" << i << "] = " << std::hex << max_value_vec_[i].get_bits();
            }

        }

        if(opcode_ == PVPU_OP_PROGRAM) {
            batch_params_.resize(sizeof(uint32_t) * batch_);
            if(batch_param_enable_) {
                StPVPUTileData tile_data = read_unimem(in_max_addr_, sizeof(uint32_t) * batch_, true);
                uint32_t* batch_param_ptr = (uint32_t*)tile_data.data.data();
                memcpy(batch_params_.data(),tile_data.data.data(),sizeof(uint32_t) * batch_);
            }
        }

        if (pvpu_run_) {
            uint32_t input_a_size = LPU::get_pvpu_input_size(k_, input_type_);

            for (uint32_t bz = 0; bz < batch_a_; bz++) {

                for (uint32_t bk = 0; bk < input_a_size; ) {
                    // uint32_t tile_k = std::min(tile_k_, input_a_size - bk);
                    uint32_t tile_k = get_pvpu_tile_k(bz, bk, false);

                    tile_k = std::min(tile_k, input_a_size - bk);

                    // LOG(INFO) << "pvpu_read_a: bz " << bz << " bk " << bk << " tile_k " << tile_k << " " << " input_a_size " << input_a_size << sc_time_stamp();
                    
                    StPVPUTileData tile_data = read_unimem(bz, bk, tile_k, 0);

                    // for (uint32_t i = 0; i < tile_data.data.size(); i++) {
                    //     LOG(INFO) << "pvpu_read_a: tile_data.data[" << i << "]: " << std::hex << (uint32_t)tile_data.data[i] << std::dec;
                    // }

                    if (bk == input_a_size - tile_k) {
                        tile_data.is_last_tile = true;
                    } else {
                        tile_data.is_last_tile = false;
                    }

                    a_tile_fifo_.write(tile_data);

                    bk += tile_k;
                }

            }
        } else if (dwpl_opcode_ == DWPL_OP_ELTWISE_ADD || dwpl_opcode_ == DWPL_OP_ELTWISE_MUL) {
            for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {
                for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {
                    for (uint32_t c = 0; c < dwpl_ic_; c += tile_k_) {
                        uint32_t tile_k = std::min(tile_k_, dwpl_ic_ - c);

                        uint32_t src_addr = dwpl_act_start_addr_ + h * dwpl_ofmp_w_ * dwpl_src_stride_ + w * dwpl_src_stride_ + c;

                        StPVPUTileData src_tile_data = read_unimem(src_addr, tile_k, true);

                        // if (c == dwpl_ic_ - tile_k && h == dwpl_ofmp_h_ - 1 && w == dwpl_ofmp_w_ - 1) {
                        if (c == dwpl_ic_ - tile_k) {
                            src_tile_data.is_last_tile = true;
                        } else {
                            src_tile_data.is_last_tile = false;
                        }
                        a_tile_fifo_.write(src_tile_data);
                        LOG(INFO) << "pvpu_read_a: src_addr " << src_addr << " tile_k " << tile_k << " " << sc_time_stamp();
                    }
                }
            }
        } else if (dwpl_opcode_ == DWPL_OP_MAX_POOL || dwpl_opcode_ == DWPL_OP_AVG_POOL || dwpl_opcode_ == DWPL_OP_DWCONV) {

            LOG(INFO) << "pvpu_read_a: dwpl_opcode_ " << dwpl_opcode_ << " " << sc_time_stamp();

            /*
            *   dwconv需要先读取bias
            */
            if (dwpl_opcode_ == DWPL_OP_DWCONV && dwpl_bias_en_) {

                LOG(INFO) << "pvpu_read_a: dwpl_bias_en_ " << dwpl_bias_en_ << " " << sc_time_stamp();

                dwpl_bias_data_.resize(dwpl_ic_ * sizeof(uint16_t));
                memset(dwpl_bias_data_.data(), 0, dwpl_bias_data_.size());
                
                for (uint32_t c = 0; c < dwpl_ic_ * sizeof(uint16_t); c += tile_k_) {
                    uint32_t tile_k = std::min(tile_k_, (uint32_t)(dwpl_ic_ * sizeof(uint16_t) - c));

                    StPVPUTileData bias_tile_data = read_unimem(dwpl_bias_addr_ + c, tile_k, true);

                    LOG(INFO) << "dwpl read bias addr " << dwpl_bias_addr_ + c << " size " << tile_k << " " << sc_time_stamp();

                    memcpy(dwpl_bias_data_.data() + c, bias_tile_data.data.data(), tile_k);
                }
            }

            for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {
                uint32_t ih = h * dwpl_stride_h_;
                uint32_t oh = h;

                for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {
                    uint32_t iw = w * dwpl_stride_w_;

                    std::vector<uint8_t> block_data(dwpl_kernel_h_ * dwpl_kernel_w_ * dwpl_ic_, dwpl_pad_value_);
                    
                    for (uint32_t kh = 0; kh < dwpl_kernel_h_ && ih + kh <= dwpl_bottom_border_; kh++) {

                        if (ih + kh < dwpl_top_border_) {
                            continue;
                        }

                        for (uint32_t kw = 0; kw < dwpl_kernel_w_ && iw + kw <= dwpl_right_border_; kw++) {

                            if (iw + kw < dwpl_left_border_) {
                                continue;
                            }

                            for (uint32_t c = 0; c < dwpl_ic_; c+=tile_k_) {
                                uint32_t tile_k = std::min(tile_k_, dwpl_ic_ - c);

                                uint32_t src_addr = dwpl_act_start_addr_ + (ih + kh - dwpl_top_border_) * (dwpl_right_border_ - dwpl_left_border_ + 1) * dwpl_src_stride_ + (iw + kw - dwpl_left_border_) * dwpl_src_stride_ + c;
                                
                                LOG(INFO) << "dwpl_read_a: src_addr " << src_addr << " tile_k " << tile_k << " " << sc_time_stamp();

                                StPVPUTileData src_tile_data = read_unimem(src_addr, tile_k, true);

                                memcpy(block_data.data() + kh * dwpl_kernel_w_ * dwpl_ic_ + kw * dwpl_ic_ + c, src_tile_data.data.data(), tile_k);
                                LOG(INFO) << "block_data["<< kh * dwpl_kernel_w_ * dwpl_ic_ + kw * dwpl_ic_ + c << "] " << (uint32_t)src_tile_data.data[0] << " " << (uint32_t)src_tile_data.data[1] << " " << sc_time_stamp();
                            }
                        }
                    }

                    StPVPUTileData tile_data;
                    tile_data.data = block_data;
                    if (h == dwpl_ofmp_h_ - 1 && w == dwpl_ofmp_w_ - 1) {
                        tile_data.is_last_tile = true;
                    } else {
                        tile_data.is_last_tile = false;
                    }
                    a_tile_fifo_.write(tile_data);
                }
            }
        } else {
            LOG(FATAL) << "Unsupported pvpu operation: " << opcode_;
        }
    }
}

void LPUPVPU::read_b() {
    while (true) {
        wait(read_b_trigger_);
        LOG(INFO) << "pvpu_read_b: " << sc_time_stamp();

        uint32_t input_b_size = 0;
        if(pvpu_run_) {
            input_b_size = LPU::get_pvpu_input_size(k_, input_type_);
        } else {
            input_b_size = LPU::get_dwpl_input_size(k_, dwpl_input_b_type_);
        } 

        if (pvpu_run_) {
            for (uint32_t bz = 0; bz < batch_b_; bz++) {
                for (uint32_t bk = 0; bk < input_b_size;) {
                    // uint32_t tile_k = std::min(tile_k_, input_b_size - bk);
                    uint32_t tile_k = get_pvpu_tile_k(bz, bk, false);

                    tile_k = std::min(tile_k, input_b_size - bk);

                    // LOG(INFO) << "pvpu_read_b: bz " << bz << " bk " << bk << " tile_k " << tile_k << " " << " input_b_size " << input_b_size << sc_time_stamp();

                    StPVPUTileData tile_data = read_unimem(bz, bk, tile_k, 1);

                    if (bk == input_b_size - tile_k) {
                        tile_data.is_last_tile = true;
                    } else {
                        tile_data.is_last_tile = false;
                    }

                    b_tile_fifo_.write(tile_data);

                    bk += tile_k;
                }
            }
        } else if (dwpl_opcode_ == DWPL_OP_ELTWISE_ADD || dwpl_opcode_ == DWPL_OP_ELTWISE_MUL) {
            for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {
                for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {
                    for (uint32_t c = 0; c < dwpl_ic_; c += tile_k_) {
                        uint32_t tile_k = std::min(tile_k_, dwpl_ic_ - c);

                        uint32_t src_addr = dwpl_weight_start_addr_ + h * dwpl_ofmp_w_ * dwpl_wgt_stride_ + w * dwpl_wgt_stride_ + c;
                        StPVPUTileData src_tile_data = read_unimem(src_addr, tile_k, false);

                        LOG(INFO) << "dwpl_read_b: src_addr " << src_addr << " tile_k " << tile_k << " " << sc_time_stamp();

                        // if (c == dwpl_ic_ - tile_k && h == dwpl_ofmp_h_ - 1 && w == dwpl_ofmp_w_ - 1) {
                        if (c == dwpl_ic_ - tile_k) {
                            src_tile_data.is_last_tile = true;
                        } else {
                            src_tile_data.is_last_tile = false;
                        }

                        b_tile_fifo_.write(src_tile_data);
                    }
                }
            }
        } else if (dwpl_opcode_ == DWPL_OP_DWCONV) {

            LOG(INFO) << "pvpu_read_b: dwpl_opcode_ " << dwpl_opcode_ << " " << sc_time_stamp();

            /*
            *   per channel quant scale
            */
            if (dwpl_quant_per_channel_) {
                dwpl_quant_scale_data_.resize(dwpl_ic_ * sizeof(uint16_t));
                memset(dwpl_quant_scale_data_.data(), 0, dwpl_quant_scale_data_.size());

                for (uint32_t c = 0; c < dwpl_ic_ * sizeof(uint16_t); c += tile_k_) {
                    uint32_t tile_k = std::min(tile_k_, (uint32_t)(dwpl_ic_ * sizeof(uint16_t) - c));

                    LOG(INFO) << "dwpl read quant_scale_addr_ " << dwpl_quant_scale_addr_ << " size " << tile_k << " " << sc_time_stamp();

                    StPVPUTileData quant_scale_tile_data = read_unimem(dwpl_quant_scale_addr_ + c, tile_k, false);

                    memcpy(dwpl_quant_scale_data_.data() + c, quant_scale_tile_data.data.data(), tile_k);
                }
            }

            std::vector<uint8_t> weight_data(dwpl_kernel_h_ * dwpl_kernel_w_ * dwpl_ic_, 0);

            for (uint32_t h = 0; h < dwpl_kernel_h_; h++) {
                for (uint32_t w = 0; w < dwpl_kernel_w_; w++) {
                    for (uint32_t c = 0; c < dwpl_ic_; c += tile_k_) {
                        uint32_t tile_k = std::min(tile_k_, dwpl_ic_ - c);

                        uint32_t src_addr = dwpl_weight_start_addr_ + h * dwpl_kernel_w_ * dwpl_wgt_stride_ + w * dwpl_wgt_stride_ + c;

                        LOG(INFO) << "dwpl_read_b: src_addr " << src_addr << " tile_k " << tile_k << " " << sc_time_stamp();

                        StPVPUTileData src_tile_data = read_unimem(src_addr, tile_k, false);
                        memcpy(weight_data.data() + h * dwpl_kernel_w_ * dwpl_ic_ + w * dwpl_ic_ + c, src_tile_data.data.data(), tile_k);
                    }
                }
            }

            StPVPUTileData weight_tile_data;
            weight_tile_data.data = weight_data;
            b_tile_fifo_.write(weight_tile_data);

        } else {
            LOG(FATAL) << "Unsupported dwpl operation: " << dwpl_opcode_;
        }
    }
}

void LPUPVPU::read_tmp() {
    while (true) {
        wait(read_tmp_trigger_);
        LOG(INFO) << "pvpu_read_tmp: " << sc_time_stamp();

        uint32_t tmp_size = k_ * sizeof(float);

        if (pvpu_run_) {
            for (uint32_t bz = 0; bz < batch_a_; bz++) {
                for (uint32_t bk = 0; bk < tmp_size;) {
                    // uint32_t tile_k = std::min(tile_tmp_k_, tmp_size - bk);
                    uint32_t tile_k = get_pvpu_tile_k(bz, bk, true);

                    tile_k = std::min(tile_k, tmp_size - bk);

                    StPVPUTileData tile_data = read_unimem(bz, bk, tile_k, 2);

                    if (bk == tmp_size - tile_k) {
                        tile_data.is_last_tile = true;
                    } else {
                        tile_data.is_last_tile = false;
                    }

                    a_tile_fifo_.write(tile_data);

                    bk += tile_k;
                }
            }
        } 
    }
}

StPVPUTileData LPUPVPU::read_unimem(uint32_t bz, uint32_t bk, uint32_t tile_k, uint32_t addr_type) {

    StPVPUTileData tile_data;
    if(addr_type == 2) {
        LPU_ASSERT(tile_k % UNIMEM_SUB_BANK_WIDTH == 0 || tile_k < tile_tmp_k_);
    }else {
        LPU_ASSERT(tile_k % UNIMEM_SUB_BANK_WIDTH == 0 || tile_k < tile_k_);
    }

    tile_data.data.resize(tile_k, 0);


    uint64_t unimem_addr = addr_type == 0 ? input_a_addr_ : addr_type == 1 ? input_b_addr_ : tmp_addr_;
    uint32_t stride = addr_type == 0 ? input_a_stride_ : addr_type == 1 ? input_b_stride_ : tmp_stride_;
    unimem_addr += bz * stride + bk;

    /* 
        *  数据跨行需要读取两次
        *  1. 读取8*32byte对齐的地址
        *  2. 读取剩余的地址
    */
    uint64_t align_addr = LPU::align_up(unimem_addr, UNIMEM_BANK_NUM * UNIMEM_SUB_BANK_WIDTH);
    uint64_t read_size = std::min(align_addr - unimem_addr, uint64_t(tile_k));

    // LOG(WARNING) << "read_unimem " << (addr_type == 0 || addr_type == 2 ? "a" : "b") << " addr: " << unimem_addr << " size: " << tile_k << " read_size: " << read_size << " stride: " << stride << " " << sc_time_stamp();


    StReqReadUnimem req_read_unimem;
    req_read_unimem.unimem_data.push_back(StUnimemData());
    req_read_unimem.unimem_data[0].addr = unimem_addr;
    req_read_unimem.unimem_data[0].data_size = read_size;
    req_read_unimem.module_type = addr_type == 0 || addr_type == 2 ? UNIMEM_REQ_TYPE_PVPU_A : UNIMEM_REQ_TYPE_PVPU_B;
    addr_type == 0 || addr_type == 2 ? a_req_read_to_unimem_->write(req_read_unimem) : b_req_read_to_unimem_->write(req_read_unimem);

    StRepReadUnimem data_read_from_unimem;
    addr_type == 0 || addr_type == 2 ? a_data_read_from_unimem_->read(data_read_from_unimem) : b_data_read_from_unimem_->read(data_read_from_unimem);

    memcpy(tile_data.data.data(), data_read_from_unimem.unimem_data[0].data.data(), read_size);


    if (read_size < tile_k) {
        StReqReadUnimem req_read_unimem;
        req_read_unimem.unimem_data.push_back(StUnimemData());
        req_read_unimem.unimem_data[0].addr = unimem_addr + read_size;
        req_read_unimem.unimem_data[0].data_size = tile_k - read_size;
        req_read_unimem.module_type = addr_type == 0 || addr_type == 2 ? UNIMEM_REQ_TYPE_PVPU_A : UNIMEM_REQ_TYPE_PVPU_B;
        addr_type == 0 || addr_type == 2 ? a_req_read_to_unimem_->write(req_read_unimem) : b_req_read_to_unimem_->write(req_read_unimem);

        StRepReadUnimem data_read_from_unimem;
        addr_type == 0 || addr_type == 2 ? a_data_read_from_unimem_->read(data_read_from_unimem) : b_data_read_from_unimem_->read(data_read_from_unimem);

        memcpy(tile_data.data.data() + read_size, data_read_from_unimem.unimem_data[0].data.data(), tile_k - read_size);
    }

    return tile_data;
}


StPVPUTileData LPUPVPU::read_unimem(uint32_t addr, uint32_t tile_k, bool is_a_reader) {

    StPVPUTileData tile_data;

    // LPU_ASSERT(tile_k % UNIMEM_SUB_BANK_WIDTH == 0 || tile_k < tile_k_);

    // LOG(INFO) << "pvpu_read_unimem addr: " << addr << " size: " << tile_k << " " << sc_time_stamp();

    tile_data.data.resize(tile_k, 0);

    /* 
        *  数据跨行需要读取两次
        *  1. 读取8*32byte对齐的地址
        *  2. 读取剩余的地址
     */
    uint64_t align_addr = LPU::align_up(addr, UNIMEM_BANK_NUM * UNIMEM_SUB_BANK_WIDTH);
    uint64_t read_size = std::min(align_addr - addr, uint64_t(tile_k));

    StReqReadUnimem req_read_unimem;
    req_read_unimem.unimem_data.push_back(StUnimemData());
    req_read_unimem.unimem_data[0].addr = addr;
    req_read_unimem.unimem_data[0].data_size = read_size;
    req_read_unimem.module_type = is_a_reader ? UNIMEM_REQ_TYPE_PVPU_A : UNIMEM_REQ_TYPE_PVPU_B;
    is_a_reader ? a_req_read_to_unimem_->write(req_read_unimem) : b_req_read_to_unimem_->write(req_read_unimem);

    StRepReadUnimem data_read_from_unimem;
    is_a_reader ? a_data_read_from_unimem_->read(data_read_from_unimem) : b_data_read_from_unimem_->read(data_read_from_unimem);

    memcpy(tile_data.data.data(), data_read_from_unimem.unimem_data[0].data.data(), read_size);


    if (read_size < tile_k) {
        StReqReadUnimem req_read_unimem;
        req_read_unimem.unimem_data.push_back(StUnimemData());
        req_read_unimem.unimem_data[0].addr = addr + read_size;
        req_read_unimem.unimem_data[0].data_size = tile_k - read_size;
        req_read_unimem.module_type = is_a_reader ? UNIMEM_REQ_TYPE_PVPU_A : UNIMEM_REQ_TYPE_PVPU_B;
        is_a_reader ? a_req_read_to_unimem_->write(req_read_unimem) : b_req_read_to_unimem_->write(req_read_unimem);

        StRepReadUnimem data_read_from_unimem;
        is_a_reader ? a_data_read_from_unimem_->read(data_read_from_unimem) : b_data_read_from_unimem_->read(data_read_from_unimem);

        memcpy(tile_data.data.data() + read_size, data_read_from_unimem.unimem_data[0].data.data(), tile_k - read_size);
    }

    return tile_data;
}

void LPUPVPU::write_unimem() {
    while (true) {

        StPVPUTileData result_tile_data = result_tile_fifo_.read();

        uint32_t data_size = result_tile_data.data.size();
        // LOG(INFO) << "pvpu_write_unimem addr " << result_tile_data.write_unimem_addr << " size " << data_size << " time: " << sc_time_stamp();
        // LPU_ASSERT(data_size % UNIMEM_SUB_BANK_WIDTH == 0 || data_size < tile_k_);

        // pvpu
        if(data_size <= UNIMEM_ADDR_ALIGN) {
            /*
                *  数据跨行需要写入两次
                *  1. 写入8*32byte对齐的地址
                *  2. 写入剩余的地址
                */
            uint64_t unimem_addr = result_tile_data.write_unimem_addr;

            uint64_t align_addr = LPU::align_up(unimem_addr, UNIMEM_BANK_NUM * UNIMEM_SUB_BANK_WIDTH);
            uint64_t write_size = std::min(align_addr - unimem_addr, uint64_t(data_size));

            // LOG(WARNING) << "pvpu_write_unimem size: " << data_size << " write size: " << write_size << " addr: " << result_tile_data.write_unimem_addr << " " << sc_time_stamp();

            StReqWriteUnimem data_write_to_unimem;
            data_write_to_unimem.unimem_data.push_back(StUnimemData());
            data_write_to_unimem.unimem_data[0].data = std::vector<uint8_t>(result_tile_data.data.data(), result_tile_data.data.data() + write_size);
            data_write_to_unimem.unimem_data[0].addr = unimem_addr;
            data_write_to_unimem.module_type = UNIMEM_REQ_TYPE_PVPU_A;
            data_write_to_unimem_->write(data_write_to_unimem);

            if (write_size < result_tile_data.data.size()) {
                StReqWriteUnimem data_write_to_unimem;
                data_write_to_unimem.unimem_data.push_back(StUnimemData());
                data_write_to_unimem.unimem_data[0].data = std::vector<uint8_t>(result_tile_data.data.data() + write_size, result_tile_data.data.data() + result_tile_data.data.size());
                data_write_to_unimem.unimem_data[0].addr = unimem_addr + write_size;
                data_write_to_unimem.module_type = UNIMEM_REQ_TYPE_PVPU_A;
                data_write_to_unimem_->write(data_write_to_unimem);

                // LOG(WARNING) << "pvpu_write_unimem size: " << data_size << " write size: " << write_size << " addr: " << result_tile_data.write_unimem_addr << " " << sc_time_stamp();
            }
        } 
        // todo dwpl
        else { 
            // todo topk
            // LPU_ASSERT(!pvpu_run_)

            uint64_t unimem_addr = result_tile_data.write_unimem_addr;
            uint32_t write_size = data_size;
            StReqWriteUnimem data_write_to_unimem;
            data_write_to_unimem.unimem_data.push_back(StUnimemData());
            data_write_to_unimem.unimem_data[0].data = std::vector<uint8_t>(result_tile_data.data.data(), result_tile_data.data.data() + write_size);
            data_write_to_unimem.unimem_data[0].addr = unimem_addr;
            data_write_to_unimem.module_type = UNIMEM_REQ_TYPE_PVPU_A;
            data_write_to_unimem_->write(data_write_to_unimem);
        }
    }
}

void LPUPVPU::pvpu_op_process() {

    uint32_t result_size = batch_ * LPU::get_pvpu_out_size(k_, output_type_);
    reset_result(result_size);

    if(bypass_) {
        LOG(INFO) << "pvpu_op_process: bypass";
        return;
    }

    abs_max_data_vec_.clear();

    switch (opcode_) {
        case PVPU_OP_PROGRAM:op_program();break;
        case PVPU_OP_ADD:op_add();break;
        case PVPU_OP_SUB:op_sub();break;
        case PVPU_OP_MULT:op_mult();break;
        case PVPU_OP_DIV:op_div();break;
        case PVPU_OP_MAX:op_max();break;
        case PVPU_OP_ABS_MAX:op_abs_max();break;
        case PVPU_OP_EXP:op_exp();break;
        case PVPU_OP_CONVERT:op_convert();break;
        case PVPU_OP_SAFE_SOFTMAX:op_safe_softmax();break;
        case PVPU_OP_ATTENTION_SOFTMAX:op_attention_softmax();break;
        case PVPU_OP_LAYERNORM:op_layernorm();break;
        case PVPU_OP_RMSNORM:op_rmsnorm();break;
        case PVPU_OP_GELU:op_gelu();break;
        case PVPU_OP_SILU:op_silu();break;
        case PVPU_OP_LUT:op_lut();break;
        case PVPU_OP_ACC:op_acc();break;
        case PVPU_OP_SIGMOID:op_sigmoid();break;
        case PVPU_OP_TOPK:op_topk();break;
        case PVPU_OP_LEAKY_RELU:op_leaky_relu();break;
        default: LOG(FATAL) << "Unsupported pvpu operation: " << (uint32_t)opcode_;
    }

    if(quant_model_ == PVPU_QUANT_MODEL_DYNAMIC && opcode_ != PVPU_OP_ATTENTION_SOFTMAX && opcode_ != PVPU_OP_TOPK) {
        lpu_wait_cycles(2);
        set_quant_rw_type();
        read_tmp_trigger_.notify();
        dynamic_quant();
    }
}

void LPUPVPU::dwpl_op_process() {

    uint32_t result_size = dwpl_ofmp_h_ * dwpl_ofmp_w_ * dwpl_ic_ * sizeof(int8_t);
    reset_result(result_size);

    if (dwpl_bypass_) {
        LOG(INFO) << "pvpu_dwpl_op_process: bypass_";
        return;
    }
    
    switch (dwpl_opcode_) {
        case DWPL_OP_DWCONV:dwpl_dwconv();break;
        case DWPL_OP_MAX_POOL:dwpl_max_pool();break;
        case DWPL_OP_AVG_POOL:dwpl_avg_pool();break;
        case DWPL_OP_ELTWISE_ADD:dwpl_eltwise_add();break;
        case DWPL_OP_ELTWISE_MUL:dwpl_eltwise_mul();break;
        default:LOG(FATAL) << "Unsupported dwpl operation: " << dwpl_opcode_;
    }
}

void LPUPVPU::dwpl_dwconv() {

#ifdef ENABLE_VERIFY
    verify_data_.clear();
    verify_addr_.clear();

    verify_data_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
    verify_addr_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);

    struct stat st;
    std::string cmodel_data_dir = "./cmodel_data";
    if (stat(cmodel_data_dir.c_str(), &st) != 0) {
        if (mkdir(cmodel_data_dir.c_str(), 0755) != 0) {
            LOG(ERROR) << "mkdir " << cmodel_data_dir << " failed";
        }
    }

    std::string dwconv_act_file = cmodel_data_dir + "/dwconv_act.txt";
    std::string dwconv_weight_file = cmodel_data_dir + "/dwconv_weight.txt";

    // 清空文件
    std::ofstream dwconv_act_file_stream(dwconv_act_file, std::ios::trunc);
    std::ofstream dwconv_weight_file_stream(dwconv_weight_file, std::ios::trunc);

    LOG(INFO) << "dwpl_dwconv " << sc_time_stamp();
#endif

    std::vector<int32_t> weight_int32;
    StPVPUTileData weight_tile_data = b_tile_fifo_.read();
    dwpl_convert_input(weight_tile_data, DWPL_TYPE_INT8, weight_int32);

    LOG(INFO) << "dwpl_dwconv weight_int32.size() " << weight_int32.size() << " " << sc_time_stamp();

    for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {

        // uint32_t ih = h * dwpl_stride_h_;

        for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {

            // uint32_t iw = w * dwpl_stride_w_;
            
            StPVPUTileData act_tile_data = a_tile_fifo_.read();
            std::vector<int32_t> act_int32;
            dwpl_convert_input(act_tile_data, dwpl_input_act_type_, act_int32);

            LOG(INFO) << "dwpl_dwconv act_int32.size() " << act_int32.size() << " " << sc_time_stamp();

            LPU_ASSERT(act_int32.size() == dwpl_kernel_h_ * dwpl_kernel_w_ * dwpl_ic_);
            LPU_ASSERT(weight_int32.size() == dwpl_kernel_h_ * dwpl_kernel_w_ * dwpl_ic_);
            

            std::vector<int32_t> out_int32(dwpl_ic_, 0);

            for (uint32_t c = 0; c < dwpl_ic_; c++) {
                
                int32_t sum = 0;
                
                for (uint32_t i = 0; i < dwpl_kernel_h_; i++) {
                    for (uint32_t j = 0; j < dwpl_kernel_w_; j++) {

                        int32_t tmp = act_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] * weight_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c];
                        sum += tmp;

                        LOG(INFO) << "dwpl_dwconv sum[" << h << "][" << w << "][" << c << "] " << sum << " act_int32" << act_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] << " weight_int32[" << i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c << "] " << weight_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] << " mult " << tmp << " " << sc_time_stamp();
                    
                    #ifdef ENABLE_VERIFY
                        dwconv_act_file_stream << std::hex << (uint32_t)act_tile_data.data[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] << " ";
                        dwconv_weight_file_stream << std::hex << (uint32_t)weight_tile_data.data[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] << " ";
                    #endif
                        // LOG(INFO) << "dwpl_dwconv sum " << sum << " act_int32[" << i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c << "] " << act_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] << " weight_int32[" << i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c << "] " << weight_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c] << " " << sc_time_stamp();
                    }

                    #ifdef ENABLE_VERIFY
                        dwconv_act_file_stream << std::endl;
                        dwconv_weight_file_stream << std::endl;
                    #endif

                }

                out_int32[c] = sum;
            }

            std::vector<LPUFloat1_8_10> results;
            for (uint32_t i = 0; i < out_int32.size(); i++) {
                
                LPUFloat1_8_10 out_float1_8_10 = dwpl_int24_to_fp1_8_10(out_int32[i]);

                LOG(INFO) << "dwpl_dwconv [out_int32][" << h << "][" << w << "][" << i << "] " << std::hex << out_int32[i] << " fp1_8_10 " << std::hex << out_float1_8_10.get_bits() << " " << sc_time_stamp();

                // bias, per channel
                if (dwpl_bias_en_) {
                    uint16_t* bias_int16 = (uint16_t*)(dwpl_bias_data_.data());
                    DWPLFloat16 bias_float16 = DWPLFloat16(bias_int16[i]);
                    LPUFloat1_8_10 bias_float1_8_10 = bias_float16.to_float1_8_10();
                    out_float1_8_10 = out_float1_8_10 + bias_float1_8_10;
                    LOG(INFO) << "dwpl_dwconv [bias][" << h << "][" << w << "][" << i << "] bias_fp16 " << std::hex << bias_float16.get_bits() << " bias_fp1_8_10 " << std::hex << bias_float1_8_10.get_bits() << " add_bias_float1_8_10 " << std::hex << out_float1_8_10.get_bits();
                }

                // relu
                if (dwpl_relu_en_) {
                    if (out_float1_8_10.sign_bit()) {
                        out_float1_8_10 = LPUFloat1_8_10((uint32_t)0);
                    }
                    LOG(INFO) << "dwpl_dwconv [relu][" << h << "][" << w << "][" << i << "] out_float1_8_10 " << std::hex << out_float1_8_10.get_bits() << " " << sc_time_stamp();
                }

                // quant scale
                if (dwpl_quant_per_channel_) {
                    uint16_t* quant_scale_int16 = (uint16_t*)(dwpl_quant_scale_data_.data());
                    DWPLFloat16 quant_scale_float16 = DWPLFloat16(quant_scale_int16[i]);
                    LPUFloat1_8_10 quant_scale_float1_8_10 = quant_scale_float16.to_float1_8_10();

                    out_float1_8_10 = out_float1_8_10 * quant_scale_float1_8_10;

                    LOG(INFO) << "dwpl_dwconv [quant_scale][" << h << "][" << w << "][" << i << "] quant_scale_fp16 " << std::hex << quant_scale_float16.get_bits() << " quant_scale_fp1_8_10 " << std::hex << quant_scale_float1_8_10.get_bits() << " mult_scale_fp1_8_10 " << std::hex << out_float1_8_10.get_bits();
                } else {
                    DWPLFloat16 quant_scale_float16 = DWPLFloat16((uint16_t)dwpl_quant_scale_);
                    LPUFloat1_8_10 quant_scale_float1_8_10 = quant_scale_float16.to_float1_8_10();

                    out_float1_8_10 = out_float1_8_10 * quant_scale_float1_8_10;

                    LOG(INFO) << "dwpl_dwconv [quant_scale][" << h << "][" << w << "][" << i << "] quant_scale_fp16 " << std::hex << quant_scale_float16.get_bits() << " quant_scale_fp1_8_10 " << std::hex << quant_scale_float1_8_10.get_bits() << " mult_scale_fp1_8_10 " << std::hex << out_float1_8_10.get_bits();
                }

                results.push_back(out_float1_8_10);
            }

            StPVPUTileData result_tile_data;
            dwpl_convert_output(results, dwpl_output_type_, result_tile_data, h, w);

            for(uint32_t i = 0; i < result_tile_data.data.size(); i++) {
                LOG(INFO) << "dwpl_dwconv out [results][" << h << "][" << w << "][" << i << "] uint16 " << std::hex << (uint32_t)result_tile_data.data[i];
            }

            result_tile_data.write_unimem_addr = dwpl_output_addr_ + (h * dwpl_ofmp_w_ + w) * dwpl_dst_stride_;
            result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;

            // bool ins_done = (h >= dwpl_ofmp_h_ - 1 && w >= dwpl_ofmp_w_ - 1) && (act_tile_data.is_last_tile);
            // save_result(result_tile_data.data, result_tile_data.write_unimem_addr, ins_done);

            result_tile_fifo_.write(result_tile_data);

        #ifdef ENABLE_VERIFY
            verify_data_[h * dwpl_ofmp_w_ + w].insert(verify_data_[h * dwpl_ofmp_w_ + w].end(), result_tile_data.data.begin(), result_tile_data.data.end());

            LOG(INFO) << "dwpl_dwconv verify_data[" << h << "][" << dwpl_ofmp_w_ << "][" << w << "] size: " << verify_data_[h * dwpl_ofmp_w_ + w].size() << " " << sc_time_stamp();

            if(verify_addr_[h * dwpl_ofmp_w_ + w].size() == 0) {
                verify_addr_[h * dwpl_ofmp_w_ + w].push_back((uint32_t)result_tile_data.write_unimem_addr);
            }
        #endif
        }
    }
}

void LPUPVPU::dwpl_max_pool() {

#ifdef ENABLE_VERIFY
    verify_data_.clear();
    verify_addr_.clear();

    verify_data_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
    verify_addr_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
#endif
    
    for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {

        // uint32_t ih = h * dwpl_stride_h_;

        for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {

            // uint32_t iw = w * dwpl_stride_w_;
            
            StPVPUTileData tile_data = a_tile_fifo_.read();

            std::vector<int32_t> a_int32;
            dwpl_convert_input(tile_data, dwpl_input_act_type_, a_int32);

            LPU_ASSERT(a_int32.size() == dwpl_kernel_h_ * dwpl_kernel_w_ * dwpl_ic_);

            std::vector<int32_t> max_value_vec(dwpl_ic_, std::numeric_limits<int32_t>::min());
            for (uint32_t i = 0; i < dwpl_kernel_h_; i++) {
                for (uint32_t j = 0; j < dwpl_kernel_w_; j++) {
                    for (uint32_t c = 0; c < dwpl_ic_; c++) {
                        max_value_vec[c] = std::max(max_value_vec[c], a_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c]);
                    }
                }
            }

            std::vector<LPUFloat1_8_10> results;
            for (uint32_t i = 0; i < max_value_vec.size(); i++) {

                LPUFloat1_8_10 max_value_float1_8_10 = dwpl_int24_to_fp1_8_10(max_value_vec[i]);

                LOG(INFO) << "dwpl_max_pool [max_value][" << h << "][" << w << "][" << i << "] INT32 " << std::hex << max_value_vec[i] << " FP1_8_10 " << std::hex << max_value_float1_8_10.get_bits();
                
                // relu
                if (dwpl_relu_en_) {
                    if (max_value_float1_8_10.sign_bit()) {
                        max_value_float1_8_10 = LPUFloat1_8_10((uint32_t)0);
                    }
                    LOG(INFO) << "dwpl_max_pool [relu][" << h << "][" << w << "][" << i << "] FP1_8_10 " << std::hex << max_value_float1_8_10.get_bits();
                }

                // quant scale
                DWPLFloat16 quant_scale_float16 = DWPLFloat16((uint16_t)dwpl_quant_scale_);
                LPUFloat1_8_10 quant_scale_float1_8_10 = quant_scale_float16.to_float1_8_10();

                max_value_float1_8_10 = max_value_float1_8_10 * quant_scale_float1_8_10;

                LOG(INFO) << "dwpl_max_pool [quant_scale][" << h << "][" << w << "][" << i << "] scale FP1_8_10 " << std::hex << quant_scale_float1_8_10.get_bits() << " result FP1_8_10 " << std::hex << max_value_float1_8_10.get_bits();

                results.push_back(max_value_float1_8_10);
            }

            // todo 计算时间
            // lpu_wait_cycles(1);

            StPVPUTileData result_tile_data;
            dwpl_convert_output(results, dwpl_output_type_, result_tile_data, h, w);

            result_tile_data.write_unimem_addr = dwpl_output_addr_ + (h * dwpl_ofmp_w_ + w) * dwpl_dst_stride_;
            result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;

            // bool ins_done = (h >= dwpl_ofmp_h_ - 1 && w >= dwpl_ofmp_w_ - 1) && (tile_data.is_last_tile);
            // save_result(result_tile_data.data, result_tile_data.write_unimem_addr, ins_done);

            result_tile_fifo_.write(result_tile_data);

        #ifdef ENABLE_VERIFY
            verify_data_[h * dwpl_ofmp_w_ + w].insert(verify_data_[h * dwpl_ofmp_w_ + w].end(), result_tile_data.data.begin(), result_tile_data.data.end());
            if(verify_addr_[h * dwpl_ofmp_w_ + w].size() == 0) {
                verify_addr_[h * dwpl_ofmp_w_ + w].push_back((uint32_t)result_tile_data.write_unimem_addr);
            }
        #endif

        }
    }
}

void LPUPVPU::dwpl_avg_pool() {

#ifdef ENABLE_VERIFY
    verify_data_.clear();
    verify_addr_.clear();

    verify_data_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
    verify_addr_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
#endif

    for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {

        uint32_t ih = h * dwpl_stride_h_;

        for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {

            uint32_t iw = w * dwpl_stride_w_;
            
            StPVPUTileData tile_data = a_tile_fifo_.read();

            std::vector<int32_t> a_int32;
            dwpl_convert_input(tile_data, dwpl_input_act_type_, a_int32);

            LPU_ASSERT(a_int32.size() == dwpl_kernel_h_ * dwpl_kernel_w_ * dwpl_ic_);

            std::vector<int32_t> sum_value_vec(dwpl_ic_, 0);
            
            for (uint32_t i = 0; i < dwpl_kernel_h_; i++) {
                for (uint32_t j = 0; j < dwpl_kernel_w_; j++) {
                    for (uint32_t c = 0; c < dwpl_ic_; c++) {
                        sum_value_vec[c] += a_int32[i * dwpl_kernel_w_ * dwpl_ic_ + j * dwpl_ic_ + c];
                    }
                }
            }

            std::vector<LPUFloat1_8_10> results;
            for (uint32_t i = 0; i < sum_value_vec.size(); i++) {
                LOG(INFO) << "dwpl_avg_pool [sum_value][" << h << "][" << w << "][" << i << "] INT32 " << std::hex << sum_value_vec[i] << " " << sc_time_stamp();
                // sum_value_vec[i] = sum_value_vec[i] / static_cast<int32_t>(dwpl_kernel_h_ * dwpl_kernel_w_);
                // sum_value_vec[i] = sum_value_vec[i] / dwpl_ic_; // todo, 需要修改

                // LOG(INFO) << "dwpl_avg_pool [mean_value][" << h << "][" << w << "][" << i << "] INT32 " << std::hex << sum_value_vec[i];
                LPUFloat1_8_10 sum_value_float1_8_10 = dwpl_int24_to_fp1_8_10(sum_value_vec[i]);

                LOG(INFO) << "dwpl_avg_pool [int_to_fp1_8_10][" << h << "][" << w << "][" << i << "] FP1_8_10 " << std::hex << sum_value_float1_8_10.get_bits();

                // relu
                if (dwpl_relu_en_) {
                    if (sum_value_float1_8_10.sign_bit()) {
                        sum_value_float1_8_10 = LPUFloat1_8_10((uint32_t)0);
                    }

                    LOG(INFO) << "dwpl_avg_pool [relu][" << h << "][" << w << "][" << i << "] FP1_8_10 " << std::hex << sum_value_float1_8_10.get_bits();
                }

                // quant scale
                DWPLFloat16 quant_scale_float16 = DWPLFloat16((uint16_t)dwpl_quant_scale_);
                LPUFloat1_8_10 quant_scale_float1_8_10 = quant_scale_float16.to_float1_8_10();

                sum_value_float1_8_10 = sum_value_float1_8_10 * quant_scale_float1_8_10;

                LOG(INFO) << "dwpl_avg_pool [quant_scale][" << h << "][" << w << "][" << i << "] sclae FP16 " << std::hex << dwpl_quant_scale_ << " scale FP1_8_10 " << std::hex << quant_scale_float1_8_10.get_bits() << " result FP1_8_10 " << std::hex << sum_value_float1_8_10.get_bits();

                results.push_back(sum_value_float1_8_10);
            }

            StPVPUTileData result_tile_data;
            dwpl_convert_output(results, dwpl_output_type_, result_tile_data, h, w);

            result_tile_data.write_unimem_addr = dwpl_output_addr_ + (h * dwpl_ofmp_w_ + w) * dwpl_dst_stride_;
            result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;

            // LOG(INFO) << "addr " << result_tile_data.write_unimem_addr << " " << dwpl_output_addr_ << " " << ih << " " <<  dwpl_ofmp_w_ << "  " << iw << " " << dwpl_dst_stride_;

            #ifdef ENABLE_VERIFY
                verify_data_[h * dwpl_ofmp_w_ + w].insert(verify_data_[h * dwpl_ofmp_w_ + w].end(), result_tile_data.data.begin(), result_tile_data.data.end());
                if(verify_addr_[h * dwpl_ofmp_w_ + w].size() == 0) {
                    verify_addr_[h * dwpl_ofmp_w_ + w].push_back((uint32_t)result_tile_data.write_unimem_addr);
                }
            #endif

            // bool ins_done = (h >= dwpl_ofmp_h_ - 1 && w >= dwpl_ofmp_w_ - 1) && (tile_data.is_last_tile);
            // save_result(result_tile_data.data, result_tile_data.write_unimem_addr, ins_done);

            // todo 计算时间
            // lpu_wait_cycles(1);

            result_tile_fifo_.write(result_tile_data);

        }
    }
}

void LPUPVPU::dwpl_eltwise_add() {

#ifdef ENABLE_VERIFY
    verify_data_.clear();
    verify_addr_.clear();

    verify_data_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
    verify_addr_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
#endif
    for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {
        for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {
            uint64_t write_unimem_size = 0;
            while (1) {
                StPVPUTileData a_tile_data = a_tile_fifo_.read();
                StPVPUTileData b_tile_data = b_tile_fifo_.read();

                std::vector<int32_t> a_int32;
                dwpl_convert_input(a_tile_data, dwpl_input_act_type_, a_int32);
                std::vector<int32_t> b_int32;
                dwpl_convert_input(b_tile_data, dwpl_input_b_type_, b_int32);

                std::vector<LPUFloat1_8_10> results;

                int32_t scale_a = (int32_t)dwpl_scale_a_;
                int32_t scale_b = (int32_t)dwpl_scale_b_;
                for (uint32_t i = 0; i < a_int32.size(); i++) {

                    int32_t result_int32 = a_int32[i] * scale_a + b_int32[i] * scale_b;


                    LPUFloat1_8_10 result_float1_8_10 = dwpl_int24_to_fp1_8_10(result_int32);

                    LOG(INFO) << " dwpl_eltwise_add fp1_8_10[" << h << "][" << w << "][" << i << "] " << std::hex << result_float1_8_10.get_bits() << " result_int32: " << result_int32 << " a_int32 " << a_int32[i] << " b_int32 " << b_int32[i] << " scale_a " << scale_a << " scale_b " << scale_b << " " << sc_time_stamp();
                    // LOG(INFO) << "fp1_8_10: " << std::hex << result_float1_8_10.get_bits() <<  " result_int32: " << result_int32 << " a_int32[i] " << a_int32[i] << " b_int32[i] " << b_int32[i];

                    // relu
                    if (dwpl_relu_en_) {
                        if (result_float1_8_10.sign_bit()) {
                            result_float1_8_10 = LPUFloat1_8_10((uint32_t)0);
                        }
                    }

                    // quant scale
                    DWPLFloat16 quant_scale_float16 = DWPLFloat16((uint16_t)dwpl_quant_scale_);
                    LPUFloat1_8_10 quant_scale_float1_8_10 = quant_scale_float16.to_float1_8_10();

                    result_float1_8_10 = result_float1_8_10 * quant_scale_float1_8_10;

                    LOG(INFO) << "dwpl_eltwise_add result fp1_8_10[" << h << "][" << w << "][" << i << "] " << std::hex << result_float1_8_10.get_bits() << " quant_scale: " << std::hex << quant_scale_float1_8_10.get_bits() << " " << sc_time_stamp();

                    results.push_back(result_float1_8_10);
                }

                StPVPUTileData result_tile_data;
                dwpl_convert_output(results, dwpl_output_type_, result_tile_data, h, w);

                result_tile_data.write_unimem_addr = dwpl_output_addr_ + h * dwpl_ofmp_w_ * dwpl_dst_stride_ + w * dwpl_dst_stride_ + write_unimem_size;
                result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;

                write_unimem_size += result_tile_data.data.size();

                bool ins_done = (h == dwpl_ofmp_h_ - 1) && (w == dwpl_ofmp_w_ - 1) && (a_tile_data.is_last_tile);
                // save_result(result_tile_data.data, result_tile_data.write_unimem_addr, ins_done);

                #ifdef ENABLE_VERIFY
                    verify_data_[h * dwpl_ofmp_w_ + w].insert(verify_data_[h * dwpl_ofmp_w_ + w].end(), result_tile_data.data.begin(), result_tile_data.data.end());
                    if(verify_addr_[h * dwpl_ofmp_w_ + w].size() == 0) {
                        verify_addr_[h * dwpl_ofmp_w_ + w].push_back((uint32_t)result_tile_data.write_unimem_addr);
                    }
                #endif

                result_tile_fifo_.write(result_tile_data);

                if (a_tile_data.is_last_tile) {
                    break;
                }
            }
        }
    }
}

void LPUPVPU::dwpl_eltwise_mul() {

#ifdef ENABLE_VERIFY
    verify_data_.clear();
    verify_addr_.clear();

    verify_data_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
    verify_addr_.resize(dwpl_ofmp_h_ * dwpl_ofmp_w_);
#endif

    for (uint32_t h = 0; h < dwpl_ofmp_h_; h++) {
        for (uint32_t w = 0; w < dwpl_ofmp_w_; w++) {
            uint64_t write_unimem_size = 0;
            while (1) {
                StPVPUTileData a_tile_data = a_tile_fifo_.read();
                StPVPUTileData b_tile_data = b_tile_fifo_.read();

                std::vector<int32_t> a_int32;
                dwpl_convert_input(a_tile_data, dwpl_input_act_type_, a_int32);
                std::vector<int32_t> b_int32;
                dwpl_convert_input(b_tile_data, dwpl_input_b_type_, b_int32);

                std::vector<LPUFloat1_8_10> results;
                for (uint32_t i = 0; i < a_int32.size(); i++) {

                    int32_t result_int32 = a_int32[i] * b_int32[i];
                    LPUFloat1_8_10 result_float1_8_10 = dwpl_int24_to_fp1_8_10(result_int32);

                    LOG(INFO) << "dwpl_eltwise_mul result fp1_8_10[" << h << "][" << w << "][" << i << "] " << std::hex << result_float1_8_10.get_bits() << " result_int32: " << result_int32 << " a_int32 " << a_int32[i] << " b_int32 " << b_int32[i];

                    // relu
                    if (dwpl_relu_en_) {
                        if (result_float1_8_10.sign_bit()) {
                            result_float1_8_10 = LPUFloat1_8_10((uint32_t)0);
                        }
                    }

                    // quant scale
                    DWPLFloat16 quant_scale_float16 = DWPLFloat16((uint16_t)dwpl_quant_scale_);
                    LPUFloat1_8_10 quant_scale_float1_8_10 = quant_scale_float16.to_float1_8_10();

                    result_float1_8_10 = result_float1_8_10 * quant_scale_float1_8_10;

                    LOG(INFO) << "dwpl_eltwise_mul result fp1_8_10[" << h << "][" << w << "][" << i << "] " << std::hex << result_float1_8_10.get_bits() << " quant_scale: " << std::hex << quant_scale_float1_8_10.get_bits();

                    results.push_back(result_float1_8_10);
                }

                StPVPUTileData result_tile_data;
                dwpl_convert_output(results, dwpl_output_type_, result_tile_data, h, w);

                result_tile_data.write_unimem_addr = dwpl_output_addr_ + h * dwpl_ofmp_w_ * dwpl_dst_stride_ + w * dwpl_dst_stride_ + write_unimem_size;
                result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
                write_unimem_size += result_tile_data.data.size();

                bool ins_done = (h == dwpl_ofmp_h_ - 1) && (w == dwpl_ofmp_w_ - 1) && (a_tile_data.is_last_tile);
                // save_result(result_tile_data.data, result_tile_data.write_unimem_addr, ins_done);

                #ifdef ENABLE_VERIFY
                    verify_data_[h * dwpl_ofmp_w_ + w].insert(verify_data_[h * dwpl_ofmp_w_ + w].end(), result_tile_data.data.begin(), result_tile_data.data.end());
                    if(verify_addr_[h * dwpl_ofmp_w_ + w].size() == 0) {
                        verify_addr_[h * dwpl_ofmp_w_ + w].push_back((uint32_t)result_tile_data.write_unimem_addr);
                    }
                #endif

                result_tile_fifo_.write(result_tile_data);

                if (a_tile_data.is_last_tile) {
                    break;
                }
            }
        }
    }

}

void LPUPVPU::dwpl_convert_input(StPVPUTileData& data, uint32_t type, std::vector<int32_t>& data_int32) {
    switch (type) {
        case DWPL_TYPE_INT8: {
            int8_t * in_int8 = (int8_t *) data.data.data();
            for (uint32_t i = 0; i < data.data.size() / sizeof(int8_t); i++) {
                data_int32.push_back(in_int8[i]);
            }
            break;
        }
        case DWPL_TYPE_UINT8: {
            uint8_t * in_uint8 = (uint8_t *) data.data.data();
            for (uint32_t i = 0; i < data.data.size() / sizeof(uint8_t); i++) {
                data_int32.push_back(in_uint8[i]);
            }
            break;
        }
        default:
            LOG(FATAL) << "Unsupported input type: " << type;
            break;
    }
}

void LPUPVPU::dwpl_convert_output(std::vector<LPUFloat1_8_10>& data_float1_8_10, uint32_t type, StPVPUTileData& out_data, uint32_t h=0, uint32_t w=0) {
    switch (type) {
        case DWPL_TYPE_INT8: {
            out_data.data.resize(data_float1_8_10.size() * sizeof(int8_t));
            int8_t * out_int8 = (int8_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float1_8_10.size(); i++) {
                int32_t clamped = std::max(-128, std::min(127, data_float1_8_10[i].to_int32()));
                out_int8[i] = static_cast<int8_t>(clamped);
                LOG(INFO) << "dwpl_convert_output int8[" << h << "][" << w << "][" << i << "] " << std::hex << (uint16_t)out_int8[i];
            }
            break;
        }
        case DWPL_TYPE_UINT8: {
            out_data.data.resize(data_float1_8_10.size() * sizeof(uint8_t));
            uint8_t * out_uint8 = (uint8_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float1_8_10.size(); i++) {
                int32_t clamped = std::max(0, std::min(255, data_float1_8_10[i].to_int32()));
                out_uint8[i] = static_cast<uint8_t>(clamped);
                LOG(INFO) << "dwpl_convert_output uint8[" << h << "][" << w << "][" << i << "] " << std::hex << (uint16_t)out_uint8[i];
            }
            break;
        }
        case DWPL_TYPE_FP16: {
            out_data.data.resize(data_float1_8_10.size() * sizeof(uint16_t));
            uint16_t * out_uint16 = (uint16_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float1_8_10.size(); i++) {
                out_uint16[i] = (uint16_t)(data_float1_8_10[i].to_fp16(false).get_bits());  // todo 需要修改
            }

            break;
        }
        default:
            LOG(FATAL) << "Unsupported output type: " << type;
            break;
    }
}

void LPUPVPU::convert_input(StPVPUTileData& data, uint32_t type, std::vector<PVPUFloat32>& data_float32) {
    switch (type) {
        case PVPU_INPUT_A_TYPE_FP16: {
            uint16_t * in_uint16 = (uint16_t *) data.data.data();
            for (uint32_t i = 0; i < data.data.size() / sizeof(uint16_t); i++) {
                // LPUFloat16 tmp_float16 = LPUFloat16(in_uint16[i]);
                // if(tmp_float16.is_nan()) {
                //     LOG(FATAL) << "convert_input fp16[" << i << "]: " << std::hex << in_uint16[i] << " is nan";
                // }
                data_float32.push_back(PVPUFloat32(LPUFloat16(in_uint16[i]).to_float32(true)));
            }
            break;
        }
        case PVPU_INPUT_A_TYPE_FP32: {
            auto in_uint32 = (uint32_t *) data.data.data();
            for (uint32_t i = 0; i < data.data.size() / sizeof(uint32_t); i++) {
                data_float32.push_back(PVPUFloat32(in_uint32[i]));
            }
            break;
        }
        case PVPU_INPUT_A_TYPE_BF16: {
            uint16_t * in_uint16 = (uint16_t *) data.data.data();
            for (uint32_t i = 0; i < data.data.size() / sizeof(uint16_t); i++) {
                data_float32.push_back(PVPUFloat32(LPUBFloat16(in_uint16[i]).to_float32(false)));
                // LOG(INFO) << "convert_input bf16[" << i << "]: " << std::hex << in_uint16[i] << " data_float32[" << i << "]: " << std::hex << data_float32[i].get_bits();
            }
            break;
        }
        default:
            LOG(FATAL) << "Unsupported input type: " << type;
            break;
    }
}

void LPUPVPU::convert_output(std::vector<PVPUFloat32>& data_float32, uint32_t type, StPVPUTileData& out_data, PVPUFloat32 scale=PVPUFloat32(1.0f)) {
    switch (type) {
        case PVPU_OUTPUT_TYPE_FP16: {
            out_data.data.resize(data_float32.size() * sizeof(uint16_t));
            auto out_uint16 = (uint16_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float32.size(); i++) {
                out_uint16[i] = data_float32[i].to_float16_bits();
                LOG(INFO) << "convert_output fp16[" << i << "]: " << std::hex << out_uint16[i] << " data_float32[" << i << "]: " << std::hex << data_float32[i].get_bits();
            }
            break;
        }
        case PVPU_OUTPUT_TYPE_INT8: {
            out_data.data.resize(data_float32.size() * sizeof(int8_t));
            auto out_int8 = (int8_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float32.size(); i++) {
                if(quant_model_ == PVPU_QUANT_TYPE_STATIC) {
                    out_int8[i] = (data_float32[i] * scale).to_int8();
                }else {
                    out_int8[i] = (data_float32[i] / scale + PVPUFloat32((uint32_t)0)).to_int8();
                }
                LOG(INFO) << "convert_output int8[" << i << "]: " << std::hex << (uint32_t)out_int8[i] << " data_float32[" << i << "]: " << std::hex << data_float32[i].get_bits() << " scale: " << std::hex << scale.get_bits() << " div " << (data_float32[i] / scale).get_bits();
            }
            break;
        }
        case PVPU_OUTPUT_TYPE_FP8: {
            out_data.data.resize(data_float32.size() * sizeof(uint8_t));
            auto out_uint8 = (uint8_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float32.size(); i++) {
                if(quant_model_ == PVPU_QUANT_TYPE_STATIC) {
                    out_uint8[i] = ((data_float32[i] * scale).to_fp8e4m3()).get_bits();
                }else {
                    out_uint8[i] = ((data_float32[i] / scale + PVPUFloat32((uint32_t)0)).to_fp8e4m3()).get_bits();
                }
                // LOG(INFO) << "convert_output fp8[" << i << "]: " << std::hex << (uint32_t)out_uint8[i] << " data_float32[" << i << "]: " << std::hex << data_float32[i].get_bits() << " scale: " << std::hex << scale.get_bits() << " div " << (data_float32[i] / scale).get_bits();
            }
            break;
        }
        case PVPU_OUTPUT_TYPE_FP32: {
            out_data.data.resize(data_float32.size() * sizeof(uint32_t));
            auto out_uint32 = (uint32_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float32.size(); i++) {
                out_uint32[i] = data_float32[i].get_bits();
            }
            break;
        }
        case PVPU_OUTPUT_TYPE_INT16: {
            out_data.data.resize(data_float32.size() * sizeof(int16_t));
            auto out_int16 = (int16_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float32.size(); i++) {
                if(quant_model_ == PVPU_QUANT_TYPE_STATIC) {
                    out_int16[i] = (data_float32[i] * scale).to_int16();
                }else {
                    out_int16[i] = (data_float32[i] / scale + PVPUFloat32((uint32_t)0)).to_int16();
                }
                // LOG(INFO) << "convert_output int16[" << i << "]: " << std::hex << out_int16[i] << " data_float32[" << i << "]: " << std::hex << data_float32[i].get_bits() << " scale: " << std::hex << scale.get_bits() << " div " << (data_float32[i] / scale).get_bits();
            }
            break;
        }
        case PVPU_OUTPUT_TYPE_UINT8: {
            out_data.data.resize(data_float32.size() * sizeof(uint8_t));
            auto out_uint8 = (uint8_t *) out_data.data.data();
            for (uint32_t i = 0; i < data_float32.size(); i++) {
                if(quant_model_ == PVPU_QUANT_TYPE_STATIC) {
                    out_uint8[i] = (data_float32[i] * scale).to_uint8();
                }else {
                    out_uint8[i] = (data_float32[i] / scale + PVPUFloat32((uint32_t)0)).to_uint8();
                }
            }
            break;
        }
        default:
            LOG(FATAL) << "Unsupported output type: " << type;
    }
}

void LPUPVPU::op_convert() {

    for (uint32_t bz = 0; bz < batch_; bz++) { 

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {

            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            for(auto &in : a_float32) {
                if (abs_max < in.abs()) {
                    abs_max = in.abs();
                }
            }
            
            StPVPUTileData result_tile_data;
            send_to_write(a_float32, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_topk() {

    uint32_t val_offset =0;
    uint32_t index_offset =0;

    for (uint32_t bz = 0; bz < batch_; bz++) {
        uint64_t write_unimem_size = 0;

        PVPUTopK topk(topk_, input_type_);

        std::vector<uint8_t> topk_val;
        std::vector<uint32_t> topk_index;

        uint32_t tile_count = 0;
        while (1) {

            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            topk.add_items(a_tile_data.data);
            for(uint32_t i = 0; i < a_tile_data.data.size(); i++) {
                LOG(WARNING) << " topk[" << bz << "][" << tile_count << "][" << i << "]: " << std::hex << (uint32_t)a_tile_data.data[i];
                tile_count++;
            }

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        topk.get_value_idx(topk_val, topk_index);

        StPVPUTileData val_tile;
        val_tile.write_unimem_addr = output_addr_ + val_offset;
        val_tile.addr_type = UNIMEM_ADDR_TYPE_COMM;
        val_tile.data = topk_val;
        result_tile_fifo_.write(val_tile);

        for(uint32_t i = 0; i < topk_val.size(); i++) {
            LOG(WARNING) << " topk_val[" << bz << "][" << i << "]: " << std::hex << (uint32_t)topk_val[i];
        }
        for(uint32_t i = 0; i < topk_index.size(); i++) {
            LOG(WARNING) << " topk_index[" << bz << "][" << i << "]: " << std::hex << topk_index[i];
        }

        StPVPUTileData index_tile;
        index_tile.write_unimem_addr = out_scale_addr_ + index_offset;
        index_tile.addr_type = UNIMEM_ADDR_TYPE_COMM;

        std::vector<uint8_t> index_data(topk_index.size() * sizeof(uint32_t));
        memcpy(index_data.data(), topk_index.data(), topk_index.size() * sizeof(uint32_t));
        index_tile.data = index_data;
        result_tile_fifo_.write(index_tile);

        val_offset += topk_val.size();
        index_offset += index_data.size();

    #ifdef ENABLE_VERIFY
        result_data_.push_back(topk_val);
        result_addr_.push_back(val_tile.write_unimem_addr);
        meta_data_.insert(meta_data_.end(), index_data.begin(), index_data.end());
        meta_addr_.push_back(index_tile.write_unimem_addr);
    #endif

    }
}

void LPUPVPU::op_leaky_relu() {

    LOG(WARNING) << "op_leaky_relu";

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> leaky_relu_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 res = a_float32[i] > PVPUFloat32(uint32_t(0)) ? a_float32[i] : a_float32[i] * mult1_mult_param_ + PVPUFloat32(uint32_t(0));

                LOG(INFO) << "bz: " << bz << " i: " << i << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits() << " res: " << std::hex << res.get_bits();
                leaky_relu_out.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
            }

            StPVPUTileData result_tile_data;
            send_to_write(leaky_relu_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_acc() {
    
    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;
        std::vector<PVPUFloat32> acc_sum(1, PVPUFloat32(uint32_t(0)));

        // for verify
        uint32_t result_addr = out_scale_addr_ + bz * sizeof(float);
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(1, PVPU_OUTPUT_TYPE_FP32),0u); // todo 只能是fp32？
        uint32_t offset = 0;

        LPUFloatACC k_sum_acc;
        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            LOG(INFO) << "acc[" << bz << "]: "<< a_float32.size();

            // todo 累加和计算
            LPUFloatTreeACC tile_acc(a_float32);
            PVPUFloat32 tile_sum = tile_acc.GetSum();

            k_sum_acc.Push(tile_sum);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        acc_sum[0] = k_sum_acc.GetSum();

        //todo 累加没有量化？
        StPVPUTileData result_tile_data;
        send_to_write(acc_sum, bz, write_unimem_size, result_tile_data, verify_data, offset);

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            StPVPURes res;
            res.batch = batch_;
            res.k = LPU::get_pvpu_out_size(1, PVPU_OUTPUT_TYPE_FP32);
            res.op = PVPU_OP_ACC;
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(res));
        }
    }
}

void LPUPVPU::op_max() {

    for (uint32_t bz = 0; bz < batch_; bz++) {
        
        uint64_t write_unimem_size = 0;
        // todo 默认起最大值
        std::vector<PVPUFloat32> max_value(1, PVPUFloat32(uint32_t(0xff7fffff)));

        // for verify
        // uint32_t result_addr = output_addr_ + bz * output_stride_;
        uint32_t result_addr = out_scale_addr_ + bz * sizeof(float);
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(1, PVPU_OUTPUT_TYPE_FP32),0u); // todo 只能是fp32？
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            PVPUFloat32 cur_max = *std::max_element(a_float32.begin(), a_float32.end());
            if (cur_max > max_value[0]) {
                max_value[0] = cur_max;
                if((max_value)[0].get_bits() == 0x80000000) {
                    max_value[0] = PVPUFloat32((uint32_t)0);
                }
            }

            // for(uint32_t i = 0; i < a_float32.size(); i++) {
            //     LOG(INFO) << "max[" << bz << "][" << i << "]: "<< std::hex << a_float32[i].get_bits();
            // }
            
            // LOG(INFO) << "max[" << bz << "]: "<< std::hex << max_value[0].get_bits();

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        StPVPUTileData result_tile_data;
        send_to_write(max_value, bz, write_unimem_size, result_tile_data, verify_data, offset);

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            StPVPURes res;
            res.batch = batch_;
            res.k = LPU::get_pvpu_out_size(1, PVPU_OUTPUT_TYPE_FP32);
            res.op = PVPU_OP_MAX;
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(res));
        }
    }
}

void LPUPVPU::op_abs_max() {

    for (uint32_t bz = 0; bz < batch_; bz++) {
        
        uint64_t write_unimem_size = 0;
        //todo 最小非规格数
        std::vector<PVPUFloat32> abs_max_value(1, PVPUFloat32(uint32_t(0x00000000)));

        // for verify
        uint32_t result_addr = out_scale_addr_ + bz * sizeof(float);
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(1, PVPU_OUTPUT_TYPE_FP32),0u); // todo 只能是fp32？
        uint32_t offset = 0;

        while (1) {
            
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            PVPUFloat32 cur_abs_max = *std::max_element(a_float32.begin(), a_float32.end(), [](PVPUFloat32 a, PVPUFloat32 b) {
                return a.abs() < b.abs();
            });

            if (cur_abs_max.abs() > abs_max_value[0]) {
                abs_max_value[0] = cur_abs_max.abs();
            }

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        StPVPUTileData result_tile_data;
        send_to_write(abs_max_value, bz, write_unimem_size, result_tile_data, verify_data, offset);

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            StPVPURes res;
            res.batch = batch_;
            res.k = LPU::get_pvpu_out_size(1, PVPU_OUTPUT_TYPE_FP32);
            res.op = PVPU_OP_ABS_MAX;
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(res));
        }
    }
}

void LPUPVPU::op_rmsnorm() {

    std::vector<PVPUFloat32> square_sum_sqrt_vec(batch_, PVPUFloat32(uint32_t(0)));

    // 1. 计算均方根
    for (uint32_t bz = 0; bz < batch_; bz++) {

        LPUFloatACC k_square_sum_acc;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> tile_square_float32;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                tile_square_float32.push_back(a_float32[i] * a_float32[i]);
                LOG(INFO) << "rmsnorm tile_square_float32[" << bz << "][" << i << "]: "<< std::hex << tile_square_float32[i].get_bits() << " a_float32[" << bz << "][" << i << "]: "<< std::hex << a_float32[i].get_bits();
            }

            LPUFloatTreeACC tile_acc(tile_square_float32);
            PVPUFloat32 tile_sum = tile_acc.GetSum();
            k_square_sum_acc.Push(tile_sum);
            LOG(INFO) << "rmsnorm tile_sum[" << bz << "]: "<< std::hex << tile_sum.get_bits();

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        PVPUFloat32 k_square_sum = k_square_sum_acc.GetSum();

        // todo epsilon
        PVPUFloat32 epsilon = acc_add_param_;
        PVPUFloat32 k_square_sum_sqrt = (k_square_sum / k_ + epsilon).sqrt();

        square_sum_sqrt_vec[bz] = k_square_sum_sqrt;

        LOG(INFO) << "rmsnorm k_square_sum_sqrt[" << bz << "]: "<< std::hex << k_square_sum_sqrt.get_bits() << " k_square_sum: " << std::hex << k_square_sum.get_bits() << " epsilon: " \
        << std::hex << epsilon.get_bits() << " k_square_sum / k_: " << std::hex << (k_square_sum / k_).get_bits() << " k_square_sum / k_ + epsilon " << (k_square_sum / k_ + epsilon) .get_bits();

        // todo 中间结果保存到meta buffer？
        // StPVPUTileData result_tile_data;)
        // result_tile_data.write_unimem_addr = out_meta_addr_ + write_unimem_size;
        // result_tile_data.addr_type = UNIMEM_ADDR_TYPE_META;
        
        // result_tile_data.data.resize(sizeof(uint32_t));
        // uint32_t out_uint32 = (uint32_t) k_square_sum_sqrt.get_bits();
        // memcpy(result_tile_data.data.data(), &out_uint32, sizeof(uint32_t));
        // result_tile_fifo_.write(result_tile_data);

        // write_unimem_size += result_tile_data.data.size();
    }

    // 2. 归一化
    set_last_step_rw_type(true);
    read_a_trigger_.notify();

    for (uint32_t bz = 0; bz < batch_; bz++) {
        
        read_b_trigger_.notify();

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {

            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);

            PVPUFloat32 k_square_sum_sqrt = square_sum_sqrt_vec[bz];
            std::vector<PVPUFloat32> norm_float32;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 nume = a_float32[i] / k_square_sum_sqrt;
                PVPUFloat32 out = nume * b_float32[i] + PVPUFloat32(uint32_t(0));
                norm_float32.push_back(out);

                if (abs_max < out.abs()) {
                    abs_max = out.abs();
                }
            }

            StPVPUTileData result_tile_data;
            send_to_write(norm_float32, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_layernorm() {

    std::vector<PVPUFloat32> square_sum_mean_sqrt_vec(batch_, PVPUFloat32(uint32_t(0)));
    std::vector<PVPUFloat32> mean_vec(batch_, PVPUFloat32(uint32_t(0)));

    // 1. 计算均值
    for (uint32_t bz = 0; bz < batch_; bz++) {

        LPUFloatACC k_sum_acc;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            LPUFloatTreeACC tile_acc(a_float32);
            PVPUFloat32 tile_sum = tile_acc.GetSum();
            k_sum_acc.Push(tile_sum);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        // todo epsilon,是加还是减法？
        // PVPUFloat32 epsilon = acc_add_param_;
        mean_vec[bz] = k_sum_acc.GetSum() / k_;
        
        LOG(INFO) << "layernorm mean_vec[" << bz << "]: "<< std::hex << mean_vec[bz].get_bits();
    }


    // 2. 计算分母
    read_a_trigger_.notify();
    for (uint32_t bz = 0; bz < batch_; bz++) {

        LPUFloatACC k_square_sum_acc;


        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            for(uint32_t i = 0; i < a_tile_data.data.size(); i++) {
                LOG(INFO) << "layernorm a_tile_data.data[" << bz << "][" << i << "]: " << std::hex << (uint32_t)a_tile_data.data[i];
            }

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> tile_square_float32;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                tile_square_float32.push_back((a_float32[i] - mean_vec[bz]) * (a_float32[i] - mean_vec[bz]));
            }

            LPUFloatTreeACC tile_square_acc(tile_square_float32);
            PVPUFloat32 tile_square_sum = tile_square_acc.GetSum();
            LOG(INFO) << "layernorm tile_square_sum[" << bz << "]: "<< std::hex << tile_square_sum.get_bits();
            k_square_sum_acc.Push(tile_square_sum);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        PVPUFloat32 epsilon = acc_add_param_;
        square_sum_mean_sqrt_vec[bz] = (k_square_sum_acc.GetSum() / k_ + epsilon).sqrt();

        LOG(INFO) << "layernorm square_sum_mean_sqrt_vec[" << bz << "]: "<< std::hex << square_sum_mean_sqrt_vec[bz].get_bits();
        LOG(INFO) << "layernorm square_sum_mean[" << bz << "]: "<< std::hex << (k_square_sum_acc.GetSum() / k_  + epsilon - mean_vec[bz] * mean_vec[bz]).get_bits();
        LOG(INFO) << "layernorm k_square_sum_acc[" << bz << "]: "<< std::hex << k_square_sum_acc.GetSum().get_bits();
    }

    // 3. 归一化
    set_last_step_rw_type(true);
    read_a_trigger_.notify();

    for (uint32_t bz = 0; bz < batch_; bz++) {

        read_b_trigger_.notify();

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {

            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);

            for(uint32_t i = 0; i < b_float32.size(); i++) {
                LOG(INFO) << "layernorm b_float32[" << bz << "][" << i << "]: " << std::hex << b_float32[i].get_bits();
            }

            PVPUFloat32 square_sum_mean_sqrt = square_sum_mean_sqrt_vec[bz];
            PVPUFloat32 mean = mean_vec[bz];

            std::vector<PVPUFloat32> norm_float32;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 nume = (a_float32[i] - mean) / square_sum_mean_sqrt;
                PVPUFloat32 out = nume * b_float32[i] + PVPUFloat32(0.0f);
                norm_float32.push_back(out);

                LOG(INFO) << "layernorm nume[" << bz << "][" << i << "]: "<< std::hex <<  (a_float32[i] - mean).get_bits();
                LOG(INFO) << "layernorm out[" << bz << "][" << i << "]: "<< std::hex << out.get_bits();

                if (abs_max < out.abs()) {
                    abs_max = out.abs();
                }
            }
            
            StPVPUTileData result_tile_data;
            send_to_write(norm_float32, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

// todo softmax由指令配置
void LPUPVPU::op_safe_softmax() {

    // uint64_t max_value_addr = out_meta_addr_;
    // uint64_t exp_addr = max_value_addr + sizeof(uint32_t);
    // uint64_t sum_addr = exp_addr;

    // step1: 求max
    std::vector<PVPUFloat32> max_value_vec(batch_, PVPUFloat32(uint32_t(0xff7fffff))); // todo 保存到metabuffer
    for (uint32_t bz = 0; bz < batch_; bz++) { 

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);
            
            // StPVPUTileData result_tile_data;
            // result_tile_data.write_unimem_addr = output_addr_ + write_unimem_size;
            // convert_output(a_float32, output_type_, result_tile_data);

            PVPUFloat32 cur_max = *std::max_element(a_float32.begin(), a_float32.end());
            if (cur_max > max_value_vec[bz]) {
                max_value_vec[bz] = cur_max;
            }   

            if (a_tile_data.is_last_tile) {
                break;
            }
        }
    }

    for (uint32_t bz = 0; bz < batch_; bz++) {
        LOG(INFO) << "softmax max_value_vec[" << bz << "]: "<< std::hex << max_value_vec[bz].get_bits();
    }

    // step2: 求exp和sum
    set_safe_softmax_rw_type();
    read_a_trigger_.notify();
    std::vector<PVPUFloat32> exp_sum_vec(batch_, PVPUFloat32(uint32_t(0))); // todo 保存到metabuffer
    
    for (uint32_t bz = 0; bz < batch_; bz++) {
        
        LPUFloatACC exp_sum_acc;
        StPVPUTileData result_tile_data;
        uint64_t write_unimem_size = 0;
        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> exp_float32;
            std::vector<uint8_t> exp_float32_uint8(a_float32.size() * 4, 0);
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 tmp_exp = (a_float32[i] - max_value_vec[bz]).exp();
                exp_float32.push_back(tmp_exp);

                uint32_t tmp_exp_bits = tmp_exp.get_bits();
                memcpy(exp_float32_uint8.data() + i * 4, &tmp_exp_bits, 4);
                // LOG(INFO) << "softmax exp_float32[" << bz << "][" << i << "]: " << std::hex << tmp_exp.get_bits();

            }

            // exp计算结果写出到tmp
            result_tile_data.write_unimem_addr = tmp_addr_ + bz * tmp_stride_ + write_unimem_size;
            result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
            result_tile_data.data = exp_float32_uint8;
            write_unimem_size += result_tile_data.data.size();
            result_tile_fifo_.write(result_tile_data);

            // LOG(WARNING) << "softmax write_unimem_size: " << exp_float32_uint8.size() << " result_tile_data.write_unimem_addr: " << result_tile_data.write_unimem_addr << " tmp_stride_: " << tmp_stride_;

            // todo 累加和计算
            LPUFloatTreeACC tree_acc(exp_float32);
            PVPUFloat32 exp_sum = tree_acc.GetSum();
            exp_sum_acc.Push(exp_sum);

            if (a_tile_data.is_last_tile) { 
                break;
            }
        }

        exp_sum_vec[bz] = exp_sum_acc.GetSum();
    }

    lpu_wait_cycles(2);

    for (uint32_t bz = 0; bz < batch_; bz++) {
        LOG(INFO) << "softmax exp_sum_vec[" << bz << "]: " << std::hex << exp_sum_vec[bz].get_bits();
    }

    // step3: 求exp/sum
    read_data_type_ = PVPU_INPUT_A_TYPE_FP32;
    set_last_step_rw_type(false);
    read_tmp_trigger_.notify();

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, PVPU_INPUT_A_TYPE_FP32, a_float32);

            std::vector<PVPUFloat32> div_float32;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                // PVPUFloat32 res = (a_float32[i] - max_value_vec[bz]).exp();
                PVPUFloat32 res = a_float32[i];
                LOG(INFO) << "softmax a_float32[" << bz << "][" << i << "]: " << std::hex << res.get_bits() << " , exp_sum_vec[" << bz << "]: " << exp_sum_vec[bz].get_bits();
                res = res / exp_sum_vec[bz] + PVPUFloat32(uint32_t(0)); 
                div_float32.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }

                // LOG(INFO) << "bz: " << bz << " i: " << i << " res: " << std::hex << res.get_bits() << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits() << " abs_max: " << std::hex << abs_max.get_bits();
            }

            StPVPUTileData result_tile_data;
            send_to_write(div_float32, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
        LOG(INFO) << "abs_max: " << std::hex << (uint32_t)abs_max.get_bits();
    }

}

void LPUPVPU::op_attention_softmax() {
    
    // step1: max由mm计算
    
    // step2: 计算exp和sum
    std::vector<uint8_t> meta_data;
    if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP32) {
        meta_data.resize(batch_ * sizeof(uint32_t));
    } else if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP16) {
        meta_data.resize(batch_ * sizeof(uint16_t));
    } else {
        LOG(FATAL) << "op_attention_softmax: invalid out_scale_type: " << out_scale_type_;
    }

    std::vector<uint32_t> meta_addr(batch_);

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0; 

        // todo get from unimem
        // PVPUFloat32 max_value(uint32_t(0xff7fffff));
        // uint32_t max_value_uint32 = 0;
        // DummyMetaBuffer::get_instance().read(in_max_addr_ + bz * sizeof(uint32_t), (uint8_t*)&max_value_uint32, sizeof(uint32_t));
        // PVPUFloat32 max_value(max_value_uint32);

        PVPUFloat32 total_sum(uint32_t(0));

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        LPUFloatACC total_sum_acc;
        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> exp_float32;
            for (uint32_t i = 0; i < a_float32.size(); i++) {

                PVPUFloat32 res = (a_float32[i] - max_value_vec_[bz]).exp();
                exp_float32.push_back(res);

                LOG(INFO) << "attention softmax res[" << bz << "][" << i << "]: "  << std::hex << res.get_bits() << " , a_float32[" << bz << "][" << i << "]: " << a_float32[i].get_bits() << " , max_value_vec[" << bz << "]: " << max_value_vec_[bz].get_bits();

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
            }

            LPUFloatTreeACC tree_acc(exp_float32);
            PVPUFloat32 exp_sum = tree_acc.GetSum();
            total_sum_acc.Push(exp_sum);
            

            // attention softmax 必须量化输出
            StPVPUTileData result_tile_data;
            PVPUFloat32 scale(1.0f);
            if (output_type_ == PVPU_OUTPUT_TYPE_INT8) {
                scale = PVPUFloat32(1.0f * 127);
            }
            else if (output_type_ == PVPU_OUTPUT_TYPE_INT16) {
                scale = PVPUFloat32(1.0f * 32767);
            } else if (output_type_ == PVPU_OUTPUT_TYPE_FP8) {
                scale = PVPUFloat32(1.0f * 480.0f);
            } else if (output_type_ == PVPU_OUTPUT_TYPE_UINT8) {
                scale = PVPUFloat32(1.0f * 255);
            } else {
                LOG(FATAL) << "op_attention_softmax: invalid output_type: " << output_type_;
            }
            
            LOG(INFO) << "cur_sum[" << bz << "]: " << std::hex << exp_sum.get_bits();

            send_to_write(exp_float32, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        total_sum = total_sum_acc.GetSum();

        LOG(INFO) << "total_sum[" << bz << "]: " << std::hex << total_sum.get_bits();

        // save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        
        // 保存 scale 到 unimem
        if (quant_model_ == PVPU_QUANT_TYPE_DYNAMIC) {
            PVPUFloat32 scale_out(1.0f);
            if (output_type_ == PVPU_OUTPUT_TYPE_INT8) {
                scale_out = PVPUFloat32(1.0f / 127);
            } else if (output_type_ == PVPU_OUTPUT_TYPE_INT16) {
                scale_out = PVPUFloat32(1.0f / 32767);
            } else if (output_type_ == PVPU_OUTPUT_TYPE_FP8) {
                scale_out = PVPUFloat32(1.0f / 480.0f);
            } else if (output_type_ == PVPU_OUTPUT_TYPE_UINT8) {
                scale_out = PVPUFloat32(1.0f / 255);
            } else {
                LOG(FATAL) << "op_attention_softmax: invalid output_type: " << output_type_;
            }

            // scale_out = PVPUFloat32(1.0f)/scale_out;
            scale_out = scale_out/total_sum;
            uint32_t total_sum_uint32 = (uint32_t) (scale_out).get_bits();
            uint16_t total_sum_uint16 = (uint16_t) (scale_out).to_float16_bits();

            LOG(INFO) << "total_sum_uint32: " << std::hex << total_sum_uint32 << " , scale_out: " << std::hex << scale_out.get_bits() << " , total_sum_uint16: " << std::hex << total_sum_uint16;

            StPVPUTileData result_sum_data;
            
            if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP32) {
                result_sum_data.data.resize (sizeof(uint32_t));
                memcpy(result_sum_data.data.data(), &total_sum_uint32, sizeof(uint32_t));
                result_sum_data.write_unimem_addr = out_scale_addr_ + bz * sizeof(uint32_t);
            } else if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP16) {
                result_sum_data.data.resize (sizeof(uint16_t));
                memcpy(result_sum_data.data.data(), &total_sum_uint16, sizeof(uint16_t));
                result_sum_data.write_unimem_addr = out_scale_addr_ + bz * sizeof(uint16_t);
            } else {
                LOG(FATAL) << "op_attention_softmax: invalid out_scale_type: " << out_scale_type_;
            }

            result_sum_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
            result_tile_fifo_.write(result_sum_data);
            
            if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP32) {
                memcpy(&meta_data[bz*sizeof(uint32_t)], &total_sum_uint32, sizeof(uint32_t));
            } else if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP16) {
                memcpy(&meta_data[bz*sizeof(uint16_t)], &total_sum_uint16, sizeof(uint16_t));
            } else {
                LOG(FATAL) << "op_attention_softmax: invalid out_scale_type: " << out_scale_type_;
            }

            meta_addr[bz] = out_scale_addr_ + bz * sizeof(uint32_t);

            std::shared_ptr<StPVPURes> pvpu_res = std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_));
            if(bz == batch_ - 1) {
                pvpu_res->meta_data = meta_data;
                pvpu_res->meta_addr = meta_addr;
                pvpu_res->has_meta = true;
            }
            save_result(verify_data, result_addr, true, pvpu_res);


        } else {
            LOG(FATAL) << "op_attention_softmax: invalid quant_model: " << quant_model_;
        }
    }

    // step3: 由mm乘 1/sum
}

void LPUPVPU::op_program() {

    reduce_out_addr_.resize(sizeof(uint32_t));
    reduce_out_data_.resize(batch_ * sizeof(uint32_t));
    memcpy(reduce_out_addr_.data(), &out_scale_addr_, sizeof(uint32_t));

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        // todo read from metabuffer???????
        // uint32_t batch_param = 0;
        // DummyMetaBuffer::get_instance().read(in_max_addr_ + bz * sizeof(uint32_t), (uint8_t*)&batch_param, sizeof(uint32_t));
        // set_program_batch_param(PVPUFloat32(batch_param));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        std::vector<PVPUFloat32> result_float32_vec;
        LPUFloatACC k_sum_acc;

        while (1) {

            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();

            uint32_t* batch_params_ptr = (uint32_t*)batch_params_.data();
            PVPUFloat32 batch_params = PVPUFloat32(batch_params_ptr[bz]);
            set_program_batch_param(batch_params);

            LOG(INFO) << "batch_params:::::: " << batch_params.get_bits(); 

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);

            std::vector<PVPUFloat32> mult0_out_0(a_float32.size());
            std::vector<PVPUFloat32> mult0_out_1(a_float32.size());
            mult0_.cal(a_float32, b_float32, mult0_out_0, mult0_out_1);

            std::vector<PVPUFloat32> exp_out_0(a_float32.size());
            std::vector<PVPUFloat32> exp_out_1(a_float32.size());  
            exp_.cal(mult0_out_0, mult0_out_1, exp_out_0, exp_out_1);

            std::vector<PVPUFloat32> div_out_0(a_float32.size());
            std::vector<PVPUFloat32> div_out_1(a_float32.size());
            div_.cal(exp_out_0, exp_out_1, div_out_0, div_out_1);

            std::vector<PVPUFloat32> mult1_out_0(a_float32.size());
            std::vector<PVPUFloat32> mult1_out_1(a_float32.size());
            mult1_.cal(div_out_0, div_out_1, mult1_out_0, mult1_out_1);

            result_float32_vec.insert(result_float32_vec.end(), mult1_out_0.begin(), mult1_out_0.end());

            LPUFloatTreeACC tile_acc(mult1_out_0);
            k_sum_acc.Push(tile_acc.GetSum());

            StPVPUTileData result_tile_data;
            if(!reduce_out_) {
                send_to_write(mult1_out_0, bz, write_unimem_size, result_tile_data, verify_data, offset);
            }

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC && !reduce_out_) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        PVPUFloat32 reduce_out;
        reduce_.cal(result_float32_vec, k_sum_acc.GetSum(), acc_add_param_, reduce_out);

        if(reduce_out_) {
            LPU_ASSERT(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC);
            uint32_t out_uint32 = (uint32_t) reduce_out.get_bits();

            StPVPUTileData result_tile_data;
            result_tile_data.data.resize(sizeof(uint32_t));
            memcpy(result_tile_data.data.data(), &out_uint32, sizeof(uint32_t));
            result_tile_data.write_unimem_addr = out_scale_addr_ + bz * sizeof(uint32_t);
            result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
            result_tile_fifo_.write(result_tile_data);

            memcpy(reduce_out_data_.data() + bz * sizeof(uint32_t), &out_uint32, sizeof(uint32_t));
        }
    }
}

void LPUPVPU::op_add() {

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();

            // for(uint32_t i = 0; i < a_tile_data.data.size(); i++) {
            //     LOG(INFO) << "a_tile_data[" << i << "]: " << std::hex << (uint32_t)a_tile_data.data[i] << std::dec;
            // }
            // for(uint32_t i = 0; i < b_tile_data.data.size(); i++) {
            //     LOG(INFO) << "b_tile_data[" << i << "]: " << std::hex << (uint32_t)b_tile_data.data[i] << std::dec;
            // }
            
            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            // for(uint32_t i = 0; i < a_float32.size(); i++) {
            //     LOG(INFO) << "a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits() << std::dec;
            // }

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);

            // for(uint32_t i = 0; i < b_float32.size(); i++) {
            //     LOG(INFO) << "b_float32[" << i << "]: " << std::hex << b_float32[i].get_bits() << std::dec;
            // }

            std::vector<PVPUFloat32> add_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 res = a_float32[i] + b_float32[i];
                add_out.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
                LOG(INFO) << "ADD[" << bz << "] a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits() << " , b_float32[" << i << "]: " << std::hex << b_float32[i].get_bits() << " , add_out[" << i << "]: " << std::hex << res.get_bits() << " , abs_max: " << std::hex << abs_max.get_bits();
            }

            StPVPUTileData result_tile_data;
            send_to_write(add_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            // for (uint32_t i = 0; i < verify_data.size(); i++) {
            //     LOG(INFO) << "verify_data[" << i << "]: " << std::hex << (uint32_t)verify_data[i] << std::dec;
            // }
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_sub() {

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();
            
            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);

            std::vector<PVPUFloat32> sub_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 res = a_float32[i] - b_float32[i];
                sub_out.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
            }

            StPVPUTileData result_tile_data;
            send_to_write(sub_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {  
            for (uint32_t i = 0; i < verify_data.size(); i++) {
                LOG(INFO) << "verify_data[" << i << "]: " << std::hex << (uint32_t)verify_data[i] << std::dec;
            }

            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_mult() {

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);
            
            std::vector<PVPUFloat32> mult_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 res = a_float32[i] * b_float32[i] + PVPUFloat32(uint32_t(0));
                mult_out.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }

                // LOG(WARNING) << "bz: " << bz << " i: " << i << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits() << " b_float32[" << i << "]: " << std::hex << b_float32[i].get_bits() << " res: " << std::hex << res.get_bits();
            }

            std::vector<PVPUFloat32> result_swap(mult_out.size());
            if (rope_swap_en_) {
                for (uint32_t i = 0; i < mult_out.size(); i+=2) {
                    if (i + 1 < mult_out.size()) {
                        PVPUFloat32 tmp = mult_out[i];
                        result_swap[i] = mult_out[i + 1];
                        result_swap[i + 1] = tmp;
                    } else {
                        result_swap[i] = mult_out[i];
                    }
                }
                mult_out = result_swap;
            } 
            
            StPVPUTileData result_tile_data;
            send_to_write(mult_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_div() {

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            StPVPUTileData b_tile_data = b_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> b_float32;
            convert_input(b_tile_data, input_type_, b_float32);
            
            std::vector<PVPUFloat32> div_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 res = a_float32[i] / b_float32[i] + PVPUFloat32(uint32_t(0));
                div_out.push_back(res);

                // LOG(INFO) << "bz: " << bz << " i: " << i << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits() << " b_float32[" << i << "]: " << std::hex << b_float32[i].get_bits() << " res: " << std::hex << res.get_bits() << " abs_max: " << std::hex << abs_max.get_bits();
                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
            }
            
            StPVPUTileData result_tile_data;
            send_to_write(div_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_exp() {

    for (uint32_t bz = 0; bz < batch_; bz++) {

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        uint64_t write_unimem_size = 0;

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            
            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> exp_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 res = a_float32[i].exp() + PVPUFloat32(uint32_t(0));
                exp_out.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
            }

            StPVPUTileData result_tile_data;
            send_to_write(exp_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_gelu() {

    PVPUFloat32 k1 = (PVPUFloat32)(0xbfcc422a);
    PVPUFloat32 k3 = (PVPUFloat32)(0xbd9bf067);

    std::vector<std::vector<PVPUFloat32>> gelu_step2_out;
    gelu_step2_out.resize(batch_);

    for (uint32_t bz = 0; bz < batch_; bz++) {

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            
            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> gelu_out_0;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 step1 = a_float32[i] * a_float32[i];
                PVPUFloat32 step2 = k3 * step1 + k1 + PVPUFloat32(0.0f);

                gelu_out_0.push_back(step2);

                gelu_step2_out[bz].push_back(step2);

                LOG(INFO) << "bz: " << bz << " i: " << i << " step1: " << std::hex << step1.get_bits() << " step2: " << std::hex << step2.get_bits() << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits();
            }

            // todo 中间结果写入到MetaBuffer

            if(a_tile_data.is_last_tile) {
                break;
            }
        }
    }

    set_last_step_rw_type(false);
    read_a_trigger_.notify();
    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        uint32_t gelu_out_o_count = 0;
        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> gelu_out_1;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 step3 = a_float32[i] * gelu_step2_out[bz][gelu_out_o_count];
                PVPUFloat32 step4 = step3.exp();
                PVPUFloat32 step5 = a_float32[i] * (PVPUFloat32(1.0f) / (PVPUFloat32(1.0f) + step4)) + PVPUFloat32(0.0f);

                gelu_out_1.push_back(step5);

                if (abs_max < step5.abs()) {
                    abs_max = step5.abs();
                }

                gelu_out_o_count++;

                LOG(INFO) << "bz: " << bz << " i: " << i << " step3: " << std::hex << step3.get_bits() << " step4: " << std::hex << step4.get_bits() << " step5: " << std::hex << step5.get_bits() << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits();
            }

            StPVPUTileData result_tile_data;
            send_to_write(gelu_out_1, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::op_silu() {

    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();
            
            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> silu_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 step1 = PVPUFloat32(1.0f) + (a_float32[i].neg()).exp();
                PVPUFloat32 step2 = PVPUFloat32(1.0f) / step1 + PVPUFloat32(0.0f);
                PVPUFloat32 res = a_float32[i] * step2 + PVPUFloat32(0.0f);
                silu_out.push_back(res);

                if (abs_max < res.abs()) {
                    abs_max = res.abs();
                }
            }
            
            StPVPUTileData result_tile_data;
            send_to_write(silu_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        abs_max_data_vec_.push_back(abs_max);
    }
}

// todo 
void LPUPVPU::op_lut() {

}

void LPUPVPU::op_sigmoid() {

    std::vector<std::vector<PVPUFloat32>> sigmoid_lut;
    for (uint32_t bz = 0; bz < batch_; bz++) {

        uint64_t write_unimem_size = 0;

        PVPUFloat32 abs_max = PVPUFloat32(uint32_t(0));

        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, input_type_, a_float32);

            std::vector<PVPUFloat32> sigmoid_out;
            for (uint32_t i = 0; i < a_float32.size(); i++) {
                PVPUFloat32 out = PVPUFloat32(1.0f) / (PVPUFloat32(1.0f) + a_float32[i].neg().exp()) + PVPUFloat32(uint32_t(0));
                sigmoid_out.push_back(out);

                if (abs_max < out.abs()) {
                    abs_max = out.abs();
                }

                LOG(INFO) << "bz: " << bz << " i: " << i << " out: " << std::hex << out.get_bits() << " a_float32[" << i << "]: " << std::hex << a_float32[i].get_bits();
            }

            StPVPUTileData result_tile_data;
            send_to_write(sigmoid_out, bz, write_unimem_size, result_tile_data, verify_data, offset);

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC) {
            save_result(verify_data, result_addr, true, std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_)));
        }

        LOG(INFO) << "abs_max: " << std::hex << (uint32_t)abs_max.get_bits();

        abs_max_data_vec_.push_back(abs_max);
    }
}

void LPUPVPU::dynamic_quant() {

    PVPUFloat32 int_max(1.0f);
    if (output_type_ == PVPU_OUTPUT_TYPE_INT8) {
        int_max = PVPUFloat32(1.0f * 127);
    } else if (output_type_ == PVPU_OUTPUT_TYPE_INT16) {
        int_max = PVPUFloat32(1.0f * 32767);
    } else if (output_type_ == PVPU_OUTPUT_TYPE_FP8) {
        int_max = PVPUFloat32(1.0f * 480.0f);
    } else if (output_type_ == PVPU_OUTPUT_TYPE_UINT8) {
        int_max = PVPUFloat32(1.0f * 255);
    } else {
        LOG(FATAL) << "dynamic_quant: invalid output_type: " << output_type_;
    }

    std::vector<uint8_t> meta_data;
    if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP32) {
        meta_data.resize(batch_ * sizeof(uint32_t));
    } else if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP16) {
        meta_data.resize(batch_ * sizeof(uint16_t));
    } else {
        LOG(FATAL) << "dynamic_quant: invalid out_scale_type: " << out_scale_type_;
    }

    std::vector<uint32_t> meta_addr(batch_);
        
    for (uint32_t bz = 0; bz < batch_; bz++) {
        
        PVPUFloat32 tmp_max = abs_max_data_vec_[bz];
        if(tmp_max.is_zero()) {
            tmp_max = PVPUFloat32((uint32_t)0x00800000);
        }
        PVPUFloat32 scale = tmp_max / int_max;
        uint64_t write_unimem_size = 0;
        LOG(INFO) << "dynamic_quant scale[" << bz << "]: " << std::hex << scale.get_bits() << " abs_max_data_vec[" << bz << "]: " << std::hex << abs_max_data_vec_[bz].get_bits() << " int_max: " << std::hex << int_max.get_bits();
        // for verify
        uint32_t result_addr = output_addr_ + bz * output_stride_;
        std::vector<uint8_t> verify_data(LPU::get_pvpu_out_size(k_, output_type_),0);
        uint32_t offset = 0;

        while (1) {
            StPVPUTileData a_tile_data = a_tile_fifo_.read();

            std::vector<PVPUFloat32> a_float32;
            convert_input(a_tile_data, PVPU_INPUT_A_TYPE_FP32, a_float32);

            
            StPVPUTileData result_tile_data;
            convert_output(a_float32, output_type_, result_tile_data, scale);

            result_tile_data.write_unimem_addr = output_addr_ + bz * output_stride_ + write_unimem_size;
            result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
            result_tile_fifo_.write(result_tile_data);

            write_unimem_size += result_tile_data.data.size();

            memcpy(verify_data.data() + offset, result_tile_data.data.data(), result_tile_data.data.size());
            offset += result_tile_data.data.size();

            if (a_tile_data.is_last_tile) {
                break;
            }
        }

        // 输出out scale
        PVPUFloat32 out_scale = abs_max_data_vec_[bz] / int_max;

        LOG(INFO) << "out_scale[" << bz << "]: " << std::hex << (uint32_t)out_scale.get_bits() << " max: " << std::hex << (uint32_t)abs_max_data_vec_[bz].get_bits();

        uint32_t out_scale_addr;
        StPVPUTileData out_scale_tile_data;

        if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP32) {

            out_scale_tile_data.data.resize(sizeof(uint32_t));
            uint32_t out_scale_bits = (uint32_t)out_scale.get_bits();
            memcpy(out_scale_tile_data.data.data(), &out_scale_bits, sizeof(uint32_t));
            out_scale_addr = out_scale_addr_ + bz * sizeof(uint32_t);

        } else if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP16) {

            out_scale_tile_data.data.resize(sizeof(uint16_t));
            uint16_t out_scale_bits = (uint16_t)out_scale.to_float16_bits();
            memcpy(out_scale_tile_data.data.data(), &out_scale_bits, sizeof(uint16_t));
            out_scale_addr = out_scale_addr_ + bz * sizeof(uint16_t);

            // LOG(INFO) << "out_scale_tile_data.data[" << bz << "]: " << std::hex << (uint16_t)out_scale_bits << " out_scale: " << std::hex << out_scale.get_bits();

        } else {
            LOG(FATAL) << "Unsupported out_scale_type: " << (uint32_t)out_scale_type_;
        }

        out_scale_tile_data.write_unimem_addr = out_scale_addr;
        out_scale_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
        result_tile_fifo_.write(out_scale_tile_data);

        if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP32) {
            uint32_t* meta_data_ptr = (uint32_t*)meta_data.data();
            meta_data_ptr[bz] = out_scale.get_bits();
        } else if(out_scale_type_ == PVPU_OUTPUT_TYPE_FP16) {
            uint16_t* meta_data_ptr = (uint16_t*)meta_data.data();
            meta_data_ptr[bz] = out_scale.to_float16_bits();
        } else {
            LOG(FATAL) << "Unsupported out_scale_type: " << (uint32_t)out_scale_type_;
        }
        
        meta_addr[bz] = out_scale_addr;

        if(quant_model_ == PVPU_QUANT_TYPE_DYNAMIC) {
            std::shared_ptr<StPVPURes> pvpu_res = std::make_shared<StPVPURes>(batch_, LPU::get_pvpu_out_size(k_, output_type_));

            if(bz == batch_ - 1) {
                pvpu_res->meta_data = meta_data;
                pvpu_res->meta_addr = meta_addr;
                pvpu_res->has_meta = true;
            }
            save_result(verify_data, result_addr, true, pvpu_res);
        }
    }
}

void LPUPVPU::send_to_write(std::vector<PVPUFloat32>& data, uint32_t bz, uint64_t& write_unimem_size,  StPVPUTileData& result_tile_data, std::vector<uint8_t>& verify_data, uint32_t& offset){

    uint32_t dest_addr_base = output_addr_;
    uint32_t output_type = output_type_;
    uint32_t output_stride = output_stride_;

    PVPUFloat32 scale(1.0f);
    if (quant_model_ == PVPU_QUANT_TYPE_DYNAMIC) {
        if(opcode_ != PVPU_OP_ATTENTION_SOFTMAX) {
            dest_addr_base = tmp_addr_;
            output_type = PVPU_OUTPUT_TYPE_FP32;
            output_stride = tmp_stride_;
        } else {
            switch (output_type_) {
                case PVPU_OUTPUT_TYPE_INT8:
                    scale = PVPUFloat32(1.0f / 127);
                    break;
                case PVPU_OUTPUT_TYPE_INT16:
                    scale = PVPUFloat32(1.0f / 32767);
                    break;
                case PVPU_OUTPUT_TYPE_FP8:
                    scale = PVPUFloat32(1.0f / 480.0f);
                    break;
                case PVPU_OUTPUT_TYPE_UINT8:
                    scale = PVPUFloat32(1.0f / 255);
                    break;
                default:
                    LOG(FATAL) << "Unsupported output type: " << output_type_;
                    break;
            }
        }
    } else if (quant_model_ == PVPU_QUANT_TYPE_STATIC) {
        scale = static_quant_param_;
    }

    if(opcode_ == PVPU_OP_MAX || opcode_ == PVPU_OP_ABS_MAX || opcode_ == PVPU_OP_ACC) {
        dest_addr_base = out_scale_addr_;
        output_type = PVPU_OUTPUT_TYPE_FP32;
        output_stride = sizeof(float);
    }

    convert_output(data, output_type, result_tile_data, scale);

    // for (uint32_t i = 0; i < result_tile_data.data.size(); i++) {
    //     LOG(INFO) << "result_tile_data.data[" << i << "]: " << std::hex << (uint32_t)result_tile_data.data[i];
    // }

    result_tile_data.write_unimem_addr = dest_addr_base + bz * output_stride + write_unimem_size;
    result_tile_data.addr_type = UNIMEM_ADDR_TYPE_COMM;
    result_tile_fifo_.write(result_tile_data);

    LOG(INFO) << "write_unimem_addr: " << result_tile_data.write_unimem_addr;

    write_unimem_size += result_tile_data.data.size();

    if(quant_model_ != PVPU_QUANT_TYPE_DYNAMIC || opcode_ == PVPU_OP_ATTENTION_SOFTMAX) {
        memcpy(verify_data.data() + offset, result_tile_data.data.data(), result_tile_data.data.size());
        offset += result_tile_data.data.size();
    }
}

void LPUPVPU::set_mult0_cfg(uint8_t cfg) {
    uint8_t add_b = GET_VAL_FROM_BIT(cfg, 6, 2);
    uint8_t mult_b = GET_VAL_FROM_BIT(cfg, 4, 2);
    uint8_t mult_a = GET_VAL_FROM_BIT(cfg, 2, 2);
    uint8_t fifo_in = GET_VAL_FROM_BIT(cfg, 1, 1);
    uint8_t bypass = GET_VAL_FROM_BIT(cfg, 0, 1);

    mult0_.set_add_b(add_b);
    mult0_.set_mult_b(mult_b);
    mult0_.set_mult_a(mult_a);
    mult0_.set_fifo_in(fifo_in);
    mult0_.set_bypass(bypass);

    mult0_.set_add_param(mult0_add_param_);
    mult0_.set_mult_param(mult0_mult_param_);

    LOG(INFO) << "mult0_cfg: " << "add_b: " << (uint32_t)add_b << " mult_b: " << (uint32_t)mult_b << " mult_a: " << (uint32_t)mult_a << " fifo_in: " << (uint32_t)fifo_in << " bypass: " << (uint32_t)bypass << " add_param: " << mult0_add_param_.get_bits() << " mult_param: " << mult0_mult_param_.get_bits();
}

void LPUPVPU::set_mult1_cfg(uint8_t cfg) {
    uint8_t add_b = GET_VAL_FROM_BIT(cfg, 6, 2);
    uint8_t mult_b = GET_VAL_FROM_BIT(cfg, 4, 2);
    uint8_t mult_a = GET_VAL_FROM_BIT(cfg, 2, 2);
    uint8_t fifo_in = GET_VAL_FROM_BIT(cfg, 1, 1);
    uint8_t bypass = GET_VAL_FROM_BIT(cfg, 0, 1);

    mult1_.set_add_b(add_b);
    mult1_.set_mult_b(mult_b);
    mult1_.set_mult_a(mult_a);
    mult1_.set_fifo_in(fifo_in);
    mult1_.set_bypass(bypass);

    mult1_.set_add_param(mult1_add_param_);
    mult1_.set_mult_param(mult1_mult_param_);

    LOG(INFO) << "mult1_cfg: " << "add_b: " << (uint32_t)add_b << " mult_b: " << (uint32_t)mult_b << " mult_a: " << (uint32_t)mult_a << " fifo_in: " << (uint32_t)fifo_in << " bypass: " 
                << (uint32_t)bypass << " add_param: " << mult1_add_param_.get_bits() << " mult_param: " << mult1_mult_param_.get_bits();
}

void LPUPVPU::set_div_cfg(uint8_t cfg) {
    uint8_t add_b = GET_VAL_FROM_BIT(cfg, 6, 2);
    uint8_t div_b = GET_VAL_FROM_BIT(cfg, 4, 2);
    uint8_t div_a = GET_VAL_FROM_BIT(cfg, 2, 2);
    uint8_t fifo_in = GET_VAL_FROM_BIT(cfg, 1, 1);
    uint8_t bypass = GET_VAL_FROM_BIT(cfg, 0, 1);
    
    div_.set_add_b(add_b);
    div_.set_div_b(div_b);
    div_.set_div_a(div_a);
    div_.set_fifo_in(fifo_in);
    div_.set_bypass(bypass);

    div_.set_add_param(div_add_param_);
    div_.set_div_param(div_param_);
    
    LOG(INFO) << "div_cfg: " << "add_b: " << (uint32_t)add_b << " div_b: " << (uint32_t)div_b << " div_a: " << (uint32_t)div_a << " fifo_in: " << (uint32_t)fifo_in << " bypass: " << (uint32_t)bypass 
                << " add_param: " << div_add_param_.get_bits() << " div_param: " << div_param_.get_bits();
}

void LPUPVPU::set_exp_cfg(uint8_t cfg) {
    uint8_t add_b = GET_VAL_FROM_BIT(cfg, 6, 2);
    uint8_t exp_a = GET_VAL_FROM_BIT(cfg, 2, 4);
    uint8_t fifo_in = GET_VAL_FROM_BIT(cfg, 1, 1);
    uint8_t bypass = GET_VAL_FROM_BIT(cfg, 0, 1);
    
    exp_.set_add_b(add_b);
    exp_.set_exp_a(exp_a);
    exp_.set_fifo_in(fifo_in);
    exp_.set_bypass(bypass);

    exp_.set_add_param(exp_add_param_);

    LOG(INFO) << "exp_cfg: " << "add_b: " << (uint32_t)add_b << " exp_a: " << (uint32_t)exp_a << " fifo_in: " << (uint32_t)fifo_in << " bypass: " << (uint32_t)bypass 
                << " add_param: " << exp_add_param_.get_bits();
}

void LPUPVPU::set_reduce_cfg(uint16_t cfg) {

    uint8_t cmp_enable = GET_VAL_FROM_BIT(cfg, 0, 2);
    uint8_t acc_enable = GET_VAL_FROM_BIT(cfg, 2, 2);
    uint8_t sqrt_a = GET_VAL_FROM_BIT(cfg, 4, 2);
    uint8_t log_a = GET_VAL_FROM_BIT(cfg, 6, 2);
    reduce_out_ = GET_VAL_FROM_BIT(cfg, 8, 4);

    uint8_t mult0_add_sub_sel = GET_VAL_FROM_BIT(cfg, 12, 1);
    uint8_t exp_add_sub_sel = GET_VAL_FROM_BIT(cfg, 13, 1);
    uint8_t div_add_sub_sel = GET_VAL_FROM_BIT(cfg, 14, 1);
    uint8_t mult1_add_sub_sel = GET_VAL_FROM_BIT(cfg, 15, 1);

    reduce_.set_reduce_out(reduce_out_);
    reduce_.set_log_a(log_a);
    reduce_.set_sqrt_a(sqrt_a);
    reduce_.set_acc_enable(acc_enable);
    reduce_.set_cmp_enable(cmp_enable);

    mult0_.set_add_sub_sel(mult0_add_sub_sel);
    exp_.set_exp_add_sub_sel(exp_add_sub_sel);
    div_.set_div_add_sub_sel(div_add_sub_sel);
    mult1_.set_add_sub_sel(mult1_add_sub_sel);

    LOG(INFO) << "reduce_cfg: " << "reduce_out: " << (uint32_t)reduce_out_ << " log_a: " << (uint32_t)log_a << " sqrt_a: " << (uint32_t)sqrt_a << " acc_enable: " << (uint32_t)acc_enable << " cmp_enable: " << (uint32_t)cmp_enable \
                << " mult0_add_sub_sel: " << (uint32_t)mult0_add_sub_sel << " exp_add_sub_sel: " << (uint32_t)exp_add_sub_sel << " div_add_sub_sel: " << (uint32_t)div_add_sub_sel << " mult1_add_sub_sel: " << (uint32_t)mult1_add_sub_sel;
}

void LPUPVPU::set_program_batch_param(const PVPUFloat32& param) {
    mult0_.set_batch_param(param);
    mult1_.set_batch_param(param);
    div_.set_batch_param(param);
    exp_.set_batch_param(param);
}

void LPUPVPU::get_verify_data(std::vector<std::vector<uint8_t>>& verify_data) {
    verify_data = verify_data_;
}

void LPUPVPU::get_verify_addr(std::vector<std::vector<uint32_t>>& verify_addr) {
    verify_addr = verify_addr_;
}

void LPUPVPU::clear_verify_data() {
    verify_data_.clear();
    verify_addr_.clear();

    result_data_.clear();
    result_addr_.clear();
    meta_data_.clear();
    meta_addr_.clear();
}

void LPUPVPU::get_result_data(std::vector<std::vector<uint8_t>>& result_data) {
    result_data = result_data_;
}

void LPUPVPU::get_result_addr(std::vector<uint32_t>& result_addr) {
    result_addr = result_addr_;
}

void LPUPVPU::get_meta_data(std::vector<uint8_t>& meta_data) {
    meta_data = meta_data_;
}

void LPUPVPU::get_meta_addr(std::vector<uint32_t>& meta_addr) {
    meta_addr = meta_addr_;
}

void LPUPVPU::get_pvpu_info(StPVPUResult& res) {
    res.op = opcode_;
    res.reduce_out = reduce_out_;
    res.reduce_out_data = reduce_out_data_;
    res.reduce_out_addr = reduce_out_addr_;
}