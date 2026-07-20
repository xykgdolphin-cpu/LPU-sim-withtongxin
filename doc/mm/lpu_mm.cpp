#include "glog/logging.h"
#include "lpu_bfloat16.h"
#include "lpu_float32.h"
#include "lpu_inst_def.h"
#include "lpu_time.h"
#include "lpu_inst_utils.h"
#include "lpu_common_def.h"
#include "lpu_float16.h"
#include "lpu_float_1_8_10.h"
#include "lpu_float_1_4_3.h"
#include "lpu_float_1_2_1.h"
#include "lpu_numeric_ops.h"
#include <cmath>
#include <cstdint>
#include "lpu_mm.h"

LPUMM::LPUMM(sc_module_name name) : LPUBaseModule(name) {

    SC_THREAD(inst_recv);
    sensitive << clk_.pos();

    SC_THREAD(read_a_buffer);
    sensitive << mm_start_;

    SC_THREAD(read_b_buffer);
    sensitive << mm_start_;

    // todo 不支持从外部 +C    
    // SC_THREAD(read_c_buffer);
    // sensitive << mm_start_;

    SC_THREAD(pe_compute);
    sensitive << clk_.pos();

    SC_THREAD(read_meta_buffer);
    sensitive << mm_start_;

    SC_THREAD(read_wgt_scale_buffer);
    sensitive << mm_start_;

    SC_THREAD(pc_compute);
    sensitive << clk_.pos();

    SC_THREAD(handle_pe_queue);
    sensitive << clk_.pos();

    SC_THREAD(handle_pc_queue);
    sensitive << clk_.pos();
}

void LPUMM::config_mm_before_run() {

    mm_ka_ = mm_k_;
    mm_kb_ = mm_k_;

    pc_out_scale_type_ = MM_PC_OUT_SCALE_PER_TOKEN;

    if (mm_weights_group_num_ != 0) {
        mm_weights_group_count_ = std::ceil((mm_k_*1.0) / mm_weights_group_num_);
    }

    if(mm_weights_quant_mode_ == MM_WGT_QUANT_PER_CHN) {
        mm_weights_group_num_ = mm_k_;
        mm_weights_group_count_ = 1;
    }

    if ((mm_input_weights_type_ == MM_DATA_TYPE_UINT4 && mm_input_act_type_ == MM_DATA_TYPE_INT8) || 
        (mm_input_weights_type_ == MM_DATA_TYPE_FP4 && mm_input_act_type_ == MM_DATA_TYPE_FP8)) {  // w4a8
        tile_m_ = 16;
        tile_n_ = 64;
        tile_k_ = 512;
        tile_ka_ = tile_k_;
        tile_kb_ = tile_k_ / 2;

        mm_kb_ = std::ceil(mm_k_ / 2.0);

    } else if((mm_input_weights_type_ == MM_DATA_TYPE_INT8 && mm_input_act_type_ == MM_DATA_TYPE_INT8) ||
            (mm_input_weights_type_ == MM_DATA_TYPE_INT8 && mm_input_act_type_ == MM_DATA_TYPE_UINT8) ||
            (mm_input_weights_type_ == MM_DATA_TYPE_FP8 && mm_input_act_type_ == MM_DATA_TYPE_FP8)) {  // w8a8
        tile_m_ = 16;
        tile_n_ = 64;
        tile_k_ = 256;
        tile_ka_ = tile_k_;
        tile_kb_ = tile_k_;

        if(mm_sparse_mode_ == MM_SPARSE_TYPE_2_4 || mm_sparse_mode_ == MM_SPARSE_TYPE_4_8) {
            tile_ka_ *= 2;
            mm_kb_ = std::ceil(mm_k_ / 2.0);
        } 
    } else if (mm_input_weights_type_ == MM_DATA_TYPE_FP16 && mm_input_act_type_ == MM_DATA_TYPE_FP16) {  // w16a16
        tile_m_ = 16;
        tile_n_ = 32;
        tile_k_ = 128;
        tile_ka_ = tile_k_ * 2;
        tile_kb_ = tile_k_ * 2;

        mm_ka_ *= 2;
        mm_kb_ *= 2;
    } else if (mm_input_weights_type_ == MM_DATA_TYPE_UINT4 && mm_input_act_type_ == MM_DATA_TYPE_INT16) {  // w4a16
        tile_m_ = 8;
        tile_n_ = 64;
        tile_k_ = 256;
        tile_ka_ = tile_k_ * 2;
        tile_kb_ = tile_k_ / 2;

        mm_ka_ *= 2;
        mm_kb_ = std::ceil(mm_k_ / 2.0);
    } else {
        LOG(FATAL) << "Unsupported mm output type: " << mm_output_type_ << " and input act type: " << mm_input_act_type_;
    }

    if(mm_max_en_) {
        max_out_data_.clear();
        max_out_data_.resize(mm_batch_, std::vector<LPUFloat32>(mm_m_, LPUFloat32(0xFF800000)));
    }
}

void LPUMM::config_conv_before_run() {
    tile_m_  = 16;
    tile_ka_ = 256;
    tile_kb_ = 256;
    tile_k_  = 256;
    tile_n_  = 64;

    mm_output_en_ = true;

    pc_out_scale_type_ = MM_PC_OUT_SCALE_PER_CHANNEL;
}

void LPUMM::inst_process(const RecvInst& inst) {
    LPU::check_inst_type(inst, INST_TYPE_MM);

    uint32_t inst_sub_type = LPU::get_inst_sub_type(inst);
    LOG(INFO) << "mm_inst_process: inst_sub_type: " << inst_sub_type << ", time: " << sc_time_stamp();
    
    if(LPU::is_mm_run_inst(inst)) {
        LOG(INFO) << "mm_inst_process: run_inst: " << inst.req_id << ", time: " << sc_time_stamp();

        mm_enable_ = true;

        mm_act_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        mm_weights_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

        mm_out_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        mm_bypass_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32) & GET_BIT_MASK(1);

        mm_act_scale_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        mm_weights_scale_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

        LOG(WARNING) << "mm_act_start_addr_: " << (uint32_t)mm_act_start_addr_ << ", mm_weights_start_addr_: " << (uint32_t)mm_weights_start_addr_ 
                  << ", mm_out_addr_: " << (uint32_t)mm_out_addr_ << ", mm_bypass_: " << (uint32_t)mm_bypass_ 
                  << ", mm_act_scale_start_addr_: " << (uint32_t)mm_act_scale_start_addr_ << ", mm_weights_scale_start_addr_: " << (uint32_t)mm_weights_scale_start_addr_ 
                  << ", time: " << sc_time_stamp();

        config_mm_before_run();

        inst_run(inst);
        return;
    }

    if(LPU::is_conv_run_inst(inst)) {
        LOG(INFO) << "conv_inst_process: run_inst: " << inst.req_id << ", time: " << sc_time_stamp();

        mm_enable_ = false;

        conv_act_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        conv_weights_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

        conv_out_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
        conv_bypass_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 8) & GET_BIT_MASK(1);

        LOG(WARNING) << "conv_act_start_addr_: " << (uint32_t)conv_act_start_addr_ << ", conv_weights_start_addr_: " 
                    << (uint32_t)conv_weights_start_addr_ << ", conv_out_addr_: " << (uint32_t)conv_out_addr_ 
                    << ", conv_bypass_: " << (uint32_t)conv_bypass_ << ", time: " << sc_time_stamp();
        
        config_conv_before_run();

        inst_run(inst);
        return;
    }

    switch (inst_sub_type) {
        case CONFIG_CONV_BASIC:
            conv_stride_h_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 8) & GET_BIT_MASK(4)) + 1;
            conv_stride_w_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 8, 8) & GET_BIT_MASK(4)) + 1;
            conv_kernel_h_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 16, 8) & GET_BIT_MASK(4)) + 1;
            conv_kernel_w_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 24, 8) & GET_BIT_MASK(4)) + 1;
            conv_dilation_h_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 8) & GET_BIT_MASK(5)) + 1;
            conv_dilation_w_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 40, 8) & GET_BIT_MASK(5)) + 1;
            conv_left_border_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 48, 8) & GET_BIT_MASK(6);
            conv_top_border_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 56, 8) & GET_BIT_MASK(6);

            conv_right_border_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 16) & GET_BIT_MASK(15);
            conv_bottom_border_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 16, 16) & GET_BIT_MASK(15);
            conv_ic_ = (GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 16) & GET_BIT_MASK(12)) + 1;
            conv_oc_ = (GET_VAL_FROM_BIT(inst.req_data.rs2, 48, 16) & GET_BIT_MASK(12)) + 1;

            conv_ofmp_h_ = (GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 16) & GET_BIT_MASK(14)) + 1;
            conv_ofmp_w_ = (GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 16, 16) & GET_BIT_MASK(14)) + 1;
            conv_input_act_type_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 8) & GET_BIT_MASK(3);
            conv_output_type_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 40, 8) & GET_BIT_MASK(3);

            LOG(WARNING) << "conv_stride_h_: " << (uint32_t)conv_stride_h_ << ", conv_stride_w_: " << (uint32_t)conv_stride_w_ 
                      << ", conv_kernel_h_: " << (uint32_t)conv_kernel_h_ << ", conv_kernel_w_: " << (uint32_t)conv_kernel_w_ 
                      << ", conv_dilation_h_: " << (uint32_t)conv_dilation_h_ << ", conv_dilation_w_: " << (uint32_t)conv_dilation_w_ 
                      << ", conv_left_border_: " << (uint32_t)conv_left_border_ << ", conv_top_border_: " << (uint32_t)conv_top_border_ 
                      << ", conv_right_border_: " << (uint32_t)conv_right_border_ << ", conv_bottom_border_: " << (uint32_t)conv_bottom_border_ 
                      << ", conv_ic_: " << (uint32_t)conv_ic_ << ", conv_oc_: " << (uint32_t)conv_oc_ 
                      << ", conv_ofmp_h_: " << (uint32_t)conv_ofmp_h_ << ", conv_ofmp_w_: " << (uint32_t)conv_ofmp_w_ 
                      << ", conv_input_act_type_: " << (uint32_t)conv_input_act_type_ << ", conv_output_type_: " << (uint32_t)conv_output_type_ 
                      << ", time: " << sc_time_stamp();

            break;

        case CONFIG_CONV_POST:
            conv_bias_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
            conv_quant_scale_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            conv_quant_scale_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 16) & GET_BIT_MASK(16);
            conv_quant_per_channel_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 16, 8) & GET_BIT_MASK(1);
            conv_bias_en_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 24, 8) & GET_BIT_MASK(1);
            conv_relu_en_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 8) & GET_BIT_MASK(1);

            LOG(WARNING) << "conv_bias_addr_: " << (uint32_t)conv_bias_addr_ << ", conv_quant_scale_addr_: " << (uint32_t)conv_quant_scale_addr_ 
                      << ", conv_quant_scale_: " << (uint32_t)conv_quant_scale_ << ", conv_quant_per_channel_: " << (uint32_t)conv_quant_per_channel_ 
                      << ", conv_bias_en_: " << (uint32_t)conv_bias_en_ << ", conv_relu_en_: " << (uint32_t)conv_relu_en_ 
                      << ", time: " << sc_time_stamp();

            break;

        case CONFIG_CONV_UNALIGN:
            conv_src_act_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(13);
            conv_src_weights_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(13);

            conv_dst_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            LOG(WARNING) << "conv_src_act_stride_: " << (uint32_t)conv_src_act_stride_ << ", conv_src_weights_stride_: " << (uint32_t)conv_src_weights_stride_ 
                      << ", conv_dst_stride_: " << (uint32_t)conv_dst_stride_ << ", time: " << sc_time_stamp();

            break;

        case CONFIG_MM_BASIC:
            mm_input_act_type_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 8) & GET_BIT_MASK(3);
            mm_input_weights_type_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 8, 8) & GET_BIT_MASK(3);
            mm_output_type_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 16, 8) & GET_BIT_MASK(4);
            mm_output_en_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 24, 8) & GET_BIT_MASK(1);
            mm_relu_en_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 8) & GET_BIT_MASK(1);
            mm_bias_en_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 40, 8) & GET_BIT_MASK(1);
            mm_max_en_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 48, 8) & GET_BIT_MASK(1);
            mm_sparse_mode_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 56, 8) & GET_BIT_MASK(2);

            mm_read_mode_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 8) & GET_BIT_MASK(1);
            mm_weights_quant_mode_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 8, 8) & GET_BIT_MASK(1);
            uint32_t weights_group;
            weights_group = GET_VAL_FROM_BIT(inst.req_data.rs2, 16, 8) & GET_BIT_MASK(2);
            mm_weights_group_num_ = weights_group==0 ? 64 : weights_group==1 ? 128 : weights_group==2 ? 256 : 0;
            LPU_ASSERT(mm_weights_group_num_ != 0);

            LOG(WARNING) << "mm_input_act_type_: " << (uint32_t)mm_input_act_type_ << ", mm_input_weights_type_: " << (uint32_t)mm_input_weights_type_ 
                      << ", mm_output_type_: " << (uint32_t)mm_output_type_ << ", mm_output_en_: " << (uint32_t)mm_output_en_ 
                      << ", mm_relu_en_: " << (uint32_t)mm_relu_en_ << ", mm_bias_en_: " << (uint32_t)mm_bias_en_ 
                      << ", mm_max_en_: " << (uint32_t)mm_max_en_ << ", mm_sparse_mode_: " << (uint32_t)mm_sparse_mode_ 
                      << ", mm_read_mode_: " << (uint32_t)mm_read_mode_ << ", mm_weights_quant_mode_: " << (uint32_t)mm_weights_quant_mode_ 
                      << ", mm_weights_group_num_: " << (uint32_t)mm_weights_group_num_ 
                      << ", time: " << sc_time_stamp();

            break;

        case CONFIG_MM_SHAPE:
            mm_m_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 16) & GET_BIT_MASK(12)) + 1;       
            mm_k_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 16, 16) & GET_BIT_MASK(16)) + 1; 
            mm_n_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 16) & GET_BIT_MASK(12)) + 1;
            mm_batch_ = (GET_VAL_FROM_BIT(inst.req_data.rs1, 48, 16) & GET_BIT_MASK(12)) + 1;

            LOG(WARNING) << "mm_m_: " << (uint32_t)mm_m_ << ", mm_k_: " << (uint32_t)mm_k_ << ", mm_n_: " << (uint32_t)mm_n_ << ", mm_batch_: " << (uint32_t)mm_batch_ 
                      << ", time: " << sc_time_stamp();

            LPU_ASSERT(mm_m_ > 0 && mm_k_ > 0 && mm_n_ > 0 && mm_batch_ > 0);

            break;

        case CONFIG_MM_ADDR:
            mm_weights_zero_point_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
            mm_out_scale_addr = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            mm_bias_start_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
            mm_out_max_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            mm_sparse_idx_addr_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            LOG(WARNING) << "mm_weights_zero_point_start_addr_: " << (uint32_t)mm_weights_zero_point_start_addr_ << ", mm_out_scale_addr: " << (uint32_t)mm_out_scale_addr 
                      << ", mm_bias_start_addr_: " << (uint32_t)mm_bias_start_addr_ << ", mm_out_max_addr_: " << (uint32_t)mm_out_max_addr_ 
                      << ", mm_sparse_idx_addr_: " << (uint32_t)mm_sparse_idx_addr_ 
                      << ", time: " << sc_time_stamp();

            break;

        case CONFIG_MM_STRIDE:
            mm_src_act_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
            mm_src_weights_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            mm_dst_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
            mm_weights_scale_stride_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            mm_weights_zero_point_stride_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 0, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);
            mm_sparse_idx_stride_ = GET_VAL_FROM_BIT(inst.req_data.rd_or_rs3, 32, 32) & GET_BIT_MASK(UNIMEM_ADDR_WIDTH);

            LOG(WARNING) << "mm_src_act_stride_: " << (uint32_t)mm_src_act_stride_ << ", mm_src_weights_stride_: " << (uint32_t)mm_src_weights_stride_ 
                      << ", mm_dst_stride_: " << (uint32_t)mm_dst_stride_ << ", mm_weights_scale_stride_: " << (uint32_t)mm_weights_scale_stride_ 
                      << ", mm_weights_zero_point_stride_: " << (uint32_t)mm_weights_zero_point_stride_ << ", mm_sparse_idx_stride_: " << (uint32_t)mm_sparse_idx_stride_ 
                      << ", time: " << sc_time_stamp();

            break;

        default:
            LOG(FATAL) << "Unsupported mm instruction sub type: " << inst_sub_type;
    }
}

void LPUMM::run_start() {
    while (true) {
        wait(run_start_trigger_);
        LOG(INFO) << "mm_run_start: " << sc_time_stamp();

        if((mm_bypass_ && mm_enable_) || (conv_bypass_ && !mm_enable_)) {
            LOG(INFO) << "mm_run_start: mm_bypass_ or conv_bypass_ is true, time: " << sc_time_stamp();
            run_end_trigger_.notify();
            continue;
        }

        clear_verify_buffer();

        mm_start_.notify();
        
    }
}

void LPUMM::mm_read_a() {
    #ifdef ENABLE_VERIFY
        verify_a_result_buffer_.resize(MM_A_BUFFER_BANK_NUM);
    #endif
    
    for (uint32_t bz = 0; bz < mm_batch_; bz++) {
        for (uint32_t bm = 0; bm < mm_m_; bm += tile_m_) {
            for (uint32_t bn = 0; bn < mm_n_; bn += tile_n_) {
                for (uint32_t bk = 0; bk < mm_ka_; bk += tile_ka_) {

                    // std::vector<std::vector<uint8_t>> a_buffer(tile_m_);

                    uint32_t tile_k = std::min(tile_ka_, mm_ka_ - bk);
                    uint32_t tile_m = std::min(tile_m_, mm_m_ - bm);

                    // LOG(INFO) << "mm_read_a_buffer: bz: " << bz << ", bm: " << bm << ", bn: " << bn 
                    //           << ", bk: " << bk << ", tile_m: " << tile_m << ", tile_k: " << tile_k;

                    std::vector<std::vector<uint8_t>> a_buffer(tile_m, std::vector<uint8_t>(tile_k));
                    // LOG(INFO) << "mm_read_a_buffer: wait a_buffer_read_end_trigger_, time: " << sc_time_stamp();
                    wait(b_buffer_read_end_trigger_);

                    // LOG(INFO) << "mm_read_a_buffer: a_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();

                #ifdef ENABLE_VERIFY
                    std::vector<uint8_t> verify_a_buffer(tile_m * tile_k);
                    uint32_t verify_a_buffer_offset = 0;
                #endif

                    for (uint32_t row = 0; row < tile_m; row += MM_A_ADDR_CHANNEL_NUM) {

                        uint32_t total_row = std::min(tile_m - row, MM_A_ADDR_CHANNEL_NUM);

                        for (uint32_t col = 0; col < tile_k; col += MM_A_BUFFER_WRITE_WIDTH) {

                            uint32_t read_size = std::min(tile_k - col, MM_A_BUFFER_WRITE_WIDTH);

                            StReqReadUnimem req;

                            for (uint32_t i = 0; i < MM_A_ADDR_CHANNEL_NUM && i < total_row; i++) {

                                StUnimemData data;
                                data.addr = mm_act_start_addr_ + bz * mm_m_ * mm_src_act_stride_ + (bm + row + i) * mm_src_act_stride_ + bk + col;
                                data.data_size = read_size;

                                // LOG(INFO) <<" mm_read_a_buffer: bz: " << bz << ", bm: " << bm << ", row: " << row 
                                //           << ", col: " << col << ", addr: " << data.addr 
                                //           << ", data_size: " << data.data_size;

                                LOG(WARNING) << "[A PORT " << i << "] addr=" << data.addr;

                                req.unimem_data.push_back(data);
                            }
                            req.module_type = UNIMEM_REQ_TYPE_MM_A;

                            a_buffer_req_read_to_unimem_->write(req);

                            StRepReadUnimem read_data;
                            a_buffer_data_read_from_unimem_->read(read_data);

                            for (uint32_t i = 0; i < MM_A_ADDR_CHANNEL_NUM && i < total_row; i++) {
                                memcpy(a_buffer[row + i].data() + col, read_data.unimem_data[i].data.data(), read_data.unimem_data[i].data.size());

                            #ifdef ENABLE_VERIFY
                                uint32_t idx = (row + i) % 2;
                                verify_a_result_buffer_[idx].insert(verify_a_result_buffer_[idx].end(), read_data.unimem_data[i].data.begin(), read_data.unimem_data[i].data.end());
                                if (read_data.unimem_data[i].data.size() < MM_A_BUFFER_WRITE_WIDTH) {
                                    verify_a_result_buffer_[idx].insert(verify_a_result_buffer_[idx].end(), MM_A_BUFFER_WRITE_WIDTH - read_data.unimem_data[i].data.size(), 0);
                                }
                            #endif
                            }
                        }
                    }

                    StMMInnerData inner_data;
                    inner_data.data = a_buffer;
                    inner_data.pos_m = bm;
                    inner_data.pos_n = bn;
                    inner_data.m_start = bm == 0;
                    inner_data.m_end = (bm + tile_m_) >= mm_m_;
                    inner_data.n_start = bn == 0;
                    inner_data.n_end = (bn + tile_n_) >= mm_n_;
                    inner_data.b_start = bz == 0;
                    inner_data.b_end = (bz + 1) >= mm_batch_;
                    inner_data.bz = bz;
                    inner_data.bm = bm;
                    inner_data.bn = bn;

                    inner_data.k_start = bk == 0;
                    inner_data.k_end = (bk + tile_ka_) >= mm_ka_;

                    
                    a_buffer_fifo_.write(inner_data);
                    
                #ifdef ENABLE_VERIFY
                    // verify_a_result_buffer_.push_back(verify_a_buffer);
                    // LOG(INFO) << "mm_read_a_buffer: verify_a_result_buffer_ push_back, time: " << sc_time_stamp();
                #endif

                    a_buffer_read_end_trigger_.notify();
                    // LOG(INFO) << "mm_read_a_buffer: a_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();
                }
            }
        }
    }
}

void LPUMM::conv_read_a() {
    LOG(INFO) << "conv_read_a: conv_ofmp_h_: " << (uint32_t)conv_ofmp_h_ << ", conv_ofmp_w_: " << (uint32_t)conv_ofmp_w_ << ", conv_kernel_h_: " << (uint32_t)conv_kernel_h_ << ", conv_kernel_w_: " << (uint32_t)conv_kernel_w_ << ", conv_ic_: " << (uint32_t)conv_ic_ << ", conv_oc_: " << (uint32_t)conv_oc_;
    
#ifdef ENABLE_VERIFY
    verify_a_result_buffer_.resize(MM_A_BUFFER_BANK_NUM);
#endif

    for (uint32_t ohw = 0; ohw < conv_ofmp_h_*conv_ofmp_w_; ohw+=tile_m_)  // tile_m_ = 16 
    {
        uint32_t tile_m = std::min(tile_m_, (uint32_t)(conv_ofmp_h_*conv_ofmp_w_ - ohw));

        for (uint32_t oc = 0; oc < conv_oc_; oc+=tile_n_) // tile_n_ = 64
        {
            for (uint32_t kh = 0; kh < conv_kernel_h_; kh++)
            {
                for (uint32_t kw = 0; kw < conv_kernel_w_; kw++)
                {
                    for (uint32_t ic = 0; ic <  conv_ic_; ic+=tile_ka_)  // tile_ka_ = 256
                    {
                        uint32_t tile_k = std::min(tile_ka_, (uint32_t)(conv_ic_ - ic));

                        std::vector<std::vector<uint8_t>> a_buffer(tile_m_, std::vector<uint8_t>(tile_k, 0));
                        
                        for (uint32_t row = 0; row < tile_m_; row++) 
                        {
                            // ofmp coor
                            uint32_t ohw_cur = ohw+row;
                            uint32_t oh = floor(ohw_cur / conv_ofmp_w_);
                            uint32_t ow = ohw_cur % conv_ofmp_w_;
                            // ifmp win coor
                            uint32_t win_i_ih_cur = (oh * conv_stride_h_) + kh*(conv_dilation_h_);
                            uint32_t win_i_iw_cur = (ow * conv_stride_w_) + kw*(conv_dilation_w_);
                            // padding 
                            bool pad_mask = (win_i_ih_cur < conv_top_border_ || win_i_ih_cur > conv_bottom_border_) ||
                                            (win_i_iw_cur < conv_left_border_ || win_i_iw_cur > conv_right_border_);
                            
                            std::vector<uint8_t> verify_a_buffer;

                            // pixel_coor -> byte_addr
                            for (uint32_t col = 0; col < tile_k; col += MM_A_BUFFER_WRITE_WIDTH)  // NOTE: bw is 64B
                            {
                                if(pad_mask) {
                                    // write zero to A buffer
                                    std::vector<uint8_t> zero_buf_vec(std::min(tile_k - col, MM_A_BUFFER_WRITE_WIDTH), 0);
                                    memcpy(a_buffer[row].data() + col, zero_buf_vec.data(), zero_buf_vec.size());

                                #ifdef ENABLE_VERIFY
                                    verify_a_buffer.insert(verify_a_buffer.end(), zero_buf_vec.begin(), zero_buf_vec.end());
                                    if (zero_buf_vec.size() < MM_A_BUFFER_WRITE_WIDTH) {
                                        verify_a_buffer.insert(verify_a_buffer.end(), MM_A_BUFFER_WRITE_WIDTH - zero_buf_vec.size(), 0);
                                    }
                                #endif
                                }
                                else{
                                    uint32_t read_size = std::min(tile_k - col, MM_A_BUFFER_WRITE_WIDTH);

                                    StReqReadUnimem req;
                                    StUnimemData data;

                                    uint32_t win_i_ih_cur_pad = win_i_ih_cur - conv_top_border_;
                                    uint32_t win_i_iw_cur_pad = win_i_iw_cur - conv_left_border_;
                                    uint32_t valid_width = conv_right_border_ - conv_left_border_ + 1;

                                    LOG(INFO) << "conv_read_a: win_i_ih_cur_pad: " << (uint32_t)win_i_ih_cur_pad << ", win_i_iw_cur_pad: " << (uint32_t)win_i_iw_cur_pad << ", valid_width: " << (uint32_t)valid_width << ", conv_src_act_stride_: " << (uint32_t)conv_src_act_stride_ << ", conv_act_start_addr_: " << (uint32_t)conv_act_start_addr_ << ", ic: " << (uint32_t)ic << ", col: " << (uint32_t)col;

                                    data.addr = conv_act_start_addr_ +  win_i_ih_cur_pad * valid_width * conv_src_act_stride_ + win_i_iw_cur_pad * conv_src_act_stride_ + ic + col;  
                                    data.data_size = read_size;

                                    LOG(INFO) << "conv_read_a: addr: " << data.addr << ", data_size: " << data.data_size;

                                    req.unimem_data.push_back(data);
                                    req.module_type = UNIMEM_REQ_TYPE_MM_A;

                                    a_buffer_req_read_to_unimem_->write(req);

                                    StRepReadUnimem read_data;
                                    a_buffer_data_read_from_unimem_->read(read_data);

                                    memcpy(a_buffer[row].data() + col, read_data.unimem_data[0].data.data(), read_data.unimem_data[0].data.size());
                                    
                                #ifdef ENABLE_VERIFY
                                    verify_a_buffer.insert(verify_a_buffer.end(), read_data.unimem_data[0].data.begin(), read_data.unimem_data[0].data.end());

                                    if (read_data.unimem_data[0].data.size() < MM_A_BUFFER_WRITE_WIDTH) {
                                        verify_a_buffer.insert(verify_a_buffer.end(), MM_A_BUFFER_WRITE_WIDTH - read_data.unimem_data[0].data.size(), 0);
                                    }
                                #endif
                                }
                            }
                            #ifdef ENABLE_VERIFY
                                verify_a_result_buffer_[row % MM_A_BUFFER_BANK_NUM].insert(verify_a_result_buffer_[row % MM_A_BUFFER_BANK_NUM].end(), verify_a_buffer.begin(), verify_a_buffer.end());
                            #endif
                        }

                        // #ifdef ENABLE_VERIFY
                        //     std::vector<uint8_t> pad_buf_vec(MM_A_BUFFER_WRITE_WIDTH, 0);
                        //     if(tile_m < tile_m_ ) {
                        //         for(uint32_t row = tile_m; row < tile_m_; row++) {
                        //             verify_a_result_buffer_[row % MM_A_BUFFER_BANK_NUM].insert(verify_a_result_buffer_[row % MM_A_BUFFER_BANK_NUM].end(), pad_buf_vec.begin(), pad_buf_vec.end());
                        //         }
                        //     }
                        // #endif

                        StMMInnerData inner_data;
                        inner_data.data = a_buffer;
                        inner_data.pos_m = 0;
                        inner_data.pos_n = oc;
                        inner_data.m_start = true;
                        inner_data.m_end = true;
                        inner_data.n_start = oc == 0;
                        inner_data.n_end = (oc + tile_n_) >= conv_oc_;
                        inner_data.b_start = ohw == 0;
                        inner_data.b_end = (ohw + tile_m_) >= conv_ofmp_h_*conv_ofmp_w_;
                        inner_data.bz = std::floor(( conv_ofmp_h_*conv_ofmp_w_) / tile_m_);
                        inner_data.bm = 0;
                        inner_data.bn = oc;
                        inner_data.ohw = ohw;
                        inner_data.tile_m = tile_m;

                        inner_data.k_start = ic == 0 && kh == 0 && kw == 0;
                        inner_data.k_end = (ic + tile_ka_) >= conv_ic_ && kh == (uint32_t)conv_kernel_h_ - 1 && kw == (uint32_t)conv_kernel_w_ - 1;

                        a_buffer_fifo_.write(inner_data);
                    }
                }
            }
        }
    }   
    // run_end_trigger_.notify();
}

void LPUMM::read_a_buffer() {
    while (true) {
        wait();
        wait(SC_ZERO_TIME);

        LOG(INFO) << "=== read_a_buffer config ===";
        LOG(INFO) << "mm_act_start_addr_: 0x" << std::hex << mm_act_start_addr_;
        LOG(INFO) << "mm_src_act_stride_: " << std::dec << mm_src_act_stride_;
        LOG(INFO) << "mm_ka_: " << mm_ka_ << ", tile_ka_: " << tile_ka_;
        LOG(INFO) << "mm_m_: " << mm_m_ << ", mm_n_: " << mm_n_ << ", mm_k_: " << mm_k_;

        if(mm_enable_) {
            mm_read_a();
        } else {
            conv_read_a();
        }
    }
}

void LPUMM::mm_read_b() {
#ifdef ENABLE_VERIFY
    verify_b_result_buffer_.resize(MM_B_BUFFER_BANK_NUM);
#endif

    for (uint32_t bz = 0; bz < mm_batch_; bz++) {
        for (uint32_t bm = 0; bm < mm_m_; bm += tile_m_) {
            for (uint32_t bn = 0; bn < mm_n_; bn += tile_n_) {
                for (uint32_t bk = 0; bk < mm_kb_; bk += tile_kb_) {

                    LOG(INFO) << "mm_read_b: mm_m_: " << mm_m_ << ", mm_n_: " << mm_n_ << ", mm_kb_: " << mm_kb_ << ", tile_m_: " << tile_m_ << ", tile_n_: " << tile_n_ << ", tile_kb_: " << tile_kb_;

                    uint32_t tile_k = std::min(tile_kb_, mm_kb_ - bk);
                    uint32_t tile_n = std::min(tile_n_, mm_n_ - bn);

                    std::vector<std::vector<uint8_t>> b_buffer(tile_n, std::vector<uint8_t>(tile_k));

                #ifdef ENABLE_VERIFY
                    std::vector<uint8_t> verify_b_buffer(tile_n * tile_k);
                    uint32_t verify_b_buffer_offset = 0;
                #endif
                    
                    for (uint32_t row = 0; row < tile_n; row += MM_B_ADDR_CHANNEL_NUM) {

                        uint32_t total_row = std::min(tile_n - row, MM_B_ADDR_CHANNEL_NUM);

                        for (uint32_t col = 0; col < tile_k; col += MM_B_BUFFER_WRITE_WIDTH) {

                            uint32_t read_size = std::min(tile_k - col, MM_B_BUFFER_WRITE_WIDTH);
                            
                            StReqReadUnimem req;

                            for (uint32_t i = 0; i < MM_B_ADDR_CHANNEL_NUM && i < total_row; i++) {

                                StUnimemData unimem_data;

                                unimem_data.addr = mm_weights_start_addr_ + bz * mm_n_ * mm_src_weights_stride_ +
                                                    (bn + row + i) * mm_src_weights_stride_ +
                                                    bk + col;

                            
                                LOG(WARNING) << "[B PORT " << i << "] addr=" << unimem_data.addr << ", size=" << read_size;
                                unimem_data.data_size = read_size;
                                req.unimem_data.push_back(unimem_data);
                            }
                            
                            req.module_type = UNIMEM_REQ_TYPE_MM_B;
                            b_buffer_req_read_to_unimem_->write(req);

                            StRepReadUnimem read_data;
                            b_buffer_data_read_from_unimem_->read(read_data);
                            
                            for (uint32_t i = 0; i < MM_B_ADDR_CHANNEL_NUM && i < total_row; i++) {
                                memcpy(b_buffer[row + i].data() + col, read_data.unimem_data[i].data.data(), read_data.unimem_data[i].data.size());

                            #ifdef ENABLE_VERIFY
                                if(row % (2 * MM_B_ADDR_CHANNEL_NUM) == 0) { // bank 0,1,2,3
                                    verify_b_result_buffer_[i].insert(verify_b_result_buffer_[i].end(), read_data.unimem_data[i].data.begin(), read_data.unimem_data[i].data.end());
                                    if (read_data.unimem_data[i].data.size() < MM_B_BUFFER_WRITE_WIDTH) {
                                        verify_b_result_buffer_[i].insert(verify_b_result_buffer_[i].end(), MM_B_BUFFER_WRITE_WIDTH - read_data.unimem_data[i].data.size(), 0);
                                    }

                                } else { // bank 4,5,6,7
                                    verify_b_result_buffer_[i+4].insert(verify_b_result_buffer_[i+4].end(), read_data.unimem_data[i].data.begin(), read_data.unimem_data[i].data.end());
                                    if (read_data.unimem_data[i].data.size() < MM_B_BUFFER_WRITE_WIDTH) {
                                        verify_b_result_buffer_[i+4].insert(verify_b_result_buffer_[i+4].end(), MM_B_BUFFER_WRITE_WIDTH - read_data.unimem_data[i].data.size(), 0);
                                    }
                                }

                                // memcpy(verify_b_buffer.data() + verify_b_buffer_offset, read_data.unimem_data[i].data.data(), read_data.unimem_data[i].data.size());
                                // verify_b_buffer_offset += read_data.unimem_data[i].data.size();
                            #endif
                            }
                        }
                    }

                    StMMInnerData inner_data;
                    inner_data.data = b_buffer;
                    inner_data.pos_m = bm;
                    inner_data.pos_n = bn;
                    inner_data.k_start = bk == 0;
                    inner_data.k_end = (bk + tile_kb_) >= mm_kb_;
                    inner_data.m_start = bm == 0;
                    inner_data.m_end = (bm + tile_m_) >= mm_m_;
                    inner_data.n_start = bn == 0;
                    inner_data.n_end = (bn + tile_n_) >= mm_n_;
                    inner_data.b_start = bz == 0;
                    inner_data.b_end = (bz + 1) >= mm_batch_;
                    inner_data.bz = bz;
                    inner_data.bm = bm;
                    inner_data.bn = bn;

                    b_buffer_fifo_.write(inner_data);

                #ifdef ENABLE_VERIFY
                    // verify_b_result_buffer_.push_back(verify_b_buffer);
                    // LOG(INFO) << "mm_read_b_buffer: verify_b_result_buffer_ push_back, time: " << sc_time_stamp();
                #endif
                    
                    b_buffer_read_end_trigger_.notify();

                    // LOG(INFO) << "mm_read_b_buffer: b_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();

                    wait(a_buffer_read_end_trigger_ & wgt_scale_buffer_read_end_trigger_ & meta_buffer_read_end_trigger_);

                    // LOG(INFO) << "mm_read_b_buffer: wait a_buffer_read_end_trigger_ & wgt_scale_buffer_read_end_trigger_ & meta_buffer_read_end_trigger_, time: " << sc_time_stamp();
                }
            }
        }
    }
}

void LPUMM::conv_read_b() {
#ifdef ENABLE_VERIFY
    verify_b_result_buffer_.resize(MM_B_BUFFER_BANK_NUM);
#endif
    for (uint32_t ohw = 0; ohw < conv_ofmp_h_*conv_ofmp_w_; ohw+=tile_m_)  // tile_m_ = 16
    {
        for (uint32_t oc = 0; oc < conv_oc_; oc+=tile_n_) // tile_n_ = 64
        {
            for (uint32_t kh = 0; kh < conv_kernel_h_; kh++)
            {
                for (uint32_t kw = 0; kw < conv_kernel_w_; kw++)
                {
                    for (uint32_t ic = 0; ic <  conv_ic_; ic+=tile_kb_)  // tile_ka_ = 256
                    {

                        uint32_t tile_k = std::min(tile_kb_, (uint32_t)(conv_ic_ - ic));
                        uint32_t tile_n = std::min(tile_n_, (uint32_t)(conv_oc_ - oc));

                        std::vector<std::vector<uint8_t>> b_buffer(tile_n_, std::vector<uint8_t>(tile_k,0));
                        uint32_t last_bank_id = 0;
                        for (uint32_t row = 0; row < tile_n; row+=MM_B_ADDR_CHANNEL_NUM) 
                        {

                            for (uint32_t col = 0; col < tile_k; col += MM_B_BUFFER_WRITE_WIDTH)  // NOTE: bw is 64B
                            {

                                uint32_t read_size = std::min(tile_k - col, MM_B_BUFFER_WRITE_WIDTH);
                            
                                StReqReadUnimem req;
                                for (uint32_t i = 0; i < MM_B_ADDR_CHANNEL_NUM && i < tile_n - row; i++) {  // WARNING: 
                                
                                    StUnimemData unimem_data;
                            
                                    unimem_data.addr = conv_weights_start_addr_ +  (oc+row+i)*(conv_src_weights_stride_ * conv_kernel_h_ * conv_kernel_w_) + 
                                                                                    kh*conv_kernel_w_*conv_src_weights_stride_ + 
                                                                                    kw*conv_src_weights_stride_ + ic + col;
                                                        
                                    unimem_data.data_size = read_size;
                                    req.unimem_data.push_back(unimem_data);
                                }

                                req.module_type = UNIMEM_REQ_TYPE_MM_B;
                                b_buffer_req_read_to_unimem_->write(req);

                                StRepReadUnimem read_data;
                                b_buffer_data_read_from_unimem_->read(read_data);
                                

                                for (uint32_t i = 0; i < MM_B_ADDR_CHANNEL_NUM && i < tile_n - row; i++) {
                                    memcpy(b_buffer[row + i].data() + col, read_data.unimem_data[i].data.data(), read_data.unimem_data[i].data.size());

                                #ifdef ENABLE_VERIFY
                                    if(row % (2 * MM_B_ADDR_CHANNEL_NUM) == 0) { // bank 0,1,2,3
                                        last_bank_id = i;
                                        // LOG(WARNING) << " conv b buffer id " << std::hex << i;
                                        verify_b_result_buffer_[i].insert(verify_b_result_buffer_[i].end(), read_data.unimem_data[i].data.begin(), read_data.unimem_data[i].data.end());
                                        if (read_data.unimem_data[i].data.size() < MM_B_BUFFER_WRITE_WIDTH) {
                                            verify_b_result_buffer_[i].insert(verify_b_result_buffer_[i].end(), MM_B_BUFFER_WRITE_WIDTH - read_data.unimem_data[i].data.size(), 0);
                                        }
    
                                    } else { // bank 4,5,6,7
                                        last_bank_id = i+4;
                                        // LOG(WARNING) << " conv b buffer id " << std::hex << i+4;                                        
                                        verify_b_result_buffer_[i+4].insert(verify_b_result_buffer_[i+4].end(), read_data.unimem_data[i].data.begin(), read_data.unimem_data[i].data.end());
                                        if (read_data.unimem_data[i].data.size() < MM_B_BUFFER_WRITE_WIDTH) {
                                            verify_b_result_buffer_[i+4].insert(verify_b_result_buffer_[i+4].end(), MM_B_BUFFER_WRITE_WIDTH - read_data.unimem_data[i].data.size(), 0);
                                        }
                                    }
    
                                    // memcpy(verify_b_buffer.data() + verify_b_buffer_offset, read_data.unimem_data[i].data.data(), read_data.unimem_data[i].data.size());
                                    // verify_b_buffer_offset += read_data.unimem_data[i].data.size();
                                #endif
                                }
                            }
                        }

                        #ifdef ENABLE_VERIFY
                            if(tile_n % tile_n_ != 0) {
                                std::vector<uint8_t> zero_data(MM_B_BUFFER_WRITE_WIDTH, 0);
                                for(uint32_t k = 0; k < tile_k; k += MM_B_BUFFER_WRITE_WIDTH) {
                                    for(uint32_t i = 1; i <= tile_n_ - tile_n % tile_n_; i++) {
                                        // LOG(WARNING) << " conv b buffer padding id " << std::hex << (last_bank_id + i) % MM_B_BUFFER_BANK_NUM;
                                        verify_b_result_buffer_[(last_bank_id + i) % MM_B_BUFFER_BANK_NUM].insert(verify_b_result_buffer_[(last_bank_id + i) % MM_B_BUFFER_BANK_NUM].end(), zero_data.begin(), zero_data.end());
                                    }
                                }
                            }
                        #endif

                        StMMInnerData inner_data;
                        inner_data.data = b_buffer;
                        inner_data.pos_m = 0;
                        inner_data.pos_n = oc;
                        inner_data.m_start = true;
                        inner_data.m_end = true;
                        inner_data.n_start = oc == 0;
                        inner_data.n_end = (oc + tile_n_) >= conv_oc_;
                        inner_data.b_start = ohw == 0;
                        inner_data.b_end = (ohw + tile_m_) >= conv_ofmp_h_*conv_ofmp_w_;
                        inner_data.bz = std::floor(( conv_ofmp_h_*conv_ofmp_w_) / tile_m_);
                        inner_data.bm = 0;
                        inner_data.bn = oc;
                        inner_data.ohw = ohw;
                        inner_data.tile_n = tile_n;

                        inner_data.k_start = ic == 0 && kh == 0 && kw == 0;
                        inner_data.k_end = (ic + tile_kb_) >= conv_ic_ && kh == (uint32_t)conv_kernel_h_ - 1 && kw == (uint32_t)conv_kernel_w_ - 1;
    
                        b_buffer_fifo_.write(inner_data);                    
                    }
                }
            }
        }
    }
}

void LPUMM::read_b_buffer() {
    while (true) {
        wait();
        wait(SC_ZERO_TIME);

        // clear_verify_buffer();

        LOG(INFO) << "=== read_b_buffer config ===";
        LOG(INFO) << "mm_weights_start_addr_: 0x" << std::hex << mm_weights_start_addr_;
        LOG(INFO) << "mm_ka_: " << mm_ka_ << ", tile_ka_: " << tile_ka_;
        LOG(INFO) << "mm_m_: " << mm_m_ << ", mm_n_: " << mm_n_ << ", mm_k_: " << mm_k_;

        if(mm_enable_) {
            mm_read_b();
        } else {
            conv_read_b();
        }
    }
}

void LPUMM::mm_read_meta() {
    for (uint32_t bz = 0; bz < mm_batch_; bz++) {
        for (uint32_t bm = 0; bm < mm_m_; bm += tile_m_) {
            
            uint32_t tile_m = std::min(tile_m_, mm_m_ - bm);

            for (uint32_t bn = 0; bn < mm_n_; bn += tile_n_) {

                uint32_t tile_n = std::min(tile_n_, mm_n_ - bn);

                std::vector<std::vector<uint8_t>> quant_scale_data;
                for (uint32_t bk = 0; bk < mm_k_; bk += tile_k_) {
                    
                    // LOG(INFO) << "mm_read_meta_buffer: wait b_buffer_read_end_trigger_, time: " << sc_time_stamp();
                    wait(b_buffer_read_end_trigger_);
                    // LOG(INFO) << "mm_read_meta_buffer: b_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();

                    uint32_t tile_k = std::min(tile_k_, mm_k_ - bk);

                    StMMInnerData inner_data;
                    inner_data.pos_m = bm;
                    inner_data.pos_n = bn;
                    inner_data.k_start = bk == 0;
                    inner_data.k_end = (bk + tile_k_) >= mm_k_;
                    inner_data.m_start = bm == 0;
                    inner_data.m_end = (bm + tile_m_) >= mm_m_;
                    inner_data.n_start = bn == 0;
                    inner_data.n_end = (bn + tile_n_) >= mm_n_;
                    inner_data.b_start = bz == 0;
                    inner_data.b_end = (bz + 1) >= mm_batch_;
                    inner_data.bz = bz;
                    inner_data.bm = bm;
                    inner_data.bn = bn;

                    /********************************************** act scale, per token  *****************************************************/
                    if (mm_input_act_type_ != MM_DATA_TYPE_FP16) {
                        std::vector<std::vector<uint8_t>> verify_act_scale_data;
                        inner_data.data = mm_read_act_scale(bz, bm, tile_m, verify_act_scale_data);
                        act_scale_fifo_.write(inner_data);

                    #ifdef ENABLE_VERIFY
                        verify_act_scale_buffer_.push_back(verify_act_scale_data);
                        LOG(INFO) << "mm_read_meta_buffer: verify_act_scale_buffer_ push_back, time: " << sc_time_stamp();
                    #endif
                    }

                    /**********************************************  quant scale  *****************************************************/
                    if (mm_output_type_ != MM_DATA_TYPE_FP16 && mm_output_type_ != MM_DATA_TYPE_BF16) {
                        if(bk == 0) {
                            std::vector<std::vector<uint8_t>> verify_quant_scale_data;
                            quant_scale_data = mm_read_quant_scale(bz, bm, tile_m, verify_quant_scale_data);

                        #ifdef ENABLE_VERIFY
                            verify_quant_scale_buffer_.push_back(verify_quant_scale_data);
                            LOG(INFO) << "mm_read_meta_buffer: verify_quant_scale_buffer_ push_back, time: " << sc_time_stamp();
                        
                        #endif
                        }

                        inner_data.data = quant_scale_data;
                        quant_scale_fifo_.write(inner_data);
                    }

                    /**********************************************  bias data  *****************************************************/
                    if(mm_bias_en_) {
                        std::vector<std::vector<uint8_t>> verify_bias_data;
                        inner_data.data = mm_read_bias(bz, bn, tile_n, verify_bias_data);
                        bias_fifo_.write(inner_data);

                    #ifdef ENABLE_VERIFY
                        verify_bias_buffer_.push_back(verify_bias_data);
                        LOG(INFO) << "mm_read_meta_buffer: verify_bias_buffer_ push_back, time: " << sc_time_stamp();
                    #endif
                    }
                    
                    /**********************************************  zero point weights  *****************************************************/
                    if(mm_input_weights_type_ == MM_DATA_TYPE_UINT4) {
                        std::vector<std::vector<uint8_t>> verify_w_zero_data;
                        inner_data.data = mm_read_w_zero(bz, bn, bk, tile_n, tile_k, verify_w_zero_data);
                        w_zero_fifo_.write(inner_data);

                    #ifdef ENABLE_VERIFY
                        verify_w_zero_buffer_.push_back(verify_w_zero_data);
                        LOG(INFO) << "mm_read_meta_buffer: verify_w_zero_buffer_ push_back, time: " << sc_time_stamp();
                    #endif
                    }

                    // /**********************************************  weights scale  *****************************************************/
                    // if(mm_input_weights_type_ != MM_DATA_TYPE_FP16) {
                    //     inner_data.data = mm_read_w_scale(bz, bn, bk, tile_n, tile_k);
                    //     w_scale_fifo_.write(inner_data);
                    // }

                    // todo rtl行为未确定
                    /**********************************************  sparse idx  *****************************************************/
                    if(mm_sparse_mode_ != MM_SPARSE_TYPE_NONE) {
                        std::vector<std::vector<uint8_t>> verify_sparse_idx_data;
                        inner_data.data = mm_read_sparse_idx(bz, bn, bk, tile_n, tile_k, verify_sparse_idx_data);
                        sparse_idx_fifo_.write(inner_data);

                    #ifdef ENABLE_VERIFY
                        verify_sparse_idx_buffer_.push_back(verify_sparse_idx_data);
                        LOG(INFO) << "mm_read_meta_buffer: verify_sparse_idx_buffer_ push_back, time: " << sc_time_stamp();
                    #endif
                    }

                    meta_buffer_read_end_trigger_.notify();
                    // LOG(INFO) << "mm_read_meta_buffer: meta_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();
                }
            }
        }
    }
}

void LPUMM::conv_read_meta() {
    for (size_t ohw = 0; ohw < conv_ofmp_h_*conv_ofmp_w_; ohw+=tile_m_)  // tile_m_ = 16
    {
        for (size_t oc = 0; oc < conv_oc_; oc+=tile_n_) // tile_n_ = 64
        {
            uint32_t tile_n = std::min(tile_n_, (uint32_t)(conv_oc_ - oc));

            /**********************************************  bias data  *****************************************************/
            uint32_t bias_size = tile_n * sizeof(uint16_t);
            std::vector<std::vector<uint8_t>> bias_data(1, std::vector<uint8_t>(bias_size, 0));
            if(conv_bias_en_) {
                for (uint32_t i = 0; i < bias_size; i += MM_META_READ_WIDTH) {
                    
                    uint32_t read_size = std::min(MM_META_READ_WIDTH,  uint32_t(tile_n * sizeof(uint16_t) - i));

                    StReqReadUnimem req;
                    StUnimemData unimem_data;
                    unimem_data.addr = conv_bias_addr_  + oc * sizeof(uint16_t) + i;
                    unimem_data.data_size = read_size;
                    req.unimem_data.push_back(unimem_data);
                    
                    req.module_type = UNIMEM_REQ_TYPE_MM_META;
                    
                    meta_buffer_req_read_to_unimem_->write(req);

                    StRepReadUnimem read_data;
                    meta_buffer_data_read_from_unimem_->read(read_data);
                    
                    memcpy(bias_data[0].data() + i, read_data.unimem_data[0].data.data(), read_data.unimem_data[0].data.size());
                }
            }

            uint32_t quant_scale_size = tile_n * sizeof(uint16_t);
            std::vector<std::vector<uint8_t>> quant_scale_data(1, std::vector<uint8_t>(quant_scale_size));
            
            // todo  not support conv_quant_per_channel now 2025-08-14
            if(conv_quant_per_channel_) 
            {                
                for (uint32_t i = 0; i < quant_scale_size; i += MM_META_READ_WIDTH) {
                    
                    uint32_t read_size = std::min(MM_META_READ_WIDTH, quant_scale_size - i);

                    StReqReadUnimem req;
                    StUnimemData unimem_data;
                    unimem_data.addr = conv_quant_scale_addr_  + oc * sizeof(uint16_t) + i;
                    unimem_data.data_size = read_size;
                    req.unimem_data.push_back(unimem_data);
                    
                    req.module_type = UNIMEM_REQ_TYPE_MM_META;
                    
                    meta_buffer_req_read_to_unimem_->write(req);

                    StRepReadUnimem read_data;
                    meta_buffer_data_read_from_unimem_->read(read_data);
                    
                    memcpy(quant_scale_data[0].data() + i, read_data.unimem_data[0].data.data(), read_data.unimem_data[0].data.size());
                }
            }
            else
            {
                for (uint32_t i = 0; i < quant_scale_size; i += sizeof(uint16_t)) {
                    memcpy(quant_scale_data[0].data() + i, &conv_quant_scale_ , sizeof(uint16_t));
                }
            }
            
            #ifdef ENABLE_VERIFY
                if (conv_bias_en_) {
                    verify_bias_buffer_.push_back(bias_data);
                    LOG(INFO) << "mm_read_meta_buffer: verify_bias_buffer_ push_back, time: " << sc_time_stamp();
                }

                verify_quant_scale_buffer_.push_back(quant_scale_data);
                LOG(INFO) << "mm_read_meta_buffer: verify_quant_scale_buffer_ push_back, time: " << sc_time_stamp();
            #endif


            for (size_t kh = 0; kh < conv_kernel_h_; kh++)
            {
                for (size_t kw = 0; kw < conv_kernel_w_; kw++)
                {
                    for (size_t ic = 0; ic <  conv_ic_; ic+=tile_kb_)
                    {
                        StMMInnerData inner_data;
                        inner_data.pos_m = 0;
                        inner_data.pos_n = oc;
                        inner_data.m_start = true;
                        inner_data.m_end = true;
                        inner_data.n_start = oc == 0;
                        inner_data.n_end = (oc + tile_n_) >= conv_oc_;
                        inner_data.b_start = ohw == 0;
                        inner_data.b_end = (ohw + tile_m_) >= conv_ofmp_h_*conv_ofmp_w_;
                        inner_data.bz = std::floor(( conv_ofmp_h_*conv_ofmp_w_) / tile_m_);
                        inner_data.bm = 0;
                        inner_data.bn = oc;

                        inner_data.k_start = ic == 0 && kh == 0 && kw == 0;
                        inner_data.k_end = (ic + tile_kb_) >= conv_ic_ && kh == (uint32_t)conv_kernel_h_ - 1 && kw == (uint32_t)conv_kernel_w_ - 1;

                        if (conv_bias_en_) {
                            inner_data.data = bias_data;
                            bias_fifo_.write(inner_data);
            
                            // #ifdef ENABLE_VERIFY
                            //     verify_bias_buffer_.push_back(bias_data);
                            //     LOG(INFO) << "mm_read_meta_buffer: verify_bias_buffer_ push_back, time: " << sc_time_stamp();
                            // #endif
                        }
            
                        // if (conv_quant_per_channel_) {
                            inner_data.data = quant_scale_data;
                            quant_scale_fifo_.write(inner_data);
            
                            // #ifdef ENABLE_VERIFY
                            //     verify_quant_scale_buffer_.push_back(quant_scale_data);
                            //     LOG(INFO) << "mm_read_meta_buffer: verify_quant_scale_buffer_ push_back, time: " << sc_time_stamp();
                            // #endif
                        // }
                    }
                }
            }
        }
    }
}

void LPUMM::read_meta_buffer() {
    while (true) {
        wait();
        wait(SC_ZERO_TIME);

        LOG(INFO) << "mm_read_meta_buffer: " << sc_time_stamp();

        /*
         *  读取bias，zero point， weights scale, act scale, quant scale
         */

        if(mm_enable_) {
            mm_read_meta();
        } else {
            conv_read_meta();
        }
    }
}


void LPUMM::read_wgt_scale_buffer() {
    while (true) {
        wait();
        wait(SC_ZERO_TIME);

        if(!mm_enable_) {
            continue;
        }

        LOG(INFO) << "mm_read_wgt_scale_buffer: " << sc_time_stamp();

        verify_weight_scale_buffer_.resize(MM_W_SCALE_BANK_NUM, std::vector<uint8_t>(0));

        /*
         *  读取weights scale
         */

        for (uint32_t bz = 0; bz < mm_batch_; bz++) {
            for (uint32_t bm = 0; bm < mm_m_; bm += tile_m_) {
                
                uint32_t tile_m = std::min(tile_m_, mm_m_ - bm);

                for (uint32_t bn = 0; bn < mm_n_; bn += tile_n_) {

                    uint32_t tile_n = std::min(tile_n_, mm_n_ - bn);

                    for (uint32_t bk = 0; bk < mm_k_; bk += tile_k_) {

                        // LOG(INFO) << "mm_read_wgt_scale_buffer: wait b_buffer_read_end_trigger_, time: " << sc_time_stamp();
                        wait(b_buffer_read_end_trigger_);
                        // LOG(INFO) << "mm_read_wgt_scale_buffer: b_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();

                        uint32_t tile_k = std::min(tile_k_, mm_k_ - bk);

                        StMMInnerData inner_data;
                        inner_data.pos_m = bm;
                        inner_data.pos_n = bn;
                        inner_data.k_start = bk == 0;
                        inner_data.k_end = (bk + tile_k_) >= mm_k_;
                        inner_data.m_start = bm == 0;
                        inner_data.m_end = (bm + tile_m_) >= mm_m_;
                        inner_data.n_start = bn == 0;
                        inner_data.n_end = (bn + tile_n_) >= mm_n_;
                        inner_data.b_start = bz == 0;
                        inner_data.b_end = (bz + 1) >= mm_batch_;
                        inner_data.bz = bz;
                        inner_data.bm = bm;
                        inner_data.bn = bn;


                        /**********************************************  weights scale  *****************************************************/
                        if(mm_input_weights_type_ != MM_DATA_TYPE_FP16) {
                            std::vector<std::vector<uint8_t>> verify_w_scale_data;
                            inner_data.data = mm_read_w_scale(bz, bn, bk, tile_n, tile_k, verify_w_scale_data);
                            w_scale_fifo_.write(inner_data);

                    // #ifdef ENABLE_VERIFY
                    //     verify_weight_scale_buffer_.push_back(verify_w_scale_data);
                    //     LOG(INFO) << "mm_read_wgt_scale_buffer: verify_weight_scale_buffer_ push_back, time: " << sc_time_stamp();
                    // #endif
                        }
                        
                        wgt_scale_buffer_read_end_trigger_.notify();
                        // LOG(INFO) << "mm_read_wgt_scale_buffer: wgt_scale_buffer_read_end_trigger_ notify, time: " << sc_time_stamp();
                    }
                }
            }
        }
    }
}

void LPUMM::pe_compute() {
    while (true) {
        wait();
        wait(SC_ZERO_TIME);

        LOG(INFO) << "mm_pe_compute start: " << sc_time_stamp();

        run_pe();

        // LOG(INFO) << "mm_pe_compute end: " << sc_time_stamp();
    }
}

uint32_t LPUMM::get_pc_n_num() {
    uint32_t pc_n_num = 0;
    if(mm_input_weights_type_ == MM_DATA_TYPE_FP16) {
        pc_n_num = MM_PC_BIT16_N_NUM;
    } else {
        pc_n_num = MM_PC_N_NUM;
    }

    return pc_n_num;
}

void LPUMM::pc_compute() {

    while (true) {
        wait();
        wait(SC_ZERO_TIME);

        StMMPCData pc_data = pe_to_pc_fifo_.read();

        verify_pc_result_.clear();

        LOG(WARNING) << "mm_pc_compute start: " << sc_time_stamp();

        uint32_t pc_n_num = get_pc_n_num();

        std::vector<std::vector<LPUFloat32>> c_buffer = pc_data.c_buffer;
        std::vector<std::vector<uint8_t>> bias_buffer = pc_data.bias_buffer;
        std::vector<std::vector<uint8_t>> quant_scale_buffer = pc_data.quant_scale_buffer;
        uint32_t bz = pc_data.bz;
        uint32_t bm = pc_data.bm;
        uint32_t bn = pc_data.bn;
        uint32_t ohw = pc_data.ohw;

        uint32_t real_tile_m = pc_data.tile_m;
        uint32_t real_tile_n = pc_data.tile_n;

        bool n_start = pc_data.n_start;

        uint32_t tile_m = c_buffer.size();
        uint32_t tile_n = c_buffer[0].size();

        if(!mm_enable_) {
            tile_m = real_tile_m;
            tile_n = real_tile_n;
        }

    #ifdef ENABLE_VERIFY
        std::vector<std::vector<uint8_t>> verify_c_buffer;
        verify_c_buffer.resize(tile_m);
        for(uint32_t m = 0; m < tile_m; m++) {
            verify_c_buffer[m].resize(tile_n*4);
            for(uint32_t n = 0; n < tile_n; n++) {
                verify_c_buffer[m][n*4] = c_buffer[m][n].get_bits() & 0xFF;
                verify_c_buffer[m][n*4+1] = c_buffer[m][n].get_bits() >> 8 & 0xFF;
                verify_c_buffer[m][n*4+2] = c_buffer[m][n].get_bits() >> 16 & 0xFF;
                verify_c_buffer[m][n*4+3] = c_buffer[m][n].get_bits() >> 24 & 0xFF;
            }
        }
        verify_c_tile_buffer_.push_back(verify_c_buffer);
        LOG(INFO) << "mm_pc_compute: verify_c_tile_buffer_ size: " << verify_c_tile_buffer_.size();;
    #endif

    #ifdef ENABLE_VERIFY
        for (uint32_t m = 0; m < tile_m; m++) {
            for (uint32_t n = 0; n < tile_n; n++) {
                LOG(INFO) << "c_buffer[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << (uint32_t)c_buffer[m][n].get_bits();
            }
        }
    #endif

        // convert fp32 to fp1-8-10
        std::vector<std::vector<LPUFloat1_8_10>> res_fp_1_8_10(tile_m, std::vector<LPUFloat1_8_10>(tile_n));
        for (uint32_t m = 0; m < tile_m; m++) {
            for (uint32_t n = 0; n < tile_n; n++) {
                // res_fp_1_8_10[m][n] = c_buffer[m][n].to_float1_8_10();
                res_fp_1_8_10[m][n] = mm_fp32_to_fp1_8_10(c_buffer[m][n]);

            #ifdef ENABLE_VERIFY
                LOG(INFO) << "to fp1_8_10[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << res_fp_1_8_10[m][n].get_bits() << ", c_buffer: " << std::hex << (uint32_t)c_buffer[m][n].get_bits() << ", m: " << m << ", n: " << n;
            #endif
            }
        }
                    
        // bias
        std::vector<uint8_t> verify_bias_buffer;
        if ((mm_bias_en_ && mm_enable_) || (conv_bias_en_ && !mm_enable_)) {
            uint16_t* bias_ptr = (uint16_t*)bias_buffer[0].data();
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_fp_1_8_10[m][n] = mm_fp1_8_10_add_fp16(res_fp_1_8_10[m][n], LPUFloat16(bias_ptr[n]));

                #ifdef ENABLE_VERIFY
                    LOG(INFO) << "add bias[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << res_fp_1_8_10[m][n].get_bits() << ", bias: " << std::hex << (uint32_t)bias_ptr[n] << ", m: " << m << ", n: " << n;
                    // if(m == 0) {
                        save_bias_tile(verify_bias_buffer, &bias_ptr[n]);
                    // }

                    if(mm_input_weights_type_ == MM_DATA_TYPE_FP16) {
                        uint16_t zero_data = 0;
                        if((n+1) % pc_n_num == 0) { 
                            for(uint32_t i = 0; i < pc_n_num; i++) {
                                save_bias_tile(verify_bias_buffer, &zero_data);
                            }
                        }
                    }

                    if(n == tile_n - 1) {
                        if(tile_n % pc_n_num != 0) {
                            uint32_t left_size = (pc_n_num - tile_n % pc_n_num) * 2;
                            verify_bias_buffer.insert(verify_bias_buffer.end(), bias_buffer[0].begin() + tile_n * 2, bias_buffer[0].begin() + tile_n * 2 + left_size);
                            LOG(INFO) << "insert zero data: " << left_size << " tile_n: " << tile_n << " n: " << n;

                            if(mm_input_weights_type_ == MM_DATA_TYPE_FP16) {
                                uint16_t zero_data = 0;
                                for(uint32_t i = 0; i < pc_n_num; i++) {
                                    save_bias_tile(verify_bias_buffer, &zero_data);
                                }
                            }
                        }
                    }

                #endif
                }
            }

        #ifdef ENABLE_VERIFY
            verify_read_bias_buffer_.push_back(verify_bias_buffer);
        #endif

        } else {
            for(uint32_t m = 0; m < tile_m; m++) {
                for(uint32_t n = 0; n < tile_n; n++) {
                    res_fp_1_8_10[m][n] = mm_fp1_8_10_add_fp16(res_fp_1_8_10[m][n], LPUFloat16((uint16_t)0));
                }
            }
        }

        // relu
        if ((mm_relu_en_ && mm_enable_) || (conv_relu_en_&& !mm_enable_)) {
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    LPUFloat1_8_10 res = res_fp_1_8_10[m][n];
                    res_fp_1_8_10[m][n] = res.relu();

                #ifdef ENABLE_VERIFY
                    LPUFloat32 tmp = res.to_float32();
                    // LOG(INFO) << "relu[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << (uint32_t)tmp.get_bits() << ", relu: " << std::hex << (uint32_t)res_fp_1_8_10[m][n].get_bits();
                #endif
                }
            }
        }

        // out max
        if (mm_max_en_ && mm_enable_) {

        // #ifdef ENABLE_VERIFY
        //     verify_max_out_data_.resize(mm_m_, (uint32_t)0);
        // #endif

            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    if (res_fp_1_8_10[m][n].to_float32() > max_out_data_[bz][bm+m].to_float32()) {
                        max_out_data_[bz][bm+m] = res_fp_1_8_10[m][n].to_float32();
                    // #ifdef ENABLE_VERIFY
                    //     verify_max_out_data_[bm+m] = res_fp_1_8_10[m][n].get_bits();
                    // #endif
                    }
                }
            }
            for (uint32_t m = 0; m < max_out_data_[bz].size(); m++) {
                LOG(INFO) << "max_out_data[" << bz << "][" << bm + m << "]: " << std::hex << max_out_data_[bz][m].get_bits();
            }
        }

        // out quant
        std::vector<uint8_t> verify_quant_scale_buffer;
        if ((mm_output_type_ != MM_DATA_TYPE_FP16 && mm_output_type_ != MM_DATA_TYPE_BF16 && mm_enable_) || (!mm_enable_)) {
            uint16_t* quant_scale_fp16 = (uint16_t*)quant_scale_buffer[0].data();
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    // LOG(INFO) << "quant_scale_fp16[m]: " << LPUFloat16(quant_scale_fp16[m]).to_float32() << ", m: " << m << ", n: " << n;
                    if(pc_out_scale_type_ == MM_PC_OUT_SCALE_PER_TOKEN) {
                        res_fp_1_8_10[m][n] = mm_fp1_8_10_mult_fp16(res_fp_1_8_10[m][n], LPUFloat16(quant_scale_fp16[m]));
                    }
                    else if(pc_out_scale_type_ == MM_PC_OUT_SCALE_PER_CHANNEL) {
                        res_fp_1_8_10[m][n] = mm_fp1_8_10_mult_fp16(res_fp_1_8_10[m][n], LPUFloat16(quant_scale_fp16[n]));
                    } else {
                        LOG(FATAL) << "Unsupported pc_out_scale_type: " << pc_out_scale_type_;
                    }
                #ifdef ENABLE_VERIFY
                    if(pc_out_scale_type_ == MM_PC_OUT_SCALE_PER_TOKEN && n % pc_n_num == 0) {
                        save_quant_scale_tile(verify_quant_scale_buffer, &quant_scale_fp16[m]);
                        LOG(INFO) << "out quant[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << res_fp_1_8_10[m][n].get_bits() << ", quant_scale_fp16: " << std::hex << (uint32_t)quant_scale_fp16[m] << " pc_n_num: " << pc_n_num;
                    }
                    else if (pc_out_scale_type_ == MM_PC_OUT_SCALE_PER_CHANNEL) {
                        save_quant_scale_tile(verify_quant_scale_buffer, &quant_scale_fp16[n]);
                        LOG(INFO) << "out quant[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << res_fp_1_8_10[m][n].get_bits() << ", quant_scale_fp16: " << std::hex << (uint32_t)quant_scale_fp16[n] << " pc_n_num: " << pc_n_num;
                    }
                #endif
                }

            #ifdef ENABLE_VERIFY
                if(pc_out_scale_type_ == MM_PC_OUT_SCALE_PER_CHANNEL && (tile_n*2) % MM_QUANT_SCALE_WIDTH != 0) {
                    uint8_t zero_data[MM_QUANT_SCALE_WIDTH] = {0};
                    // LOG(ERROR) << "tile_n % MM_QUANT_SCALE_WIDTH: " << MM_QUANT_SCALE_WIDTH - tile_n % MM_QUANT_SCALE_WIDTH << " tile_n " << tile_n;
                    verify_quant_scale_buffer.insert(verify_quant_scale_buffer.end(), zero_data, zero_data + MM_QUANT_SCALE_WIDTH - (tile_n * 2) % MM_QUANT_SCALE_WIDTH);
                }
            #endif
            }

            // if(pc_out_scale_type_ == MM_PC_OUT_SCALE_PER_TOKEN && tile_m % MM_QUANT_SCALE_WIDTH != 0) {
            //     uint8_t zero_data[MM_QUANT_SCALE_WIDTH] = {0};
            //     verify_quant_scale_buffer.insert(verify_quant_scale_buffer.end(), zero_data, zero_data + MM_QUANT_SCALE_WIDTH - tile_m % MM_QUANT_SCALE_WIDTH);
            // }

            #ifdef ENABLE_VERIFY
                verify_read_quant_scale_buffer_.push_back(verify_quant_scale_buffer);
            #endif
        }
                    
        // out int8
        std::vector<uint8_t> res_int;
        if ((mm_output_type_ == MM_DATA_TYPE_INT8 && mm_enable_) || (conv_output_type_ == MM_DATA_TYPE_INT8 && !mm_enable_)) {
            std::vector<std::vector<uint8_t>> res_int8(tile_m, std::vector<uint8_t>(tile_n));
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int8[m][n] = res_fp_1_8_10[m][n].to_int8();
                #ifdef ENABLE_VERIFY
                    LOG(INFO) << "out int8[" << bz << "][" << bm + m << "][" << n << "]: " << (int32_t)res_int8[m][n] << ", res_fp_1_8_10: " << res_fp_1_8_10[m][n].to_float32();
                #endif
                }
            }

            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int.push_back(res_int8[m][n]);
                }
            }
        }
        // out uint8
        else if ((mm_output_type_ == MM_DATA_TYPE_UINT8 && mm_enable_) || (conv_output_type_ == MM_DATA_TYPE_UINT8 && !mm_enable_)) {
            std::vector<uint8_t> res_uint8(tile_m * tile_n);
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_uint8[m * tile_n + n] = res_fp_1_8_10[m][n].to_uint8();
                #ifdef ENABLE_VERIFY
                    LOG(INFO) << "out uint8[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << (uint32_t)res_uint8[m * tile_n + n] << ", res_fp_1_8_10: " << std::hex << res_fp_1_8_10[m][n].get_bits();
                #endif
                }
            }

            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int.push_back(res_uint8[m * tile_n + n]);
                }
            }
        }
        // int16
        else if ((mm_output_type_ == MM_DATA_TYPE_INT16 && mm_enable_) || (conv_output_type_ == MM_DATA_TYPE_INT16 && !mm_enable_)) {
            std::vector<uint16_t> res_int16(tile_m * tile_n);
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int16[m * tile_n + n] = res_fp_1_8_10[m][n].to_int16();
                #ifdef ENABLE_VERIFY
                    LOG(INFO) << "out int16[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << (uint32_t)res_int16[m * tile_n + n] << ", res_fp_1_8_10: " << std::hex << res_fp_1_8_10[m][n].get_bits();
                #endif
                }
            }

            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int.push_back(res_int16[m * tile_n + n] & 0xFF);
                    res_int.push_back(res_int16[m * tile_n + n] >> 8);
                }
            }
        }
        // out fp8
        else if ((mm_output_type_ == MM_DATA_TYPE_FP8 && mm_enable_) || (conv_output_type_ == MM_DATA_TYPE_FP8 && !mm_enable_)) {
            std::vector<uint8_t> res_fp8(tile_m * tile_n);
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_fp8[m * tile_n + n] = res_fp_1_8_10[m][n].to_fp8e4m3().get_bits();
                #ifdef ENABLE_VERIFY
                    LOG(INFO) << "out fp8[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << (uint32_t)res_fp8[m * tile_n + n] << ", res_fp_1_8_10: " << std::hex << (uint32_t)res_fp_1_8_10[m][n].get_bits();
                #endif
                }
            }

            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int.push_back(res_fp8[m * tile_n + n]);
                }
            }
        }
        // out fp16
        else if ((mm_output_type_ == MM_DATA_TYPE_FP16 && mm_enable_) || (conv_output_type_ == MM_DATA_TYPE_FP16 && !mm_enable_)) {
            std::vector<uint16_t> res_fp16(tile_m * tile_n);
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    LPUFloat16 fp16 = res_fp_1_8_10[m][n].to_fp16();
                    // if (fp16.get_exponent() == 0) {
                    //     res_fp16[m * tile_n + n] = fp16.sign_bit() ? 0x8000 : 0x0000;
                    // } else {
                    res_fp16[m * tile_n + n] = (uint16_t)(fp16.get_bits() & 0xFFFF);
                    // }
                #ifdef ENABLE_VERIFY
                    LOG(INFO) << "out fp16[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << res_fp16[m * tile_n + n] << ", fp16: " << fp16.to_float32();
                #endif
                }
            }
            
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int.push_back(res_fp16[m * tile_n + n] & 0xFF);
                    res_int.push_back(res_fp16[m * tile_n + n] >> 8);
                }
            }
        }
        // out bf16
        else if ((mm_output_type_ == MM_DATA_TYPE_BF16 && mm_enable_) || (conv_output_type_ == MM_DATA_TYPE_BF16 && !mm_enable_)) {
            std::vector<uint16_t> res_bf16(tile_m * tile_n);
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    LPUBFloat16 bf16 = res_fp_1_8_10[m][n].to_bf16();
                    if (bf16.get_exponent() == 0) {
                        res_bf16[m * tile_n + n] = bf16.sign_bit() ? 0x8000 : 0x0000;
                    } else {
                        res_bf16[m * tile_n + n] = (uint16_t)(bf16.get_bits() & 0xFFFF);
                    }
                    #ifdef ENABLE_VERIFY
                        LOG(INFO) << "out bf16[" << bz << "][" << bm + m << "][" << n << "]: " << std::hex << res_bf16[m * tile_n + n] << ", bf16: " << bf16.to_float32();
                    #endif
                }
            }

            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n; n++) {
                    res_int.push_back(res_bf16[m * tile_n + n] & 0xFF);
                    res_int.push_back(res_bf16[m * tile_n + n] >> 8);
                }
            }
        }
        else {
            LOG(FATAL) << "Unsupported output type: " << (uint32_t)mm_output_type_;
        }

    #ifdef ENABLE_VERIFY
        verify_pc_result_.push_back(res_int);
    #endif

        // 写回unimem
        if(mm_enable_){
            StReqWriteUnimem write_req;
            uint32_t out_type_size = ((mm_output_type_ == MM_DATA_TYPE_FP16) || (mm_output_type_ == MM_DATA_TYPE_INT16) || (mm_output_type_ == MM_DATA_TYPE_BF16)) ? 2 : 1;
            uint64_t start_addr = mm_out_addr_ + bz * mm_m_ * mm_dst_stride_ + bm * mm_dst_stride_ + bn * out_type_size;

            uint32_t tile_n_size = res_int.size()/tile_m;
            for (uint32_t m = 0; m < tile_m; m++) {
                for (uint32_t n = 0; n < tile_n_size; n+=MM_WRITE_WIDTH) {

                    uint32_t write_size = std::min(MM_WRITE_WIDTH, tile_n_size - n);

                    StUnimemData unimem_data;
                    unimem_data.addr = start_addr + m * mm_dst_stride_ + n;
                    auto iter = res_int.begin() + m * tile_n_size;
                    // LOG(WARNING) << "mm_pc_compute: write addr: 0x" << std::hex << unimem_data.addr << ", size: " << write_size << ", data: " << (uint32_t)iter[0] << ", " << (uint32_t)iter[1] << ", " << (uint32_t)iter[2] << ", " << (uint32_t)iter[3] << ", " << (uint32_t)iter[4] << ", " << (uint32_t)iter[5] << ", " << (uint32_t)iter[6] << ", " << (uint32_t)iter[7];
                    unimem_data.data = std::vector<uint8_t>(res_int.begin() + m * tile_n_size + n, res_int.begin() + m * tile_n_size + n + write_size);

                    write_req.unimem_data.push_back(unimem_data);
                    write_req.module_type = UNIMEM_REQ_TYPE_MM_A;
                    write_data_to_unimem_->write(write_req);
                }
            }
        }
        else {
            // conv output
            StReqWriteUnimem write_req;
            uint32_t out_type_size = ((conv_output_type_ == MM_DATA_TYPE_FP16) || (conv_output_type_ == MM_DATA_TYPE_INT16) || (conv_output_type_ == MM_DATA_TYPE_BF16)) ? 2 : 1;
            uint64_t start_addr = conv_out_addr_ + ohw * conv_dst_stride_ + bn * out_type_size;

            // LOG(WARNING) << "mm_pc_compute: write conv out addr: " << start_addr << " conv_out_addr_: " << conv_out_addr_ << " conv_dst_stride_ " << conv_dst_stride_ << ", ohw: " << ohw << ", bn: " << bn << ", out_type_size: " << out_type_size;

            uint32_t tile_n_size = res_int.size()/tile_m;

            uint32_t real_tile_n_size = real_tile_n * out_type_size;

            // LOG(WARNING) << "mm_pc_compute: write conv out tile_m: " << real_tile_m << " tile_n: " << real_tile_n << " tile_n_size: " << tile_n_size << " tile_m: " << tile_m;

            for (uint32_t m = 0; m < real_tile_m; m++) {
                for (uint32_t n = 0; n < real_tile_n_size; n+=MM_WRITE_WIDTH) {

                    uint32_t write_size = std::min(MM_WRITE_WIDTH, tile_n_size - n);

                    StUnimemData unimem_data;
                    unimem_data.addr = start_addr + m * conv_dst_stride_ +  n;
                    // LOG(INFO) << "mm_pc_compute: write addr: " << unimem_data.addr << " m: " << m << " n: " << n << " conv_dst_stride_ " << conv_dst_stride_ << ", size: " << write_size;
                    unimem_data.data = std::vector<uint8_t>(res_int.begin() + m * tile_n_size + n, res_int.begin() + m * tile_n_size + n + write_size);

                    // for(uint32_t i = 0; i < write_size; i++) {
                    //     LOG(INFO) << "mm_pc_compute: write data: " << std::hex << (uint32_t)unimem_data.data[i + m * tile_n_size + n];
                    // }

                    LOG(WARNING) << "mm_pc_compute: write addr: " << unimem_data.addr << " m: " << m << " n: " << n << " conv_dst_stride_ " << conv_dst_stride_ << ", size: " << write_size << " data: " << (uint32_t)unimem_data.data[0] << " " << (uint32_t)unimem_data.data[1] << " " << (uint32_t)unimem_data.data[2] << " " << (uint32_t)unimem_data.data[3] << " " << (uint32_t)unimem_data.data[4] << " " << (uint32_t)unimem_data.data[5] << " " << (uint32_t)unimem_data.data[6] << " " << (uint32_t)unimem_data.data[7];
                    

                    write_req.unimem_data.push_back(unimem_data);
                    write_req.module_type = UNIMEM_REQ_TYPE_MM_A;
                    write_data_to_unimem_->write(write_req);
                }
            }
        }


        //  write max out data
        // todo 实际rtl不是这么做的，应该是每个cbuffer都写出？
        if (mm_max_en_ && mm_enable_ && pc_data.n_end && pc_data.b_end && pc_data.m_end) {

            std::vector<uint8_t> max_out_data_int8;
            for(uint32_t b = 0; b < max_out_data_.size(); b++) {
                for (uint32_t m = 0; m < max_out_data_[b].size(); m++) {
                    max_out_data_int8.push_back(max_out_data_[b][m].get_bits() & 0xFF);
                    max_out_data_int8.push_back(max_out_data_[b][m].get_bits() >> 8 & 0xFF);
                    max_out_data_int8.push_back(max_out_data_[b][m].get_bits() >> 16 & 0xFF);
                    max_out_data_int8.push_back(max_out_data_[b][m].get_bits() >> 24 & 0xFF);
                }
            }

            for(uint32_t m = 0; m < max_out_data_int8.size(); m++) {  
                LOG(INFO) << "max_out_data_int8[" << m << "]: " << std::hex << (uint32_t)max_out_data_int8[m];
            }

            // uint32_t out_type_size = ((mm_output_type_ == MM_DATA_TYPE_FP16) || (mm_output_type_ == MM_DATA_TYPE_INT16)) ? 2 : 1;
            // uint64_t start_addr = mm_out_max_addr_ + bz * mm_m_ * sizeof(float);
            uint64_t start_addr = mm_out_max_addr_;

            uint32_t max_out_data_size = max_out_data_int8.size();
            for (uint32_t m = 0; m < max_out_data_size; m+=MM_WRITE_WIDTH) {
                uint32_t write_size = std::min(MM_WRITE_WIDTH, max_out_data_size - m);

                StReqWriteUnimem write_req;
                StUnimemData unimem_data;
                unimem_data.addr = start_addr + m;
                unimem_data.data = std::vector<uint8_t>(max_out_data_int8.begin() + m, max_out_data_int8.begin() + m + write_size);

                // LOG(WARNING) << "max out addr " << unimem_data.addr << " max_out_data_int8[" << bm + m << "]: " << std::hex << (uint32_t)unimem_data.data[0] << ", " << (uint32_t)unimem_data.data[1] << ", " << (uint32_t)unimem_data.data[2] << ", " << (uint32_t)unimem_data.data[3];

                write_req.unimem_data.push_back(unimem_data);
                write_req.module_type = UNIMEM_REQ_TYPE_MM_A;
                write_data_to_unimem_->write(write_req);
            }
        }

        if (pc_data.n_end && pc_data.b_end && pc_data.m_end) {
            // wait 1 cycle to make sure all data is written to unimem
            lpu_wait_cycles(1);
            run_end_trigger_.notify();
        }

        mm_pc_verify_finish_ = true;    
    }
}


MMParallelType LPUMM::get_parallel_type() {
    if (mm_enable_) {
        if (mm_input_weights_type_ == MM_DATA_TYPE_INT8 && mm_input_act_type_ == MM_DATA_TYPE_INT8)  return MM_PARALLEL_TYPE_INT8_INT8;
        if (mm_input_weights_type_ == MM_DATA_TYPE_UINT4 && mm_input_act_type_ == MM_DATA_TYPE_INT8) return MM_PARALLEL_TYPE_UINT4_INT8;
        if (mm_input_weights_type_ == MM_DATA_TYPE_UINT4 && mm_input_act_type_ == MM_DATA_TYPE_INT16) return MM_PARALLEL_TYPE_UINT4_INT16;
        if (mm_input_weights_type_ == MM_DATA_TYPE_INT8 && mm_input_act_type_ == MM_DATA_TYPE_UINT8) return MM_PARALLEL_TYPE_INT8_UINT8;
        if (mm_input_weights_type_ == MM_DATA_TYPE_FP4 && mm_input_act_type_ == MM_DATA_TYPE_FP8) return MM_PARALLEL_TYPE_FP4_FP8;
        if (mm_input_weights_type_ == MM_DATA_TYPE_FP8 && mm_input_act_type_ == MM_DATA_TYPE_FP8) return MM_PARALLEL_TYPE_FP8_FP8;
        if (mm_input_weights_type_ == MM_DATA_TYPE_FP16 && mm_input_act_type_ == MM_DATA_TYPE_FP16) return MM_PARALLEL_TYPE_FP16_FP16;
    } else {
        if(conv_input_act_type_ == MM_DATA_TYPE_INT8) return MM_PARALLEL_TYPE_INT8_INT8;
        if(conv_input_act_type_ == MM_DATA_TYPE_UINT8) return MM_PARALLEL_TYPE_INT8_UINT8;
    }

    LOG(FATAL) << "Unsupported parallel type";
    return MM_PARALLEL_TYPE_NONE;

}

void LPUMM::matrix_uint4_int16(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();

    uint32_t tile_ka = a_buffer[0].size();
    uint32_t tile_kb = b_buffer[0].size();

    uint32_t tile_k = std::ceil(tile_ka / 2.0);

    // LPU_ASSERT(tile_ka == tile_kb * 4);

    uint32_t group_num = std::ceil((tile_k * 1.0) / mm_weights_group_num_);
    std::vector<std::vector<uint8_t>> weights_uint8(tile_n, std::vector<uint8_t>(tile_k));
    
    //weights 4bit -> 8bit
    for(uint32_t n = 0; n < tile_n; n++){
        for(uint32_t k = 0; k < tile_kb; k++) {
            // LOG(INFO) << "b_buffer[" << n << "][" << k << "] = " << (int32_t)b_buffer[n][k];
            weights_uint8[n][k*2] = b_buffer[n][k] & 0x0F;
            if (k*2+1 < tile_k) {
                weights_uint8[n][k*2+1] = (b_buffer[n][k] >> 4)& 0x0F;
            }
        }
    }

    //weights zero points uint4 -> uint8
    uint32_t zero_tile_size = w_zero_data_[0].size() * 2;
    std::vector<std::vector<uint8_t>> weights_zero_points_uint8(group_num, std::vector<uint8_t>(zero_tile_size));
    for(uint32_t k = 0; k < group_num; k++){
        for(uint32_t n = 0; n < zero_tile_size; n+=2){
            weights_zero_points_uint8[k][n] = w_zero_data_[k][n/2] & 0x0F;
            if (n+1 < zero_tile_size) {
                weights_zero_points_uint8[k][n+1] = (w_zero_data_[k][n/2] >> 4) & 0x0F;
            }
            // LOG(INFO) << "w_zero_data_[" << k << "][" << n/2 << "] = " << (int32_t)w_zero_data_[k][n/2];
        }
    }
    weights_zero_points_uint8 = LPU::rs_transpose(weights_zero_points_uint8, RS_DATA_TYPE_BIT8);

    // weights + zero points
    std::vector<std::vector<int8_t>> weights_sub_zero(tile_n, std::vector<int8_t>(tile_k));
    for (uint32_t n = 0; n < tile_n; n++) {
        for (uint32_t k = 0; k < tile_k; k++) {
            weights_sub_zero[n][k] = (int8_t)weights_uint8[n][k] - (int8_t)weights_zero_points_uint8[n][k / mm_weights_group_num_];
            // LOG(INFO) << "weights_sub_zero[" << n << "][" << k << "] = " << (int32_t)weights_sub_zero[n][k] << " weights_uint8[" << n << "][" << k << "] = " << (int32_t)weights_uint8[n][k] << " weights_zero_points_uint8[" << n << "][" << k / mm_weights_group_num_ << "] = " << (int32_t)weights_zero_points_uint8[n][k / mm_weights_group_num_];
        }
    }

    // (act * weights) * w_scale * act_scale
    for (uint32_t K = 0; K < tile_k; K+=W4A16_PARALLEL_K) {
        for (uint32_t N = 0; N < tile_n; N+=W4A16_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W4A16_PARALLEL_M) {
                
                uint32_t tm = std::min(W4A16_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W4A16_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W4A16_PARALLEL_K, tile_k - K);

                std::vector<std::vector<int32_t>> matrix_int32(tm, std::vector<int32_t>(tn, 0));

            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K * 2, a_buffer[M+m].begin() + (K + tk) * 2);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K/2, b_buffer[N+n].begin() + K/2 + std::ceil(tk/2.0));
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif

                // act * weights
                std::vector<uint8_t> w_zero_vec;
                for (uint32_t m = 0; m < tm; m++) {
                    int16_t* act_ptr = (int16_t*)a_buffer[M+m].data();
                    for (uint32_t n = 0; n < tn; n++) {
                        int8_t* weights_ptr = (int8_t*)weights_sub_zero[N+n].data();
                        for (uint32_t k = 0; k < tk; k++) {
                            int16_t act = act_ptr[K+k];
                            int16_t weights = (int16_t)weights_ptr[K+k];
                            matrix_int32[m][n] += (int32_t)act * (int32_t)weights;
                            // LOG(INFO) <<"[" << m << "][" << n << "][" << k << "] act: " << act << " weights: " << weights << " matrix_int32[" << m << "][" << n << "] = " << matrix_int32[m][n];

                            #ifdef ENABLE_VERIFY
                                if(m == 0 && k == 0) {
                                    save_w_zero_tile(w_zero_vec, &weights_zero_points_uint8[N+n][(K+k)/mm_weights_group_num_]);

                                    if(N + n == tile_n -1) {
                                        for(uint32_t i = N + n + 1; i < zero_tile_size; i++) {
                                            save_w_zero_tile(w_zero_vec, &weights_zero_points_uint8[i][(K+k)/mm_weights_group_num_]);
                                        }
                                    }
                                }
                            #endif
                        }
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_w_zero_buffer_.push_back(w_zero_vec);
                #endif

                // matrix * weights scale * act scale
                std::vector<uint8_t> act_scale_vec;
                std::vector<uint8_t> w_scale_vec;
                uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                for (uint32_t m = 0; m < tm; m++) {
                    #ifdef ENABLE_VERIFY
                        save_a_scale_tile(act_scale_vec, &act_scale_ptr[M+m]);
                    #endif

                    for (uint32_t n = 0; n < tn; n++) {
                        uint16_t* w_scale_ptr = (uint16_t*)w_scale_data_[N+n].data();
                        uint32_t group_idx = std::floor(K / (mm_weights_group_num_*1.0f));
                        LPUFloat32 mult_w_scale = mm_int26_mult_fp16(matrix_int32[m][n], LPUFloat16(w_scale_ptr[group_idx]));
                        LPUFloat32 mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_ptr[M+m]));

                        LPUFloat32 tmp =  c_buffer[M+m][N+n];
                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(c_buffer[M+m][N+n], mult_act_scale);

                        LOG(INFO) << "matrix_int32[" << M+m << "][" << N+n << "] = " << matrix_int32[m][n] << " mult_w_scale: " << std::hex << mult_w_scale.get_bits() << " mult_act_scale: " << std::hex << mult_act_scale.get_bits() << " before add: " << std::hex << (uint32_t)tmp.get_bits() << " after add: " << std::hex << (uint32_t)c_buffer[M+m][N+n].get_bits();

                    #ifdef ENABLE_VERIFY
                        if(m == 0) {
                            save_w_scale_tile(w_scale_vec, &w_scale_ptr[group_idx]);

                            if(n == tn -1 && tn % MM_PC_N_NUM != 0) {
                                for(uint32_t i = 0; i < MM_PC_N_NUM - tn % MM_PC_N_NUM; i++) {
                                    uint16_t* w_scale_pad = (uint16_t*)w_scale_data_[N+n+i+1].data();
                                    save_w_scale_tile(w_scale_vec, &w_scale_pad[group_idx]);
                                }
                            }
                        }
                    #endif
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_act_scale_buffer_.push_back(act_scale_vec);
                    verify_read_w_scale_buffer_.push_back(w_scale_vec);
                #endif

                lpu_wait_cycles(1);
            }
        }
    }
}

void LPUMM::matrix_int8_int8(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {

    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();

    uint32_t tile_ka = a_buffer[0].size();

    if (mm_sparse_mode_ != MM_SPARSE_TYPE_NONE && mm_enable_) {
        LPU_ASSERT(a_buffer[0].size() == 2 * b_buffer[0].size());
        LPU_ASSERT(sparse_idx_data_.size() == tile_n);
        LPU_ASSERT(sparse_idx_data_[0].size() == tile_ka / 8);
    } else {
        LPU_ASSERT(a_buffer[0].size() == b_buffer[0].size());
    }

    uint32_t tile_k = b_buffer[0].size();

    LOG(INFO) << "matrix tile_m: " << tile_m << ", tile_n: " << tile_n << ", tile_k: " << tile_k;

    for (uint32_t K = 0; K < tile_k; K+=W8A8_PARALLEL_K) {
        for (uint32_t N = 0; N < tile_n; N+=W8A8_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W8A8_PARALLEL_M) {

                uint32_t tm = std::min(W8A8_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W8A8_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W8A8_PARALLEL_K, tile_k - K);

                LOG(INFO) << "tm: " << tm << ", tn: " << tn << ", tk: " << tk << " K: " << K << " N: " << N << " M: " << M;
        
                std::vector<std::vector<int32_t>> matrix_int32(tm, std::vector<int32_t>(tn, 0));
                

            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K, a_buffer[M+m].begin() + K + tk);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K, b_buffer[N+n].begin() + K + tk);
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif

                std::vector<uint8_t> sparse_idx_vec;
                for (uint32_t m = 0; m < tm; m++) {
                    for (uint32_t n = 0; n < tn; n++) {

                        std::vector<uint8_t> a_vec;
                        if (mm_sparse_mode_ != MM_SPARSE_TYPE_NONE && mm_enable_) {
                            for (uint32_t k = 0; k < tk * 2; k++) {
                                #ifdef ENABLE_VERIFY
                                    if(m == 0 && k%8 == 0) {
                                        save_sparse_idx_tile(sparse_idx_vec, &sparse_idx_data_[N+n][(K+k)/8]);
                                    }
                                #endif

                                uint32_t a_idx = (K + k) / 8;
                                uint32_t a_bit = (K + k) % 8;
                                if (sparse_idx_data_[N + n][a_idx] & (1 << a_bit)) {
                                    LOG(INFO) << "N: " << N << " a_idx: " << a_idx << " a_bit: " << a_bit << " a_buffer[M][k]: " << (uint32_t)a_buffer[M][k];
                                    a_vec.push_back(a_buffer[M+m][K+k]);
                                }
                            }
                        } else {
                            for (uint32_t k = 0; k < tk; k++) {
                                a_vec.push_back(a_buffer[M+m][K+k]);
                            }
                        }

                        LPU_ASSERT(a_vec.size() == tk);

                        for (uint32_t k = 0; k < tk; k++) {
                            int8_t a = (int8_t)a_vec[k];
                            int8_t b = (int8_t)b_buffer[N+n][K+k];
                            matrix_int32[m][n] += (int32_t)a * (int32_t)b;
                        }
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_sparse_idx_buffer_.push_back(sparse_idx_vec);
                #endif

                
                // res * weights scale * act scale
                // add to c buffer
                std::vector<uint8_t> act_scale_vec;
                std::vector<uint8_t> w_scale_vec;
                for (uint32_t m = 0; m < tm; m++) {

                #ifdef ENABLE_VERIFY
                    if(mm_enable_) {
                        uint32_t* act_scale = (uint32_t*)act_scale_data_[0].data();
                        save_a_scale_tile(act_scale_vec, &act_scale[M+m]);
                    }
                #endif

                    for (uint32_t n = 0; n < tn; n++) {
                        LPUFloat32 mult_act_scale;
                        // LOG(INFO) << "M: " << M << " N: " << N << " K: " << K << " tm: " << tm << " tn: " << tn << " tk: " << tk << " n: " << n;
                        if(mm_enable_){
                            uint32_t group_idx = K / mm_weights_group_num_;
                            uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                            uint16_t* w_scale_ptr = (uint16_t*)w_scale_data_[N+n].data();
                            LPUFloat32 mult_w_scale = mm_int26_mult_fp16(matrix_int32[m][n], LPUFloat16(w_scale_ptr[group_idx]));
                            mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_ptr[M+m]));
                            LOG(INFO) << "["<<m<<"]["<<n<<"] matrix_int32 i_bits: " << std::hex << (uint32_t)matrix_int32[m][n] << " mult_w_scale: " << std::hex << mult_w_scale.get_bits() \
                            << " mult_act_scale: " << std::hex << mult_act_scale.get_bits() << " c_buffer: " << std::hex << (uint32_t)c_buffer[M+m][N+n].get_bits() \
                            << " w_scale_ptr: " << std::hex << (uint32_t)w_scale_ptr[group_idx] << " act_scale_ptr: " << std::hex << (uint32_t)act_scale_ptr[M+m];

                            #ifdef ENABLE_VERIFY
                                if(m == 0) {
                                    save_w_scale_tile(w_scale_vec, &w_scale_ptr[group_idx]);

                                    if(n == tn -1 && tn % MM_PC_N_NUM != 0) {
                                        for(uint32_t i = 0; i < MM_PC_N_NUM - tn % MM_PC_N_NUM; i++) {
                                            uint16_t* w_scale_pad = (uint16_t*)w_scale_data_[N+n+i+1].data();
                                            save_w_scale_tile(w_scale_vec, &w_scale_pad[group_idx]);
                                        }
                                    }
                                }
                            #endif

                        }
                        else{
                            uint32_t act_scale_data_ = 0x3F800000;
                            uint16_t w_scale_data_ = 0x3c00;
                            LPUFloat32 mult_w_scale = mm_int26_mult_fp16(matrix_int32[m][n], LPUFloat16(w_scale_data_));
                            mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_data_));
                            LOG(INFO) << "["<<bm + M + m<<"]["<<bn + N + n<<"]" << std::hex << "matrix_int32 i_bits: " << (int32_t)matrix_int32[m][n] << " mult_act_scale: " << mult_w_scale.get_bits();
                        }
                        LPUFloat32 tmp = c_buffer[M+m][N+n];
                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(tmp, mult_act_scale);
                        LOG(INFO) << "c_buffer[" << bm + M + m << "][" << bn + N + n << "] old cbuffer: " << std::hex << std::hex << tmp.get_bits() << " mult_act_scale: " << std::hex << mult_act_scale.get_bits() << " c_buffer: " << std::hex << c_buffer[M+m][N+n].get_bits();
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_act_scale_buffer_.push_back(act_scale_vec);
                    verify_read_w_scale_buffer_.push_back(w_scale_vec);
                #endif

                lpu_wait_cycles(1);
            }
        }
    }
}

void LPUMM::matrix_int8_uint8(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();

    // std::vector<std::vector<int64_t>> c(tile_m, std::vector<int64_t>(tile_n, 0));
    
    assert(a_buffer[0].size() == b_buffer[0].size());

    uint32_t tile_k = a_buffer[0].size();

    for (uint32_t K = 0; K < tile_k; K+=W8A8_PARALLEL_K) {
        for (uint32_t N = 0; N < tile_n; N+=W8A8_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W8A8_PARALLEL_M) {

                uint32_t tm = std::min(W8A8_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W8A8_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W8A8_PARALLEL_K, tile_k - K);
                
                std::vector<std::vector<int32_t>> matrix_int32(tm, std::vector<int32_t>(tn, 0));
                

            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K, a_buffer[M+m].begin() + K + tk);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K, b_buffer[N+n].begin() + K + tk);
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif

                for (uint32_t m = 0; m < tm; m++) {

                    uint8_t* a_ptr = (uint8_t*)a_buffer[M+m].data();

                    for (uint32_t n = 0; n < tn; n++) {

                        int8_t* b_ptr = (int8_t*)b_buffer[N+n].data();

                        for (uint32_t k = 0; k < tk; k++) {

                            uint8_t a = a_ptr[K+k];
                            int8_t b = b_ptr[K+k];
                            matrix_int32[m][n] += (int32_t)a * (int32_t)b;

                            // LOG(INFO) << "a: " << (int32_t)a << " b: " << (int32_t)b << " matrix_int32: " << matrix_int32[m][n];
                        }
                    }
                }

                // res * weights scale * act scale
                // add to c buffer
                std::vector<uint8_t> act_scale_vec;
                std::vector<uint8_t> w_scale_vec;
                for (uint32_t m = 0; m < tm; m++) {

                #ifdef ENABLE_VERIFY
                    if (mm_enable_) {
                        uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                        save_a_scale_tile(act_scale_vec, &act_scale_ptr[M+m]);
                    }
                #endif

                    for (uint32_t n = 0; n < tn; n++) {
                        LPUFloat32 mult_act_scale;
                        if(mm_enable_){
                            uint16_t* w_scale_ptr = (uint16_t*)w_scale_data_[N+n].data();
                            uint32_t group_idx = K / mm_weights_group_num_;
                            uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                            LPUFloat32 mult_w_scale = mm_int26_mult_fp16(matrix_int32[m][n], LPUFloat16(w_scale_ptr[group_idx]));
                            mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_ptr[M+m]));
                            LOG(INFO) << "["<<m<<"]["<<n<<"] matrix_int32 i_bits: " << (int32_t)matrix_int32[m][n] << " mult_w_scale: " << mult_w_scale.to_float32() \
                            << " mult_act_scale: " << mult_act_scale.to_float32() << " c_buffer: " << c_buffer[M+m][N+n].to_float32() \
                            << " w_scale_ptr: " << LPUFloat16(w_scale_ptr[group_idx]).to_float32() << " act_scale_ptr: " << LPUFloat32(act_scale_ptr[M+m]).to_float32();
                            
                        #ifdef ENABLE_VERIFY
                            if(m == 0) {
                                save_w_scale_tile(w_scale_vec, &w_scale_ptr[group_idx]);
    
                                if(n == tn -1 && tn % MM_PC_N_NUM != 0) {
                                    for(uint32_t i = 0; i < MM_PC_N_NUM - tn % MM_PC_N_NUM; i++) {
                                        uint16_t* w_scale_pad = (uint16_t*)w_scale_data_[N+n+i+1].data();
                                        save_w_scale_tile(w_scale_vec, &w_scale_pad[group_idx]);
                                    }
                                }
                            }
                        #endif
                        }
                        else{
                            uint32_t act_scale_data_ = 0x3F800000;
                            uint16_t w_scale_data_ = 0x3c00;
                            LPUFloat32 mult_w_scale = mm_int26_mult_fp16(matrix_int32[m][n], LPUFloat16(w_scale_data_));
                            mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_data_));
                        }
                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(c_buffer[M+m][N+n], mult_act_scale);
                        
                        //LOG(INFO) << "["<<m<<"]["<<n<<"] matrix_int32 i_bits: " << std::hex << (uint32_t)matrix_int32[m][n] << " mult_w_scale: " << std::hex << mult_w_scale.get_bits();

                        // LOG(INFO) << "c_buffer[" << M+m << "][" << N+n << "] = " << std::hex << (uint32_t)c_buffer[M+m][N+n].get_bits();
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_act_scale_buffer_.push_back(act_scale_vec);
                    verify_read_w_scale_buffer_.push_back(w_scale_vec);
                #endif

                lpu_wait_cycles(1);
            }
        }
    }
}

void LPUMM::matrix_fp4_fp8(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();
    
    LOG(INFO) << "a_buffer[0].size() " << a_buffer[0].size() << " b_buffer[0].size() " << b_buffer[0].size();
    assert(a_buffer[0].size() == b_buffer[0].size()*2 || a_buffer[0].size() == b_buffer[0].size()*2 - 1);
    
    uint32_t tile_k = a_buffer[0].size();
    uint32_t tile_kb = b_buffer[0].size();

    // convert fp4 to fp8
    std::vector<std::vector<LPUFP8_E4M3>> b_buffer_fp8(tile_n, std::vector<LPUFP8_E4M3>(tile_k));
    for (uint32_t n = 0; n < tile_n; n++) {
        for (uint32_t k = 0; k < tile_kb; k++) {
            b_buffer_fp8[n][k*2] = LPUFP4_E2M1((uint8_t)(b_buffer[n][k] & 0x0F)).to_float8();
            if (k*2+1 < tile_k) {
                b_buffer_fp8[n][k*2+1] = LPUFP4_E2M1((uint8_t)(b_buffer[n][k]>>4)).to_float8();
            }
        }
    }

    for (uint32_t K = 0; K < tile_k; K+=W4A8_PARALLEL_K) {
        for (uint32_t N = 0; N < tile_n; N+=W4A8_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W4A8_PARALLEL_M) {

                uint32_t tm = std::min(W4A8_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W4A8_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W4A8_PARALLEL_K, tile_k - K);

                std::vector<std::vector<LPUFloatE6Int25>> matrix_e6int25(tm, std::vector<LPUFloatE6Int25>(tn, LPUFloatE6Int25(0, 0)));

            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K, a_buffer[M+m].begin() + K + tk);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K/2, b_buffer[N+n].begin() + K/2 + std::ceil(tk/2.0));
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif
                
                // todo 实际输出是e6int26
                for (uint32_t m = 0; m < tm; m++) {
                    uint8_t* a_ptr = (uint8_t*)a_buffer[M+m].data();
                    for (uint32_t n = 0; n < tn; n++) {
                        std::vector<LPUFloatE3Int17> mult_a_b_vec;
                        for (uint32_t k = 0; k < tk; k++) {
                            LPUFP8_E4M3 a = LPUFP8_E4M3(a_ptr[K+k]);
                            LPUFP8_E4M3 b = b_buffer_fp8[N+n][K+k];
                            // LPUFloat32 mult_a_b = mm_fp8e4m3_mult_fp8e4m3(a, b);
                            // matrix_fp32[m][n] = matrix_fp32[m][n] + mult_a_b;
                            LPUFloatE3Int17 mult_a_b = mm_e2int8_mult_e2int8(a.to_e2int8(), b.to_e2int8());
                            mult_a_b_vec.push_back(mult_a_b);
                        }

                        matrix_e6int25[m][n] = mm_e3int17_batch_add(mult_a_b_vec);
                    }
                }

                // res * weights scale * act scale
                // add to c buffer
                std::vector<uint8_t> act_scale_vec;
                std::vector<uint8_t> w_scale_vec;
                uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                for (uint32_t m = 0; m < tm; m++) {

                    #ifdef ENABLE_VERIFY
                        save_a_scale_tile(act_scale_vec, &act_scale_ptr[M+m]);
                    #endif

                    for (uint32_t n = 0; n < tn; n++) {
                        uint16_t* w_scale_ptr = (uint16_t*)w_scale_data_[N+n].data();
                        uint32_t group_idx = std::floor(K / (mm_weights_group_num_*1.0f));
                        LPUFloat32 mult_w_scale = mm_e6int25_mult_fp16(matrix_e6int25[m][n], LPUFloat16(w_scale_ptr[group_idx]));
                        LPUFloat32 mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_ptr[M+m]));

                        LPUFloat32 tmp_c = c_buffer[M+m][N+n];
                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(c_buffer[M+m][N+n], mult_act_scale);

                        LOG(INFO) << "["<<bm + M + m<<"]["<<bn + N + n<<"] matrix_e6int25 i_bits: " << std::hex << (uint32_t)matrix_e6int25[m][n].i_bits << " mult_w_scale: " << std::hex << mult_w_scale.get_bits() << " w_scale: "\
                                    << std::hex << w_scale_ptr[group_idx] << " act_scale: " << std::hex << act_scale_ptr[M+m] << " mult_act_scale: " << mult_act_scale.get_bits() << " old_c: " << std::hex << tmp_c.get_bits() << " c_buffer: " << std::hex << c_buffer[M+m][N+n].get_bits();

                    #ifdef ENABLE_VERIFY
                        if(m == 0) {
                            save_w_scale_tile(w_scale_vec, &w_scale_ptr[group_idx]);

                            if(n == tn -1 && tn % MM_PC_N_NUM != 0) {
                                for(uint32_t i = 0; i < MM_PC_N_NUM - tn % MM_PC_N_NUM; i++) {
                                    uint16_t* w_scale_pad = (uint16_t*)w_scale_data_[N+n+i+1].data();
                                    save_w_scale_tile(w_scale_vec, &w_scale_pad[group_idx]);
                                }
                            }
                        }
                    #endif
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_act_scale_buffer_.push_back(act_scale_vec);
                    verify_read_w_scale_buffer_.push_back(w_scale_vec);
                #endif

                lpu_wait_cycles(1);
            }
        }
    }
}

void LPUMM::matrix_fp8_fp8(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();

    assert(a_buffer[0].size() == b_buffer[0].size());
    
    uint32_t tile_k = a_buffer[0].size();

    for (uint32_t K = 0; K < tile_k; K+=W8A8_PARALLEL_K) {
        for (uint32_t N = 0; N < tile_n; N+=W8A8_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W8A8_PARALLEL_M) {
                
                uint32_t tm = std::min(W8A8_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W8A8_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W8A8_PARALLEL_K, tile_k - K);

                std::vector<std::vector<LPUFloatE6Int25>> matrix_e6int25(tm, std::vector<LPUFloatE6Int25>(tn, LPUFloatE6Int25(0, 0)));


            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K, a_buffer[M+m].begin() + K + tk);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K, b_buffer[N+n].begin() + K + tk);
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif
                
                for (uint32_t m = 0; m < tm; m++) {
                    uint8_t* a_ptr = (uint8_t*)a_buffer[M+m].data();
                    for (uint32_t n = 0; n < tn; n++) {
                        uint8_t* b_ptr = (uint8_t*)b_buffer[N+n].data();
                        std::vector<LPUFloatE3Int17> mult_a_b_vec;
                        for (uint32_t k = 0; k < tk; k++) {
                            LPUFP8_E4M3 a = LPUFP8_E4M3(a_ptr[K + k]);
                            LPUFP8_E4M3 b = LPUFP8_E4M3(b_ptr[K + k]);

                            // LPUFloat32 mult_a_b = mm_fp8e4m3_mult_fp8e4m3(a, b);
                            LPUFloatE3Int17 mult_a_b = mm_e2int8_mult_e2int8(a.to_e2int8(), b.to_e2int8());
                            mult_a_b_vec.push_back(mult_a_b);
                        }

                        matrix_e6int25[m][n] = mm_e3int17_batch_add(mult_a_b_vec);
                    }
                }

                // res * weights scale * act scale
                // add to c buffer
                std::vector<uint8_t> act_scale_vec;
                std::vector<uint8_t> w_scale_vec;
                uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                for (uint32_t m = 0; m < tm; m++) {

                    #ifdef ENABLE_VERIFY
                        save_a_scale_tile(act_scale_vec, &act_scale_ptr[M+m]);
                    #endif

                    for (uint32_t n = 0; n < tn; n++) {
                        uint16_t* w_scale_ptr = (uint16_t*)w_scale_data_[N+n].data();
                        uint32_t group_idx = std::floor(K / (mm_weights_group_num_*1.0f));
                        LPUFloat32 mult_w_scale = mm_e6int25_mult_fp16(matrix_e6int25[m][n], LPUFloat16(w_scale_ptr[group_idx]));
                        LOG(INFO) << "["<<m<<"]["<<n<<"] matrix_e6int25 i_bits: " << std::hex << (uint32_t)matrix_e6int25[m][n].i_bits << " mult_w_scale: " << std::hex << mult_w_scale.get_bits();

                        LPUFloat32 mult_act_scale = mm_fp32_mult_fp32(mult_w_scale, LPUFloat32(act_scale_ptr[M+m]));

                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(c_buffer[M+m][N+n], mult_act_scale);

                    #ifdef ENABLE_VERIFY
                        if(m == 0) {
                            save_w_scale_tile(w_scale_vec, &w_scale_ptr[group_idx]);

                            if(n == tn -1 && tn % MM_PC_N_NUM != 0) {
                                for(uint32_t i = 0; i < MM_PC_N_NUM - tn % MM_PC_N_NUM; i++) {
                                    uint16_t* w_scale_pad = (uint16_t*)w_scale_data_[N+n+i+1].data();
                                    save_w_scale_tile(w_scale_vec, &w_scale_pad[group_idx]);
                                }
                            }
                        }
                    #endif
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_act_scale_buffer_.push_back(act_scale_vec);
                    verify_read_w_scale_buffer_.push_back(w_scale_vec);
                #endif

                lpu_wait_cycles(1);
            }
        }
    }
}

void LPUMM::matrix_fp16_fp16(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();

    assert(a_buffer[0].size() == b_buffer[0].size());
    
    uint32_t tile_k = a_buffer[0].size();

    // LOG(WARNING) << "=== matrix_fp16_fp16: bm=" << bm << ", bn=" << bn 
    //           << ", tile_m=" << tile_m << ", tile_n=" << tile_n 
    //           << "tile_k=" << tile_k << "===";

    for (uint32_t K = 0; K < tile_k; K+=W16A16_PARALLEL_K * 2) {
        for (uint32_t N = 0; N < tile_n; N+=W16A16_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W16A16_PARALLEL_M) {

                // LOG(INFO) << "M: " << M << ", N: " << N << ", K: " << K;
                
                uint32_t tm = std::min(W16A16_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W16A16_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W16A16_PARALLEL_K * 2, tile_k - K);


            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K, a_buffer[M+m].begin() + K + tk);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K, b_buffer[N+n].begin() + K + tk);
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif

                std::vector<std::vector<LPUFloat32>> matrix_fp32(tm, std::vector<LPUFloat32>(tn, LPUFloat32(0.0f)));

                for (uint32_t m = 0; m < tm; m++) {

                    uint16_t* a_ptr = (uint16_t*)a_buffer[M+m].data();

                    for (uint32_t n = 0; n < tn; n++) {

                        uint16_t* b_ptr = (uint16_t*)b_buffer[N+n].data();

                        std::vector<MMFP16MultRes> tmp_mmfp16_vec;
                        uint8_t special_num_flag = 0;

                        for (uint32_t k = 0; k < tk; k+=2) {
                            LPUFloat16 a = LPUFloat16(a_ptr[(K + k)/2]);
                            LPUFloat16 b = LPUFloat16(b_ptr[(K + k)/2]);

                            // matrix_fp32[m][n] = matrix_fp32[m][n] + LPUFloat32(a.to_float32() * b.to_float32());
                            // LOG(INFO) << "matrix_fp32[" << m << "][" << n << "]" << "[" << k << "]" << " = " << matrix_fp32[m][n].to_float32() << ", a: " << a.to_float32() << ", b: " << b.to_float32();

                            if((a.is_inf() && b.is_zero()) ||
                                (b.is_inf() && a.is_zero()) ||
                                a.is_nan() || b.is_nan()) {

                                special_num_flag = special_num_flag | 1 << FP_MAC_NAN_BIT;
                                LOG(WARNING) << "a is nan, b is nan";
                            }   
                            else if(a.is_inf() || b.is_inf()) {
                                if(a.sign_bit() == b.sign_bit()) {
                                    special_num_flag = special_num_flag | 1 << FP_MAC_POSITIVE_INF_BIT;
                                    LOG(WARNING) << "a is inf, b is zero";
                                }
                                else {
                                    special_num_flag = special_num_flag | 1 << FP_MAC_NEGATIVE_INF_BIT;
                                    LOG(WARNING) << "a is inf, b is zero";
                                }
                            }
                            
                            MMFP16MultRes tmp = mm_f16_mult_f16(a, b);
                            tmp_mmfp16_vec.push_back(tmp);
                            // LOG(INFO) << " a: " << a.to_float32() << ", b: " << b.to_float32() << ", tmp: " << (a*b).to_float32();
                        }

                        matrix_fp32[m][n] = fp16_batch_add(tmp_mmfp16_vec, special_num_flag);
                        LOG(INFO) << " matrix_fp32[" << m << "][" << n << "] = " << std::hex << matrix_fp32[m][n].get_bits();
                    }
                }

                // add to c buffer
                for (uint32_t m = 0; m < tm; m++) {
                    for (uint32_t n = 0; n < tn; n++) {
                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(c_buffer[M+m][N+n], matrix_fp32[m][n]);
                        LOG(INFO) <<" c_buffer[" << M+m << "][" << N+n << "] = " << std::hex << c_buffer[M+m][N+n].get_bits();
                    }
                }

                lpu_wait_cycles(1);
            }
        }
    }
}

void LPUMM::matrix_uint4_int8(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    
    LOG(INFO) << "matrix_uint4_int8 tile compute";

    uint32_t tile_m = a_buffer.size();
    uint32_t tile_n = b_buffer.size();

    uint32_t tile_ka = a_buffer[0].size();
    uint32_t tile_kb = b_buffer[0].size();

    // LPU_ASSERT(tile_ka == tile_kb * 2);

    uint32_t tile_k = tile_ka;

    uint32_t group_num = std::ceil((tile_k * 1.0) / mm_weights_group_num_);
    std::vector<std::vector<uint8_t>> weights_uint8(tile_n, std::vector<uint8_t>(tile_k));
    
    // weights 4bit -> 8bit
    for (uint32_t n = 0; n < tile_n; n++) {
        for (uint32_t k = 0; k < tile_kb; k++) {
            weights_uint8[n][k*2] = b_buffer[n][k] & 0x0F;
            if (k*2+1 < tile_k) {
                weights_uint8[n][k*2+1] = (b_buffer[n][k] >> 4) & 0x0F;
            }
        }
    }


    //将w_zero_data_中 0b00010001 拆分成两个uint8_t
    uint32_t zero_tile_size = w_zero_data_[0].size() * 2;
    std::vector<std::vector<uint8_t>> w_zero_data_uint8(group_num, std::vector<uint8_t>(zero_tile_size));
    for(uint32_t k = 0; k < group_num; k++) 
    {
        for(uint32_t n = 0; n < zero_tile_size ; n+=2)
        {
            // 拆分每个8bit为两个4bit值
            w_zero_data_uint8[k][n] = w_zero_data_[k][n/2] & 0x0F;                // 高4bit
            w_zero_data_uint8[k][n + 1] = (w_zero_data_[k][n/2] >> 4) & 0x0F;     // 低4bit

        }
    };

    //将w_zero_data_ 2 * 64 , 转置成 64 * 2
    w_zero_data_uint8 = LPU::rs_transpose(w_zero_data_uint8, RS_DATA_TYPE_BIT8);
    
    // weights - zero points
    std::vector<std::vector<int8_t>> weights_sub_zero(tile_n, std::vector<int8_t>(tile_ka));
    for (uint32_t n = 0; n < tile_n; n++) {
        for (uint32_t k = 0; k < tile_ka; k++) {
            uint32_t group_idx = std::min(k / mm_weights_group_num_, group_num - 1);
            weights_sub_zero[n][k] = (int8_t)(weights_uint8[n][k] - (int8_t)w_zero_data_uint8[n][k / mm_weights_group_num_]);
            // LOG(INFO) << "w_zero_data_uint8[" << n << "][" << k / mm_weights_group_num_ << "] = " << (int32_t)w_zero_data_uint8[n][k / mm_weights_group_num_];
        }
    }

    // (act * weights) * w_scale * act_scale
    for (uint32_t K = 0; K < tile_ka; K+=W4A8_PARALLEL_K) {
        for (uint32_t N = 0; N < tile_n; N+=W4A8_PARALLEL_N) {
            for (uint32_t M = 0; M < tile_m; M+=W4A8_PARALLEL_M) {
                
                uint32_t tm = std::min(W4A8_PARALLEL_M, tile_m - M);
                uint32_t tn = std::min(W4A8_PARALLEL_N, tile_n - N);
                uint32_t tk = std::min(W4A8_PARALLEL_K, tile_ka - K);

                std::vector<std::vector<int32_t>> matrix_int32(tm, std::vector<int32_t>(tn));



            #ifdef ENABLE_VERIFY

                std::vector<std::vector<uint8_t>> a_tile(tm, std::vector<uint8_t>(tk));
                std::vector<std::vector<uint8_t>> b_tile(tn, std::vector<uint8_t>(tk));

                for (uint32_t m = 0; m < tm; m++) {
                    a_tile[m] = std::vector<uint8_t>(a_buffer[M+m].begin() + K, a_buffer[M+m].begin() + K + tk);
                }

                for (uint32_t n = 0; n < tn; n++) {
                    b_tile[n] = std::vector<uint8_t>(b_buffer[N+n].begin() + K/2, b_buffer[N+n].begin() + K/2 + std::ceil(tk/2.0));
                }
                save_a_b_tile(a_tile, b_tile);
                
            #endif

                // act * weights
                std::vector<uint8_t> w_zero_vec;
                for (uint32_t m = 0; m < tm; m++) {
                    int8_t* act_ptr = (int8_t*)a_buffer[M+m].data();
                    for (uint32_t n = 0; n < tn; n++) {
                        int8_t* weights_ptr = (int8_t*)weights_sub_zero[N+n].data();
                        for (uint32_t k = 0; k < tk; k++) {
                            int8_t act = act_ptr[K+k];
                            int8_t weights = weights_ptr[K+k];
                            matrix_int32[m][n] += (int32_t)act * (int32_t)weights;
                            // LOG(INFO) << "matrix_int32[" << m << "][" << n << "][" << k << "] = " << matrix_int32[m][n] << " act: " << (int32_t)act << " weights: " << (int32_t)weights;

                            #ifdef ENABLE_VERIFY
                                if(m == 0 && k == 0) {
                                    save_w_zero_tile(w_zero_vec, &w_zero_data_uint8[N+n][(K+k)/mm_weights_group_num_]);
                                    if(N + n == tile_n -1) {
                                        for(uint32_t i = N + n + 1; i < zero_tile_size; i++) {
                                            save_w_zero_tile(w_zero_vec, &w_zero_data_uint8[i][(K+k)/mm_weights_group_num_]);
                                        }
                                    }
                                }
                            #endif
                        }
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_w_zero_buffer_.push_back(w_zero_vec);
                #endif

                // matrix * weights scale * act scale
                uint32_t* act_scale_ptr = (uint32_t*)act_scale_data_[0].data();
                std::vector<uint8_t> act_scale_vec;
                std::vector<uint8_t> w_scale_vec;
                for (uint32_t m = 0; m < tm; m++) {
                    #ifdef ENABLE_VERIFY
                        save_a_scale_tile(act_scale_vec, &act_scale_ptr[M+m]);
                    #endif

                    for (uint32_t n = 0; n < tn; n++) {
                        uint16_t* w_scale_ptr = (uint16_t*)w_scale_data_[N+n].data();
                        uint32_t group_idx = std::floor(K / (mm_weights_group_num_*1.0f));
                        LPUFloat32 mult_w_scale = mm_int26_mult_fp16(matrix_int32[m][n], LPUFloat16(w_scale_ptr[group_idx]));
                        LPUFloat32 mult_act_scale = mult_w_scale * LPUFloat32(act_scale_ptr[M+m]);

                        // LOG(INFO) << "matrix_int32[" << m << "][" << n << "] = " << matrix_int32[m][n] << " mult_w_scale: " << std::hex << mult_w_scale.get_bits() << " mult_act_scale: " << std::hex << mult_act_scale.get_bits();

                        LPUFloat32 tmp =  c_buffer[M+m][N+n];
                        c_buffer[M+m][N+n] = mm_fp32_add_fp32(c_buffer[M+m][N+n], mult_act_scale);

                        LOG(INFO) << "matrix_int32[" << m << "][" << n << "] = " << matrix_int32[m][n] << " mult_w_scale: " << std::hex << mult_w_scale.get_bits() << " mult_act_scale: " << std::hex << mult_act_scale.get_bits() << " before add: " << std::hex << (uint32_t)tmp.get_bits() << " after add: " << std::hex << (uint32_t)c_buffer[M+m][N+n].get_bits();

                        #ifdef ENABLE_VERIFY
                            if(m == 0) {
                                save_w_scale_tile(w_scale_vec, &w_scale_ptr[group_idx]);

                                if(n == tn -1 && tn % MM_PC_N_NUM != 0) {
                                    for(uint32_t i = 0; i < MM_PC_N_NUM - tn % MM_PC_N_NUM; i++) {
                                        uint16_t* w_scale_pad = (uint16_t*)w_scale_data_[N+n+i+1].data();
                                        save_w_scale_tile(w_scale_vec, &w_scale_pad[group_idx]);
                                    }
                                }
                            }
                        #endif
                    }
                }

                #ifdef ENABLE_VERIFY
                    verify_read_act_scale_buffer_.push_back(act_scale_vec);
                    verify_read_w_scale_buffer_.push_back(w_scale_vec);
                #endif

                lpu_wait_cycles(1);
            }
        }
    }

}

void LPUMM::matrix_compute(std::vector<std::vector<uint8_t>>& a_buffer, std::vector<std::vector<uint8_t>>& b_buffer, std::vector<std::vector<LPUFloat32>>& c_buffer, uint32_t bm, uint32_t bn) {
    MMParallelType parallel_type = get_parallel_type();

    switch (parallel_type) {
        case MM_PARALLEL_TYPE_INT8_INT8:
            matrix_int8_int8(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        case MM_PARALLEL_TYPE_INT8_UINT8:
            matrix_int8_uint8(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        case MM_PARALLEL_TYPE_UINT4_INT8:
            matrix_uint4_int8(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        case MM_PARALLEL_TYPE_UINT4_INT16:
            matrix_uint4_int16(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        case MM_PARALLEL_TYPE_FP4_FP8:
            matrix_fp4_fp8(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        case MM_PARALLEL_TYPE_FP8_FP8:
            matrix_fp8_fp8(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        case MM_PARALLEL_TYPE_FP16_FP16:
            matrix_fp16_fp16(a_buffer, b_buffer, c_buffer, bm, bn);
            break;
        default:
            LOG(FATAL) << "Unsupported parallel type";
    }
}

void LPUMM::run_pe() {

    StMMInnerData a_buffer = a_buffer_fifo_.read();
    StMMInnerData b_buffer = b_buffer_fifo_.read();

    std::vector<std::vector<uint8_t>> a_data = a_buffer.data;
    std::vector<std::vector<uint8_t>> b_data = b_buffer.data;

    LOG(INFO) << "a_data size: " << a_data.size() << " x " << a_data[0].size();
    LOG(INFO) << "b_data size: " << b_data.size() << " x " << b_data[0].size();
    // LOG(INFO) << "a_buffer.pos_m: " << a_buffer.pos_m << ", a_buffer.pos_n: " << a_buffer.pos_n << ", a_buffer.k_start: " << a_buffer.k_start << ", a_buffer.k_end: " << a_buffer.k_end << ", a_buffer.m_start: " << a_buffer.m_start << ", a_buffer.m_end: " << a_buffer.m_end << ", a_buffer.n_start: " << a_buffer.n_start << ", a_buffer.n_end: " << a_buffer.n_end << ", a_buffer.b_start: " << a_buffer.b_start << ", a_buffer.b_end: " << a_buffer.b_end;

    LPU_ASSERT(a_buffer.pos_m == b_buffer.pos_m);
    LPU_ASSERT(a_buffer.pos_n == b_buffer.pos_n);
    LPU_ASSERT(a_buffer.k_start == b_buffer.k_start);
    LPU_ASSERT(a_buffer.k_end == b_buffer.k_end);
    LPU_ASSERT(a_buffer.m_start == b_buffer.m_start);
    LPU_ASSERT(a_buffer.m_end == b_buffer.m_end);
    LPU_ASSERT(a_buffer.n_start == b_buffer.n_start);
    LPU_ASSERT(a_buffer.n_end == b_buffer.n_end);
    LPU_ASSERT(a_buffer.b_start == b_buffer.b_start);
    LPU_ASSERT(a_buffer.b_end == b_buffer.b_end);
    LPU_ASSERT(a_buffer.ohw == b_buffer.ohw);

    uint32_t pos_m = a_buffer.pos_m;
    uint32_t pos_n = a_buffer.pos_n;

    bool k_start = a_buffer.k_start;
    bool k_end = a_buffer.k_end;
    bool m_start = a_buffer.m_start;
    bool m_end = a_buffer.m_end;
    bool n_start = a_buffer.n_start;
    bool n_end = a_buffer.n_end;
    bool b_start = a_buffer.b_start;
    bool b_end = a_buffer.b_end;
    uint32_t bz = a_buffer.bz;
    uint32_t bm = a_buffer.bm;
    uint32_t bn = a_buffer.bn;
    uint32_t ohw = a_buffer.ohw;

    uint32_t tile_m = a_data.size();
    uint32_t tile_n = b_data.size();

    if(k_start && c_buffer_.size() == 0) {
        c_buffer_.resize(tile_m, std::vector<LPUFloat32>(tile_n, 0u));
    }
    
    LPU_ASSERT(c_buffer_.size() == tile_m);
    LPU_ASSERT(c_buffer_[0].size() == tile_n);

    if (mm_input_act_type_ != MM_DATA_TYPE_FP16 && mm_enable_) {
        LOG(INFO) << "mm_pe_run: read act_scale_data";
        StMMInnerData act_scale_data = act_scale_fifo_.read();  
        act_scale_data_ = act_scale_data.data;

        LOG(INFO) << "act_scale_data size: " << act_scale_data.data.size() << " x " << act_scale_data.data[0].size();

        LPU_ASSERT(act_scale_data.pos_m == pos_m);
        LPU_ASSERT(act_scale_data.pos_n == pos_n);
        LPU_ASSERT(act_scale_data.k_start == k_start);
        LPU_ASSERT(act_scale_data.k_end == k_end);
    }

    if ((mm_output_type_ != MM_DATA_TYPE_FP16 && mm_output_type_ != MM_DATA_TYPE_BF16 && mm_enable_) || !mm_enable_) {
        LOG(INFO) << "mm_pe_run: read quant_scale_data";
        StMMInnerData quant_scale_data = quant_scale_fifo_.read();
        quant_scale_data_ = quant_scale_data.data;

        LOG(INFO) << "quant_scale_data size: " << quant_scale_data.data.size() << " x " << quant_scale_data.data[0].size();

        LPU_ASSERT(quant_scale_data.pos_m == pos_m);
        LPU_ASSERT(quant_scale_data.pos_n == pos_n);
        LPU_ASSERT(quant_scale_data.k_start == k_start);
        LPU_ASSERT(quant_scale_data.k_end == k_end);
    }

    if ((mm_bias_en_ && mm_enable_) || (conv_bias_en_ && !mm_enable_)) {
        LOG(INFO) << "mm_pe_run: read bias_data";
        StMMInnerData bias_data = bias_fifo_.read();
        bias_data_ = bias_data.data;

        LOG(INFO) << "bias_data size: " << bias_data.data.size() << " x " << bias_data.data[0].size();

        LPU_ASSERT(bias_data.pos_m == pos_m);
        LPU_ASSERT(bias_data.pos_n == pos_n);
        LPU_ASSERT(bias_data.k_start == k_start);
        LPU_ASSERT(bias_data.k_end == k_end);
    }

    if(mm_input_weights_type_ != MM_DATA_TYPE_FP16 && mm_enable_) {
        LOG(INFO) << "mm_pe_run: read w_scale_data";
        StMMInnerData w_scale_data = w_scale_fifo_.read();
        w_scale_data_ = w_scale_data.data;

        LOG(INFO) << "w_scale_data size: " << w_scale_data.data.size() << " x " << w_scale_data.data[0].size();

        LPU_ASSERT(w_scale_data.pos_m == pos_m);
        LPU_ASSERT(w_scale_data.pos_n == pos_n);
        LPU_ASSERT(w_scale_data.k_start == k_start);
        LPU_ASSERT(w_scale_data.k_end == k_end);
    }

    if(mm_input_weights_type_ == MM_DATA_TYPE_UINT4 && mm_enable_) {
        LOG(INFO) << "mm_pe_run: read w_zero_data";
        StMMInnerData w_zero_data = w_zero_fifo_.read();
        w_zero_data_ = w_zero_data.data;

        LOG(INFO) << "w_zero_data size: " << w_zero_data.data.size() << " x " << w_zero_data.data[0].size();

        LPU_ASSERT(w_zero_data.pos_m == pos_m);
        LPU_ASSERT(w_zero_data.pos_n == pos_n);
        LPU_ASSERT(w_zero_data.k_start == k_start);
        LPU_ASSERT(w_zero_data.k_end == k_end);
    }

    if(mm_sparse_mode_ != MM_SPARSE_TYPE_NONE && mm_enable_) {
        LOG(INFO) << "mm_pe_run: read sparse_idx_data";
        StMMInnerData sparse_idx_data = sparse_idx_fifo_.read();
        sparse_idx_data_ = sparse_idx_data.data;

        LOG(INFO) << "sparse_idx_data size: " << sparse_idx_data.data.size() << " x " << sparse_idx_data.data[0].size();

        LPU_ASSERT(sparse_idx_data.pos_m == pos_m);
        LPU_ASSERT(sparse_idx_data.pos_n == pos_n);
        LPU_ASSERT(sparse_idx_data.k_start == k_start);
        LPU_ASSERT(sparse_idx_data.k_end == k_end);
    }

    matrix_compute(a_data, b_data, c_buffer_, pos_m, pos_n);
    // LOG(INFO) <<"bn: " << bn << ", bm: " << bm << ", bk: " << bk;

    if(k_end && mm_output_en_) {

        // LOG(INFO) << "mm_pe_run: write pc_data";

        StMMPCData pc_data;
        pc_data.c_buffer = c_buffer_;
        pc_data.bias_buffer = bias_data_;
        pc_data.quant_scale_buffer = quant_scale_data_;
        pc_data.n_start = n_start;
        pc_data.n_end = n_end;
        pc_data.m_start = m_start;
        pc_data.m_end = m_end;
        pc_data.b_start = b_start;
        pc_data.b_end = b_end;
        pc_data.bz = bz;
        pc_data.bm = bm;
        pc_data.bn = bn;
        pc_data.ohw = ohw;
        pc_data.tile_m = a_buffer.tile_m;
        pc_data.tile_n = b_buffer.tile_n;
        pe_to_pc_fifo_.write(pc_data);
        c_buffer_.clear();
    }

    if(!mm_output_en_ && n_end && b_end && m_end && k_end) {
        run_end_trigger_.notify();
    }

    mm_pe_verify_finish_ = true;
}

std::vector<std::vector<uint8_t>> LPUMM::mm_read_act_scale(uint32_t bz, uint32_t bm, uint32_t tile_m, std::vector<std::vector<uint8_t>>& verify_act_scale_data) {

    uint32_t a_scale_size = tile_m * sizeof(uint32_t);

    std::vector<std::vector<uint8_t>> act_scale_data(1, std::vector<uint8_t>(a_scale_size));

    verify_act_scale_data.resize(1);

    for (uint32_t i = 0; i < a_scale_size; i += MM_META_READ_WIDTH) {
                                
        uint32_t read_size = std::min(MM_META_READ_WIDTH, a_scale_size - i);

        StReqReadUnimem req;
        StUnimemData unimem_data;
        unimem_data.addr = mm_act_scale_start_addr_ + bz * mm_m_ * sizeof(uint32_t) + bm * sizeof(uint32_t) + i;

        // todo 最后可能超出mem地址
        if(unimem_data.addr + MM_META_READ_WIDTH > UNIMEM_SIZE) {
            unimem_data.data_size = UNIMEM_SIZE - unimem_data.addr;
        } else {
            unimem_data.data_size = MM_META_READ_WIDTH;
        }

        req.unimem_data.push_back(unimem_data);

        req.module_type = UNIMEM_REQ_TYPE_MM_META;
        meta_buffer_req_read_to_unimem_->write(req);

        StRepReadUnimem read_data;
        meta_buffer_data_read_from_unimem_->read(read_data);

        memcpy(act_scale_data[0].data() + i, read_data.unimem_data[0].data.data(), read_size);
    #ifdef ENABLE_VERIFY
        verify_act_scale_data[0].insert(verify_act_scale_data[0].end(), read_data.unimem_data[0].data.begin(), read_data.unimem_data[0].data.end());
    #endif
    }

    return act_scale_data;
}

std::vector<std::vector<uint8_t>> LPUMM::mm_read_quant_scale(uint32_t bz, uint32_t bm, uint32_t tile_m, std::vector<std::vector<uint8_t>>& verify_quant_scale_data) {
    
    uint32_t quant_scale_size = tile_m * sizeof(uint16_t);
    std::vector<std::vector<uint8_t>> quant_scale_data(1, std::vector<uint8_t>(quant_scale_size));

    verify_quant_scale_data.resize(1);

    // 并行度最大是16
    LPU_ASSERT(tile_m <= 16);

    // todo 和并行度有关吗？
    uint32_t quant_scale_read_size = 32;
                            
    for (uint32_t i = 0; i < quant_scale_size; i += quant_scale_read_size) {
        
        uint32_t read_size = std::min(quant_scale_read_size, quant_scale_size - i);

        StReqReadUnimem req;
        StUnimemData unimem_data;
        unimem_data.addr = mm_out_scale_addr + bz * mm_m_ * sizeof(uint16_t) + bm * sizeof(uint16_t) + i;

        // todo 最后可能超出mem地址
        if(unimem_data.addr + quant_scale_read_size > UNIMEM_SIZE) {
            unimem_data.data_size = UNIMEM_SIZE - unimem_data.addr;
        } else {
            unimem_data.data_size = quant_scale_read_size;
        }

        req.unimem_data.push_back(unimem_data);
        req.module_type = UNIMEM_REQ_TYPE_MM_META;
        meta_buffer_req_read_to_unimem_->write(req);

        StRepReadUnimem read_data;
        meta_buffer_data_read_from_unimem_->read(read_data);
        
        memcpy(quant_scale_data[0].data() + i, read_data.unimem_data[0].data.data(), read_size);

    #ifdef ENABLE_VERIFY
        // todo quant scale 最大 16 * 2 = 32 字节
        verify_quant_scale_data[0].insert(verify_quant_scale_data[0].end(), read_data.unimem_data[0].data.begin(), read_data.unimem_data[0].data.begin() + quant_scale_read_size);
    #endif
    }

    return quant_scale_data;
}

std::vector<std::vector<uint8_t>> LPUMM::mm_read_bias(uint32_t bz, uint32_t bn, uint32_t tile_n, std::vector<std::vector<uint8_t>>& verify_bias_data) {
    
    uint32_t bias_size = tile_n * sizeof(uint16_t);
    std::vector<std::vector<uint8_t>> bias_data(1, std::vector<uint8_t>(tile_n_ * sizeof(uint16_t)));

    verify_bias_data.resize(1);
    
    for (uint32_t i = 0; i < bias_size; i += MM_META_READ_WIDTH) {
        
        uint32_t read_size = std::min(MM_META_READ_WIDTH, bias_size - i);

        StReqReadUnimem req;
        StUnimemData unimem_data;
        unimem_data.addr = mm_bias_start_addr_ + bz * mm_n_ * sizeof(uint16_t) + bn * sizeof(uint16_t) + i;

        // todo 最后可能超出mem地址
        if(unimem_data.addr + MM_META_READ_WIDTH > UNIMEM_SIZE) {
            unimem_data.data_size = UNIMEM_SIZE - unimem_data.addr;
        } else {
            unimem_data.data_size = MM_META_READ_WIDTH;
        }
        
        req.unimem_data.push_back(unimem_data);
        
        req.module_type = UNIMEM_REQ_TYPE_MM_META;
        
        meta_buffer_req_read_to_unimem_->write(req);

        StRepReadUnimem read_data;
        meta_buffer_data_read_from_unimem_->read(read_data);
        
        memcpy(bias_data[0].data() + i, read_data.unimem_data[0].data.data(), MM_META_READ_WIDTH);
    #ifdef ENABLE_VERIFY
        verify_bias_data[0].insert(verify_bias_data[0].end(), read_data.unimem_data[0].data.begin(), read_data.unimem_data[0].data.end());
    #endif
    }

    return bias_data;
}

std::vector<std::vector<uint8_t>> LPUMM::mm_read_w_zero(uint32_t bz, uint32_t bn, uint32_t bk, uint32_t tile_n, uint32_t tile_k, std::vector<std::vector<uint8_t>>& verify_w_zero_data) {
    
    uint32_t group_num = std::ceil((tile_k * 1.0) / mm_weights_group_num_);
    uint32_t group_size = std::ceil(tile_n / 2.0);

    // todo 所有情况都是32？
    uint32_t read_size_align = 32;

    std::vector<std::vector<uint8_t>> w_zero_data(group_num, std::vector<uint8_t>(read_size_align));

    verify_w_zero_data.resize(group_num);

    uint32_t start_addr = mm_weights_zero_point_start_addr_ + 
                            bz * mm_weights_group_count_ * mm_weights_zero_point_stride_ + 
                            (bk/mm_weights_group_num_) * mm_weights_zero_point_stride_ + bn / 2;


    for (uint32_t i = 0; i < group_num; i++) {

        LPU_ASSERT(group_size <= read_size_align);

        uint32_t read_size = std::min(read_size_align, group_size);

        StReqReadUnimem req;
        StUnimemData unimem_data;
        unimem_data.addr = start_addr + i * mm_weights_zero_point_stride_;

        // todo 最后可能超出mem地址
        if(unimem_data.addr + read_size_align > UNIMEM_SIZE) {
            unimem_data.data_size = UNIMEM_SIZE - unimem_data.addr;
        } else {
            unimem_data.data_size = read_size_align;
        }

        req.unimem_data.push_back(unimem_data);

        req.module_type = UNIMEM_REQ_TYPE_MM_META;
        meta_buffer_req_read_to_unimem_->write(req);

        StRepReadUnimem read_data;
        meta_buffer_data_read_from_unimem_->read(read_data);

        memcpy(w_zero_data[i].data(), read_data.unimem_data[0].data.data(), read_size_align);

    #ifdef ENABLE_VERIFY
        verify_w_zero_data[i].insert(verify_w_zero_data[i].end(), read_data.unimem_data[0].data.begin(), read_data.unimem_data[0].data.begin() + read_size_align);
    #endif
    }

    return w_zero_data;
}

#if 1
std::vector<std::vector<uint8_t>> LPUMM::mm_read_w_scale(uint32_t bz, uint32_t bn, uint32_t bk, uint32_t tile_n, uint32_t tile_k, std::vector<std::vector<uint8_t>>& verify_w_scale_data) {
    
    uint32_t group_num = std::ceil((tile_k * 1.0) / mm_weights_group_num_);
    uint32_t group_size = tile_n * sizeof(uint16_t);

    // tile_n align up to 64
    uint32_t tile_n_align = std::ceil(tile_n / 64.0) * 64;

    std::vector<std::vector<uint8_t>> w_scale_data(group_num, std::vector<uint8_t>(tile_n_align * sizeof(uint16_t)));

    LOG(INFO) << "tile_n: " << tile_n << ", tile_k: " << tile_k << ", group_num: " << group_num << ", group_size: " << group_size << " mm_weights_group_num_: " << mm_weights_group_num_;

    uint32_t start_addr = mm_weights_scale_start_addr_ + 
                            bz * mm_weights_group_count_ * mm_weights_scale_stride_ + 
                            (bk/mm_weights_group_num_) * mm_weights_scale_stride_ + bn * sizeof(uint16_t);

    // verify_w_scale_data.resize(MM_W_SCALE_BANK_NUM);

    LPU_ASSERT(MM_W_SCALE_BANK_NUM == 2);

    LPU_ASSERT(tile_n_ == MM_WGT_SCALE_READ_WIDTH)

    uint32_t offset[group_num] = {0};

    // tile（max 64）分为左右两部分，2个通道读取数据
    for (uint32_t i = 0; i < group_num; i++) {

        for (uint32_t j = 0; j < tile_n; j += MM_WGT_SCALE_READ_WIDTH) {

            StReqReadUnimem req;
            for(uint32_t c = 0; c < 2; c++) {
                StUnimemData unimem_data;
                unimem_data.addr = start_addr + i * mm_weights_scale_stride_ + j * sizeof(uint16_t) + c * MM_WGT_SCALE_READ_WIDTH;

                // todo 当最后一笔数地址越界时 不用读2次
                if(unimem_data.addr >= UNIMEM_SIZE) {
                    // LOG(WARNING) << "wgt scale addr: " << unimem_data.addr << " >= UNIMEM_SIZE: " << UNIMEM_SIZE;
                    unimem_data.data_size = 0;
                }else {
                    // LOG(WARNING) << "wgt scale addr: " << unimem_data.addr << " " << unimem_data.addr + MM_WGT_SCALE_READ_WIDTH << " " << UNIMEM_SIZE;
                    if(unimem_data.addr + MM_WGT_SCALE_READ_WIDTH <= UNIMEM_SIZE) {
                        unimem_data.data_size = MM_WGT_SCALE_READ_WIDTH;
                    }else {
                        unimem_data.data_size = UNIMEM_SIZE - unimem_data.addr;
                    }
                }
                req.unimem_data.push_back(unimem_data);

                LOG(INFO) << "wgt scale addr: " << unimem_data.addr << ", read_size: " << unimem_data.data_size;
            }

            req.module_type = UNIMEM_REQ_TYPE_MM_WGT_SCALE;
            wgt_scale_buffer_req_read_to_unimem_->write(req);

            StRepReadUnimem read_data;
            wgt_scale_buffer_data_read_from_unimem_->read(read_data);
                
            for(uint32_t c = 0; c < 2; c++) {
                if(read_data.unimem_data[c].data.size() == 0) {
                    continue;
                }
                memcpy(w_scale_data[i].data() + offset[i], read_data.unimem_data[c].data.data(), read_data.unimem_data[c].data.size());
                offset[i] += read_data.unimem_data[c].data.size();
            }


        #ifdef ENABLE_VERIFY
            for(uint32_t c = 0; c < 2; c++) {
                verify_weight_scale_buffer_[c].insert(verify_weight_scale_buffer_[c].end(), read_data.unimem_data[c].data.begin(), read_data.unimem_data[c].data.end());
                // // 如果读取的数据大于实际需要的数据，则填充0
                // if (read_data.unimem_data[c].data.size() > read_size) {
                //     std::vector<uint8_t> tmp_data(read_data.unimem_data[c].data.size() - read_size, 0);
                //     verify_weight_scale_buffer_[(i + c * block_rows) % MM_W_SCALE_BANK_NUM].insert(verify_weight_scale_buffer_[(i + c * block_rows) % MM_W_SCALE_BANK_NUM].end(), tmp_data.begin(), tmp_data.end());
                // }
            }
        #endif
        }
    }

    // verify_w_scale_data = w_scale_data;
    w_scale_data = LPU::rs_transpose(w_scale_data, RS_DATA_TYPE_BIT16);

    return w_scale_data;
}
#else
std::vector<std::vector<uint8_t>> LPUMM::mm_read_w_scale(uint32_t bz, uint32_t bn, uint32_t bk, uint32_t tile_n, uint32_t tile_k, std::vector<std::vector<uint8_t>>& verify_w_scale_data) {
    
    uint32_t group_num = std::ceil((tile_k * 1.0) / mm_weights_group_num_);
    uint32_t group_size = tile_n * sizeof(uint16_t);
    std::vector<std::vector<uint8_t>> w_scale_data(group_num, std::vector<uint8_t>(tile_n * sizeof(uint16_t)));

    LOG(INFO) << "tile_n: " << tile_n << ", tile_k: " << tile_k << ", group_num: " << group_num << ", group_size: " << group_size << " mm_weights_group_num_: " << mm_weights_group_num_;

    uint32_t start_addr = mm_weights_scale_start_addr_ + 
                            bz * mm_weights_group_count_ * mm_weights_scale_stride_ + 
                            (bk/mm_weights_group_num_) * mm_weights_scale_stride_ + bn * sizeof(uint16_t);

    // verify_w_scale_data.resize(MM_W_SCALE_BANK_NUM);

    // tile分为上下两部分，2个通道读取数据
    uint32_t block_rows = std::ceil(group_num/2.0);
    for (uint32_t i = 0; i < block_rows; i++) {
        uint32_t offset = 0;
        for (uint32_t j = 0; j < tile_n * sizeof(uint16_t); j += MM_WGT_SCALE_READ_WIDTH) {

            uint32_t read_size = std::min(MM_WGT_SCALE_READ_WIDTH, (uint32_t)(tile_n * sizeof(uint16_t) - j));

            StReqReadUnimem req;
            for(uint32_t c = 0; c < 2; c++) {
                if(i + c * block_rows < group_num) {
                    StUnimemData unimem_data;
                    unimem_data.addr = start_addr + (i + c * block_rows) * mm_weights_scale_stride_ + j;
                    unimem_data.data_size = MM_WGT_SCALE_READ_WIDTH;
                    req.unimem_data.push_back(unimem_data);

                    LOG(INFO) << "wgt scale addr: " << unimem_data.addr << ", read_size: " << read_size;
                }
            }

            req.module_type = UNIMEM_REQ_TYPE_MM_WGT_SCALE;
            wgt_scale_buffer_req_read_to_unimem_->write(req);

            StRepReadUnimem read_data;
            wgt_scale_buffer_data_read_from_unimem_->read(read_data);
            
            for(uint32_t c = 0; c < 2; c++) {
                if(i + c * block_rows < group_num) {
                    memcpy(w_scale_data[i + c * block_rows].data() + offset, read_data.unimem_data[c].data.data(), read_size);
                }
            }

            offset += read_size;

        #ifdef ENABLE_VERIFY
            for(uint32_t c = 0; c < 2; c++) {
                if(i + c * block_rows < group_num) {
                    verify_weight_scale_buffer_[(i + c * block_rows) % MM_W_SCALE_BANK_NUM].insert(verify_weight_scale_buffer_[(i + c * block_rows) % MM_W_SCALE_BANK_NUM].end(), read_data.unimem_data[c].data.begin(), read_data.unimem_data[c].data.begin() + read_size);
                    // 如果读取的数据大于实际需要的数据，则填充0
                    if (read_data.unimem_data[c].data.size() > read_size) {
                        std::vector<uint8_t> tmp_data(read_data.unimem_data[c].data.size() - read_size, 0);
                        verify_weight_scale_buffer_[(i + c * block_rows) % MM_W_SCALE_BANK_NUM].insert(verify_weight_scale_buffer_[(i + c * block_rows) % MM_W_SCALE_BANK_NUM].end(), tmp_data.begin(), tmp_data.end());
                    }
                }
            }
        #endif
        }
    }

    // verify_w_scale_data = w_scale_data;
    w_scale_data = LPU::rs_transpose(w_scale_data, RS_DATA_TYPE_BIT16);

    return w_scale_data;
}
#endif

std::vector<std::vector<uint8_t>> LPUMM::mm_read_sparse_idx(uint32_t bz, uint32_t bn, uint32_t bk, uint32_t tile_n, uint32_t tile_k, std::vector<std::vector<uint8_t>>& verify_sparse_idx_data) {

    std::vector<std::vector<uint8_t>> sparse_idx_data(tile_n, std::vector<uint8_t>(std::ceil(tile_k / 8.0f)));

    uint32_t start_addr = mm_sparse_idx_addr_ + 
                            bz * mm_n_ * mm_sparse_idx_stride_ + 
                            bn * mm_sparse_idx_stride_ + bk/8;
    
    verify_sparse_idx_data.resize(tile_n);

    for (uint32_t i = 0; i < tile_n; i++) {
    
        for (uint32_t j = 0; j < std::ceil(tile_k / 8.0f); j += MM_META_READ_WIDTH) {

            uint32_t read_size = std::min(MM_META_READ_WIDTH, (uint32_t)(std::ceil(tile_k / 8.0f) - j));

            StReqReadUnimem req;
            StUnimemData unimem_data;
            unimem_data.addr = start_addr + i * std::ceil(tile_k / 8.0f) + j;
            unimem_data.data_size = MM_META_READ_WIDTH;
            req.unimem_data.push_back(unimem_data);

            req.module_type = UNIMEM_REQ_TYPE_MM_META;
            meta_buffer_req_read_to_unimem_->write(req);

            StRepReadUnimem read_data;
            meta_buffer_data_read_from_unimem_->read(read_data);

            memcpy(sparse_idx_data[i].data() + j, read_data.unimem_data[0].data.data(), read_size);

    #ifdef ENABLE_VERIFY
        verify_sparse_idx_data[i].insert(verify_sparse_idx_data[i].end(), read_data.unimem_data[0].data.begin(), read_data.unimem_data[0].data.end());
    #endif
        }
    }

    return sparse_idx_data;
}


void LPUMM::set_input_act_type(uint8_t input_act_type) {
    verify_input_act_type_ = input_act_type;
    LOG(INFO) << "verify_input_act_type_: " << (uint32_t)verify_input_act_type_;
}

void LPUMM::set_input_weight_type(uint8_t input_weight_type) {
    verify_input_weights_type_ = input_weight_type;
    LOG(INFO) << "verify_input_weights_type_: " << (uint32_t)verify_input_weights_type_;
}

void LPUMM::set_sparse_mode(uint8_t sparse_mode) {
    verify_sparse_mode_ = sparse_mode;
    LOG(INFO) << "verify_sparse_mode_: " << (uint32_t)verify_sparse_mode_;
}

void LPUMM::set_sparse_idx(std::vector<std::vector<uint8_t>>& sparse_idx) {
    verify_sparse_idx_ = sparse_idx;  //[m][k*2]   
    LOG(INFO) << "verify_sparse_idx_ size: " << verify_sparse_idx_.size() << " x " << verify_sparse_idx_[0].size();
}

void LPUMM::set_zero_point(std::vector<uint8_t>& zero_point) {
    verify_zero_point_ = zero_point;  //[n/2 ]
    LOG(INFO) << "verify_zero_point_ size: " << verify_zero_point_.size();
}

void LPUMM::set_act_scale(std::vector<uint8_t>& act_scale) {
    verify_act_scale_ = act_scale;  //[m*4]
    LOG(INFO) << "verify_act_scale_ size: " << verify_act_scale_.size();
}

void LPUMM::set_weight_scale(std::vector<uint8_t>& weight_scale) {
    verify_weight_scale_ = weight_scale;  //[n*2]
    LOG(INFO) << "verify_weight_scale_ size: " << verify_weight_scale_.size();
}

void LPUMM::set_matrix_a(std::vector<std::vector<uint8_t>>& matrix_a) {
    verify_matrix_a_ = matrix_a;  //[m][k * 2 * sizeof(DATA_TYPE)]
    LOG(INFO) << "verify_matrix_a_ size: " << verify_matrix_a_.size() << " x " << verify_matrix_a_[0].size();
}

void LPUMM::set_matrix_b(std::vector<std::vector<uint8_t>>& matrix_b) {
    verify_matrix_b_ = matrix_b;    // [k * sizeof(DATA_TYPE)][n]
    LOG(INFO) << "verify_matrix_b_ size: " << verify_matrix_b_.size() << " x " << verify_matrix_b_[0].size();
}

void LPUMM::set_pe_c_data(std::vector<std::vector<uint8_t>>& pe_c_data) {
    verify_pe_c_data_ = pe_c_data;   //[m][n*sizeof(DATA_TYPE)]
    LOG(INFO) << "verify_pe_c_data_ size: " << verify_pe_c_data_.size() << " x " << verify_pe_c_data_[0].size();

    c_buffer_.resize(verify_pe_c_data_.size(), std::vector<LPUFloat32>(verify_pe_c_data_[0].size() / sizeof(uint32_t), LPUFloat32((uint32_t)0)));

    for(uint32_t i = 0; i < verify_pe_c_data_.size(); i++) {
        for(uint32_t j = 0; j < verify_pe_c_data_[0].size() / sizeof(uint32_t); j++) {
            c_buffer_[i][j] = LPUFloat32((uint32_t)verify_pe_c_data_[i][j * sizeof(uint32_t)] << 0 | (uint32_t)verify_pe_c_data_[i][j * sizeof(uint32_t) + 1] << 8 | (uint32_t)verify_pe_c_data_[i][j * sizeof(uint32_t) + 2] << 16 | (uint32_t)verify_pe_c_data_[i][j * sizeof(uint32_t) + 3] << 24);
        }
    }
}

void LPUMM::get_c_result(std::vector<std::vector<uint8_t>>& c_result) {
    c_result = verify_c_result_;  //[m][n*sizeof(DATA_TYPE)]
    LOG(INFO) << "verify_c_result_ size: " << verify_c_result_.size() << " x " << verify_c_result_[0].size();
}

void LPUMM::set_mkn(uint32_t m, uint32_t k, uint32_t n) {
    mm_m_ = m;
    mm_k_ = k;
    mm_n_ = n;
}

void LPUMM::pe_verify() {

    LOG(INFO) << "mm_pe_verify: verify_input_act_type_: " << (uint32_t)verify_input_act_type_ << ", verify_input_weights_type_: " << (uint32_t)verify_input_weights_type_ << ", verify_sparse_mode_: " << (uint32_t)verify_sparse_mode_;

    mm_pe_verify_finish_ = false;

    mm_enable_ = true;
    mm_bias_en_ = false;
    
    uint32_t m = verify_matrix_a_.size();
    uint32_t n = verify_matrix_b_.size();

    uint32_t kb = verify_matrix_b_[0].size();
    uint32_t ka = verify_matrix_a_[0].size();

    uint32_t k = ka / LPU::get_mm_act_size(1, verify_input_act_type_);

    mm_output_type_ = MM_DATA_TYPE_FP16;

    mm_input_act_type_ = verify_input_act_type_;
    mm_input_weights_type_ = verify_input_weights_type_;
    mm_sparse_mode_ = verify_sparse_mode_;
    mm_weights_group_num_ = k;
    mm_output_en_ = false;

    StMMInnerData fifo_data;

    // act scale
    if(mm_input_act_type_ != MM_DATA_TYPE_FP16) {
        LOG(INFO) << "mm_pe_verify: write act_scale_data";
        std::vector<std::vector<uint8_t>> act_scale_data(1, std::vector<uint8_t>(m * 4));
        act_scale_data[0] = verify_act_scale_;

        fifo_data.data = act_scale_data;
        // act_scale_fifo_.write(fifo_data);
        verify_act_scale_buffer_queue_.push(fifo_data);
    }

    // weight scale
    if(mm_input_weights_type_ != MM_DATA_TYPE_FP16) {
        LOG(INFO) << "mm_pe_verify: write w_scale_data";
        std::vector<std::vector<uint8_t>> w_scale_data(n, std::vector<uint8_t>(2));
        for (uint32_t i = 0; i < n; i++) {
            w_scale_data[i][0] = verify_weight_scale_[i*2];
            w_scale_data[i][1] = verify_weight_scale_[i*2+1];
        }

        fifo_data.data = w_scale_data;
        // w_scale_fifo_.write(fifo_data);
        verify_weight_scale_buffer_queue_.push(fifo_data);
    }

    // sparse idx
    // todo
    if(mm_sparse_mode_ != MM_SPARSE_TYPE_NONE) {
        LOG(INFO) << "mm_pe_verify: write sparse_idx_data";
        fifo_data.data = verify_sparse_idx_;
        // sparse_idx_fifo_.write(fifo_data);
        verify_sparse_idx_buffer_queue_.push(fifo_data);
    }

    // zero point
    if(mm_input_weights_type_ == MM_DATA_TYPE_UINT4) {

        LOG(INFO) << "mm_pe_verify: write w_zero_data";
        std::vector<std::vector<uint8_t>> w_zero_data(1, std::vector<uint8_t>(std::ceil(n / 2.0f)));
        LOG(INFO) << "n: " << n << " verify_zero_point_.size(): " << verify_zero_point_.size();

        LPU_ASSERT(std::ceil(n / 2.0f) == verify_zero_point_.size());
        for (uint32_t i = 0; i < std::ceil(n / 2.0f); i++) {
            w_zero_data[0][i] = verify_zero_point_[i];
        }

        fifo_data.data = w_zero_data;
        // w_zero_fifo_.write(fifo_data);
        verify_w_zero_buffer_queue_.push(fifo_data);
    }

    LOG(INFO) << "mm_pe_verify: write a_buffer";
    StMMInnerData a_buffer;
    a_buffer.data = verify_matrix_a_;
    // a_buffer_fifo_.write(a_buffer);
    verify_a_buffer_queue_.push(a_buffer);

    LOG(INFO) << "mm_pe_verify: write b_buffer";
    StMMInnerData b_buffer;
    b_buffer.data = verify_matrix_b_;
    // b_buffer_fifo_.write(b_buffer);
    verify_b_buffer_queue_.push(b_buffer);
}

void LPUMM::get_pe_verify_data(std::vector<std::vector<uint8_t>>& verify_c_result) {
    LOG(INFO) << "mm_pe_verify: get pe verify data" << " mm_m_: " << mm_m_ << " mm_n_: " << mm_n_;

    verify_c_result.clear();
    verify_c_result.resize(mm_m_, std::vector<uint8_t>(mm_n_*sizeof(uint32_t)));
    
    for(uint32_t i = 0; i < mm_m_; i++) {

        float* verify_c_buffer_ptr = (float*)verify_pe_c_data_[i].data();

        for(uint32_t j = 0; j < mm_n_; j++) {
            LPUFloat32 c;

            LPUFloat32 tmp1 = c_buffer_[i][j];
            if(tmp1.is_denorm()) {
                tmp1 = tmp1.sign_bit() ? LPUFloat32((uint32_t)0x80000000) : LPUFloat32((uint32_t)0);
            }

            LPUFloat32 tmp2 = LPUFloat32(verify_c_buffer_ptr[j]);
            if(tmp2.is_denorm()) {
                tmp2 = tmp2.sign_bit() ? LPUFloat32((uint32_t)0x80000000) : LPUFloat32((uint32_t)0);
            }

            c = tmp1;
            // LOG(WARNING) << std::hex << "c: " << c.get_bits() << " tmp1: " << tmp1.get_bits() << " tmp2: " << tmp2.get_bits() << " " << c_buffer_[i][j].get_bits() << " " << LPUFloat32(verify_c_buffer_ptr[j]).get_bits();
            verify_c_result[i][j*sizeof(float)] = c.get_bits() & 0xFF;
            verify_c_result[i][j*sizeof(float)+1] = (c.get_bits() >> 8) & 0xFF;
            verify_c_result[i][j*sizeof(float)+2] = (c.get_bits() >> 16) & 0xFF;
            verify_c_result[i][j*sizeof(float)+3] = (c.get_bits() >> 24) & 0xFF;

            LOG(INFO) << "verify_c_result[" << i << "][" << j << "] = " << std::hex << (uint32_t)verify_c_result[i][j * sizeof(float)] << " " << (uint32_t)verify_c_result[i][j * sizeof(float) + 1] << " " << (uint32_t)verify_c_result[i][j * sizeof(float) + 2] << " " << (uint32_t)verify_c_result[i][j * sizeof(float) + 3];
        }
    }

    c_buffer_.clear();

    mm_pe_verify_finish_ = false;
}

bool LPUMM::mm_pe_verify_finish() {
    return mm_pe_verify_finish_;
}

// void LPUMM::set_buffer_verify(bool is_buffer_verify) {
//     is_buffer_verify_ = is_buffer_verify;
// }

void LPUMM::clear_verify_buffer() {
#ifdef ENABLE_VERIFY

    LOG(INFO) << "mm_pe_verify: clear verify buffer";

    for(uint32_t i = 0; i < verify_a_result_buffer_.size(); i++) {
        verify_a_result_buffer_[i].clear();
    }
    for(uint32_t i = 0; i < verify_b_result_buffer_.size(); i++) {
        verify_b_result_buffer_[i].clear();
    }

    // verify_a_result_buffer_.clear();
    // verify_b_result_buffer_.clear();
    verify_act_scale_buffer_.clear();
    verify_weight_scale_buffer_.clear();
    verify_w_zero_buffer_.clear();
    verify_sparse_idx_buffer_.clear();
    verify_bias_buffer_.clear();
    verify_quant_scale_buffer_.clear();
    verify_a_tile_buffer_.clear();
    verify_b_tile_buffer_.clear();
    verify_c_tile_buffer_.clear();

    verify_read_act_scale_buffer_.clear();
    verify_read_w_scale_buffer_.clear();
    verify_read_w_zero_buffer_.clear();
    verify_read_sparse_idx_buffer_.clear();
    verify_read_bias_buffer_.clear();
    verify_read_quant_scale_buffer_.clear();

    verify_max_out_data_.clear();
    verify_pc_result_.clear();

    verify_mm_result_buffer_.clear();
#endif
}

void LPUMM::get_verify_a_buffer(std::vector<std::vector<uint8_t>>& a_buffer) {
    a_buffer = verify_a_result_buffer_;
}

void LPUMM::get_verify_b_buffer(std::vector<std::vector<uint8_t>>& b_buffer) {
    b_buffer = verify_b_result_buffer_;
}

void LPUMM::get_verify_act_scale_buffer(std::vector<std::vector<std::vector<uint8_t>>>& act_scale_buffer) {
    act_scale_buffer = verify_act_scale_buffer_;
}

void LPUMM::get_verify_weight_scale_buffer(std::vector<std::vector<uint8_t>>& weight_scale_buffer) {
    weight_scale_buffer = verify_weight_scale_buffer_;
}

void LPUMM::get_verify_w_zero_buffer(std::vector<std::vector<std::vector<uint8_t>>>& w_zero_buffer) {
    w_zero_buffer = verify_w_zero_buffer_;
}

void LPUMM::get_verify_sparse_idx_buffer(std::vector<std::vector<std::vector<uint8_t>>>& sparse_idx_buffer) {
    sparse_idx_buffer = verify_sparse_idx_buffer_;
}

void LPUMM::get_verify_bias_buffer(std::vector<std::vector<std::vector<uint8_t>>>& bias_buffer) {
    bias_buffer = verify_bias_buffer_;
}

void LPUMM::get_verify_quant_scale_buffer(std::vector<std::vector<std::vector<uint8_t>>>& quant_scale_buffer) {
    quant_scale_buffer = verify_quant_scale_buffer_;
}

void LPUMM::handle_pe_queue() {
    while(true) {
        wait();

        if (verify_a_buffer_queue_.empty() || verify_b_buffer_queue_.empty()) {
            continue;
        }

        if (!verify_a_buffer_queue_.empty()) {
            StMMInnerData a_buffer = verify_a_buffer_queue_.front();
            verify_a_buffer_queue_.pop();
            a_buffer_fifo_.write(a_buffer);
        }

        if (!verify_b_buffer_queue_.empty()) {
            StMMInnerData b_buffer = verify_b_buffer_queue_.front();
            verify_b_buffer_queue_.pop();
            b_buffer_fifo_.write(b_buffer);
        }

        if (!verify_act_scale_buffer_queue_.empty()) {
            StMMInnerData act_scale_buffer = verify_act_scale_buffer_queue_.front();
            verify_act_scale_buffer_queue_.pop();
            act_scale_fifo_.write(act_scale_buffer);
        }

        if (!verify_weight_scale_buffer_queue_.empty()) {
            StMMInnerData weight_scale_buffer = verify_weight_scale_buffer_queue_.front();
            verify_weight_scale_buffer_queue_.pop();
            w_scale_fifo_.write(weight_scale_buffer);
        }

        if (!verify_w_zero_buffer_queue_.empty()) {
            StMMInnerData w_zero_buffer = verify_w_zero_buffer_queue_.front();
            verify_w_zero_buffer_queue_.pop();
            w_zero_fifo_.write(w_zero_buffer);
        }

        if (!verify_sparse_idx_buffer_queue_.empty()) {
            StMMInnerData sparse_idx_buffer = verify_sparse_idx_buffer_queue_.front();
            verify_sparse_idx_buffer_queue_.pop();
            sparse_idx_fifo_.write(sparse_idx_buffer);
        }

        if (!verify_bias_buffer_queue_.empty()) {
            StMMInnerData bias_buffer = verify_bias_buffer_queue_.front();
            verify_bias_buffer_queue_.pop();
            bias_fifo_.write(bias_buffer);
        }

        if (!verify_quant_scale_buffer_queue_.empty()) {
            StMMInnerData quant_scale_buffer = verify_quant_scale_buffer_queue_.front();
            verify_quant_scale_buffer_queue_.pop();
            quant_scale_fifo_.write(quant_scale_buffer);
        }
    }
}

void LPUMM::handle_pc_queue() {
    while(true) {
        wait();

        if (verify_pc_c_data_queue_.empty()) {
            continue;
        }

        std::vector<std::vector<uint8_t>> verify_pc_c_data = verify_pc_c_data_queue_.front();
        verify_pc_c_data_queue_.pop();

        std::vector<std::vector<uint8_t>> verify_pc_out_scale_data;
        if(!verify_pc_out_scale_data_queue_.empty()) {
            verify_pc_out_scale_data.push_back(verify_pc_out_scale_data_queue_.front());
            verify_pc_out_scale_data_queue_.pop();
        }

        std::vector<std::vector<uint8_t>> verify_pc_bias_data;
        if(pc_bias_en_) {
            verify_pc_bias_data.push_back(verify_pc_bias_data_queue_.front());
            verify_pc_bias_data_queue_.pop();
        }

        std::vector<std::vector<LPUFloat32>> verify_c_fp32;
        for(uint32_t i = 0; i < verify_pc_c_data.size(); i++) {
            uint32_t* c_fp32_ptr = (uint32_t*)verify_pc_c_data[i].data();
            std::vector<LPUFloat32> c_fp32;
            for(uint32_t j = 0; j < verify_pc_c_data[i].size() / 4; j++) {
                c_fp32.push_back(LPUFloat32(c_fp32_ptr[j]));
            }
            verify_c_fp32.push_back(c_fp32);
        }

        StMMPCData pc_data;
        pc_data.c_buffer = verify_c_fp32;
        pc_data.bias_buffer = verify_pc_bias_data;
        pc_data.quant_scale_buffer = verify_pc_out_scale_data;
        pc_data.n_start = true;
        pc_data.n_end = true;
        pc_data.m_start = true;
        pc_data.m_end = true;
        pc_data.b_start = true;
        pc_data.b_end = true;
        pc_data.bm = 0;
        pc_data.bn = 0;
        pc_data.bz = 0;
        pc_data.tile_m = verify_c_fp32.size();
        pc_data.tile_n = verify_c_fp32[0].size();
        pe_to_pc_fifo_.write(pc_data);
    }
}

void LPUMM::set_pc_c_data(std::vector<std::vector<uint8_t>>& pc_c_data) {
    verify_pc_c_data_ = pc_c_data;
}

void LPUMM::set_compute_type(bool is_mm) {
    LOG(INFO) << "set_compute_type: is_mm: " << is_mm;
    if(is_mm) {
        pc_out_scale_type_ = MM_PC_OUT_SCALE_PER_TOKEN;
        mm_enable_ = true;
    } else {
        pc_out_scale_type_ = MM_PC_OUT_SCALE_PER_CHANNEL;
        mm_enable_ = false;
    }
}

void LPUMM::set_pc_bias_data(std::vector<uint8_t>& pc_bias_data) {
    verify_pc_bias_data_ = pc_bias_data;
}

void LPUMM::set_pc_out_scale_data(std::vector<uint8_t>& pc_out_scale_data) {
    verify_pc_out_scale_data_ = pc_out_scale_data;
}

void LPUMM::set_pc_output_type(uint8_t pc_output_type) {
    pc_output_type_ = pc_output_type;
}

void LPUMM::set_pc_bias_en(bool pc_bias_en) {
    pc_bias_en_ = pc_bias_en;
}

void LPUMM::set_pc_relu_en(bool pc_relu_en) {
    pc_relu_en_ = pc_relu_en;
}

void LPUMM::pc_verify() {
    mm_output_type_ = pc_output_type_;
    mm_input_weights_type_ = MM_DATA_TYPE_FP16;
    mm_max_en_ = false;
    mm_relu_en_ = pc_relu_en_;
    mm_bias_en_ = pc_bias_en_;
    conv_output_type_ = pc_output_type_;
    conv_bias_en_ = pc_bias_en_;
    conv_relu_en_ = pc_relu_en_;
    // mm_enable_ = true;

    if((mm_output_type_ != MM_DATA_TYPE_FP16 && mm_output_type_ != MM_DATA_TYPE_BF16 && mm_enable_) || !mm_enable_) {
        verify_pc_out_scale_data_queue_.push(verify_pc_out_scale_data_);
    }

    if(pc_bias_en_) {
        verify_pc_bias_data_queue_.push(verify_pc_bias_data_);
    }

    verify_pc_c_data_queue_.push(verify_pc_c_data_);
}

bool LPUMM::mm_pc_verify_finish() {
    return mm_pc_verify_finish_;
}

void LPUMM::get_pc_verify_data(std::vector<std::vector<uint8_t>>& pc_verify_data) {
    
    pc_verify_data = verify_pc_result_;

    mm_pc_verify_finish_ = false;
}

void LPUMM::save_a_b_tile(const std::vector<std::vector<uint8_t>>& a_tile, const std::vector<std::vector<uint8_t>>& b_tile) {
    verify_a_tile_buffer_.push_back(a_tile);
    verify_b_tile_buffer_.push_back(b_tile);
}

void LPUMM::save_a_scale_tile(std::vector<uint8_t>& a_scale_tile, uint32_t* data) {
    uint8_t* a_scale_ptr = (uint8_t*)data;
    for(uint32_t i = 0; i < 4; i++) {
        a_scale_tile.push_back(a_scale_ptr[i]);
    }
}

void LPUMM::save_w_scale_tile(std::vector<uint8_t>& w_scale_tile, uint16_t* data) {
    uint8_t* w_scale_ptr = (uint8_t*)data;
    for(uint32_t i = 0; i < 2; i++) {
        w_scale_tile.push_back(w_scale_ptr[i]);
    }
}

void LPUMM::save_w_zero_tile(std::vector<uint8_t>& w_zero_tile, uint8_t* data) {
    uint8_t* w_zero_ptr = (uint8_t*)data;
    for(uint32_t i = 0; i < 1; i++) {
        w_zero_tile.push_back(w_zero_ptr[i]);
    }
}

void LPUMM::save_bias_tile(std::vector<uint8_t>& bias_tile, uint16_t* data) {
    uint8_t* bias_ptr = (uint8_t*)data;
    for(uint32_t i = 0; i < 2; i++) {
        bias_tile.push_back(bias_ptr[i]);
    }
}

void LPUMM::save_quant_scale_tile(std::vector<uint8_t>& quant_scale_tile, uint16_t* data) {
    uint8_t* quant_scale_ptr = (uint8_t*)data;
    for(uint32_t i = 0; i < 2; i++) {
        quant_scale_tile.push_back(quant_scale_ptr[i]);
    }
}

void LPUMM::save_sparse_idx_tile(std::vector<uint8_t>& sparse_idx_tile, uint8_t* data) {
    uint8_t* sparse_idx_ptr = (uint8_t*)data;
    for(uint32_t i = 0; i < 1; i++) {
        sparse_idx_tile.push_back(sparse_idx_ptr[i]);
    }
}

void LPUMM::get_verify_a_buffer_read(std::vector<std::vector<std::vector<uint8_t>>>& a_buffer) {
    a_buffer = verify_a_tile_buffer_;
}

void LPUMM::get_verify_b_buffer_read(std::vector<std::vector<std::vector<uint8_t>>>& b_buffer) {
    b_buffer = verify_b_tile_buffer_;
}

void LPUMM::get_verify_c_buffer_read(std::vector<std::vector<std::vector<uint8_t>>>& c_buffer) {
    c_buffer = verify_c_tile_buffer_;
}

void LPUMM::get_verify_a_scale_read(std::vector<std::vector<uint8_t>>& act_scale_buffer) {
    act_scale_buffer = verify_read_act_scale_buffer_;
}

void LPUMM::get_verify_w_scale_read(std::vector<std::vector<uint8_t>>& w_scale_buffer) {
    w_scale_buffer = verify_read_w_scale_buffer_;
}

void LPUMM::get_verify_w_zero_read(std::vector<std::vector<uint8_t>>& w_zero_buffer) {
    w_zero_buffer = verify_read_w_zero_buffer_;
}

void LPUMM::get_verify_bias_read(std::vector<std::vector<uint8_t>>& bias_buffer) {
    bias_buffer = verify_read_bias_buffer_;
}

void LPUMM::get_verify_quant_scale_read(std::vector<std::vector<uint8_t>>& quant_scale_buffer) {
    quant_scale_buffer = verify_read_quant_scale_buffer_;
}

void LPUMM::get_verify_sparse_idx_read(std::vector<std::vector<uint8_t>>& sparse_idx_buffer) {
    sparse_idx_buffer = verify_read_sparse_idx_buffer_;
}

void LPUMM::get_verify_mm_info(uint32_t& bz, uint32_t & m, uint32_t & n, uint32_t & out_size, uint32_t & start_addr, uint32_t& stride, uint32_t & out_max_addr, uint32_t & max_enable, uint32_t & out_enable) {

    m = mm_m_;
    n = mm_n_;
    if(mm_output_type_ == MM_DATA_TYPE_FP16 || mm_output_type_ == MM_DATA_TYPE_INT16 || mm_output_type_ == MM_DATA_TYPE_BF16) {
        out_size = 2;
    } else {
        out_size = 1;
    }

    bz = mm_batch_;
    start_addr = mm_out_addr_;
    stride = mm_dst_stride_;
    out_max_addr = mm_out_max_addr_;
    max_enable = mm_max_en_;
    out_enable = mm_output_en_;
}

void LPUMM::get_verify_conv_info(uint32_t & h, uint32_t & w, uint32_t & oc, uint32_t & out_size, uint32_t & start_addr, uint32_t& stride) {

    h = conv_ofmp_h_;
    w = conv_ofmp_w_;
    oc = conv_oc_;

    if(conv_output_type_ == MM_DATA_TYPE_FP16 || conv_output_type_ == MM_DATA_TYPE_INT16 || conv_output_type_ == MM_DATA_TYPE_BF16) {
        out_size = 2;
    } else {
        out_size = 1;
    }

    start_addr = conv_out_addr_;
    stride = conv_dst_stride_;
}