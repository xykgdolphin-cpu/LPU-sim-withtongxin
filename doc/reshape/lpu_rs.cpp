#include "glog/logging.h"
#include "lpu_inst_def.h"
#include "lpu_time.h"
#include "lpu_inst_utils.h"
#include "lpu_rs.h"

LPURS::LPURS(sc_module_name name) : LPUBaseModule(name) {
    SC_THREAD(inst_recv);
    sensitive << clk_.pos();

    SC_THREAD(write_unimem);
    sensitive << run_start_trigger_;
}

void LPURS::check_inst() {
    if (src_addr_ % UNIMEM_ADDR_ALIGN != 0) {
        LOG(FATAL) << "src_addr_ is not aligned";
    }

    if (dest_addr_ % UNIMEM_ADDR_ALIGN != 0) {
        LOG(FATAL) << "dest_addr_ is not aligned";
    }
}

void LPURS::config_before_run() {
    if (data_type_ == RS_DATA_TYPE_BIT8) {
        tile_k_ = RS_TILE_K_8BIT;
        tile_m_ = RS_TILE_M_8BIT;
    } else if (data_type_ == RS_DATA_TYPE_BIT16) {
        tile_k_ = RS_TILE_K_16BIT;
        tile_m_ = RS_TILE_M_16BIT;
    } else {
        LOG(FATAL) << "invalid data_type: " << data_type_;
    }
}

void LPURS::inst_process(const RecvInst& inst) {
    LPU::check_inst_type(inst, INST_TYPE_RS);

    if(LPU::is_run_inst(inst)) {
        LOG(INFO) << "rs_inst_process: run_inst: " << inst.req_id << ", time: " << sc_time_stamp();
        src_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32);
        dest_addr_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32);
        bypass_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 8) & GET_BIT_MASK(1);

        LOG(INFO) << "rs_inst_process: src_addr: " << src_addr_ << ", dest_addr: " << dest_addr_ << ", bypass: " << bypass_ << ", time: " << sc_time_stamp();

        // check_inst();
        config_before_run();
        inst_run(inst);
        return;
    }

    uint32_t inst_sub_type = LPU::get_inst_sub_type(inst);
    LOG(INFO) << "rs_inst_process: inst_sub_type: " << inst_sub_type << ", time: " << sc_time_stamp();
    
    switch (inst_sub_type) {
        case CONFIG_RS_SHAPE:
            k_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 0, 32) + 1;
            m_ = GET_VAL_FROM_BIT(inst.req_data.rs1, 32, 32) + 1;
            data_type_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 0, 32);
            reserve_ = GET_VAL_FROM_BIT(inst.req_data.rs2, 32, 32);

            LOG(INFO) << "rs_inst_process: CONFIG_RS_SHAPE: k: " << (uint32_t)k_ << ", m: " << (uint32_t)m_ << ", " 
                      << "data_type: " << (uint32_t)data_type_ <<  ", time: " << sc_time_stamp();
            break;
        default:
            LOG(FATAL) << "Unsupported rs instruction sub type: " << inst_sub_type;
    }
}

void LPURS::run_start() {
    while (true) {  
        wait(run_start_trigger_);
        LOG(INFO) << "rs_run_start: " << sc_time_stamp();

        if(!bypass_) {

            for (uint32_t bm = 0; bm < m_; bm += tile_m_) {

                uint32_t k_size = LPU::get_rs_data_size(k_, data_type_);
                for (uint32_t bk = 0; bk < k_size; bk += tile_k_) {
                    
                    uint32_t tile_m = std::min(tile_m_, m_ - bm);
                    uint32_t tile_k = std::min(tile_k_, k_size - bk);

                    StRSTileData tile_data;
                    tile_data.data.resize(tile_m, std::vector<uint8_t>(tile_k, 0));

                    for (uint32_t i = 0; i < tile_m; i++) {

                        uint64_t uni_mem_addr = src_addr_ + (bm + i) * k_size + bk;

                        /*
                        *  当uni_mem_addr不是32byte对齐时，需要读取两次
                        *  1. 读取32byte对齐的地址
                        *  2. 读取剩余的地址
                        */
                        uint64_t align_addr = LPU::align_up(uni_mem_addr, RS_ADDR_ALIGN);
                        uint64_t read_size = std::min(align_addr - uni_mem_addr, uint64_t(tile_k));

                        StReqReadUnimem req_read_unimem;
                        req_read_unimem.unimem_data.push_back(StUnimemData());
                        req_read_unimem.unimem_data[0].addr = uni_mem_addr;
                        req_read_unimem.unimem_data[0].data_size = read_size;
                        req_read_unimem.module_type = UNIMEM_REQ_TYPE_RS;
                        req_read_to_unimem_->write(req_read_unimem);
                        LOG(WARNING) << "[RS READ] addr=" << uni_mem_addr;
                        
                        StRepReadUnimem data_read_from_unimem;
                        data_read_from_unimem_->read(data_read_from_unimem);

                        memcpy(tile_data.data[i].data(), data_read_from_unimem.unimem_data[0].data.data(), read_size);

                        if (read_size < tile_k) {
                            uint64_t read_size_2 = tile_k - read_size;

                            StReqReadUnimem req_read_unimem;
                            req_read_unimem.unimem_data.push_back(StUnimemData());
                            req_read_unimem.module_type = UNIMEM_REQ_TYPE_RS;
                            req_read_unimem.unimem_data[0].addr = uni_mem_addr + read_size;
                            req_read_unimem.unimem_data[0].data_size = read_size_2;
                            req_read_to_unimem_->write(req_read_unimem);

                            StRepReadUnimem data_read_from_unimem;
                            data_read_from_unimem_->read(data_read_from_unimem);

                            memcpy(tile_data.data[i].data() + read_size, data_read_from_unimem.unimem_data[0].data.data(), read_size_2);
                        }
                    }

                    tile_data_fifo_.write(tile_data);
                }
            } 
        }else {
            LOG(INFO) << "rs_run_start: bypass: " << bypass_ << ", time: " << sc_time_stamp();
        }
    }
}

void LPURS::write_unimem() {
    while (true) {
        wait(run_start_trigger_);
        LOG(INFO) << "rs_write_unimem: " << sc_time_stamp();

        if (bypass_) {
            run_end_trigger_.notify();
            continue;
        }

        for (uint32_t bm = 0; bm < m_; bm += tile_m_) {

            uint32_t k_size = LPU::get_rs_data_size(k_, data_type_);
            for (uint32_t bk = 0; bk < k_size; bk += tile_k_) {

                StRSTileData tile_data;
                tile_data_fifo_.read(tile_data);

                // transpose tile_data
                std::vector<std::vector<uint8_t>> transposed_data = LPU::rs_transpose(tile_data.data, data_type_);

                for (uint32_t i = 0; i < transposed_data.size(); i++) {

                    uint64_t offset = (bk + i) * m_ + bm;
                    if(data_type_ == RS_DATA_TYPE_BIT16) {
                        offset = (bk/2 + i) * (m_ * 2) + bm*2;
                    }
                    
                    uint64_t uni_mem_addr = dest_addr_ + offset;

                    /*
                     * 当uni_mem_addr不是32byte对齐时，需要写入两次
                     * 1. 写入32byte对齐的地址
                     * 2. 写入剩余的地址
                     */
                    uint64_t align_addr = LPU::align_up(uni_mem_addr, RS_ADDR_ALIGN);
                    uint64_t write_size = std::min(align_addr - uni_mem_addr, uint64_t(transposed_data[i].size()));

                    StReqWriteUnimem write_unimem_data;
                    write_unimem_data.unimem_data.push_back(StUnimemData());
                    write_unimem_data.module_type = UNIMEM_REQ_TYPE_RS;
                    write_unimem_data.unimem_data[0].addr = uni_mem_addr;
                    write_unimem_data.unimem_data[0].data = std::vector<uint8_t>(transposed_data[i].data(), transposed_data[i].data() + write_size);
                    data_write_to_unimem_->write(write_unimem_data);
                    LOG(WARNING) << "[RS WRITE] addr=" << uni_mem_addr ;
                    if (write_size < transposed_data[i].size()) {
                        uint64_t write_size_2 = transposed_data[i].size() - write_size;

                        StReqWriteUnimem write_unimem_data;
                        write_unimem_data.unimem_data.push_back(StUnimemData());
                        write_unimem_data.module_type = UNIMEM_REQ_TYPE_RS;
                        write_unimem_data.unimem_data[0].addr = uni_mem_addr + write_size;
                        write_unimem_data.unimem_data[0].data = std::vector<uint8_t>(transposed_data[i].data() + write_size, transposed_data[i].data() + transposed_data[i].size());
                        data_write_to_unimem_->write(write_unimem_data);
                    }
                }
            }
        }

        LOG(INFO) << "rs_write_unimem done, time: " << sc_time_stamp();
        run_end_trigger_.notify();
    }
}