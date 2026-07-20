# 硬件架构认知

> 数据通路：**DRAM (多组 MC) ─► DMC ─► FIFO ─► SRAM (UnifiedMem) ─► MM/PVPU 计算单元**
>
> 本文档聚焦 LD 路径（DRAM→SRAM）。MM/PVPU 的内部细节见 `translators/mm.py` 和 `sim/hw_system.py` 现有实现。

## DRAM 多层级结构

```
addr ──────────────────────────────────────────────────────────►
 byte | DMC | sub | MC interleave + within-MC col/row | mc_group
 [4:0]| [7:6]|[5]  | (随 interleave_len 变化)            | (顶部，按容量隔开)
```

- **mc_group (3 组)**：地址空间里最外层。每组容量 `0x46000000` = 4 DMC × 5 MC × 7K row × 256 col × 32B = 1,174,405,120 B。总 DRAM = 3 × 0x46000000 = 0xd2000000。
- **DMC (4 个 / 系统)**：每次 256B 操作刚好分到 4 个 DMC，每个 DMC 处理 64B。地址 bits[7:6] 决定 DMC id。每个 DMC：
  - 64B 宽 = 2 个 32B sub-chan 拼接而成（sub 即 bits[5]，等价于 `chan_id % 2`）
  - 拥有 **2 条总线**，分别服务两个 sub-chan 的 32B 读返回数据，与指令组绑定（`ld_read` 的 `chan_id` 字段决定占哪条）
- **MC (每 DMC 下 3 组 × 5 个 = 15 个 / DMC，全系统 60 个)**：
  - 每个 MC = 总线宽度 32B，可等效认为内含 1 个 bank
  - 同一 (DMC, mc_group) 内 5 个 MC 之间按 `interleave_len` 旋转：连续 `2^interleave_len` 个 32B 在 MC 0，下一段在 MC 1，…，MC 4 之后回到 MC 0（同 row 下一 col）
- **MC 内部 row/col**：col 低位（256 个 / row），row 高位（7168 个 / MC）

### 地址解码公式

参见 [`translators/dram_addr.py:decode_dram_addr`](../translators/dram_addr.py)：

```
byte_offset = addr & 0x1F                            # 32B 内偏移
A           = addr >> 5                              # 32B 索引
mc_group_id, A_group = divmod(A, chunks_per_group)   # 3 组里第几组
dmc_id      = (A_group >> 1) & 0x3                   # bits [7:6] of addr
J           = ((A_group >> 3) << 1) | (A_group & 1)  # 剥掉 DMC 位
intra_run   = J % (1 << interleave_len)
run_id      = J // (1 << interleave_len)
mc_id       = run_id % 5
cycle_id    = run_id // 5
within_mc   = cycle_id * (1 << interleave_len) + intra_run
col_id      = within_mc % 256
row_id      = within_mc // 256
```

反编码 `encode_dram_addr` 用于自检 / 测试地址生成。

## SRAM（UnifiedMem）层级

参考 [`__old_mm_port/parse_addr.py:10-15`](../__old_mm_port/parse_addr.py#L10-L15) 的位字段：

| 字段 | 位区间 | 取值 |
|---|---|---|
| word (32B 内 byte) | [4:0] | 0..31 |
| bank | [7:5] | 0..7（8 个） |
| row | [17:8] | 0..1023（10 bits） |
| subbank | [19:18] | 0..3（2 bits） |

总容量 = 8 banks × 4 subbanks × 1024 rows × 32B = 1 MiB。

仿真侧用 [`sim/unifiedmem.py:UnifiedMemory`](../sim/unifiedmem.py) 跟踪：bank/subbank 粒度的 `subBank` 资源，每个 subBank 维护：
- `countdown` ：bank 何时空闲
- 双层 round-robin 状态：见 [simulation.md](simulation.md#round-robin)

## DRAM ↔ SRAM 之间的 FIFO

- 中间是一个**256B 行**为单位的 FIFO（容量可配，默认 16 行）
- 每行内部按 8 个 32B chan 编号；DRAM 读侧逐 32B 入队（带 `complete_time`），SRAM 写侧按 `chans_needed` 等所有依赖 chan 到齐后出队
- 模型实现：[`sim/fifo.py:DramSramFifo`](../sim/fifo.py)。生命周期 `config(writes_required)` → `admit(line_idx, chan_id, t)` × N → `earliest_start_time(line_idx, chans_needed)` + `write(line_idx, t)` × M
- 不做跨 LD 复用：`config()` 默认前一条 LD 已完全排空（写计数全部归零），否则报错

## 与 SimConfig 的对应（LD 视角）

LD 路径上的"虚拟硬件维度"和现有 `SimConfig` 的对应：

| 虚拟概念 | 数量 | 在 SimConfig 里的位置 |
|---|---|---|
| MC（每个含 1 bank） | 60 | `ch = 60`，`ra = de = bank = 1` |
| DMC | 4 / 系统 | 单独建模 `dmc_buses[dmc, sub]`（✓ 已加） |
| FIFO | 1 / 系统 | `HW_system.ld_fifo`（✓ 已加） |

因此 (mc_group, dmc, mc) → (ch, ra=0, de=0, bank=0) 是一个 1 维线性 hash：
```
ch = mc_group * (dmc_count * mcs_per_group) + dmc * mcs_per_group + mc
```

例如 dmc_count=4、mcs_per_group=5 时：
- (0,0,0) → ch 0
- (0,3,4) → ch 19
- (2,3,4) → ch 59

DMC 总线在 HW_system 里作为独立资源 `dmc_buses[4][2]` 维护，**不**走 channel 的 DQ / device bus。

## 当前实现 vs Planned

| 项 | 状态 |
|---|---|
| `decode_dram_addr` / `encode_dram_addr` | ✓ [`translators/dram_addr.py`](../translators/dram_addr.py) |
| `DramSramFifo` 时间感知模型 + in-order admission | ✓ [`sim/fifo.py`](../sim/fifo.py) |
| 地址映射 `map_chunk` / `map_ld` | ✓ [`translators/ld_model.py`](../translators/ld_model.py) |
| LD translator `translate()` | ✓ [`translators/ld.py`](../translators/ld.py) |
| `HW_system.ld_fifo` + `dmc_buses` + LD check_inst/check_win/issue_inst | ✓ [`sim/hw_system.py`](../sim/hw_system.py) |
| `pipeline._TRANSLATOR_MODULES` 加 `'LD'` | ✓ [`pipeline.py`](../pipeline.py) |
| `SimConfig.dmc_burst_apox` + `ld_*` 拓扑常量 | ✓ [`tools/share.py`](../tools/share.py) + [`config/lpuv2.yaml`](../config/lpuv2.yaml) |
