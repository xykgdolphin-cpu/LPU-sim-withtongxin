# Reshape (RS) 接入 lpu_sim 仿真框架

> 与 MM / LD / ST / PVPU 平行；本文档聚焦 RS 路径的指令格式、仿真硬件资源、`ReshapeFIFO` 时序契约。
> cmodel 在 [`lpu_rs.cpp`](lpu_rs.cpp)；地址生成参考 [sram_addr_calculator1.py](../../../sram_addr_calculator1.py) 的 `RSPortCalculator`。

## 总体数据通路

```
SRAM (UnifiedMem)
  │ rs_read × 1 input lane (256b / cycle)
  ▼
ReshapeFIFO  (per-row 抽象：FIFO + 阵列合一)
  │  ── FIFO→阵列 1 拍 1 项流水（隐式建模）──►
  ▼
SRAM (UnifiedMem)
  ▲
  │ rs_write × 1 output lane (256b / cycle)
```

Reshape 单元只在 SRAM 内部搬运（无 DRAM 参与），因此其端口时序与 LD/ST 用的 `dmc_burst_apox` 无关；每条 RS 指令携带自己的 `cycle` 字段（典型值 1，匹配 256b/拍 的端口带宽）。

## 物理结构 → 抽象模型

物理（cmodel + 用户描述）：
- 32 路 FIFO（8-bit）/ 16 路 FIFO（16-bit 时奇数行 disable）；行 i 容量 = `2 + i` 字节
- FIFO 后是 32 行 × 32 项的转置阵列；行 i 阵列与 FIFO i 一一对应
- 内部搬运：FIFO i → 阵列行 i 以 **1 拍 1 个元素**的速率
- 输入：每次 SRAM 读 256b（= P 个元素），同时往所有活跃 FIFO 各写 1 项
- 输出：扫描阵列行 0→P-1；某行填满后整行写出至 SRAM；写出后该行清空，下一 tile 数据补入

**等效抽象**（用户提案，已实现于 [`sim/fifo.py::ReshapeFIFO`](../../sim/fifo.py)）：把每行 FIFO + 阵列行合并为一个抽象 FIFO，每行容量 = `P + (2 + i)` 元素（8-bit）或 `P + (1 + i)` 元素（16-bit）。隐藏 FIFO→阵列搬运细节，但通过两个修正保持时序正确性：

| 修正 | 物理对应 | 抽象表达 |
|------|----------|----------|
| A. 释放 D 槽位时 writable time = T, T+1, …, T+D-1 (D = 当次 drain 元素数) | FIFO→阵列 refill 速率 1/cycle | `read(row_id, ..., D)` 时往 `_row_slot[row_id]` deque 尾部追加 D 个递增时间戳 |
| B. `can_read(D) = max(第 D 个元素 ready, last_drain + last_drain_count)` | 阵列必须先 refill 满才能再次 drain | `_last_drain[row_id]` + `_last_drain_count[row_id]` 状态变量 |

D（drain_count）一般等于 `tile_m`（数据类型默认值），但边界 tile 可能更小（见下文）。抽象 FIFO 的 `deque[release_time]` 结构（前出后进）天然刻画 A；`_last_drain` / `_last_drain_count` 数组刻画 B。

## 三类指令

所有指令以 `(LEVEL.RS, OPTYPE.xxx, ...)` 元组形式存放。`OPTYPE` 值 1/2/3 与其它单元同 value 但通过 `LEVEL.RS` 区分（沿用框架现行约定）。

| OPTYPE 名 | value | 字段（按位置） | 含义 |
|---|---|---|---|
| `rs_config` | 1 | `(num_active_rows, drain_count_default, capacity_per_row)` | 重置 `rs_fifo`；assert 上次已 drain。`drain_count_default` 是该 RunRS 的最大 drain 单位（= 数据类型的 `tile_m`），实际 drain 数量由每条 `rs_write` 携带 |
| `rs_read` | 2 | `((bank, sub, row), cycle)` | 1 个 SRAM 读 → 触发 `rs_fifo.write_all`（写入每个活跃行 1 元素）；SRAM 占用 `cycle` 拍 |
| `rs_write` | 3 | `((bank, sub, row), row_id_in_fifo, drain_count, cycle)` | 1 个 SRAM 写 → 触发 `rs_fifo.read(row_id_in_fifo, ..., drain_count)`；SRAM 占用 `cycle` 拍 |

`row_id_in_fifo` 是 0..`num_active_rows-1` 范围内的 FIFO 行索引（= 当前 tile 内的 i）。

`drain_count` 是该 tile 实际弹出的元素数（= `tile_m_cur`，即 `min(tile_m, m - bm)`）。当 `m % tile_m != 0` 时边界 tile 的 drain_count 小于内部 tile，对应的 SRAM write 也是 sub-32B 写入（带不对齐地址，详见下节）。

## 关于地址对齐与 sub-32B 写入

cmodel `LPURS::check_inst()` 检查 **base** `src_addr_ / dest_addr_` 必须 32B 对齐（虽在源码里被注释掉，但反映设计意图）。**逐行**地址 `src_addr + (bm+i)*k_size + bk` / `dest_addr + (...)*m + bm*x` 是否 32B 对齐取决于 `k_size` 与 `m`：

| 数据类型 | 读对齐条件 | 写对齐条件 |
|---|---|---|
| BIT8  | k 必须 32 倍数 | m 必须 32 倍数 |
| BIT16 | k 必须 16 倍数 | m 必须 16 倍数 |

实测两类工作负载：
- `kernels/Reshape_case03_03_11_24_59`：k=128, m=64, BIT16 → 全部 32B 对齐
- `kernels/Qwen3PrefillQuant_case03_03_11_32_57`：k=128, **m=16**, BIT8 → 输入读对齐，但**输出写每行 16B、地址按 16B 步进**（如 0x80800, 0x80810, 0x80820, …），其中 `0x80810` 不是 32B 对齐

cmodel 在这种情况下直接发 16B 写请求（`write_size = min(align_distance, row_size) = min(16, 16) = 16`，无 cross-boundary 拆分）。`parse_mm_addr` 丢弃地址低 5 位（32B 对齐解码），两个 16B 写到同一 32B 内的高/低半区会被 decode 为同一 `(bank, sub, row)`，由 UnifiedMem level0 RR 自然串行。

**translator 因此不再断言 32B 对齐**：每个 `rs_write` 都是 1 个 bank-粒度 SRAM 事务（`cycle=1`），sub-32B 写入靠 UnifiedMem 序列化建模。这与 cmodel 一致——若实际硬件能用 byte-enable 一拍写完两个半区，目前建模偏保守（多 1 拍/对）。

## HW_system 新增资源

[`sim/hw_system.py`](../../sim/hw_system.py) 持有：

```python
self.rs_fifo                = ReshapeFIFO()      # persistent，跨 RunRS 复用
self.rs_in_port_countdown   = 0                  # 1 个输入端口 (256b/cycle)
self.rs_out_port_countdown  = 0                  # 1 个输出端口
```

`get_latency()` 末尾加 `rs_in_port_countdown` / `rs_out_port_countdown`；`rs_fifo` 本身通过 `UnifiedMem` 占用间接计入。

### Level0 source 扩展

`UnifiedMem` level0 RR 从 7 源 扩展到 **9 源**：

```
[0] mm rd   [1] mm wr   [2] ld   [3] st
[4] pvpu rd 1   [5] pvpu rd 2   [6] pvpu wr 1
[7] rs rd       [8] rs wr
```

RS 无 level1 子源（`level1_source = 0`）。bitmap 是 Python int 任意位宽，结构上无需改动。

## `ReshapeFIFO` 时序契约

```python
fifo = ReshapeFIFO()
fifo.config(num_active_rows, drain_count_default, capacity_per_row)   # 必须上次已 drain
slot = fifo.can_write_all()              # 下次写入到所有行的可 issue 时间；inf 表示某行满
fifo.write_all(complete_time)            # 提交一次写入：每行 pop 1 槽，append 1 数据
fifo.can_read(row_id, drain_count=None)  # row_id 的下次 drain 可 issue 时间；
                                          # drain_count 为 None 时用 config 的默认值
fifo.read(row_id, complete_time, drain_count=None)
                                          # 提交 drain：pop drain_count 个数据，
                                          # append [t, t+1, …, t+drain_count-1] 到槽 deque
                                          # 更新 last_drain[row_id] = complete_time
                                          # 更新 last_drain_count[row_id] = drain_count
fifo.occupancy() -> int                  # 所有行 data 队列总元素数
```

**幂等性**：`can_write_all` 第一次调用会缓存"可发射时间"到 `_write_reserved`，重复调用返回相同值；`write_all` 消费缓存。这与 `DramSramFifo.can_admit` / `admit` 的语义对偶，便于 sim 主循环对同一 cmd 多次 check_inst 而不污染状态。

**可变 drain_count**：`can_read` / `read` 的 `drain_count` 形参允许 caller 在边界 tile（`tile_m_cur < tile_m`，常见于 `m % tile_m != 0` 或 `m < tile_m`）传入实际弹出数。Correction A 的 staggered 槽数随之变化（释放 drain_count 个）；Correction B 的 gate 用 `last_drain_count`（上次 drain 的实际 count），物理含义是"上一次清空的 `last_drain_count` 个阵列槽需要 `last_drain_count` 拍按 1/cycle refill 完成"。

## 每条 RS 指令的 check_inst / check_win / issue_inst 契约

### `rs_config`

- check: return 0；check_win: True
- issue: `rs_fifo.config(num_active_rows, drain_count, capacity_per_row)`（断言上次已 drain）

### `rs_read`（SRAM → ReshapeFIFO）

- check:
  - `fifo_slot = rs_fifo.can_write_all()`；`inf` 则 stall
  - `request_time = max(fifo_slot, rs_in_port_countdown)`（端口串行）
  - `sync = unified_memory.check_state(bank, sub, row, request_time, 7, 0)`
- check_win: `unified_memory.check_win(bank, sub, row, 7, 0)`
- issue:
  - `finish = sync + cycle`
  - `unified_memory.set_state(bank, sub, row, finish, 7, sync, 0)`
  - `rs_in_port_countdown = finish`
  - `rs_fifo.write_all(finish)`

### `rs_write`（ReshapeFIFO → SRAM）

- check:
  - `fifo_ready = rs_fifo.can_read(row_id_in_fifo, drain_count)`；`inf` 则 stall（数据未齐或 correction B 未满足）
  - `request_time = max(fifo_ready, rs_out_port_countdown)`
  - `sync = unified_memory.check_state(bank, sub, row, request_time, 8, 0)`
- check_win: `unified_memory.check_win(bank, sub, row, 8, 0)`
- issue:
  - `finish = sync + cycle`
  - `unified_memory.set_state(bank, sub, row, finish, 8, sync, 0)`
  - `rs_out_port_countdown = finish`
  - `rs_fifo.read(row_id_in_fifo, finish, drain_count)`

## 指令组结构

每个 RunRS 翻译为 3 个组（compact 之后空组剔除）：

| Group # | 内容 | pre_group |
|---|---|---|
| 0 (config) | `rs_config` | `cross_lpu_pre_groups`（外部传入） |
| 1 (input)  | `rs_read × N_input_rows` | `[config_gid]` |
| 2 (output) | `rs_write × N_output_rows` | `[config_gid]` |

**Group 1 与 Group 2 之间无显式依赖**——读写交错完全由 `ReshapeFIFO` 容量 + read/write ready 时序仲裁；恰好对应 cmodel 中 tile N+1 reads 与 tile N writes 通过 `tile_data_fifo_` 流水重叠的语义。

### 指令数计算

- `N_input_rows  = ceil(m / tile_m) * ceil(k_size / tile_k) * tile_m`（每个 tile 输入 `tile_m` 行）
- `N_output_rows = ceil(m / tile_m) * ceil(k_size / tile_k) * (tile_k / dtype_size)`（输出 `num_rows` 行）

例：`kernels/Reshape_case03_03_11_24_59` 单 RunRS（k=128, m=64, BIT16, k_size=256, tile_m=16, tile_k=32）：
- 4 M-tile × 8 K-tile = 32 个 (bm, bk) tile
- 每 tile：16 reads + 16 writes
- 总计：512 reads + 512 writes → 共 `1 + 512 + 512 = 1025` cmds / 3 groups（compact 不剔除任何组）

## FIFO 容量参数

| 数据类型 | P (= `num_active_rows` = `drain_count`) | `capacity_per_row[i]` |
|---|---|---|
| BIT8  | 32 | `P + 2 + i = 34 + i` 字节 / 元素 |
| BIT16 | 16 | `P + 1 + i = 17 + i` 16-bit 元素 |

物理推导：FIFO[2i] 在 16-bit 模式下容量 = `(2 + 2i)` bytes = `(1 + i)` 16-bit 元素；阵列贡献 P=16 行 16-bit 元素。

## RunInst → RSConfig 解析

[`translators/rs.py::rs_config_from_run_inst`](../../translators/rs.py)：
- `RunRS` 的 `run_params` 提供 `src_addr` / `dest_addr` /（可选）`bypass`
- `ConfigRSShape` config 提供 `K`、`M`（cmodel encode 为 actual-1，translator `+1` 解码）和 `data_type`
- `compute_tiles()` 根据 `data_type` 设置 `tile_m` / `tile_k`

## Viz 接入

[`visualize_log.py`](../../visualize_log.py) 已接入 RS：

- `LEVEL_NAMES[10] = "RS"`
- `RS_OPTYPES = {1: rs_config, 2: rs_read, 3: rs_write}`
- `OPTYPE_MAP[10] = RS_OPTYPES`
- SCHEMAS 注册 3 类 RS 指令字段；`NESTED_EXPAND` 展开 `rs_read / rs_write` 的 `sram_addr` 元组
- `derive_role()` RS 分支按硬件语义产生 3 个固定 role：

  | role | sort_key | 触发条件 |
  |---|---|---|
  | RS config | (4, 0, 0) | `rs_config` |
  | RS read   | (4, 1, 0) | `rs_read` |
  | RS write  | (4, 2, 0) | `rs_write` |

  sort_key 一族 `(4, ...)` 排在 PVPU `(2, ...)` 和 ST `(3, ...)` 之后。

## 验证

| 测试 | 结果 |
|---|---|
| `python sim/fifo.py`（含 `ReshapeFIFO` 4 个 self-test） | ok |
| `from translators.rs import translate` | ok |
| 单 RunRS translate（k=128, m=64, BIT16）→ 3 groups / 1025 cmds | ok |
| 完整 pipeline on `kernels/Reshape_case03_03_11_24_59`（32 LD + 32 RS + 32 ST，k=128 m=64 BIT16 全对齐） | latency = 62125 |
| 完整 pipeline on `kernels/Qwen3PrefillQuant_case03_03_11_32_57`（含 RS k=128 m=16 BIT8，输出 sub-32B 写入） | latency = 660585 |
| 全 FIFO drain 不变式（`sim.py` 末尾断言 `*.occupancy() == 0`） | ok |

## SimConfig 字段

RS 无需新增 SimConfig 字段——所有时序参数（`cycle`、`P`、`capacity_per_row`）都在指令字段或常量中。

## 暂未支持 / 限制

- 跨 32B 边界的单次写入拆分：实测真实工作负载里 `row_size <= 32B` 永远不会跨界（cmodel `write_size = min(align_distance, row_size)` 在 m≤32 时返回 row_size），所以单条 `rs_write` 始终是一次 bank-粒度事务。若未来 m 大到使单行输出跨界，需在 translator 里发两条 inst（对偶于 LD 的 fragment 拆分）
- 单一 input port + 单一 output port 模型；如果 reshape 单元未来增加多 port 并发，需扩展端口数组
- ReshapeFIFO 假设 FIFO→阵列填充速率严格 1/cycle；若实际是其他速率，调整 `read()` 中 staggered 时间步长
- Sub-32B 写入按 1 拍/次建模（同 cmodel）。若实际硬件能用 byte-enable 把同 32B 内的偶/奇半区合并成 1 拍，目前偏保守
