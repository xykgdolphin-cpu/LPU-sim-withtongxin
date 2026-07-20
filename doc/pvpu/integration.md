# PVPU 接入 lpu_sim 仿真框架

> 与现有 `MM / LD / ST` 三类单元在 `lpu_sim` 中的接入方式平行；本文档聚焦 PVPU 路径的指令格式、仿真硬件资源、stage / group 结构与时序契约。
> Latency 数值来自 [`doc/pvpu/latency.md`](latency.md)；地址生成的源逻辑见 [`translators/pvpu.py`](../../translators/pvpu.py)（内联自 `sram_addr_calculator_pvpuv4.py`）。

## 总体数据通路

```
SRAM (UnifiedMem)
  │  pvpu_in_write × {1 | 2 | 4} lanes  (see "每行 size 决定 lane 数" below)
  ▼
PVPU input FIFO  (DramSramFifo, chans_per_line=4)
  │  pvpu_compute  (consume 1 line, occupy pvpu_unit 1 cycle, II=1)
  │  ── pipeline_latency cycles ──►
  ▼
PVPU output FIFO (DramSramFifo, chans_per_line=2)        [optional per stage]
  │  pvpu_out_read × {1 | 2} lanes
  ▼
SRAM (UnifiedMem)
```

每个 PVPU 端口物理上有 **2 个 sub-port**（对应 SRAM 偶/奇 bank），合计 512b 带宽 = 2 × 256b。一次访问占用 1 个还是 2 个 sub-port 取决于该次的数据宽度（详见后文「每行 size 决定 lane 数」），最终落到 `pvpu_in_write` / `pvpu_out_read` 的 `lane_id` 字段（0..3 输入，0..1 输出）。

读端口可激活 0 / 1 / 2 个（PORT_A、PORT_B），写端口 0 / 1 个；同 stage 内所有行共用一份激活配置（`pvpu_config_fifo`）。

## 五类指令

所有指令以 `(LEVEL.PVPU, OPTYPE.xxx, ...)` 元组形式存放，`OPTYPE` 值复用 1-5（与 LD/ST/MM 同值但通过 LEVEL 区分，沿用框架现行约定）。

| OPTYPE 名 | value | 字段（按位置） | 含义 |
|---|---|---|---|
| `pvpu_config_fifo` | 1 | `(in_writes_required: dict[int, int], in_lane_mask: tuple[bool]×4, out_writes_required: dict[int, int] \| None, out_active: bool)` | 重新 config 两个 FIFO（drain 前 stage）；记录本 stage 的激活 lane mask（**反映实际触达的 sub-port**，FP16 1-lane 模式下 lane 1/3 是 False）与 `out_active` |
| `pvpu_in_write` | 2 | `(sram_addr: (bank, sub, row), line_idx, lane_id ∈ [0,4), cycle)` | SRAM → input FIFO 一次 256b 写入；admit lane；SRAM sub-bank 占用 `cycle` 拍 |
| `pvpu_compute` | 3 | `(in_line_idx \| None, out_line_idx \| None, has_input: bool, has_output: bool, latency, active_in_lanes: tuple[int], active_out_lanes: tuple[int], cycle=1)` | 计算单元执行 1 拍 (II=1)；若 has_input 则 `input_fifo.write(in_line)`；若 has_output 则在 `sync + latency` 时按 `active_out_lanes` admit output FIFO（1 个或 2 个 lane） |
| `pvpu_out_read` | 4 | `(sram_addr, line_idx, lane_id ∈ [0,2), cycle)` | output FIFO → SRAM 一次 256b 读出；SRAM sub-bank 占用 `cycle` 拍 |
| `pvpu_delay_acc` | 5 | `(mode ∈ {'noop', 'compute', 'output'})` | 阶段间延迟累加：把上一 stage 的"compute output 出现时间"或"out_read 完成时间"提升为本 stage input FIFO 的统一 admit floor |

### Lane 编码（必须与 `HW_system.check_inst` 内的 lane 派发同步）

| lane_id | 端口 | sub-port | 用于 UnifiedMem level0 source |
|---|---|---|---|
| 0 | PORT_A | even | 4 (pvpu rd 1) |
| 1 | PORT_A | odd  | 4 (pvpu rd 1) |
| 2 | PORT_B | even | 5 (pvpu rd 2) |
| 3 | PORT_B | odd  | 5 (pvpu rd 2) |

输出端 `pvpu_out_read` 的 lane_id ∈ {0, 1}，都走 level0 source 6（pvpu wr 1）。

> **lane_id 不直接绑定 SRAM bank 奇偶**。1-lane 模式恒走偶 sub-port（lane 0 / 2 / 0），SRAM 端的目标 bank 由 inst 内的 `sram_addr` + bank-enable 信号决定；2-lane 模式才同时占用偶+奇 sub-port。

## 每行 size 决定 lane 数

每个 PVPU 端口物理上有 2 个 sub-port，**一次端口事务用 1 个还是 2 个 sub-port 取决于该次数据量**——直接对齐 cmodel `read_unimem(addr, data_size)` 的语义。`PVPUStage.rows` 里每行包含 `A_size / B_size / W_size`（来自 `_split_request_addrs` 返回的 `(addr, size)` 元组）：

| 该行字节数 (`*_size`) | sub-port 使用 | 输入 lane 路由 | 输出 lane 路由 |
|---|---|---|---|
| ≤ 32B (= 1 sub-bank) | **1 个 sub-port，恒用偶 sub-port** | A → lane 0；B → lane 2 | → lane 0 |
| > 32B (≤ 256B，单 256B 行内) | 2 个 sub-port（偶 + 奇相邻 sub-bank） | A → lanes 0 + 1；B → lanes 2 + 3 | → lanes 0 + 1 |

典型 dtype 分布：

- **FP16 / BF16 input** (`cfg.tile_k=32`)：每行 A/B = 32B → 1-lane（偶 sub-port）。compute 元素吞吐 = 16/cycle = 32B/cycle。
- **FP32 input** (`cfg.tile_k=64`)：每行 A/B = 64B → 2-lane（偶 + 奇 sub-port）。compute 元素吞吐 = 16/cycle = 64B/cycle。
- **输出 W**：`write_size = (tile_k / in_dtype_size) * out_dtype_size`。例：
  - FP16 in → INT8 out：16B/行 → 1 output lane
  - FP16 in → FP32 tmp：64B/行 → 2 output lanes
  - FP32 in → FP32 out：64B/行 → 2 output lanes
  - dynamic_quant_scale 等纯尾写：2B 或 4B/batch → 1 output lane
- **跨 256B 边界**：`_split_request_addrs` 把一条 ≤256B 请求拆成两条 ≤32B + 余量，每条仍按各自 size 判定 lane 数。

**为什么 1-lane mode 恒走偶 sub-port**：让连续 32B 访问物理上**真正串行**（同 sub-port 串行 = 同 `pvpu_in_ports[0]` countdown 排队）。若改为按 `bank & 1` 分流到 lane 0 / lane 1，会被误以为成两个独立 sub-port 上的并发。bank 选择交给 SRAM 侧的 bank-enable 信号，与 lane 路由解耦。

代码落地：
- [`PVPUPortCalculator._split_request_addrs`](../../translators/pvpu.py)：返回 `[(chunk_addr, chunk_size), ...]`，cross 256B 边界拆 2 个 chunk
- `_zip_port_addrs`：把 `(addr, size)` 摊入行 dict 的 `A / A_size / B / B_size / W / W_size`
- `_emit_pvpu_in_writes_for_row` / `_emit_pvpu_out_reads_for_row`：按 `*_size` 选 1-lane 或 2-lane 路径，返回**实际触达的 lane 列表**，供 compute 用作 `active_in_lanes` / `active_out_lanes`
- `in_lane_mask` 在 `_build_stage_groups` 中**按实际触达的 sub-port 集合**生成，未被使用的 lane 在 mask 里是 False，FIFO 不为闲置 lane 预留 chans

## HW_system 新增资源

[`sim/hw_system.py`](../../sim/hw_system.py)：

```python
self.pvpu_input_fifo           # DramSramFifo(pvpu_in_fifo_lines, 4)
self.pvpu_output_fifo          # DramSramFifo(pvpu_out_fifo_lines, 2)
self.pvpu_unit                 # compute-unit countdown (int)
self.pvpu_in_ports[4]          # 物理 sub-port countdown (A-even, A-odd, B-even, B-odd)
self.pvpu_out_ports[2]         # 物理 sub-port countdown (out-even, out-odd)
self.pvpu_in_floor             # next stage's input FIFO admit floor (int)
self.pvpu_in_lane_mask         # tuple[bool, bool, bool, bool]
self.pvpu_out_active           # bool
self.pvpu_last_compute_appear  # max(sync + latency) across current stage's compute
self.pvpu_last_out_read_finish # max(finish) across current stage's out_read
```

> **物理 sub-port 模型**：PVPU 每个端口（input A / input B / output）物理上有 2 个 sub-port，分别对应 SRAM 的偶/奇 bank。同一 sub-port 每拍最多发起一次读/写，占用时长 = `cycle` 拍（指令字段，典型 1）。**PVPU 与 DRAM 无关，端口时序不使用 `dmc_burst_apox`**（那是 LD/ST DMC 总线 + DRAM DQ 时序参数）。这避免了同一 lane 上多个 in_write / out_read 在同拍发射的过度并行问题。

`get_latency()` 末尾追加 `self.pvpu_unit` / `max(pvpu_in_ports)` / `max(pvpu_out_ports)`；两个 FIFO 间接通过 `unified_memory.get_latency()` 计入。

## 每条 PVPU 指令的 check_inst / check_win / issue_inst 契约

### `pvpu_config_fifo`
- check: return 0；check_win: True
- issue: `pvpu_input_fifo.config(in_wr)` 断言前 stage 已 drain；若 `out_wr is not None` 再 `pvpu_output_fifo.config(out_wr)`；更新 `pvpu_in_lane_mask` / `pvpu_out_active`

### `pvpu_delay_acc`
- check: return 0；check_win: True
- issue: `pvpu_in_floor = {'noop': 0, 'compute': last_compute_appear, 'output': last_out_read_finish}[mode]`；同时把 `last_compute_appear` / `last_out_read_finish` 重置为 0（为下一 stage 累加做准备）

### `pvpu_in_write` (SRAM → input FIFO)
- check:
  - `slot = max(input_fifo.can_admit(line), pvpu_in_floor)`；slot = inf 则 stall
  - `request_time = max(slot, pvpu_in_ports[lane_id])` —— 物理 sub-port 占用累积
  - `sync = unified_memory.check_state(..., request_time, level0=4|5)`
- check_win: `unified_memory.check_win(..., level0=4|5)`
- issue: `finish = sync + cycle`；`unified_memory.set_state(..., finish, ..., sync)`；`input_fifo.admit(line, lane_id, finish)`；`pvpu_in_ports[lane_id] = finish`

### `pvpu_compute`
- check:
  - 若 `has_input`：`in_ready = input_fifo.earliest_start_time(in_line, active_in_lanes)`；None 则 stall。否则 `in_ready = pvpu_in_floor`（"tail-write" 模式，用于 dynamic_quant_scale / topk_eob 等纯写出 stage）
  - `sync = max(in_ready, pvpu_unit)`
  - **若 `has_output`**：`slot_time = output_fifo.can_admit(out_line)`；slot=inf 则 stall；否则 `sync = max(sync, slot_time - latency)` —— 因为 admit 发生在 `sync + latency`，必须 `≥ slot_time`
- check_win: True
- issue:
  - `compute_finish = sync + 1` (II = 1)
  - `output_appear = sync + latency`
  - 若 `has_input`：`input_fifo.write(in_line, compute_finish)`
  - 若 `has_output`：按 `active_out_lanes` 逐个 admit：`for lane in active_out_lanes: output_fifo.admit(out_line, lane, output_appear)` —— 1-lane 输出（INT8 / scale 等）只 admit 1 个 lane；2-lane 输出（FP32 tmp / FP32 同族）admit 2 个 lane
  - `pvpu_unit = compute_finish`
  - 累计 `last_compute_appear = max(..., output_appear)`

`can_admit` 是幂等的：首次调用 reserve 一个 slot 缓存在 `_reserved`，第二次返回同样的值，issue 阶段第一次 `admit` 消费 reservation，第二次 `admit`（另一个 lane）走 `self._lines[line]` 路径，共享同一个 slot。

### `pvpu_out_read` (output FIFO → SRAM)
- check:
  - `fifo_ready = output_fifo.earliest_start_time(line, [lane_id])`；None 则 stall
  - `request_time = max(fifo_ready, pvpu_out_ports[lane_id])` —— 物理 sub-port 占用累积
  - `sync = unified_memory.check_state(..., request_time, level0=6)`
- check_win: `unified_memory.check_win(..., level0=6)`
- issue: `finish = sync + cycle`；`unified_memory.set_state(..., finish, ..., sync)`；`output_fifo.write(line, finish)`；`pvpu_out_ports[lane_id] = finish`；累计 `last_out_read_finish = max(..., finish)`

## Stage 划分

每个 PVPU RunInst 翻译为多个 `PVPUStage`，由 [`PVPUPortCalculator.build_stages`](../../translators/pvpu.py) 生成。Stage 数量取决于 opcode：

| Op | Stages | Latency tags（按顺序） |
|---|---|---|
| ADD / SUB / MULT | 1 | add / sub / mult |
| SILU | 1 | silu |
| CONVERT | 1 | convert0 \| convert1 |
| GELU | 2 | gelu0 → gelu1 |
| RMSNORM | 2 | rmsnorm0 → rmsnorm1 |
| SAFE_SOFTMAX | 3 | softmax0 → softmax1 → softmax2 |
| `+ DYNAMIC quant`（非 attention / topk） | + 2 | + dynamic_quant_main → dynamic_quant_scale |
| ATTENTION_SOFTMAX | 2 (+1 if DYNAMIC) | prefetch → attention_softmax_main (→ attention_softmax_out_scale) |
| TOPK | 2 | topk_main → topk_eob |
| PROGRAM (+ batch_param_en / reduce_out) | 1-3 | (prefetch →) program_main (→ program_reduce_out) |

未列入 latency 表的 op（div / exp / sigmoid / leaky_relu / max / abs_max / acc / layernorm / attention_softmax / topk / program）地址 trace 仍正确，但 latency 标记为 None，translator 把它替换为 0 并 stderr 警告一次。

每个 stage 的 `(read_a, read_b, write_out)` 激活状态从 `PVPUStage.rows` 中行的 (A, B, W) 字段聚合而成（任一行非空即视为该端口激活）。

## 指令组结构

每个 stage 产生最多 8 个 group，按下表顺序追加。空 cmd_list 由 `_compact_groups` 在末尾删除并重映射 gid。

| group # | 内容 | 出现条件 |
|---|---|---|
| 0 | prelude: `pvpu_config_fifo` + `pvpu_delay_acc` | 总是（即使 stage 0 也发，delay_acc mode='noop'） |
| 1 | `pvpu_in_write × N` (port A, even bank) | stage 任一行 A ≠ None |
| 2 | `pvpu_in_write × N` (port A, odd bank) | 同上 |
| 3 | `pvpu_in_write × N` (port B, even bank) | stage 任一行 B ≠ None |
| 4 | `pvpu_in_write × N` (port B, odd bank) | 同上 |
| 5 | `pvpu_compute × N` | 总是（每个非空 row 1 条 compute） |
| 6 | `pvpu_out_read × N` (even bank) | stage 任一行 W ≠ None |
| 7 | `pvpu_out_read × N` (odd bank) | 同上 |

### 组间依赖

- prelude 的 `pre_group`：
  - stage 0 → `cross_lpu_pre_groups`（外部传入）
  - stage ≥ 1 → 前 stage 所有未被丢弃的 group gids
- 本 stage 的所有 input / compute / output 组 → `pre_group = [prelude_gid]`
- stage 内 input / compute / output 之间**无依赖**——时序仲裁由 FIFO 的 `earliest_start_time` 完成

### 阶段间的 `delay_acc` mode 选择

- stage 0 → `'noop'`（floor = 0）
- 否则若上一 stage 有输出（任一行 W ≠ None）→ `'output'`（floor = `last_out_read_finish`）
- 否则 → `'compute'`（floor = `last_compute_appear`，等于 `max(sync + latency)`）

## writes_required 计算

| FIFO | 每个 line 的消费次数 | 来源 |
|---|---|---|
| input FIFO  | 1（固定） | 每行被 1 条 compute 消费（compute 一次 `input_fifo.write`），与 lane 数无关 |
| output FIFO | **`len(active_out_lanes)`**（1 或 2） | 该行的 W_size 决定：≤32B → 1 个 out_read 消费；>32B → 2 个 out_read（even + odd）消费 |

`out_writes_required` 是按 line 索引的 dict（不再硬编码 2）。如果整 stage 没有任何输出，该 dict = None，`pvpu_config_fifo` 不会调 `output_fifo.config()`。

注意：input FIFO 的 line_idx 与 output FIFO 的 line_idx 是**独立**的计数器（per-stage 各从 0 起），因为某些行可能仅有 A/B（compute 但不输出）或仅有 W（tail-write 模式 compute 没输入）。

## "Tail-write" 模式：`has_input=False` 的 pvpu_compute

某些 stage 全部是纯 W 行（无 A/B），例如：

- `dynamic_quant_scale`：每 batch 一次 scale 写出
- `attention_softmax_out_scale`：每 batch 一次 scale 写出
- `topk_eob`：每 batch 写 value + index
- `program_reduce_out`：每 batch 1 个 fp32 reduce 结果

这些 stage 不实际读 input FIFO，但仍生成 `pvpu_compute` 指令以推动 output FIFO 的 admit。compute 的 `has_input=False`，其 sync_point 用 `pvpu_in_floor` 代替 `input_fifo.earliest_start_time(...)`，相当于把"前 stage 处理完毕"作为唯一前置条件。issue 时也跳过 `input_fifo.write`。

## 验证 / Smoke Test

- 单 RunInst 翻译 → 看 group 数与 STAGE_LATENCIES 总和对得上
- 小 batch 完整 sim → 不报错且 latency > 0
- Drain 不变式：sim 跑完后 `pvpu_input_fifo.occupancy() == 0` 且 `pvpu_output_fifo.occupancy() == 0`（同 LD/ST 的约束）
- **viz 每 PVPU role 行 max-overlap = 1**（输入 lane 0/1/2/3、输出 lane 0/1、compute 都不会在同 tick 出现两条 cmd；prelude 是纯 bookkeeping 不占资源，例外允许 overlap）

### 单 RunInst 延迟公式

```
total = Σ_stage (launch_latency_i + N_rows_i) + 2     # ±1 cycle 误差
                                            └─ 头 1 拍 in_write 入 FIFO + 尾 1 拍 out_read 落 SRAM
```

各 stage 之间**无流水**（前一 stage 全部数据流过 pipeline 后才让下一 stage 起跑），符合 cmodel 的 `set_*_rw_type` + `read_*_trigger.notify()` 串行语义。

实测（batch=2，FP16 input 除注明外）：

| case | 实测 | `Σ(lat+rows)+2` | 备注 |
|---|---|---|---|
| ADD k=32 (1 stage, 4 rows × 1 lane) | 31 | (23+4)+2 = 29 | +2 ≈ 端口 serial 的额外 1-2 拍 |
| SILU k=32 (1 stage) | 45 | (40+4)+2 = 46 | -1 |
| GELU k=64 (2 stages) | 110 | (22+8)+(71+8)+2 = 111 | -1 |
| RMSNORM k=64 (2 stages) | 131 | (45+8)+(64+8)+2 = 127 | +4 |
| SAFE_SOFTMAX+DYNAMIC k=32 (5 stages) | 223 | (23+4)+(56+4)+(56+8)+(59+8)+(0+2)+2 = 222 | +1 |
| CONVERT FP16→INT8 STATIC k=64 (convert1) | 68 | (59+8)+2 = 69 | -1 |
| CONVERT FP16→INT8 DYNAMIC k=64 (convert0+dyn) | — | (23+8)+(59+8)+(0+2)+2 = 102 | DYNAMIC 模式走 convert0 + dyn quant overhead |

### 真实负载

Qwen3PrefillQuant 真实日志前 30 条 RunInst（LD/MM/ST/PVPU 混合）经 `pipeline.run_sim_pipeline` 端到端跑通：约 370 sim groups → 117k cmds → 仿真 5.3 s → latency = 37 791。前 300 条 RunInst：989 k cmds，wall ≈ 48 s，latency = 256 412。

## SimConfig 字段

新增于 [`tools/share.py`](../../tools/share.py)：

| 字段 | 默认 | 用途 |
|---|---|---|
| `SimConfig.pvpu_in_fifo_lines`  | 16 | input FIFO 容量（line 数） |
| `SimConfig.pvpu_out_fifo_lines` | 16 | output FIFO 容量 |
| `SimConfig.pvpu_in_chans`       | 4  | input FIFO 最大 lane 数 |
| `SimConfig.pvpu_out_chans`      | 2  | output FIFO lane 数（固定） |

## 未实现 / 限制

- DWPL 子模式（cmodel 里 `pvpu_run_ = false` 那条分支：DWCONV / MAX_POOL / AVG_POOL / ELTWISE_*）未接入
- `PVPU_OP_LUT` 在 cmodel 中是 TODO，本 translator 同样未处理（不会出现在合法 log 里）
- latency 表中缺失的 op（div / exp / sigmoid / leaky_relu / max / abs_max / acc / layernorm / attention_softmax / topk / program）会按 latency=0 仿真，并 stderr 警告一次

## Viz 支持

[`visualize_log.py`](../../visualize_log.py) 已接入 PVPU：

- `LEVEL_NAMES[9] = "PVPU"` + `PVPU_OPTYPES = {1: pvpu_config_fifo, 2: pvpu_in_write, 3: pvpu_compute, 4: pvpu_out_read, 5: pvpu_delay_acc}`
- `SCHEMAS` 注册 5 类 PVPU 指令字段，`NESTED_EXPAND` 展开 `pvpu_in_write/out_read` 的 `sram_addr` 元组
- `derive_role()` PVPU 分支按硬件语义合并成 8 个固定 role（同 sort_key 跨 stage / 跨 RunInst 自动合并）：

  | role | sort_key | 触发条件 |
  |---|---|---|
  | PVPU prelude | (2,0,0) | 所有 `pvpu_config_fifo` + `pvpu_delay_acc`（控制路径无资源占用，允许同 tick 多 cmd） |
  | PVPU in A-even / A-odd | (2,1,0) / (2,1,1) | `pvpu_in_write` args[2]∈{0, 1} |
  | PVPU in B-even / B-odd | (2,1,2) / (2,1,3) | `pvpu_in_write` args[2]∈{2, 3} |
  | PVPU compute | (2,2,0) | `pvpu_compute` |
  | PVPU out even / odd | (2,3,0) / (2,3,1) | `pvpu_out_read` args[2]∈{0, 1} |

- 空的 lane role（如 FP16 1-lane 模式下 A-odd / B-odd 整条无 cmd）会被 viz 自动跳过——`derive_role` 是基于 cmd 内容产出 sort_key，没有该 sort_key 就不出现在 `roleLabels` 里
- `pvpu_config_fifo` 的 `in_writes_required` / `out_writes_required` dict 会被 `__summary__` 字段压缩（避免每条 config 在 viz 里展开几千个 key）
- cell 点击详情同时显示 `group` 编号（重合 / 非重合两种情况都显示，非重合时摆在 H3 header 里）
- 旧的"viz 暂未为 PVPU 加专门可视化"限制已消除
