# 仿真框架认知

## 顶层 instruction-driven 循环

[`sim/sim.py:sim`](../sim/sim.py)：

```
build HW + inst_queue
for _ in range(total_cmd + 1):
    if issue_cmd is not None:        # 跳过第 0 轮
        queue.issue_inst(group)      # 把上一轮选中的 cmd 出队
        queue.clear_empty_group(group)
        HW.issue_inst(cmd, group)    # 真正给资源记 countdown

    issuable = queue.get_inst()      # 所有 pre_group 已满足的候选 (gid, cmd)
    lats = [(HW.check_inst(c,g), g, c) for g,c in issuable]
    lats.sort(key=lambda x: x[0])

    for lat, g, c in lats:           # 选 issue 时间最早的
        if c[0] in {DE,RA,CH,SYS} or HW.check_win(c, g):
            issue_cmd, issue_group, add_tick = c, g, lat
            break

global_tick = max(HW.get_latency(), np.max(resource_state))
```

要点：
- **`check_inst` 不带副作用 ≠ 完全没副作用**：它会把 `sync_point` 写进 `HW.last_cmd_info[gid]`，给 `issue_inst` 复用；UnifiedMem 的 `check_state` 还会更新 round-robin 的 `rr_time` / `request_bitmap`
- **同一 cmd 在 sort 中只调一次 `check_inst`**：因此循环里每条候选的状态写入都会发生，但 issue 时只会施加一条
- **`check_win` 只对涉及 UnifiedMem 仲裁的指令调用**：判别 round-robin 谁能获胜

## HW_system 结构

[`sim/hw_system.py:HW_system`](../sim/hw_system.py) 持有的资源：

| 资源 | 数据结构 | 用途 |
|---|---|---|
| `channels[ch]` | `Channel` × SimConfig.ch | DRAM 通道；嵌套 ranks→devices→banks |
| `channel_dqs[ch]` | `Resource` | 每个 channel 的 DQ 总线 |
| `unified_memory` | `UnifiedMemory(8, 4, 1024)` | SRAM 仿真 |
| `mm_unit` | int countdown | MM 计算单元忙到何时 |
| `mm_read_buffer / write_buffer` | `np.int64[ping_pong_level][channel]` | MM ping-pong 缓冲 |
| `mm_read_channel / write_channel` | `np.int64[channel]` | MM 读/写通道 |
| `ld_fifo` / `st_fifo` | `DramSramFifo` × 1 | DRAM↔SRAM 中转 FIFO（与 PVPU FIFO 独立） |
| `dmc_buses[dmc, sub]` / `st_dmc_buses[sub]` | `np.int64` | LD/ST 的 DMC 总线占用 |
| `ld_write_ports[bank]` / `st_read_ports[parity]` | `np.int64[8]` / `np.int64[2]` | **SRAM 物理读写端口 countdown**（见下方）|
| `pvpu_input_fifo` / `pvpu_output_fifo` | `DramSramFifo` × 2 | PVPU FIFO，详见 [pvpu/integration.md](pvpu/integration.md) |
| `pvpu_unit` / `pvpu_in_ports[4]` / `pvpu_out_ports[2]` | int / `np.int64` | PVPU 计算单元 + 物理 sub-port countdown |
| `last_cmd_info[gid]` | dict | `check_inst` 给 `issue_inst` 留 sync_point |

### SRAM 物理读写端口模型（LD / ST / PVPU 共享设计）

`UnifiedMem` 的 level0 RR 只在 sub-bank 粒度仲裁——两个写到同 bank 不同 sub-bank 的请求会被视为不同 subBank 对象，可同拍发射。但物理上 SRAM 一个 bank 只有一组读写端口，所以需要在 RR 之外加一层 **per-port countdown** 来强制串行。各单元的 lane / port 粒度：

| 单元 | 资源 | 索引 | 每拍最多发起 | 串行的 bucket（translator 侧） |
|---|---|---|---|---|
| LD write | `ld_write_ports[8]` | sram_bank 0..7 | 1 个 ld_write/bank | 8 个 sram_bank 桶 |
| ST read  | `st_read_ports[2]` | bank parity 0/1 | 1 个 st_read/parity | 2 个 parity 桶 |
| PVPU in  | `pvpu_in_ports[4]` | lane 0..3 (A-even, A-odd, B-even, B-odd) | 1 个 in_write/lane | 4 个 lane 桶 |
| PVPU out | `pvpu_out_ports[2]` | output lane 0/1 (even, odd) | 1 个 out_read/lane | 2 个 lane 桶 |

各 check_inst 在算 `sync_point` 时把 `request_time` 抬高到对应 port countdown：

```
request_time = max(fifo_ready / slot_time, ports[idx])
sync_point   = unified_memory.check_state(..., request_time, level0_source, ...)
```

issue_inst 把 `ports[idx]` 推到 finish time——LD/ST 取 `sync + dmc_burst_apox · count`（受 DRAM DQ 时序参数支配），PVPU/RS 取 `sync + cycle`（per-inst 字段，纯 SRAM 端口占用，与 DRAM 无关）。`get_latency()` 末尾把所有 port 数组的 max 计入全局延迟。

**LD 扩展（已实现）**：
- `self.ld_fifo = DramSramFifo(capacity_lines, chans_per_line)` 全局单例
- `self.dmc_buses = np.zeros((dmc_count, 2), dtype=np.int64)`：每个 DMC 两条总线（对应两个 sub-chan）
- `_mc_to_dram_bank(mc_group, dmc, mc) → (ch, ra, de, bank)` 映射函数

## 资源 countdown 模型

`Resource` / `IndependentResource`（[`tools/share.py`](../tools/share.py)）：
- `check_state()` 返回该资源可空闲使用的时间点（数值是绝对周期）
- `set_state(countdown, delay)` 把资源标记为忙到 `countdown`
- DRAM bank 用 `np_bankstate` numpy 数组共享存储，四个字段：`[act_ready, pre_ready, read_ready, write_ready]`

DRAM bank 的 `check_inst(target_row, write)` 返 `(first_cmd_delay, follwing_cmd_delay)`：
- `first_cmd_delay`：可下发 read/write CMD 的时间
- `follwing_cmd_delay`：之后每条 burst 的额外延迟（或换行开销）

host_read / MM 的 sync_point 都遵循：
```
sync_point = max(bank_first + bank_following + RL, bus_states...)
issue_time = sync_point - RL - bank_following
```

## UnifiedMem 双层 round-robin

[`sim/unifiedmem.py:subBank`](../sim/unifiedmem.py) 每个 (bank, sub_bank) 单元维护：

```
all_request_bitmap      level0 各源的请求位图（7 源）
all_rr_ptr              level0 上次 winner（轮转起点）
mm_read_request_bitmap  level1-mm（4 源）
mm_read_rr_ptr
ld_request_bitmap       level1-ld（4 源）
ld_rr_ptr
rr_time                 仲裁时间点（math.inf 表示无活动仲裁）
__winner_cache__        缓存计算结果
countdown               bank 何时空闲
```

**level0 sources** （根据注释）：
```
[0] mm rd   [1] mm wr   [2] ld   [3] st
[4] pvpu rd 1   [5] pvpu rd 2   [6] pvpu wr 1
```

**level1 sources**：仅 `mm_rd`（4 路）和 `ld`（4 路）需要细分；其它源 level1=0 即"单层 RR"。

### 三阶段调用

1. **`check_state(bank, subbank, row, request_time, level0_source, level1_source=0)`** ── step 1
   - `request_time < rr_time`：可能产生新仲裁。`rr_time > free_time` 则**重置** bitmap 为本请求；否则只**加入**竞争
   - `request_time == rr_time`：加入当前仲裁
   - `request_time > rr_time`：错过本轮（不处理）
   - 返回 `max(request_time, free_time)`

2. **`check_win(bank, subbank, row, level0_source, level1_source=0)`** ── step 2
   - 调 `__compute_winner__()`：先 level0 仲裁，winner 是 mm_rd / ld 时再 level1 仲裁
   - 返本请求是否就是 winner

3. **`set_state(bank, subbank, row, countdown, level0_source, delay, level1_source=0)`** ── step 3
   - 更新 `rr_ptr` 到本 winner（下一轮从这之后开始轮转）
   - 清 bitmap，`rr_time = inf`，`countdown = finish_point`

### LD 走单层 RR

`ld_write` 用 `level0=2, level1=0`：
- `ld_request_bitmap` 始终是 `1<<0 = 1`，level1 winner 恒为 0
- 等价于在 7 路 level0 上单层竞争

理由：LD translator 已按 sram_bank 分了 inst group，避免 LD 内部不同 chan 撞同一个 bank；从外部看 LD 表现为单一 source。

## inst_queue 与 pre_group

[`sim/inst_queue.py`](../sim/inst_queue.py)：
- `add_group(id, pre_group, command_queue)`：登记一个指令组
- `issuable(group_list)`：当前还活着的 groups ∩ self.pre_group == ∅ 则可发
- `get_inst()`：返所有可发 group 的队首指令；遇到 BARRIER 检查 barrier_count 是否到位，到位则跳过 barrier 把真正的指令再返
- `issue_inst(gid)`：popleft 该 group 队首 + barrier_count[gid] += 1
- `clear_empty_group(gid)`：队空则从 `self.groups` 删

**Pre_group 释放语义**：一个 group 出表 ⇒ 它的所有指令都已 `issue_inst` 过。**不要求** countdown 完成。即"前序组的所有指令都已发射"。

对 LD FIFO 契约的兼容：
- LD A 的所有 `ld_write` 指令 issue ⇒ `HW.issue_inst` 全部调过 ⇒ `ld_fifo.write(line_idx, t)` 全部调过 ⇒ A 的所有 line 写计数归零 ⇒ FIFO 中无 A 的残留
- 下一条 LD B 的 `ld_config` 出表前提是 A 的所有 group 都出表 ⇒ B 的 `ld_config` 触发 `fifo.config()` 时 FIFO 必空 ✓

## BARRIER

MM 内部 ping-pong 顺序（read → mm → write 同一 ping-pong group）由 BARRIER 维护（[`translators/mm.py:228-279`](../translators/mm.py#L228-L279)）。

LD 不用 BARRIER：FIFO 模型在 sim 侧通过 `earliest_start_time` 阻塞写直到所有依赖 chan 到齐，效果等价但状态在 HW_system 而非 cmd stream。

## DramSramFifo 模型

[`sim/fifo.py:DramSramFifo`](../sim/fifo.py)：

```python
fifo = DramSramFifo(capacity_lines, chans_per_line)
fifo.config({line_idx: writes_required, ...})   # 必须空 FIFO
fifo.can_admit(line_idx) -> bool                # 容量 + in-order 快照
fifo.admit(line_idx, chan_id, complete_time)
fifo.earliest_start_time(line_idx, chans_needed) -> Optional[int]
fifo.write(line_idx, complete_time) -> (evicted: bool, evict_time: Optional[int])
```

- 内部存：`_lines[line_idx] = {chan_times: dict[chan_id, t], writes_remaining: int}`
- 写完 `writes_remaining` 归零自动驱逐
- `config()` 触发时检查 `_lines or _pending_writes` 非空就报错，确保 LD 之间排空
- **`can_admit` 强制 in-order line allocation**：新 line 只有等于当前 `_pending_writes` 中最小 idx 才能进 FIFO。这条规则避免了 chan 分桶 head-of-line 死锁（小 line 卡 chan-X 队首 → 后续 line 半 admit 进 FIFO → 缺失的 chan 永不到达 → 死锁）。维护 `_pending_keys` 排序 + `_cursor` 做 O(1) advance。

## LD 在 HW_system 的发射流程

```
ld_config:
  check_inst → last_cmd_info[gid] = 0; return 0
  check_win  → True
  issue_inst → ld_fifo.config(inst[2])     # 断言 FIFO 已空

ld_read:
  inst = (LEVEL.LD, OPTYPE.ld_read, (mc_group, dmc, mc, row, col),
          line_idx, chan_id, col_len)
  ch = mc_group * (dmc_count*mcs_per_group) + dmc*mcs_per_group + mc
  bank = channels[ch].ranks[0].devices[0].banks[0]
  sub = chan_id & 1
  check_inst:
    if not ld_fifo.can_admit(line_idx): return inf  # 不写 last_cmd_info
    bank_first, bank_following = bank.check_inst(row, write=False)
    sync_point = max(
        bank_first + bank_following + RL,    # 内部 DRAM 时序，原样
        dmc_buses[dmc, sub],                  # 外部 DMC bus
    )
    last_cmd_info[gid] = sync_point
    return sync_point - bank_following - RL
  check_win → True
  issue_inst:
    Δ_int = max(tCCDL, burst_apox)            # 内部 bank 时序
    bank_last_read = sync_point - RL + (col_len-1) * Δ_int
    Δ_bus = max(tCCDL, dmc_burst_apox)        # 外部 DMC bus
    bus_end = sync_point + (col_len-1) * Δ_bus + dmc_burst_apox
    bank.issue_inst(bank_last_read, row, col, col_len, False, write=False)
    dmc_buses[dmc, sub] = bus_end
    ld_fifo.admit(line_idx, chan_id, bus_end)

ld_write:
  inst = (LEVEL.LD, OPTYPE.ld_write, (bank, subbank, row),
          line_idx, chans_needed, write_count)
  check_inst:
    fifo_ready = ld_fifo.earliest_start_time(line_idx, chans_needed)
    if fifo_ready is None: return inf       # 不写 last_cmd_info
    sync_point = unified_memory.check_state(bank, subbank, row,
                     fifo_ready, level0_source=2, level1_source=0)
    last_cmd_info[gid] = sync_point
    return sync_point
  check_win → unified_memory.check_win(bank, subbank, row, 2, 0)
  issue_inst:
    finish = sync_point + dmc_burst_apox * write_count
    unified_memory.set_state(bank, subbank, row, finish, 2, sync_point, 0)
    ld_fifo.write(line_idx, finish)
```

**关键时序参数**：
- `SimConfig.burst_apox`（外部 DRAM DQ）— 内部 bank/Δ_int 用，**LD 不动**
- `SimConfig.dmc_burst_apox`（DMC 总线 / SRAM 写一拍 32B）— LD 路径外部新增

## get_latency

```python
return max(unified_memory.get_latency(),
           np.max(mm_read_channel), np.max(mm_write_channel),
           np.max(mm_read_buffer), np.max(mm_write_buffer),
           mm_unit,
           int(np.max(dmc_buses)),     # ✓ 已加
           )
```

## SimConfig 字段（LPU v2）

| 字段 | 默认 | 用途 |
|---|---|---|
| `SimConfig.dmc_burst_apox` | 1 | DMC bus + SRAM 写一拍 32B |
| `SimConfig.ld_fifo_capacity_lines` | 16 | FIFO 深度 |
| `SimConfig.ld_chans_per_line` | 8 | DRAM 32B 通道数 |
| `SimConfig.ld_dmc_count` | 4 | DMC 数量 |
| `SimConfig.ld_mcs_per_group` | 5 | 每组 MC 数 |
| `SimConfig.ld_mc_groups` | 3 | MC 组数（`ch ≥ ld_mc_groups * ld_dmc_count * ld_mcs_per_group = 60`） |

默认值在 [`tools/share.py`](../tools/share.py) 里以 SimConfig 类属性形式持有，被 [`config/lpuv2.yaml`](../config/lpuv2.yaml) 中的同名 yaml 字段覆盖（通过 `SimConfig.read_from_yaml`）。`HwParams` / `DramTopology` 在 translator 侧仍是默认值持有，未注入 sim 侧。

## sim_verify=True 的隐含要求

[`sim/sim.py:sim`](../sim/sim.py) 在 `sim_verify=False` 时把 `SimConfig.ch` 强制为 1（MM-only 加速路径）。LD 需要访问 `channels[0..59]` —— **跑 LD 必须传 `sim_verify=True`**，否则 `channels[ch_id]` 越界。

## Pipeline 集成

[`pipeline._TRANSLATOR_MODULES`](../pipeline.py)：

```python
_TRANSLATOR_MODULES = {
    'MM': 'translators.mm',
    'LD': 'translators.ld',     # ✓ 已注册
    # 'ST': 'translators.st',   # planned
    # ...
}
```

只有注册的 unit 才会被 translate；其他单元跳过并 stderr 提示。LD 全链路 `parse_log → build_deps → reduced DAG → translate → sim` 已贯通；当前在 Qwen3PrefillQuant 上 5 LDs 跑通，10 LDs ≈ 8.5s（瓶颈在 sim 主循环 Python 开销，非 LD 引入）。
