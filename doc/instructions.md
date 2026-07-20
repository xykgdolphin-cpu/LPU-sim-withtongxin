# 指令设计、地址生成与指令组生成

## 顶层流水

```
lpu.log  ──parse_log──►  RunInst[]  ──build_deps──►  (deps 填充)
                                  ──_reduced_predecessors──►  reduced DAG
                                  ──build_sim_commands──►  list[(gid, pre_group, cmd_list)]
                                                          │
                                                          └► sim()
```

代码：[`pipeline.py`](../pipeline.py)

每条 RunInst（按单元类型 LD/MM/ST/PVPU/RS/DMA）经由 `_TRANSLATOR_MODULES` 注册的 translator 翻译，每个 translator 都对外暴露统一接口：

```python
translate(inst, group_id_base, cross_lpu_pre_groups, **hw_params)
  -> (groups: list[(gid, pre_group, cmd_list)],
      group_ids: list[int],
      next_group_id_base: int)
```

- `cross_lpu_pre_groups`：上游 LPU 已分配出的 group_ids（来自 transitive-reduced DAG）
- `groups` 里每条元组：`(gid, pre_group, cmd_list)`，其中 `pre_group` 含 **直接** 前序 gid（依赖由 sim 跑 DAG 推满）
- `group_ids`：本条 RunInst 分配出的所有 gid，传给下游 LPU 作 cross_lpu_pre

## 指令元组约定

所有指令都是位置 tuple，前两项固定：

```
(LEVEL.<X>, OPTYPE.<y>, ...其余字段..., cycle)
```

- `LEVEL` 标识资源层级 / 子系统：`DE / RA / CH / SYS / BARRIER / MM / LD / ...`
- `OPTYPE` 是 enum，**同值不同名**（例如 `mm_read = ld_read = 1`），Python `Enum` 自动 alias，分派由 `(LEVEL, OPTYPE)` 组合决定。`.name` 拿到的是 canonical 首名（debug 输出可能显示为 `pu` / `reg2buf` / `buf2reg`，是 alias 的预期行为）
- `cycle` 通常在末尾，表示指令"自身耗时"。`check_inst` 返回的 issue_time 加上 cycle 才是 finish_time

`BARRIER` 是夹在 `cmd_list` 里的特殊条目，格式 `(LEVEL.BARRIER, {gid: cmd_count_threshold, ...})`，由 [`inst_queue.py`](../sim/inst_queue.py) 处理（**LD 不用 BARRIER**，详见下文 group 结构）。

## LEVEL / OPTYPE 注册

[`tools/share.py`](../tools/share.py) 现状：

```python
class LEVEL(Enum):
    DE=1; RA=2; CH=3; SYS=4; BARRIER=5; MM=6; LD=7

class OPTYPE(Enum):
    # value 1 alias: pu / host_read / mm_read / ld_config
    # value 2 alias: reg2buf / host_write / mm / ld_read
    # value 3 alias: buf2reg / host_write_device_buffer / mm_write / ld_write
    ...
```

## LD 三种指令字段

| OPTYPE | 字段（按位置） | 说明 |
|---|---|---|
| `ld_config` | `(LEVEL.LD, OPTYPE.ld_config, writes_required)` | `writes_required`: `dict[line_idx, int]`，每条 256B line 需要的 SRAM 写次数；无 cycle 字段 |
| `ld_read` | `(LEVEL.LD, OPTYPE.ld_read, dram_addr, line_idx, chan_id, col_len)` | `dram_addr`: 5-tuple `(mc_group_id, dmc_id, mc_id, row_id, col_id)`；`chan_id ∈ [0, chans_per_line)`；`col_len`: 同 MC bank 同 row 内连续 burst 的列数（translator 默认 1） |
| `ld_write` | `(LEVEL.LD, OPTYPE.ld_write, sram_addr, line_idx, chans_needed, write_count)` | `sram_addr`: 3-tuple `(bank, sub_bank, row)`；`chans_needed`: tuple，每个 SRAM 32B 写依赖的 1~2 个 DRAM chan id；`write_count`: 同 (bank,sub,row) 连续写次数（translator 默认 1） |

参考 [`translators/ld.py:translate`](../translators/ld.py)。

时序换算（在 sim 侧）：
- `ld_read` bus_end = `bus_start + (col_len-1) * max(tCCDL, dmc_burst_apox) + dmc_burst_apox`（外部 DMC bus）
- `ld_read` bank_last_read 仍按内部 DRAM 时序：`sync - RL + (col_len-1) * max(tCCDL, burst_apox)`
- `ld_write` cycle = `dmc_burst_apox * write_count`

## LD 指令组结构（每条 RunLD）

```
group 0:                ld_config                         (1 条)
group 1..chans_per_line: ld_read，按 chan_id 分桶          (每组 0..N 条)
group chans+1..chans+banks: ld_write，按 sram_bank 分桶   (每组 0..N 条)
```

默认 `chans_per_line=8`、`num_sram_banks=8`，初始 17 组。

**依赖**：`pre_group = [group_0_gid]` 对 group 1..N；`group_0` 仅挂 `cross_lpu_pre_groups`。
**理由**：FIFO 在 sim 侧做完整的 `admit/earliest_start_time/write` 时序仲裁，组间无需 BARRIER，配置组完成后所有 read/write 可任意交错发射。

### 同 bank 重复写（8+1 case）

`loc%32 ≠ 0` 且 chunk 跨过 256B 时，SRAM 侧会出现"首 bank 与末 bank 同号但不同 row"，例：

```
chunk: glb%32=0, loc%32=28, len=256
sram_writes 9 条：bank 7 写 4B → bank 0..6 各 32B → bank 7 再写 28B（不同 row）
```

两条 bank-7 写按地址顺序进入同一个 `ld_write` 指令组。

### 空组压缩

`translate()` 末尾跑 [`_compact_groups`](../translators/ld.py)：删 `cmd_list` 为空的 group、对剩余 gid 从 `group_id_base` 起重新连续编号、`pre_group` 按 old→new 映射重写（外部 cross-LPU id 是 passthrough）。结果是：

- `group_ids` 长度 ≤ 17
- 返回的 `next_group_id_base = group_id_base + len(group_ids)`，**无空洞**
- 跨条 LD 串联时 gid 全局递增、无冲突（在 1013 条 LD 的 Qwen3PrefillQuant 上验证通过 8 条不变式）

## 地址映射两条独立链路

### 配置解析 (3D 循环 → 1D 传输)

`Config{LD,ST}Loop` + `Config{LD,ST}Stride` + `Run{LD,ST}` → [`DMAConfig`](../translators/_dma_common.py)：

```
N1 = loop_1 + 1; N2 = loop_2 + 1; N3 = loop_3 + 1
length = len_1d + 1
for k3 in [0, N3):
    for k2 in [0, N2):
        for k1 in [0, N1):
            glb_1d = glb_addr + k1*glb_strid_1 + k2*glb_strid_2 + k3*glb_strid_3
            loc_1d = loc_addr + k1*loc_strid_1 + k2*loc_strid_2 + k3*loc_strid_3
            yield Transfer1D(k3, k2, k1, glb_1d, loc_1d, length)
```

字段方向映射：
- **LD**（DRAM→SRAM）：`glb=src_addr, loc=dest_addr, glb_strid=src_stride*, loc_strid=dest_stride*`
- **ST**（SRAM→DRAM）：反过来

### DRAM 边界切分

每个 1D 传输按 DRAM 对齐切：
- LD: 256B 对齐（4 × 64B），单 chunk 含一个 256B line 的部分或全部
- ST: 64B 对齐

[`_dma_common.split_by_dram_align`](../translators/_dma_common.py) 实现：每片 `next_boundary = (glb // align + 1) * align`，`loc` 跟着同步步进（被动）。

### Chunk → 32B atoms（map_chunk）

[`translators/ld_model.py:map_chunk`](../translators/ld_model.py) 把每个 chunk 翻译为：

```
DramRead(line_idx, chan_id, glb_addr)  -- DRAM 侧需要拉的 32B
SramWrite(line_idx, chans_needed, sram_bank, sram_addr, valid_offset, valid_length)
```

- `chans_needed`: 1 或 2 个 DRAM chan，取决于 `(glb - loc) % 32`
- `valid_offset/length`: chunk 头尾的 SRAM 部分写
- `sram_bank = (sram_addr // 32) % num_sram_banks`

### 当前认知的 chan_id 含义

`chan_id = (offset_within_256B) // 32`，0..7：

| chan_id | DMC | sub |
|---|---|---|
| 0,1 | DMC 0 | 0,1 |
| 2,3 | DMC 1 | 0,1 |
| 4,5 | DMC 2 | 0,1 |
| 6,7 | DMC 3 | 0,1 |

`dmc_id = chan_id // 2`，`sub = chan_id & 1`。DMC 总线按 `sub` 区分。

### SRAM 地址解码

byte-level SRAM 地址 → `(bank, subbank, row)` 由 [`hw_model.parse_mm_addr`](../hw_model.py) 完成：

```
bank = (addr >> 5) & 0x7
row  = (addr >> 8) & 0x3FF
subbank = (addr >> 18) & 0x3
```

LD translator 调 `parse_mm_addr(SramWrite.sram_addr)` 得到 3-tuple 填进 `ld_write`。

### DRAM 地址解码

参考 [architecture.md](architecture.md#地址解码公式)；translator 调 `decode_dram_addr(DramRead.glb_addr, topo)` 得到 5-tuple 填进 `ld_read`。

## 64B 对齐验证工具

为了诊断 DRAM/SRAM 两侧 64B 跨界时机是否同步，每个 chunk 可通过 [`_dma_common.chunk_64b_report`](../translators/_dma_common.py) 拿到：
- `glb_mod64`, `loc_mod64`
- `glb_crossings`, `loc_crossings`（在 chunk 内部跨 64B 的字节偏移）
- `aligned`：两侧是否完全同步
- `sram_banks`：覆盖的 SRAM bank 集合

LD 在多 kernel 上的对齐率统计、ST 的同样统计参见之前对话记录。

## Filter 工具

[`filter_log.py`](../filter_log.py) 通用日志过滤：`--units LD,ST` 等。CoreSync 仅保留 target/executor 均在保留集合内的行。Pure MM/LD/ST/LD+ST 日志可作 sub-case 输入。
