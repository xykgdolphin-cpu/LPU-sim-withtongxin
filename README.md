# LPU 仿真器使用说明

LPU 指令日志的事件驱动仿真：把 `lpu.log` 里的 `Run{MM,LD,ST,…}` 翻译成事件流，喂进 `sim/hw_system.py` 模拟出 latency。当前已打通的 unit：**MM / LD / ST**。

工作目录约定：所有命令都在 `lpu_sim/` 根目录下执行。

---

## CLI 入口

```
python run.py sim    <log> --config <yaml> [--limit N] [--profile] [--sim-verify] [--verbose]
python run.py viz    <log_or_dir> [--open]
python run.py filter <log> [output] [--units MM]      # 例：--units LD,ST
```

**`sim` 子命令的常用参数**：

| 参数 | 说明 |
|---|---|
| `--config` | yaml 配置（统一用 `config/lpuv2.yaml`） |
| `--limit N` | 只翻译前 N 条 RunInst（任意 unit 类型） |
| `--profile` | 在 sim 主循环里打印分段耗时（`get_inst / check_inst / sort / check_win / issue` + 候选数统计） |
| `--sim-verify` | **必带**：跑 LD / ST / 合并 case 时禁用 ch=1 加速（默认 ch 会被强制为 1，会让 LD/ST 的 channels[0..63] 越界）；MM-only 可以省略 |
| `--viz <out.html>` | 生成可交互的逐周期可视化 HTML（详见下方）|
| `--verbose` | 把 sim 主循环每条 issue 的 cmd 打到 stderr（debug 用，慢） |

---

## 单 unit case 示例

每个示例下面给的是 **当前对齐的 latency**（同一 limit 下的 baseline 参考）。

### MM-only

```
python run.py sim kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu_mm_only.log \
    --config config/lpuv2.yaml --limit 5
```

| limit | 5 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|
| latency | 20204 | 40406 | 60594 | 80796 |

MM-only 不需要 `--sim-verify`（仿真器会强制 ch=1 加速 MM 路径）。

### LD-only

```
python run.py sim kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu_ld_only.log \
    --config config/lpuv2.yaml --limit 5 --sim-verify
```

| limit | 5 | 10 | 15 | 20 |
|---|---:|---:|---:|---:|
| latency | 3616 | 6519 | 10868 | 15168 |

### ST-only

```
python run.py sim kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu_st_only.log \
    --config config/lpuv2.yaml --limit 5 --sim-verify
```

| limit | 5 | 10 | 20 |
|---|---:|---:|---:|
| latency | 1270 | 2220 | 4120 |

---

## 合并 case（MM + LD + ST）

```
python run.py sim kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu.log \
    --config config/lpuv2.yaml --limit 10 --sim-verify
```

| limit | 10 | 30 |
|---|---:|---:|
| latency | 4730 | 21032 |

合并 case 必带 `--sim-verify`。`PVPU` / `RS` / `DMA` 暂时没翻译器，会被 stderr 警告 "skipped"。

---

## 翻译器单测（不跑 sim）

每个 translator 都带 demo，可以快速 sanity-check 地址展开 / 指令组拆分：

```
python translators/mm.py       # 暂未挂 demo
python translators/ld.py       <log> [translate] [run_nums...]
python translators/st.py       <log> [translate] [run_nums...]
python translators/ld_model.py <log>
python translators/st_model.py <log>
```

例：检查 ST 的指令组布局：

```
python translators/st.py kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu_st_only.log \
    translate 1 2 3
```

---

## 可视化与日志过滤

逐周期发射可视化（推荐用 `--viz` 一步生成）：

```
python run.py sim kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu.log \
    --config config/lpuv2.yaml --limit 30 --sim-verify \
    --viz /tmp/out.html
```

`/tmp/out.html` 用浏览器直接打开（无需服务器、无外部依赖）。功能：

- 行=指令组、列=tick 的稀疏 2D 网格；空白处不生成 DOM 节点（旧版每个 tick × group 交叉点都会生成 `<td>`，100K 周期会变成百万级节点）
- 顶部工具栏：
  - **Jump to tick**：输入 tick 数 + Enter（或点 Go）跳到该列居中
  - **Group + Prev/Next**：选 group，按上下条命令步进，目标 cell 闪烁高亮
  - 键盘：聚焦 cell 后，`←/→` 在同一 group 内跳邻命令；`↑/↓` 找邻 group 同 tick 的 cell
- 单击 cell 弹出 modal，按 schema 显示参数（含 LD/ST 的嵌套 tuple 已被 flatten）

旧版两步流程（先 `--verbose > log` 再 `python visualize_log.py`）仍然保留，主要用于回溯已存档的 verbose log：

```
python visualize_log.py path/to/old.log --html /tmp/old.html
```

依赖图可视化（dep graph，跟逐周期是不同的视角）：

```
python run.py viz kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu.log --open
```

按 unit 过滤 lpu.log：

```
python run.py filter kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu.log --units LD,ST
```

---

## Profiling

加 `--profile` 可以看到 sim 主循环的分段耗时和候选规模。例：

```
python run.py sim kernels/Qwen3PrefillQuant_case03_03_11_32_57/lpu.log \
    --config config/lpuv2.yaml --limit 30 --sim-verify --profile
```

输出形如：

```
[sim profile] total measured: 10.206s
  check_inst   4.373s   42.8%   calls=84423   per_call=51.80us
  issue        2.641s   25.9%   calls=84150   per_call=31.39us
  sort         1.755s   17.2%   calls=84423   per_call=20.79us
  get_inst     1.140s   11.2%   calls=84423   per_call=13.51us
  check_win    0.296s    2.9%   calls=84423   per_call= 3.50us
[sim profile] counters:
  issuable_avg   19.95
  issuable_max   28
```

---

## 进一步阅读

- `doc/architecture.md` — DRAM/SRAM/FIFO/DMC 总线的硬件结构
- `doc/simulation.md` — 主循环、Resource countdown、UnifiedMem 双层 RR、FIFO 模型、LD/ST 在 HW_system 的发射流程
- `doc/instructions.md` — 指令格式
