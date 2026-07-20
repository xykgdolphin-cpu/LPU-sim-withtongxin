# LPU 仿真器认知文档

整个项目目前由三段组成：
1. **`pipeline.py` + `translators/`**：把 `lpu.log` 解析为 RunInst，做依赖分析（含 transitive reduction），
   再为每条 RunInst 调对应单元的 translator，产出"指令组"列表喂给仿真器。
2. **`sim/sim.py` + `sim/hw_system.py`**：instruction-driven 的事件仿真，按 `check_inst → 排序 → check_win → issue_inst` 循环消耗指令组里的指令，写资源 countdown。
3. **`tools/share.py`**：跨模块共用的 `LEVEL` / `OPTYPE` enum、`SimConfig`、`Resource` 基类。

本文件夹三篇主文档：

| 文件 | 内容 |
|---|---|
| [architecture.md](architecture.md) | 硬件认知：DRAM 多层级（DMC / MC group / MC / row / col）、SRAM（bank / subbank / row）、DRAM↔SRAM FIFO、与 `SimConfig` 的对应 |
| [instructions.md](instructions.md) | 指令格式约定、`LEVEL.LD` / `OPTYPE.ld_*` 字段、translator 契约、指令组结构（1 config + 8 read + 8 write）、地址映射与拆分（3D→1D→chunk→32B atoms）、空组压缩 |
| [simulation.md](simulation.md) | 仿真顶层循环、`HW_system` 结构、`check_inst` / `check_win` / `issue_inst` 契约、`inst_queue` + `pre_group` 释放语义、UnifiedMem 双层 RR、BARRIER、`DramSramFifo` 模型、LD 侧的扩展计划 |
| [pvpu/integration.md](pvpu/integration.md) | PVPU 接入：5 类指令、输入/输出 FIFO 复用、计算单元 countdown、阶段间 delay_acc、group 结构与 lane 编码 |
| [pvpu/latency.md](pvpu/latency.md) | PVPU 每个 stage 的启动延时表（"启动延时 new"） |

文档约定：
- 所有路径都是相对 `lpu_sim/` 的；代码引用尽量带文件 + 行号
- 已实现与未实现严格区分（标记 "planned" / "TODO"）
- 数字常量（DMC=4、MC=5/组、Bank=8 等）所有公式都通过 `HwParams` / `DramTopology` / `SimConfig` 暴露，文档里出现的也是默认值

更新原则：每次对架构/接口认知有调整时，先改文档再改代码。
