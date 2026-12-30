# Tile-NPU-Sim 开发约定 (供 AI 编码代理阅读)

## 项目与职责

本仓库为 C++20 功能模拟器：单 hart、按程序序同步执行 RV64IM、Zifencei、Zicbom 与 NPU 指令。核心为内部静态库 `sim_core`；默认 target `sim` 是用于程序运行和调试的二进制，命令行由 CLI11 解析。使用方法见 `README.md`；本文件维护开发约定和模块边界。

ISA 手册位于相邻仓库 `../Tile-NPU-ISA/`，指令语义与编码位段以 `tile-npu-isa.typ` 和 `rivet/*.yaml` 为准。发现手册与实现不一致时默认修模拟器；需要调整 ISA 时先澄清手册，再同步实现与测试。只有编码或布局变化才更新编码设计说明和 Rivet 文件。

## 构建与验证

在本目录执行：

```bash
xmake                                    # 构建默认 sim 二进制
xmake f --menu                           # 按 Build、Debug、Guests 分组配置
xmake test                               # 只运行 host 单元测试，不需要交叉工具链
python3 tests/run.py guest --build       # 构建并运行 guest 测试
python3 tests/run.py riscv-tests --build # 构建并运行官方套件
python3 tests/run.py qwen3 --build       # 构建并运行 Qwen3 回归
python3 tests/run.py all --build         # 运行全部可用套件
xmake run sim program.bin                # 默认运行程序
xmake f --sdb=y && xmake                 # 构建带 sdb 的二进制
xmake run sim -i program.bin             # 进入交互 sdb
xmake project -k compile_commands        # 为 clangd 生成 compile_commands.json
```

- 修改后至少运行 `xmake test`。`sim_tests/core` 只包含 host 用例；guest 测试在独立二进制 `sim_guest_tests` 中，由 `tests/run.py` 调用。
- 构建选项在 `xmake.lua`，使用 `xmake f --xxx=...`；编译器缓存位于仓库内 `.cache/ccache`。`--trace=none|itrace|mtrace|all` 选择 trace 后端，`--trace_flush_records=N` 设置 batch flush 的记录间隔 (默认 4096)；运行时用 `--trace=...` 选择构建时启用的后端 (`all` 仅在两个后端都编译时可用)，日志默认写到首个镜像同目录的 `itrace.log` / `mtrace.mtrb`，可用 `--trace-dir DIR` 改目录，`--trace-start/--trace-end` 限定 PC 窗口。
- 宿主构建启用 `set_warnings("all", "error")`，所有已启用的警告都按错误处理。
- guest 镜像使用 `-march=rv64im_zifencei -mabi=lp64`，需要 RISC-V 交叉工具链；默认前缀 `riscv64-linux-gnu-`，可用 `xmake f --riscv_cross=<prefix>` 覆盖。构建 `sim` 和 `sim_tests` 本身不需要交叉工具链。
- Qwen3 的 Q3B/Q3P 格式、prompt 分词与 `qwen3_run` 用法见 `README.md`。tiny 回归由 `tests/run.py qwen3` 驱动：`qwen3_snapshot_app`、模型、prompt 与 NumPy 参考均由脚本生成。
- `tests/run.py` 负责 suite 选择、过滤、构建缺失 artifact 和结果汇总；xmake 只负责生成 `sim_tests`、`sim_guest_tests`、`guest_images` 及可选 app/image artifact。

### 调试功能的编译门控

- 调试功能统一使用小写 xmake option (如 `trace`、`sdb`) 和 `CONFIG_<NAME>` 编译宏；不要新增 `ENABLE_*` 或 `TILE_NPU_ENABLE_*` 风格的开关。
- 如果开关控制的 API 或状态位于 `sim_core`，并且会被 `sim`/测试引用，就在 `sim_core` 上用 `add_defines(..., { public = true })` 传播宏；只服务 `sim`/monitor 的实现保持 private，避免无谓扩大核心接口。
- 关闭开关时必须同时排除实现源文件、核心 API/成员、CLI 参数、monitor 分支和 host/guest 测试；关闭后的构建不能暴露对应命令行选项，也不能留下未定义符号。
- `CONFIG_TRACE` 是 `sim_core` public define，`trace` 选择任一后端时定义；公共的 `--trace`/`--trace-dir`/`--trace-start`/`--trace-end`/`--trace-flush` 代码由它统一门控，新增或删除后端不需要改这些公共条件。
- `CONFIG_ITRACE` 是 `sim_core` public define，启用时编译 `src/trace/itrace/` 下的反汇编与 writer、打开 `ItraceCallback`/`set_itrace_callback`/`set_itrace_pc_window`、`--itrace` 和 `--trace=itrace`。
- `CONFIG_MTRACE` 是 `sim_core` public define，启用时编译 `src/trace/mtrace/`、打开 `MtraceRecorder`/`MtraceCallback`/`set_mtrace_callback`/`set_mtrace_pc_window`、`--mtrace` 和 `--trace=mtrace`。
- `CONFIG_SDB` 只在 `sim` target 私有定义，启用时编译 `sdb.cpp`、打开 `-i/--interactive` 与 monitor 的 sdb 分支；`sim_core` 不提供 SDB API。

## 模块导航

| 路径 | 职责 |
| ---- | ---- |
| `src/common/` | 架构常量、指令 IR、GPR、五个 NPU 数据域、共享配置、绑定、主机状态与单步结果 |
| `src/decode/` | `decode.h` 提供公开译码入口，按 q 分派，使用 `RV64IM_TABLE` 和 `NPU_TABLE` 匹配编码，再由对应 handler 构造 IR |
| `src/config.{h,cpp}` | MC/VC/MD、区间绑定的读写和有效形状、步长的解析 |
| `src/execute/` | 标量执行、NPU IR 与动态校验、按搬运/访存/逐元素与归约/矩阵与量化分组的执行器 |
| `src/simulator.{h,cpp}`、`src/common/step.{h,cpp}` | 顺序取指执行、停机锁存、步骤状态、ErrorFlag 与 HostStatus 的故障锁存 |
| `src/platform/` | AddressSpace、Ram、SystemBus（含共享 SPM）、SerialConsole |
| `src/difftest/difftest_abi.h`、`src/difftest/npc_ref.cpp` | 标量与 NPU DiffTest 参考模型的 C ABI 及实现 |
| `src/trace/` | PC 窗口、助记符、ITRACE 反汇编和 MTRB 事件编码；二进制格式见 `mtrace/FORMAT.md` |
| `src/monitor/` | CLI 入口 `src/monitor/main.cpp`、镜像装载、步进、状态诊断与 SDB |
| `tests/units/`、`tests/guest/` | 宿主单测、独立汇编生成的裸机镜像与架构状态断言 |
| `apps/qwen3/`、`scripts/qwen3/` | 裸机推理、模型转换与 NumPy 参考 |
| `xmake/`、`tests/run.py` | 构建 guest/官方套件镜像与运行回归 |

项目头文件按模块放在 `src/` 下，统一以 `src/` 为引用根目录，如 `#include "common/state.h"`、`#include "decode/decode.h"`。实现文件先包含对应主头，其余项目头按字典序排列。测试辅助头以 `tests/include/` 为引用根目录。

## 建模与执行契约

- 指令定长 32 bit，小端取指。`q = 11` 使用标量译码，其余三个象限依次描述逐元素/归约、访存/搬运、矩阵/配置/SYS。
- LT、RT 各 32 个 i8 矩阵，Acc 有 16 个 f32 矩阵，Vec 有 32 个 32-bit 向量，MatC 有 4 个带 valid 和二维有效边界的 i32 累加器。矩阵的物理行宽恒为 32。访存、填充与搬运保留元素位模式，算术的元素解释由指令决定。
- `bound_shape` 将绑定 MC/VC 的最大下标转换为从 1 至 32 的实际长度。`bound_stride` 对 md0 按域返回 LT/RT 32、Acc 128、Vec 4 字节；md1..7 接受零步长。合法编码写零号槽直接退休；写其他槽的 setx 按完整 64 位参数校验。
- `decode` 遇保留编码、越界编号或 argmax 双目的同号返回空。执行器仅接收译码成功的 IR，负责检查形状、MatC 边界、配置值与动态索引。
- 访存的基址来自标量 GPR；整块偏移按域倍增，gather 索引按 u32 解释。访存先检查 gather 长度，再检查基址/步长对齐，最后检查地址空间。store 在首次写之前预检全部地址，load 暂存有效区域并统一提交。索引与目的是同一 Vec 时仍使用操作前的索引。
- `AddressSpace::region` 分类整段地址，不触发设备副作用；`contains` 接受的范围必须支持整段读写。SystemBus 映射 16 KiB 共享 SPM（`0x40000000..0x40003fff`）和互不重叠的设备窗口。只有主存可取指；单条 NPU 访存的所有有效字节须同属主存或同属 SPM。
- 模拟器与 DiffTest 参考模型均不模拟数据缓存，标量与 NPU 直接访问同一份主存和 SPM。Zicbom 按 `rs1` 原始字节地址检查 u48 范围和映射，不要求对齐，合法时不读写内存或设备。guest 须按 ISA 保留实际硬件所需的缓存维护与同步指令。
- `-ffp-contract=off` 保留普通乘加的独立舍入；显式 FMA 使用 `std::fma`。`FpEnvGuard` 在 NPU 算术期间设置默认浮点环境并恢复宿主环境。归约树按相邻两两配对，奇数节点直通。argmax 忽略单侧 NaN，数值平局取较小索引，全 NaN 取第一个 lane 的原始位模式。
- `Simulator::reset()` 清理架构状态与粘滞报告并进入 IDLE，`step()` 在 IDLE 时停止取指。`reset(entry_pc)` 执行初始化并启动新 kernel。两者均保留平台内存，重置同步序号。DONE/FAULT 锁存到复位或下一次启动。`ERR_PC` 与 `ERR_ADDR` 各自保留首个有效报告，地址零是有效值。异步 NPU 访存错误只报告故障地址。顺序模型中 `mark.spm` 分配的序号立即完成，`wait.spm` 等待未分配的序号触发 `CFG_USAGE_ERR`。
- `kernel.end` 进入 DONE，runner 返回 0。`ebreak` 设置 EBREAK_STOP，runner 按测试平台约定读取 a0。监控器保留完整 64-bit 诊断，超出宿主退出码范围的非零值返回 1。

- `StepStatus` 表示 retired/idle/done/fault。仅 `fault` 携带 `ErrorFlag`，直接用于诊断和主机粘滞位。`kernel.end` 返回 `done`，`ebreak` 报告 `ebreak_stop`，系统编码 `0x00000073` 报告 `illegal_inst`。

## 新增指令与测试

1. 对照手册与 Rivet 确认格式、保留位、寄存器域、索引来源和动态错误优先级。
2. 在译码表中用 pattern 写明固定字段、保留位和寄存器编号位宽；handler 提取操作数、检查跨字段约束并构造 IR。译码表在编译期检查模式互不重叠。
3. 更新 IR，在所属执行器实现指令语义和动态校验，同步反汇编、MTRACE 数据路径和 guest 编码宏。
4. 对正常编码、保留位、边界索引、别名、故障状态和不应发生的部分写入添加断言。

测试放置与运行约定：

- `tests/include/framework.h` 提供 `TEST_CASE`、`check_eq` 与 `i8_bits`；`tests/units/main.cpp` 是 host 入口，`tests/guest/main.cpp` 是 guest 入口。`sim_tests --list` 列出 host 用例，`sim_guest_tests --list` 列出 guest 用例，二者都支持 `--filter SUBSTR`；只有 guest 入口接受 `--guest-dir`。host 执行 fixture 在 `tests/include/units/execute_helpers.h`，NPU 编码构造器在 `tests/include/units/npu.h`；guest 图片加载接口在 `tests/include/guest/guest_image.h`。
- host 译码测试使用内联机器码常量或 `tests/include/units/npu.h` 的构造器，并标注对应汇编；指令字和地址的断言用 `hex()` 包装。
- NPU 正例优先放在 `tests/guest/npu/*.S`，复用 `tests/guest/include/npu.inc` 的编码宏；`tests/guest/npu_guest_test.cpp` 负责装载、执行与断言，镜像目录通过 `--guest-dir` 传入。复用 `run_until_stop` 的步数上限和停机诊断；非法编码负例放在 `tests/units`。
- guest C 程序链接共享 `crt0.S`，裸 `.S` 提供自己的 `_start`，生成到构建目录的 `guest/`。标量自校验程序放在 `tests/guest/rv64im/`，按 `ebreak/a0` 约定退出。
- 官方套件的 env 在 `tests/guest/riscv-tests-env/`；排除项在 `xmake/riscv_tests.lua`，对应尚未建模的 trap 投递。镜像由 `xmake build riscv_tests` 生成，由 `tests/run.py riscv-tests` 执行。
- tiny Qwen3 回归以固定 seed 模型对照 NumPy 参考：整数探针与 token 精确匹配，f32 探针使用容差。
- 仓库内 guest 源码生成的镜像属于构建依赖；用户提供的外部镜像和下载的模型不加入构建依赖或提交。

## 代码风格与 Git

- `README.md` 与代码注释使用英文，本文件使用中文。注释说明设计原因、契约和必要的位段布局，避免复述显然的代码或历史变更。
- 不在执行器中重复声明“执行失败不改变架构状态”等通用保证；需要注释时，说明具体的暂存、预检或提交顺序及其原因。
- 沿用 `#pragma once`、`snake_case`、`enum class` 和 `constexpr`；常量用 `ALL_CAPS`。
- 操作码合法性用元数据表或显式枚举分支判断。校验和执行分派的 `switch` 显式写出 `default`，分别拒绝非法输入或报告已验证输入违反不变式；数据域查询保留约定的无效值返回。新增枚举时同步检查所有相关分支，带 `default` 的分支不能依赖普通 `-Wswitch` 提醒遗漏。
- 使用仓库 `.clang-format`，要求 clang-format >= 14。提交前只格式化本次修改的 C++ 文件，例如 `clang-format -i src/decode/decode_npu.cpp`；不对 Markdown、YAML 或汇编源码运行它。
- `tests/guest/riscv-tests-env/riscv_test.h` 的宏体是 GNU as 汇编，保留其 `/* clang-format off */` 保护。对齐的译码表、位段表和元数据表用 `// clang-format off/on` 保持排版。
- 指令位段通过 `encoding::field<Hi,Lo>` 与格式解析器提取，避免重复魔数位移。译码位图按 Rivet 的具体字段命名 (如 `dom2`、`IS`、`BX`)，与实际位段对齐。
- 主分支为 `main`，开发使用特性分支；提交遵循英文 Conventional Commits：`<type>(<scope>): <imperative summary>`，摘要简短、不以句号结尾。
- 不提交构建产物和下载内容：`.xmake/`、`build/`、`.cache/`、`compile_commands.json`、`external/` 已忽略；ITRACE/MTRACE 生成的 `itrace.log`、`mtrace.mtrb` 同样不提交。推送远端需用户明确要求。
