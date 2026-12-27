# AGENTS.md

## 项目状态

这是台账，不是变更日志：每项一行，证据放在 `docs/` 与各计划的变更记录里。一个方案交付时在文末**「进度台账」**加一行；结果、经验与裁决写进文档。

- **已交付**：Phase 1–4.2 与 4.3a–c；application 阶段 A–B；Phase 5（5.1–5.3，含与 OpenFOAM-14 对照过的验证算例）；Phase 6 各批次（逐批交付日期与证据见文末**「进度台账」**）；Phase 7 首批（7.1 非侵入式 POD-NN）已于 2026-12-21 交付。明细见 `README.md` §路线图，证据见 `docs/numerical.md`、`docs/python.md`、`docs/rom.md`、`docs/neural.md`。
- **Phase 6 之外的未决事项**：Re=20 圆柱核心加密的稳定性边界；Taylor–Green 时间阶在固定 dt 下不单调（机制未定）——`docs/numerical.md`。
- **测试**：基线计数与按构建模式门控的细节（手工维护）见 `docs/tests.md` §测试基线。
- **能力与目录布局**：见 `README.md`。没有 C++ 演示可执行文件。
- **求解器结构**：可复用的 `predictMomentum` / `correctPressure` 原语（`Momentum`/`Pressure`）；`Simple`/`Piso` 是薄驱动层——扩展原语，不要扩展循环。
- **PISO**：可用（`tests/test_piso.cpp`）；不变量见 `docs/numerical.md` §规则速查，与 OpenFOAM 的对照证据见该文档 §与 OpenFOAM 实现的对比（经 `openfoam` MCP server）。

## 技能（`.agents/skills/`，五个 harness 共用）

五个 harness 共用这些技能（各 harness 的加载入口见 `README.md`「Agent 开发环境（harness）」的文件图）。请使用这些技能：

- **`refactor-code`**——对本项目代码的每一项有计划的改动都走它的四个阶段（制定方案 → 修改代码 → 代码审查 → 更新文档）。阶段 1 必须先给出方案并等到用户确认，之后才能动任何代码。

没有 OpenFOAM 技能：对照的操作机制在 `openfoam` MCP server 里，结论在 `docs/numerical.md` 里。

## 子 agent 策略

本节是委派的唯一出处（路由表、代码编辑默认与父直接例外、文档门槛、只读触发条件、持久会话模式、父 agent 保留职责、模型钉定规则）。同样这五份简报运行在 Codex（`.codex/agents/*.toml`）、ZCode（`.zcode/agents/*.md`）、Claude Code（`.claude/agents/*.md`）与 Antigravity（`.agents/plugins/fvm-harness/agents/*.md`）上——模型钉定与工具限制各自在定义文件里，绝不在这里复述。

**委派是默认做法**（用户决定，2026-11-29）：阶段 2 代码编辑交给 `fvm-implementer`，阶段 3 审查交给 `fvm-reviewer`，父 agent 自己改代码要在方案里记一行理由；文档更新要过文档门槛，只读 agent 须满足触发条件。`refactor-code` 只把工作流阶段映射到 agent，绝不复述策略。

**模型钉定——只验证，不臆测。** ZCode（`providerId/modelId$level`）与 Claude Code（完整模型 id + `effort: high`）的 `model:` 必须写完全限定 id，绝不用裸别名或 `inherit`（无法解析的值会静默回退到会话模型）；Codex 的 toml 不设 effort；Antigravity 定义文件不写第三方模型字段，调用 `invoke_subagent` 时通过 `Model="flash"` 指定轻量模型。账号、钉定或档位变更后，须在全新会话做一次无工具探针并在对应日志/数据库核实实际生效模型（ZCode 的 `db.sqlite`/`-wal` 查法见 `docs/harness.md` §逐 harness 差异；记录见 `.agents/notes/zcode-model-pin.md`）。

| 任务类别 | 默认 agent | 模式 |
| --- | --- | --- |
| 已确认方案下的代码编辑步骤组（refactor 阶段 2）——默认执行者 | `fvm-implementer` | 串行，写入范围互不重叠 |
| 整个 diff 的结构/风格审查（仅阶段 3）——默认审查者 | `fvm-reviewer` | 可并行 |
| 过文档门槛的文档更新（阶段 4） | `fvm-docs` | 串行 |
| 构建 / ctest / 绑定 / OpenFOAM 日志排查（按触发条件启动） | `fvm-test-triage` | 可并行 |
| 回答单一具体问题的只读事实查证（按触发条件启动） | `fvm-explorer` | 可并行 |

**代码编辑默认与父直接例外**——阶段 2 的每个步骤组都由 `fvm-implementer` 执行；阶段 1 的方案标出每组的执行者，并为父 agent 自己执行的任一组记一行理由。Antigravity **Orchestrator** 模式下，`exit_plan_mode` 已将阶段 2 交给执行模型（Hydrogen），故由执行模型直接改代码，不再套派 `fvm-implementer`（非 Orchestrator 会话或大规模并行分片仍派 `fvm-implementer`；`fvm-explorer`/`fvm-reviewer`/`fvm-test-triage`/`fvm-docs` 照常按上下文/工具隔离需求委派）。父 agent 自己改代码只限于：**琐碎的机械改动**（不含设计内容且只改几行：一行 ctest 注册、一次重命名、一处 docstring 修正）、重试之后仍然**派生失败**（失败与回退记入方案）、或针对该组的**用户指示**。下面三条规则让这个默认做法保持安全：

- **设计留在父 agent**：公式、符号/下标约定、边界处理以及每一个调用点都由方案定死、由简报携带；方案没覆盖到的细节是一个 stop-and-report 问题，而不是由子 agent 决定。简报携带设计，不携带最终代码——代码由子 agent 来写。
- **发现的问题交回子 agent**：父 agent 门禁审查发现的缺陷、对 stop-and-report 问题的答复，都排队发回同一个 `fvm-implementer` 会话；只有在琐碎改动规则下，父 agent 才自己打补丁。
- **延迟是已接受的成本**：一次往返有实测的下限——约 40 s，外加父 agent 侧约 1k token 的协调开销；十月的基准测试（`.agents/notes/fvm-implementer-benchmark.md`）也发现小改动上父 agent 直接做更快；用户仍然选择子 agent 执行，为的是执行跑在 flash 模型上、父 agent 的上下文留给设计与审查。不要拿这个基准测试来重新讨论这件事。

**文档门槛**——改动触及 >= 3 个文件、或 >= 2 个文件且 >= 100 行变更、或把同一模式应用到 >= 3 个调用点时，由 `fvm-docs` 执行阶段 4；否则父 agent 直接做并记一行理由。只读 agent 按下面触发条件派发，不算越过门槛。

**只读触发条件**——`fvm-explorer`：>= 2 个独立只读问题并行铺开（阶段 1 制定方案），或全文件/跨模块/多文档扫读（> ~150 行）只取提炼结论；阻塞问题或求解器敏感设计阅读由父 agent 直接读第一手（头文件、签名、窄行窗）。`fvm-test-triage`：结构化报告（`first_error`/`tail`/`summarize_log`）不够直接、完整日志或多轮排查会淹没上下文、或阶段 2 熔断交办；单一明显失败由父 agent 直接处理。每次只读派发须收益大于开销，拿不准时父 agent 直接做（代码编辑默认方向相反）。

**持久会话模式**——一个已确认方案对应一个持久 `fvm-implementer` 会话：仅派生一次（概览 + 第一份简报），后续组发排队消息，下一组前审查前组 diff（先 `git diff --stat` 再看 hunk），完成后关闭。给 flash 子 agent 全新上下文与自包含简报，绝不用 `fork_context`；做完即关闭，不占并发名额。

**审查者规则**——`fvm-reviewer` 不受门槛约束：每个 diff 审一次整 diff，仅在阶段 3。provider/配额派生失败重置后重试并记入方案；仅在用户说不必等时由父 agent 替代。阶段 2 门禁审查由父 agent 快速一过；卡住的步骤组走熔断规则，绝不交阶段 2 中途审查者。

**简报与报告**——简报携带范围文件、接口/不变量、调用点清单、验证指令及可由子 agent 决定的琐碎细节。报告 <= 150 字（改动文件、验证状态、偏离、风险）；长材料写 `.agents/notes/<topic>.md` 并返回摘要加路径。批量试验：每条消息最多 3 个互不重叠的 porter 类组、一份合并报告；否则每次门禁审查对应一份简报。

**父 agent 保留职责**——需求分析、分解、架构、数值设计、冲突解决、最终集成，以及求解器敏感代码（SIMPLE/PISO、压力修正、Rhie–Chow、通量重构、边界通量逻辑）的终审；仅在简报携带完整设计时委派。flash 子 agent 遇歧义、反复失败、数值风险或跨模块改动时上报，并行子 agent 绝不编辑重叠文件。

**已实测的无效手段**（无新数据勿重议）：推理强度覆盖（A/B：40 s 对 41 s）、逐组重派生 implementer、去掉 stop-and-report。

### Token 纪律（父 agent 上下文是稀缺资源）

- 一个父 agent 会话只跑一个 refactor-code 任务，生成一份方案；新的任务需要在新的会话启动。跨阶段或跨 agent 会话传递的状态走 `AGENTS.md` / `docs/`，绝不靠对话历史。
- 宁要 `fvm-explorer` 的提炼，不要父 agent 自己读整个文件；父 agent 必须读的时候，读头文件、签名或窄行窗，并在看任何完整 diff 之前先跑 `git diff --stat`。
- `build_and_test` 默认以紧凑形式报告成功（`quiet=true`）；只有在排查失败需要完整 transcript 时才传 `quiet=false`。

## 命名约定

- **严格的子命名空间**：`fvm::core`、`fvm::math`、`fvm::io`、`fvm::numerical`；每个模块有自己的 `include/` + `src/`。
- 跨模块依赖用 `using` 声明来保持简洁（例如 `math` 使用 `fvm::core::Scalar`）。要声明在**模块自己的命名空间内部**，绝不在全局作用域：全局作用域的 `using` 会把别名注入每个包含该头文件的翻译单元，掩盖缺失的 include（每个头文件必须列出它实际用到的别名），并与 Eigen/pybind11 内部实现冲突（实测：269 个 MSVC C4459 警告）。using 声明只导入一个名字——它不会把另一个命名空间嵌套进来。
- **依赖规则**：`core` → 无；`math` → core（+ Eigen）；`io` → core；`numerical` → core + math。在 `numerical` 内部：`Momentum` → Diffusion/Convection/GridOperators/TransportEquation/TimeScheme；`Pressure` → Momentum/GridOperators；`Simple`/`Piso` → Momentum/Pressure/Convection（它们持有线性求解器）。不要引入环。
- **源文件保持纯 ASCII**（MSVC C4819）；文档用中文，代码注释用英文。
- **提交信息用英文**，conventional-commit 风格（`feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:`，可加 `(scope)`）；祈使语气的主题行，句末不加句号。

## 构建说明

面向使用者的前置条件和标准的手工 CMake/CTest 命令在 README.md 的「构建与测试」节；只有在 MCP 工具不可用时才用它们。

**agent 注意：**使用 `build-and-test` MCP 工具，不要在 shell 里直接调用 `cmake`/`ctest`/`ninja`——它在 agent 沙箱**之外**运行（vcpkg 要写 `$VCPKG_ROOT`）。

选项与默认值以工具 schema 为准。要点：`run` 取 none / unit / application / all——`unit` = ctest `-LE application`，快；`application` 默认只跑 `application_default` 子集（`full=true` 跑整层），需要 `python=true`；`none`/`unit` 同步执行，`application`/`all` 后台执行、用 `test_status` 轮询。`python=true` 把绑定构建到单独的 `build/<config>-agent-py` 目录，那里的 ctest 也运行 `pyfvm_tests`。

在改代码的工作流里使用默认值，除非该步骤另有说明（refactor 阶段 2 的分组验证是例外；那种粒度由 `refactor-code` 技能负责）；用户直接要求构建/测试时，先确认选项。Python 算例脚本不需要逃出沙箱。

**ZCode 的 ~30 s 调用超时不是失败**：同步运行照常跑完，到 `build/<config>-agent[-py]/build_and_test.log` 读 ctest 汇总行；机制见 `README.md`「Agent 开发环境（harness）」。

## MCP 服务器

项目级 stdio JSON-RPC server（纯标准库 Python）`build-and-test`、`build-and-test-wsl` 与 `openfoam`，运行在沙箱**之外**，优先使用；各 harness 的注册位置见 `README.md`「Agent 开发环境（harness）」，逐家差异见 `docs/harness.md`。

### build-and-test（`.agents/mcp/build_and_test_server.py`）

`build_and_test(...)` 与 `test_status()` 负责配置、构建并运行分层 ctest（参数见上文**「构建说明」**）；绑定回归放 `pyfvm_tests`，不运行任意脚本。**WSL 孪生实例** `build-and-test-wsl` 用 WSL `python3` 运行同一脚本，在本地复现 Linux 构建（如 `-fPIC`）；前提清单见 README，缺项属于 stop-and-report，不要自行安装。

### openfoam（`.agents/mcp/openfoam_server.py`）

OpenFOAM-14 参考校验的唯一入口（结构化 JSON；参数见各工具的 schema）。除工具 schema 之外，还有两点经验：

- `run_case`——新建带时间戳的 case 目录，在后台启动 `foamRun`；该运行只在 MCP server 进程存活期间存在——运行途中绝不要重启 agent 会话。
- `extract_fields`——仅支持 ascii case；`writeFormat binary` 会被拒绝。

对比纪律以 `docs/numerical.md` §对比纪律 为准（先单步、`nCorrectors = 1` 与 `= 2` 都要跑、绝不放宽容差等）。

只有 `run_case` 需要用户审批——调用前先征得用户同意；`build_and_test` 与只读 `openfoam` 工具免审批。绝不修改 OpenFOAM 源码树或已有 case 目录；各 harness 的强制手段见 `README.md`。

## 关键设计决策

只记架构不变量与指针；推导与证据：`docs/<module>.md`。随设计变更保持同步。

- **求解器数值规则的速查在 `docs/numerical.md` §规则速查**（11 条）；线性求解器与容差规则在 `docs/math.md`，SU2 输入合约为 `docs/io.md`。改动 `Momentum` / `Pressure` / `Simple` / `Piso` / `Convection` / `BoundaryCondition` / 线性求解器之前先读对应规则；规则变更时同步更新速查。
- **LinearSolver 是抽象的**：只经工厂创建（eigen 四家；`FVM_BUILD_AMGCL=ON` 后另有 AMGCL 两家），`makeLinearSolver(cfg)` 按 `backend` × `method` 分派；`Simple`/`Piso` 持独立的 `solverConfig`（动量）与 `pressureSolverConfig`（压力），压力不继承动量容差；Hypre 仍只停留在子类 + 工厂练习。**SparseMatrix 封装 Eigen**，只暴露 `insert`、`finalize`、`native`（`docs/math.md`）。
- **网格抽象是 face-first 的**：`fvm::core::Mesh` 暴露统一的内部面/边界面 id 与 patch 拓扑；`CartesianMesh` 与 `UnstructuredMesh` 实现它；单元保持 cell-centered。数值代码只看得到 `const Mesh&`——`src/numerical` 不得包含 `CartesianMesh.h`——而 `CartesianMesh` 保留它的结构化便捷层（`docs/core.md`）。
- **网格/通量约定是相对 owner 定义的**：`S` 从 owner 指向外侧；内部面上 `phi > 0` 表示 owner→neighbour，边界上的 `phi` 取 owner 向外的方向；patch 顺序保持为 east/north/west/south（0/1/2/3）（`docs/core.md`；VTK 输出格式见 `docs/io.md`）。
- **双表示回归纪律**：`makeStructuredMesh` + `tests/test_mesh_dual.cpp` 锁定几何、算子、耦合动量装配以及端到端 SIMPLE 的等价性（`docs/numerical.md` §4.3a）。
- **装配是累加的**：`assembleDiffusion`/`assembleConvection` 向 `(A, b)` 累加而不清零；`assembleTransport` 负责完整装配，返回一个未 finalize 的 `EquationSystem`（`docs/numerical.md`）。
- **通量是一等公民**（OpenFOAM 的 `phi`）：装配器接收 `FaceFluxField`，绝不接收速度场；用 `interpolateCellVelocityFlux` 或 `computeMassFlux` 构造它（`docs/core.md`）。

## 进度台账

路线图（唯一出处）：见 README.md §路线图。本节只跟踪执行进度——不要在这里复述路线图。本文件须保持在 24,000 字节以内（Antigravity 单条规则文件上限，超出部分被静默截断），加行前先量字节数。

### Phase 6

方案与变更记录：`.agents/plans/phase6-*.md`；设计与证据：`docs/rom.md`。

| 批次 | 交付日期 | 证据 |
| --- | --- | --- |
| 6.1 ROM 快照契约 + POD/DMD 离线管线 | 2026-11-12 | `docs/rom.md` |
| 6.2 `pyfvm.assemble_momentum` 绑定 | 2026-11-13 | `docs/python.md`、`docs/rom.md` |
| 6.3 仅速度的 POD-Galerkin ROM | 2026-11-13 | `docs/rom.md` §Galerkin ROM |
| 6.4 预测性压力投影 | 2026-11-14 | `docs/rom.md` §压力响应的演进 |
| 6.5a 投影装配去重 | 2026-11-15 | 同上 |
| 6.5b 离线预计算降阶算子——部分交付：仿射压力闭包 UNSTABLE（仅用于诊断与短时程） | 2026-11-16 | 同上 |
| 6.5c M1 压力入基 ROM | 2026-11-17 | 同上 |
| 6.5c M2 约化压力解 | 2026-11-18 | 同上 |
| 验证算例扩容（Stokes 振荡板、BFS 启动、`parameter_fn`） | 2026-11-20 | `docs/rom.md` §验证算例扩容 |
| Re 参数化涡街 ROM | 2026-11-23/24 | `docs/rom.md` §Re 参数化 ROM |
| 可视化产物（`--frames`、CSV 导出） | 2026-11-26 | `docs/rom.md`、计划的变更记录 |
| cavity 定态 Re 参数化 ROM | 2026-12-03 | `docs/rom.md` §cavity 定态 Re 参数化 ROM |
| Re 参数化涡街 ROM 补救（定常性护栏 + 定常成员 + sweep 默认秩 32） | 2026-12-14 | `docs/rom.md` §Re 参数化 ROM → 补救 |
| Re 参数化涡街 ROM 补救二批（FOM 快照缓存 + `r_p` 敏感性 + 更密锚点 / Re=80 纳入） | 2026-12-19 | `docs/rom.md` §Re 参数化 ROM → 补救二批 |

已登记、未立项：

- Re 参数化涡街 ROM 补救二批在三个 held-out target（85 / 95 / 105）上的轨迹门如实未达（幅值 / 周期 / 包络门已过），覆盖声明不写；由此登记的候选见 `docs/rom.md` §后续批次与已知问题：速度基秩 `r` 的敏感性、五成员基在 95 / 105 上的表现、逐成员 end-time、「只推进 M2」的开关。已登记的门槛（6.5c M2 两门、cavity 门 4）以文档记录为准，不在台账里重定义；cavity 门 4 的探针并入 Phase 7 首批。
- 针对任意时变 BC 的通用边界项因子分解（6.5b 计划中的 D1 项只以单一已知参数的形式交付，`parameter_fn`）。
- 单步低于 10 ms 的 ROM：需要攻克 M1 的共同地板（场重构 + 导出装配），超出了 M2 “只改 `Pressure.cpp`”的边界。
- 条件触发候选：ROM 分析 MCP；meshgen MCP 自 Phase 5 起未变。

### Phase 7

方案与变更记录：`.agents/plans/phase7-*.md`。

| 批次 | 交付日期 | 证据 |
| --- | --- | --- |
| 7.1 非侵入式 POD-NN（方腔定态 Re → a）+ Re 加密族 + 门④探针 | 2026-12-21 | `docs/neural.md` §非侵入式 POD-NN |

已登记、未立项：

- cavity Galerkin 的秩规则改按能量截断（默认 `族大小 − 1` 在密族上失效）；POD-NN 的压力输出、瞬态形态、多维参数证据、门 1 的定义、超参权衡——明细见 `docs/rom.md` §后续批次与已知问题。
