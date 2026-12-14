# AGENTS.md

## 项目状态

这是台账，不是变更日志：每项一行，证据放在 `docs/` 与各计划的变更记录里。一个方案交付时加一行；结果、经验与裁决写进文档。

- **已交付**（截至 2026-12-05）：Phase 1–4.2 与 4.3a–c；application 阶段 A–B（方腔 vs Ghia、平面 Poiseuille、Stokes 振荡平板、后向台阶、圆柱）；Phase 5——5.1 `BoundaryField` 中的逐面 Dirichlet，5.2 AMGCL 后端（`FVM_BUILD_AMGCL=ON`），5.3 验证算例（方腔 Re=3200、O-4 多块网格上的圆柱 Re=20/40、后向台阶 Re=389、斜切通道、Taylor–Green 瞬态、Re=100 卡门涡街），均与 OpenFOAM-14 做过对照——证据见 `docs/numerical.md`、`docs/python.md`。Phase 6：见**「下一阶段（Phase 6）」**。
- **Phase 6 之外的未决事项**：Re=20 圆柱核心加密的稳定性边界；Taylor–Green 时间阶在固定 dt 下不单调（机制未定）——`docs/numerical.md`。
- **测试**（手工维护的基线；README 指向此处）：unit 层最近一次记录为全绿的是 2026-12-14（`build_and_test(Release, python=true, run=unit)` 2/2 Passed）——`pyfvm_tests` 89 个（= test_pyfvm 49 + test_rom 40）；118 个 C++ 用例（115 + 3 个 AMGCL，后者只存在于 `FVM_BUILD_AMGCL=ON` 的构建中）与 application 层 13 个条目（其中 5 个属于 `application_default`）的全层记录仍是 2026-12-05（2026-12-14 批次零 C++ / 绑定改动）。ROM 示例驱动脚本没有注册到 application 层。
- **能力与目录布局**：见 `README.md`。没有 C++ 演示可执行文件。
- **求解器结构**：可复用的 `predictMomentum` / `correctPressure` 原语（`Momentum`/`Pressure`）；`Simple`/`Piso` 是薄驱动层——扩展原语，不要扩展循环。
- **PISO**：可用（`tests/test_piso.cpp`）；不变量与对照证据：**「关键设计决策」** + `docs/numerical.md`（经 `openfoam` MCP server）。

## 技能（`.agents/skills/`，Codex、OpenCode、ZCode 与 Claude Code 共用）

四个 agent 都从 `.agents/skills` 加载项目技能（Codex：项目技能根目录；OpenCode：`opencode.json` 里的 `skills.paths`；ZCode：原生扫描 `.agents/skills`；Claude Code 只扫描 `.claude/skills/`，所以 `.claude/skills/refactor-code/SKILL.md` 是一个入口 stub，告诉它去读同一份文件）。请使用这些技能：

- **`refactor-code`**——对本项目代码的每一项有计划的改动都走它的四个阶段（制定方案 → 修改代码 → 代码审查 → 更新文档）。阶段 1 必须先给出方案并等到用户确认，之后才能动任何代码。

没有 OpenFOAM 技能：对照的操作机制在 `openfoam` MCP server 里，结论在 `docs/numerical.md` 里。

## 子 agent 策略

本节是委派的唯一出处（路由表、代码编辑默认与父直接例外、文档门槛、只读触发条件、持久会话模式、父 agent 保留职责、模型钉定规则）。同样这五份简报运行在三个 harness 上——Codex（`.codex/agents/*.toml`）、ZCode（`.zcode/agents/*.md`）与 Claude Code（`.claude/agents/*.md`）——每个 agent 的模型钉定与工具限制都在它自己的定义文件里，绝不在这里复述。**委派是默认做法**（用户决定，2026-11-29）：阶段 2 的代码编辑交给 `fvm-implementer`，阶段 3 的审查交给 `fvm-reviewer`，父 agent 自己做的代码编辑要在方案里记一行理由；文档更新要过文档门槛，只读 agent 要满足下面的触发条件。运行时行为在 agent 定义文件里；`refactor-code` 技能只把工作流阶段映射到 agent，绝不复述策略。

**模型钉定——只验证，不臆测。** `model:` frontmatter 必须是完全限定的 id（ZCode 里是 `providerId/modelId$level`；Claude Code 里是完整模型 id 加 `effort: high`）——绝不用在仓库之外才能解析的别名，绝不用 `inherit`：`inherit`、空值，以及**任何无法解析的值——比如 `GLM-5.3-Flash$max` 这样的裸名称——都会静默地取会话模型**。没有显式档位时，子 agent 的 effort 跟随会话当前的 effort；ZCode 与 Claude Code 把它钉为 `high`（用户决定 2026-12-01），Codex 的 toml 不设置。ZCode 的钉定在 2026-12-11 改指 `account:bigmodel-individual-coding-plan/GLM-5.3-Flash$high`（主机上已没有 `bigmodel-api` 这个 provider），当日已在全新会话中验证：五个孪生定义各做一次无工具探针全部完成，`model_usage`（查法见下文）里最新的 `query_source='subagent'` 行全部写的是预期的 `provider_id`/`model_id` 与 `variant=high`；该测量不覆盖 Codex 一侧。agent 定义在会话启动时只读取一次，所以钉定的修改要到下一个会话才生效：账号、钉定或档位有任何变更后，在全新会话里跑一次无工具探针，并在 ZCode 本地的 `~/.zcode/cli/db/db.sqlite` 的 `model_usage` 表里确认（查私有副本——先把 `db.sqlite`、再把 `db.sqlite-wal` 复制到一个临时目录；对在线库以 `?immutable=1` 打开会忽略 `-wal` 文件）新的 `query_source='subagent'` 行写的是预期的 `provider_id`/`model_id` 与 `variant`。钉定可以写 ZCode 里配置的任何账号，不限于会话所用的账号；账号不再配置时会以 provider-not-found 明确报错——绝不用它换一个意外的 `inherit`。历史、测量与探针记录：`.agents/notes/zcode-model-pin.md`（notes 目录被 git 忽略，所以是本地文件）。

| 任务类别 | 默认 agent | 模式 |
| --- | --- | --- |
| 已确认方案下的代码编辑步骤组（refactor 阶段 2）——默认执行者 | `fvm-implementer` | 串行，写入范围互不重叠 |
| 整个 diff 的结构/风格审查（仅阶段 3）——默认审查者 | `fvm-reviewer` | 可并行 |
| 过文档门槛的文档更新（阶段 4） | `fvm-docs` | 串行 |
| 构建 / ctest / 绑定 / OpenFOAM 日志排查（按触发条件启动） | `fvm-test-triage` | 可并行 |
| 回答单一具体问题的只读事实查证（按触发条件启动） | `fvm-explorer` | 可并行 |

**代码编辑默认与父直接例外**——阶段 2 的每个步骤组都由 `fvm-implementer` 执行；阶段 1 的方案标出每组的执行者，并为父 agent 自己执行的任一组记一行理由。父 agent 自己改代码只限于：**琐碎的机械改动**（不含设计内容且只改几行：一行 ctest 注册、一次重命名、一处 docstring 修正）、重试之后仍然**派生失败**（失败与回退记入方案）、或针对该组的**用户指示**。下面三条规则让这个默认做法保持安全：

- **设计留在父 agent**：公式、符号/下标约定、边界处理以及每一个调用点都由方案定死、由简报携带；方案没覆盖到的细节是一个 stop-and-report 问题，而不是由子 agent 决定。简报携带设计，不携带最终代码——代码由子 agent 来写。
- **发现的问题交回子 agent**：父 agent 门禁审查发现的缺陷、对 stop-and-report 问题的答复，都排队发回同一个 `fvm-implementer` 会话；只有在琐碎改动规则下，父 agent 才自己打补丁。
- **延迟是已接受的成本**：一次往返有实测的下限——约 40 s，外加父 agent 侧约 1k token 的协调开销；十月的基准测试（`.agents/notes/fvm-implementer-benchmark.md`）也发现小改动上父 agent 直接做更快；用户仍然选择子 agent 执行，为的是执行跑在 flash 模型上、父 agent 的上下文留给设计与审查。不要拿这个基准测试来重新讨论这件事。

**文档门槛**——改动触及 >= 3 个文件、或 >= 2 个文件且 >= 100 行变更、或把同一模式应用到 >= 3 个调用点时，由 `fvm-docs` 执行阶段 4 的更新；否则父 agent 直接做，并记一行理由。文档门槛衡量的是改动量——只读 agent 用下面的触发条件（属于政策内的正常委派，绝不算越过门槛）。

**只读触发条件**——`fvm-explorer`：>= 2 个相互独立的只读问题铺开并行，同时父 agent 推进关键路径（阶段 1 制定方案是自然的时机）；或者是一次全文件 / 跨模块 / 多文档的扫读（> 约 150 行），而只有提炼出的结论重要；阻塞性的问题由父 agent 直接做，求解器敏感的数值设计阅读要读第一手（头文件、签名、窄行窗）。`fvm-test-triage`：结构化报告（`first_error` / `tail` / `summarize_log`）不是一看就懂，而完整日志或多轮排查会淹没父 agent 的上下文，排查与父 agent 的工作并行，或阶段 2 的熔断规则把卡住的步骤组转到这里；单一且明显的失败、直接从报告就能读出来的，由父 agent 直接做。每次只读派发的收益都必须大过固定开销；拿不准时父 agent 直接做——对代码编辑，默认方向相反（见上文）。

**持久会话模式**——一个已确认的方案对应一个持久的 `fvm-implementer` 会话：只派生一次，带上步骤组概览加第一份简报；后续各组以排队消息喂入；下一组开始前审查每组的 diff（先 `git diff --stat`，再看涉及的 hunk）；方案完成后关闭——绝不逐组重新派生。给 flash 子 agent 全新的上下文和自包含的简报，绝不用 `fork_context`（它会继承父 agent 的模型和整个上下文）；每个子 agent 做完就关闭（已完成的 agent 仍占着并发名额）。

**审查者规则**——`fvm-reviewer` 是不受门槛约束的例外，也是默认审查者：每个 diff 恰好一次，审整个 diff，仅在阶段 3。provider/配额导致的派生失败，在重置后重试并记入方案；只有当用户说不必等时，才由父 agent 代替它审查。阶段 2 的门禁审查是父 agent 自己的快速一过；卡住的步骤组走熔断规则（自己排查，或经 `fvm-test-triage` 排查），绝不交给阶段 2 中途的审查者。

**简报与报告**——简报携带范围文件、接口/不变量、调用点清单、验证指令，以及子 agent 可以自行决定的琐碎细节。报告：<= 150 字（改动的文件、验证状态、偏离、风险）；长材料写到 `.agents/notes/<topic>.md`，报告只返回摘要加路径。批量试验：每条消息最多 3 个互不重叠的 porter 类步骤组，一份合并报告；否则每次门禁审查对应一份简报。

**父 agent 保留职责**——需求分析、分解、架构、数值设计决策、冲突解决、最终集成，以及对求解器敏感代码（SIMPLE/PISO、压力修正、Rhie–Chow、通量重构、边界通量逻辑）的最终审查；只有在简报携带完整设计时才可委派。flash 子 agent 遇到歧义、反复出现的测试失败、数值风险发现或跨模块改动时，要上报而不是自行决定；并行的子 agent 绝不编辑重叠的文件。

**已实测的无效手段**（没有新数据就不要重新讨论）：推理强度覆盖（A/B：40 s 对 41 s）、每组都重新派生 implementer、去掉 stop-and-report。

### Token 纪律（父 agent 上下文是稀缺资源）

- 每个父 agent 会话只跑一个 refactor 阶段；跨阶段或跨 agent 会话传递的状态走 `AGENTS.md` / `docs/`，绝不靠对话历史。
- 宁要 `fvm-explorer` 的提炼，不要父 agent 自己读整个文件；父 agent 必须读的时候，读头文件、签名或窄行窗，并在看任何完整 diff 之前先跑 `git diff --stat`。
- `build_and_test` 默认以紧凑形式报告成功（`quiet=true`）；只有在排查失败需要完整 transcript 时才传 `quiet=false`。

## 架构

- 代码组织为 `core`、`math`、`io`、`numerical` 四个模块，另有可选的 `pyfvm` 绑定，以及 `tests/` 里的 `doctest` 测试覆盖。
- 数值栈对网格通用；`Momentum`/`Pressure` 是可复用的原语，`Simple`/`Piso` 是薄驱动层。
- 严格的模块间依赖规则见下文**「命名约定」**。

完整目录布局：见 README.md 的「项目结构」节。

## 命名约定

- **严格的子命名空间**：`fvm::core`、`fvm::math`、`fvm::io`、`fvm::numerical`；每个模块有自己的 `include/` + `src/`。
- 跨模块依赖用 `using` 声明来保持简洁（例如 `math` 使用 `fvm::core::Scalar`）。要声明在**模块自己的命名空间内部**，绝不在全局作用域：全局作用域的 `using` 会把别名注入每个包含该头文件的翻译单元，掩盖缺失的 include（每个头文件必须列出它实际用到的别名），并与 Eigen/pybind11 内部实现冲突（实测：269 个 MSVC C4459 警告）。using 声明只导入一个名字——它不会把另一个命名空间嵌套进来。
- **依赖规则**：`core` → 无；`math` → core（+ Eigen）；`io` → core；`numerical` → core + math。在 `numerical` 内部：`Momentum` → Diffusion/Convection/GridOperators/TransportEquation/TimeScheme；`Pressure` → Momentum/GridOperators；`Simple`/`Piso` → Momentum/Pressure/Convection（它们持有线性求解器）。不要引入环。
- **源文件保持纯 ASCII**（MSVC C4819）；文档用中文，代码注释用英文。
- **提交信息用英文**，conventional-commit 风格（`feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:`，可加 `(scope)`）；祈使语气的主题行，句末不加句号。

## 构建说明

面向使用者的前置条件和标准的手工 CMake/CTest 命令在 README.md 的「构建与测试」节；只有在 MCP 工具不可用时才用它们。

**agent 注意：**使用 `build-and-test` MCP 工具，不要在 shell 里直接调用 `cmake`/`ctest`/`ninja`——它在 agent 沙箱**之外**运行（vcpkg 要写 `$VCPKG_ROOT`）。选项：`config` Release/Debug，`target` all/fvm_tests/pyfvm，`run` none/unit/application/all（`unit` = ctest `-LE application`，快；`application` = ctest `-L application`，需要 `python=true`；旧值 `tests` 是 `all` 的别名），`python` true/false，`quiet` true/false，`wait` true/false，`cmake_args`（可选字符串，仅 `-D<NAME>=<VALUE>` token，追加到 configure；ON 模式验证用，例如 `-DFVM_BUILD_AMGCL=ON`）（默认值：Release、all、unit、false、true、自动推断——`none`/`unit` 同步执行，`application`/`all` 后台执行）。`python=true` 会把绑定构建到单独的 `build/<config>-agent-py` 目录；那里的 ctest 也会运行 `pyfvm_tests`。在改代码的工作流里使用默认值，除非该步骤另有说明（refactor 阶段 2 的分组验证是例外；那种粒度由 `refactor-code` 技能负责）；用户直接要求构建/测试时，先确认选项。Python 算例脚本不需要逃出沙箱。

## MCP 服务器

两个项目级的 stdio JSON-RPC server（纯标准库 Python）：`build-and-test` 与 `openfoam`，注册在 `.codex/config.toml` / `opencode.json` / `.zcode/config.json` / `.mcp.json`（Claude Code），运行在 agent 沙箱**之外**——WSL 与 vcpkg 的访问正是靠这一点才可行。优先使用它们；手工兜底命令：README.md 的「构建与测试」节。harness 内部细节（文件图、环境变量、验证规则）：README.md 的「Agent 开发环境（harness）」节。

### build-and-test（`.agents/mcp/build_and_test_server.py`）

两个工具 `build_and_test(...)` 与 `test_status()` 负责配置、构建并运行分层 ctest；选项与默认值：见上文**「构建说明」**。它有意不运行任意脚本——绑定回归放在 `pyfvm_tests` 里。ZCode 的注册设置了 `FVM_MCP_SYNC_ONLY=1`（`.zcode/config.json`）：该 harness 会在解释器启动阶段卡住分离出去的后台孙进程，所以那里的每次运行都是同步执行的——`test_status` 用不上，长时间的运行会阻塞这个单线程 server 直到它结束，而当客户端的工具调用超时（约 30 s）时 server 仍会跑完，结果从 `build_and_test.log` 读取；同步的 application 运行使用 `FVM_MCP_SYNC_RUN_TIMEOUT`（默认 14400 s），而不是 unit 的 1800 s 上限。

**WSL 孪生实例**：`build-and-test-wsl` 用 WSL 的 `python3` 运行同一份脚本（`wsl.exe -e bash -lc "exec python3 .agents/mcp/build_and_test_server.py"`），用于在 CI 之前在本地复现 Linux 构建路径（例如 `-fPIC` 链接问题）。同样这两个工具，同样免审批；构建目录带 `-wsl` 后缀（或为了 ext4 的速度放在 `FVM_BUILD_ROOT` 下），异步 marker 带 `host` 字段，两个实例因此绝不会回收对方的陈旧运行。默认发行版内的前置条件：`python3`、`cmake`、`ninja`、C++ 工具链与 Linux vcpkg（环境变量 `VCPKG_ROOT`，在 `~/.profile` 中导出——`bash -lc` 永远看不到只在交互式 `.bashrc` 里的 export）；缺项属于 stop-and-report 情形，不要自行安装。

### openfoam（`.agents/mcp/openfoam_server.py`）

OpenFOAM-14 参考校验的唯一入口（结构化 JSON；参数见各工具的 schema）。除工具 schema 之外，还有三点经验：

- `run_case`——新建带时间戳的 case 目录，在后台启动 `foamRun`；该运行只在 MCP server 进程存活期间存在——运行途中绝不要重启 agent 会话。
- `summarize_log`——逐步残差表；*第二次* p 求解的 `res_p` 是判断额外的 corrector 确实在推进的指纹。
- `extract_fields`——仅支持 ascii case；`writeFormat binary` 会被拒绝。

对比纪律（完整协议：`docs/numerical.md` §对比纪律）：先钉死对比契约；先做**单步**（`end_time == dt`，`p(0,0)` + 进口 `phi/S` 达到求解器容差）；一个目录一种配置；`nCorrectors = 1` 与 `= 2` 都要跑；绝不放宽容差。

只有 `run_case` 需要用户审批——调用前先征得用户同意；`build_and_test` 与只读的 `openfoam` 工具免审批。ZCode 没有逐工具的审批机制，所以它的会话在行为上遵守这份约定。各 harness 的强制手段（OpenCode 的 shell deny、Claude Code 的 `.claude/settings.json` ask/deny 规则）与加固：README 的「Agent 开发环境（harness）」节。辅助脚本（`.agents/mcp/openfoam/`）是人工兜底。绝不修改 OpenFOAM 源码树或任何已有的 case 目录。

## 关键设计决策

只记规则；推导与证据：`docs/<module>.md`（主要是 `docs/numerical.md`）。随设计变更保持同步。

- **LinearSolver 是抽象的**（`createEigenBiCGSTAB` / `createEigenCG` / `createEigenSparseLU` / `createEigenBiCGSTABILUT`）；`makeLinearSolver(cfg)` 按正交的 `backend` × `method` 组合分派（method 另有仅 eigen 可用的 `"bicgstab_ilut"`；未知组合抛 `invalid_argument`，amgcl 一族在 OFF 构建上会在 method 检查之前抛 `runtime_error`）。使用方：pyfvm 的单系统入口，以及自 5.3-1 起的 `Simple`/`Piso`——动量用 `solverConfig`，压力用 `pressureSolverConfig`，两者是独立的字段；不设置 = 与旧的硬编码工厂逐位一致，并且压力不再继承 `solverConfig` 的容差（仓库内所有示例都显式设置它）。AMGCL 后端位于 `FVM_BUILD_AMGCL=ON` 开关之后（`createAmgclCG` / `createAmgclBiCGSTAB`，overlay port `ports/amgcl`，TU 级 `AMGCL_NO_BOOST`）；Hypre 仍只是子类 + 工厂层面的练习。**SparseMatrix 封装 Eigen**，只暴露 `insert`、`finalize`、`native()`（`docs/math.md`）。
- **网格抽象是 face-first 的**：`fvm::core::Mesh` 暴露统一的内部面/边界面 id 与 patch 拓扑；`CartesianMesh` 与 `UnstructuredMesh` 实现它；单元保持 cell-centered。数值代码只看得到 `const Mesh&`——`src/numerical` 不得包含 `CartesianMesh.h`——而 `CartesianMesh` 保留它的结构化便捷层（`docs/core.md`）。
- **网格/通量约定是相对 owner 定义的**：`S` 从 owner 指向外侧；内部面上 `phi > 0` 表示 owner→neighbour，边界上的 `phi` 取 owner 向外的方向；patch 顺序保持为 east/north/west/south（0/1/2/3）；结构化 VTK 输出用 `.vti` ImageData，非结构化用 `.vtu` UnstructuredGrid（节点数 3/4/其他 → VTK 类型 5/9/7；场名做 XML 转义）（`docs/core.md`）。
- **双表示回归纪律**：`makeStructuredMesh` + `tests/test_mesh_dual.cpp` 锁定几何、算子、耦合动量装配以及端到端 SIMPLE 的等价性（`docs/numerical.md` §4.3a）。
- **SU2 网格输入是严格的、且按 marker 排序**：`io::readSu2` 把 2D SU2 ASCII 文件映射到 `MeshInput`，并把拓扑校验委托给 `UnstructuredMesh`；marker 在文件中的顺序就是 patch 顺序，每一种不合约的变体都会被拒绝（`docs/io.md`）。
- **装配是累加的**：`assembleDiffusion`/`assembleConvection` 向 `(A, b)` 累加而不清零；`assembleTransport` 负责完整装配，返回一个未 finalize 的 `EquationSystem`（`docs/numerical.md`）。
- **通量是一等公民**（OpenFOAM 的 `phi`）：装配器接收 `FaceFluxField`，绝不接收速度场；用 `interpolateCellVelocityFlux` 或 `computeMassFlux` 构造它（`docs/core.md`）。
- **源项遵循 Patankar 约定**：按单位体积的 `S(phi) = Sc + Sp*phi`，`Sp <= 0` 由异常强制（`docs/numerical.md`）。
- **`SolverConfig::tolerance` 是相对残差** `|Ax-b|/|b|`；BiCGSTAB 封装把 Eigen 的容差按 `|b|` 缩放，并自己检查收敛——绝不依赖 `solver.info()`（`docs/math.md`）。
- **SIMPLE（同位网格 + Rhie–Chow）**：Gauss 形式的压力源项 `sum_f p_f S_f`；松弛后的对角项从已 finalize 的矩阵副本读取；`d = V/a_P` 插值到面并投影到 `S_f` 上；持久面通量先用无压的 `phiHbyA` 覆盖，再原地修正；逐面的 `C`/`Cb` 只推导一次，按面存储，由修正步读回（`docs/numerical.md` §Pressure）。
- **压力方程是针对绝对压力装配的**：`A p = b`，`b = -sum_f outward(phiHbyA_f) + sum_Dirichlet C_b p_b`——右端项符号写错会形成正反馈并导致发散（`docs/numerical.md`）。
- **边界面通量与内部面同源**：边界上的 `phiHbyA` 用无压的 `uHat`（或 Dirichlet 速度值），`p_b` 进入右端项，压力项随后再作用到通量上——那里绝不用 `uStar`（`docs/numerical.md`）。
- **纯 Neumann 压力使用参考单元消元**：去掉单元 0 并钉住 `p_0 = p_old(0)`（保持 CG 的 SPD 性）；封闭域在入口处必须通过 `checkFluxCompatibility`；`correctPressure` 在每个 corrector 上都对 `phiHbyA` 重新平衡（`docs/numerical.md`）。
- **时间积分是隐式 theta 格式**（`TimeTerm{rho, dt, scheme}`；`dt <= 0` 表示稳态）；ddt 项位于共享动量算子内部，`solveSimple` 传入 `TimeTerm{}`（`docs/numerical.md` §TimeScheme）。
- **瞬态动量要求 `relaxation == 1`**；ddt 对角项 `rho V/dt` 是 `a_P` 的一部分，所以 `d = V/a_P` 在瞬态下是一致的（`docs/numerical.md`）。
- **`correctPressure` 用*未松弛*的已解压力重构通量与速度**（`u = uHat - d grad(p_solved)`，物理的 p 边界条件）：存储的 `p` 可以是松弛过的，而速度取完整的修正；没有 `cumulativeVelocityCorrection` 开关，也没有顺序约束（`docs/numerical.md` §修正与收敛判据）。
- **SIMPLE/PISO 复用同一个预测/修正（predictor/corrector），并且 PISO 必须在 corrector 之间刷新 Rhie–Chow 数据**：第一个之后的每个 corrector 之前都要 `refreshUHat(pred, velocity)`；`solvePiso` 拒绝 `nCorrectors < 2`（`docs/numerical.md` §Piso）。
- **逐面边界值经 `valueAt(face)` 解析**：`setValues(patch, type, values)` 按 `mesh.patchFaces(patch)` 的遍历顺序把值散写到一个按全局面索引的存储里（O(1) 查找）；`valueAt` 返回逐面值，否则回退到 patch 常量，所以默认路径与之前逐位一致。Dirichlet 值是面值 phi_b，Neumann 值是面法向导数 d(phi)/dn；BC 类型仍是 patch 级的，每个边界使用方（散度/LSQ 梯度、对流的边界速度与入口右端项、扩散边界右端项、压力的 phiHbyA 与 C_b*p_b）都经 `valueAt` 读取（`docs/numerical.md` §BoundaryCondition）。
- **非正交/偏斜修正默认开启，并且在笛卡尔网格上恒为零**：扩散交叉项 `X = gamma*(k·G)` 只进右端项（矩阵对称性/SPD 不变，不做边界修正）；压力用 `crossP = rho*(dUf*R.x*S.x + dVf*R.y*S.y)`，每个 corrector 做 `nNonOrthogonalCorrectors+1` 次求解，且只有最后一个子迭代写通量；偏斜修正只作用于 Central 对流与内部质量通量插值；修正梯度由 LSQ 梯度提供。`nonOrthSplit` 总是选择内部的 `(alpha,k)` 组合（默认 `MinimumCorrection`，可选 `OverRelaxed`）；`nonOrthogonalDiffusion` 只控制显式交叉项（扩散 `X` 与压力 `crossP`）。两种内部 split 只有在 `G·d = Δφ`（LSQ 精确的线性场）时才严格一致；否则它们的固定点相差 O(h²)。边界在两种模式下都保持 over-relaxed，因为边界没有显式补全项。Dirichlet-p 的边界系数 `C_b` 是 over-relaxed 的（`rho*(dU*Sx^2 + dV*Sy^2)/max(S.delta, 0.05|S||delta|)`），与扩散边界的 `beta_f` 一致；在非正交网格上，单步对照只在 corrector 数收敛时才有意义（中间状态依赖于 split，`docs/numerical.md` §斜交网格对照）。在旋转正交网格上，只要 `dUf != dVf`，压力 `crossP` 就保留一个各向异性补全项，所以绝不要因为 `maxNonOrthogonality ≈ 0` 就跳过它（那里扩散 `X` 与偏斜项恰好为零，`docs/numerical.md` §压力方程）。各驱动器通过 `meshQualityWarning` 发出警告（非正交角 > 70°，偏斜度 `|s|/|d| > 1`），并拒绝负的 `nNonOrthogonalCorrectors`（`docs/numerical.md` §4.3c）。

## 下一阶段（Phase 6）

路线图（唯一出处）：见 README.md §路线图 → Phase 6。本节只跟踪执行进度——不要在这里复述路线图。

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

已登记、未立项：

- Re 参数化涡街 ROM 的补救已于 2026-12-14 交付（定常性护栏、定常两成员配置 {100,120}、sweep 默认秩 32，`docs/rom.md` §Re 参数化 ROM → 补救）；仍未解决的：M2 的尾段误差 0.0438（原轨迹门③ 0.0174 的 2.5 倍；M1 的 0.0083 已达）、Re 覆盖收窄到 100–120（更密锚点是后续候选）、M2 的 `r_p` 敏感性与 FOM 快照缓存。那里如实未达的门槛（门 3）、6.5c M2 中的（轨迹 vs M1、成本）以及 cavity ROM 中的（门 4）都记录在文档里，没有重新定义。
- 针对任意时变 BC 的通用边界项因子分解（6.5b 计划中的 D1 项只以单一已知参数的形式交付，`parameter_fn`）。
- 单步低于 10 ms 的 ROM：需要攻克 M1 的共同地板（场重构 + 导出装配），超出了 M2 “只改 `Pressure.cpp`”的边界。
- 条件触发候选：ROM 分析 MCP；meshgen MCP 自 Phase 5 起未变。
