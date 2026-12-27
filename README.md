# FVM-solver

这是一个面向学习的 2D FVM 求解器，支持 structured 与 unstructured polygon mesh，并通过统一的 `Mesh` 接口提供 dual mesh representations。数值 operator 都是 mesh-generic（接收 `const Mesh&`），底层使用 Eigen-backed sparse solvers。

求解器实现了 incompressible Navier–Stokes 的 steady SIMPLE 与 transient PISO，采用 collocated grid 和 Rhie–Chow interpolation；scalar transport 支持隐式 theta-scheme。对流输入统一使用持久化的 `FaceFluxField`（`phi`）。算例通过可选的 `pyfvm` Python bindings（pybind11、numpy-interop）以脚本方式编写；项目不再提供 C++ demo executable。

## 功能特性

- 2D FVM：支持 structured 或 unstructured polygon mesh；dual mesh representations 隐藏在同一个接口之后。
- mesh-generic numerical operators：核心数值装配代码只依赖抽象 `Mesh` 接口。
- Eigen-backed sparse solvers：提供 sparse matrix assembly 和多种线性求解器后端。
- incompressible Navier–Stokes：steady SIMPLE 与 transient PISO，基于 collocated grid 与 Rhie–Chow interpolation；斜交网格支持 non-orthogonal diffusion/pressure correction、可选择的内部 non-orthogonal split（minimum / over-relaxed）、skew-corrected interpolation 与 LSQ gradients。
- transient scalar transport：隐式 theta-scheme。
- flux-first 数据模型：持久化 `FaceFluxField`（`phi`）是 assembler 的唯一对流输入。
- Python 算例脚本：通过可选 `pyfvm` bindings 编写；没有 C++ demo executable。
- ROM（Phase 6，`python/rom/`）：快照契约 v1、POD/exact DMD、Galerkin ROM（预测性压力投影 / M1 压力入基 / M2 约化压力解）、Re 参数化 ROM（涡街瞬态与方腔定态）、定常性护栏与 FOM 快照缓存；核心仅 numpy，不 import `pyfvm`。非侵入式 POD-NN（Phase 7.1，`python/neural/`，PyTorch 为可选依赖，惰性 import）。

## 项目结构

```text
src/
  core/                — Types (Scalar/Index/Vector/Point2/IndexSpan)
    Mesh.h               — abstract face-first Mesh base (unified face ids, patches)
    CartesianMesh.h/.cpp — uniform 2D implementation + structured convenience API
    UnstructuredMesh.h/.cpp — polygon mesh from MeshInput + makeStructuredMesh
    MeshGeomCache.h/.cpp — cached interpolation/diffusion/non-orthogonality coefficients
    Field.h/FluxField.h  — mesh-generic ScalarField/VectorField (cell-centered) and
                           FaceFluxField (single per-face phi array, header-only)
  math/                — SparseMatrix (triplet assembly over Eigen), LinearSolver (abstract +
                         Eigen CG / BiCGSTAB / BiCGSTAB-ILUT / SparseLU factories)
  io/                  — readSu2 (.su2 mesh input) + writeVti/writeVtu (.vti/.vtu output)
  numerical/include/    — mesh-generic APIs (operators and drivers take const Mesh&)
    BoundaryCondition.h  — BCType{Dirichlet,Neumann} + mesh-backed BoundaryField
    GridOperators.h      — cellGradient (generalized Gauss), leastSquaresGradients
    Diffusion.h          — -div(gamma grad phi) assembly from MeshGeomCache
    Convection.h         — div(F phi) from FaceFluxField; ConvectionScheme{Upwind,Central};
                           flux constructors interpolateCellVelocityFlux / computeMassFlux;
                           initializeMassFlux (+ hasDirichletPressure), checkFluxCompatibility
    TransportEquation.h  — steady conv-diff-source assembly + assembleTransientTransport (theta)
    TimeScheme.h         — TimeScheme{Euler,CrankNicolson}, TimeTerm (header-only)
    Momentum.h           — MomentumAssembly, assembleMomentum, MomentumPrediction,
                           predictMomentum, refreshUHat
    Pressure.h           — CorrectorResult, correctPressure
    Simple.h / Piso.h    — driver configs/results; solveSimple / solvePiso
  numerical/src/         — the implementations above. Momentum.cpp holds the Rhie-Chow data
                           (computeUHat -> uHat = H/a_P, d = V/a_P); Pressure.cpp holds the
                           absolute-pressure equation, reference-cell elimination and the
                           flux/U/p reconstruction.
tests/                   — doctest: mesh, unstructured, su2_reader (SU2 format
                           contract), mesh_dual (Cartesian vs
                           makeStructuredMesh equivalence), field, flux, linalg, diffusion,
                           convection, transport, transient (time order), simple
                           (Poiseuille, cavity Re=100), piso (impulsive Couette,
                           transient Poiseuille), vtk_writer
python/                  — pyfvm bindings (optional, -DFVM_BUILD_PYTHON=ON): pyfvm.cpp (pybind11
                           layer, snake_case API), _path.py (sys.path bootstrap), examples/
                           (19 case/driver scripts + shared helpers _common.py and mesh_su2.py;
                           per-script guide in docs/python.md), tests/ (test_pyfvm.py =
                           binding-contract tests, test_rom.py = ROM pipeline tests,
                           test_pod_nn.py = POD-NN tests; all run as the ctest entry
                           pyfvm_tests), rom/ (offline + online ROM pipeline: snapshot npz
                           contract v1, POD, exact DMD, Galerkin ROM with the projection /
                           precomputed / pressure-basis / reduced-pressure variants,
                           limit-cycle stationarity diagnostics, FOM snapshot cache; numpy-only
                           core, no pyfvm import), neural/ (neural ROMs and neural operators,
                           Phase 7: non-intrusive POD-NN, PyTorch optional and
                           lazily imported; may use rom, never imported by rom),
                           overlay-ports/python3 (empty vcpkg port:
                           link against system Python)
ports/                   — vcpkg overlay port for amgcl (header-only, locked 1.5.0 +
                           SHA512, depends only on eigen3; linked when FVM_BUILD_AMGCL=ON)
docs/                    — module docs (Chinese): core.md, math.md, io.md, numerical.md,
                           python.md, rom.md, tests.md
```

## 构建与测试

### 前提

- CMake >= 3.20
- vcpkg
- Ninja

需要在环境中准备好：

- `VCPKG_ROOT` — vcpkg 安装目录。
- `Path` — 必须包含 `ninja.exe` 所在目录。

这两项应在启动 agent 之前配置为持久 Windows 环境变量；已经运行的 agent 不会感知其后的变更。

### C++ 构建与测试

```powershell
cmake -B build -S . -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

### Python bindings（可选）

启用 `-DFVM_BUILD_PYTHON=ON` 后会添加 `pyfvm` module 与 `pyfvm_tests` ctest entry：

```powershell
cmake -B build/release-py -S . -G Ninja "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DCMAKE_BUILD_TYPE=Release -DFVM_BUILD_PYTHON=ON
cmake --build build/release-py
ctest --test-dir build/release-py --output-on-failure
```

pyfvm 测试与算例脚本运行时依赖 numpy：`python -m pip install -r python/requirements.txt`。

其中 application 算例精度回归可用标签单独运行：

```powershell
ctest --test-dir build/release-py -L application --output-on-failure
```

binding 的 vcpkg feature、overlay port、解释器版本锁定与产物定位机制见 [`docs/python.md`](docs/python.md)。

### AMGCL 线性求解后端（可选）

追加 `-DFVM_BUILD_AMGCL=ON`（默认 OFF）会启用 AMGCL 线性求解后端：新增 `createAmgclCG`（压力类 SPD）/ `createAmgclBiCGSTAB`（动量类非对称）两个工厂（编译定义 `FVM_HAVE_AMGCL`），依赖经仓库内 overlay port `ports/amgcl/`（`vcpkg-configuration.json`）接入；OFF 构建不执行任何 amgcl 接线，既有 CI 行为不变。Python 侧经 `SolverConfig` 两个正交字段选择：`backend`（`"eigen"` 默认 | `"amgcl"`）× `method`（`"bicgstab"` 默认 | `"cg"`）。

### 运行算例

```powershell
python python/examples/<name>.py
```

## 示例

基础算例与解析基准算例运行后 vti/vtu 写到 `python/examples/output/<算例名>/`，与当前工作目录无关；瞬态算例（Couette、Stokes、Taylor–Green、涡街）在非测试模式另输出多帧序列 `<stem>_0000.<ext>…`（ParaView 按文件序列打开即得流场演化动画），默认约每 50 步一帧、长算例自动拉伸封顶 ~50 帧；其中 Stokes、Taylor–Green、涡街三个脚本可用 `--frames-every K` 调整（0 关闭），Couette 固定输出 3 帧：

- **convection_diffusion.py**：单位方域稳态对流-扩散。无散度回流速度场（流函数 ψ = sin(πx)·sin(πy) 派生），γ = 0.01（Pe ~ 100），西墙 T=1、东墙 T=0、南北绝热。演示 `solve_transport` 与 numpy 填场。
- **cavity.py**：顶盖驱动方腔流 `--re {100,400,1000,3200}`（默认 100；Re≤400 用 64×64，Re=1000 用 128×128，Re=3200 为 256×256 大算例，SIMPLE + Central）；对照 Ghia et al. (1982) 中心线基准并报告 L∞/L2，`--test` 执行精度断言。输出 `cavity_re<Re>.vti` 可在 ParaView 看主涡与角隅二次涡。
- **impulsive_couette.py**：瞬态 Couette 启动（PISO，ν=0.1，dt=0.005 × 100 步到 t=0.5），与精确 Fourier 级数解对比打印误差；逐步调用模式下输出 3 帧序列（t=0/0.25/0.5）展示边界层成长。
- **poiseuille.py**：平面 Poiseuille 通道（L=10/H=1、Re=20、320×32，SIMPLE + Central；入口速度 Dirichlet、出口压力 Dirichlet 0），检验充分发展抛物线剖面与压降斜率。
- **stokes_oscillating.py**：Stokes 第二问题振荡平板（顶板速度 `cos(ωt)`，PISO Euler），在周期稳态后对照半无限域解析剖面；附带逐步调用与长调用等价性检查。非测试模式输出帧序列（默认每 50 步）。
- **piso_nonortho_channel.py**：4.3c 梯形收缩通道单步 PISO 算例，用于复现非正交/skewness 修正对照；`--no-corrections` 关闭修正，`--correctors N` 调整 corrector 数。

## 依赖

- `eigen3` — sparse linear algebra
- `doctest` — unit testing (header-only)
- `pybind11` — Python bindings (optional; only via the vcpkg `python` manifest feature when `FVM_BUILD_PYTHON=ON`)
- `amgcl` — AMG-preconditioned linear solver backend (optional; only linked when `FVM_BUILD_AMGCL=ON`, via the in-repo overlay port `ports/amgcl/` — version locked 1.5.0 + SHA512, depends only on `eigen3`)

## 路线图

### 已完成

Phase 1–3 为路线图之前的基础：Phase 1 项目骨架（`Mesh`/`Field` 数据定义、基于 Eigen 的线性方程组求解、VTK 输出后处理）；Phase 2 动量方程组装（对流/扩散/边界条件离散格式）；Phase 3 SIMPLE 循环与 OpenFOAM 风格的持久面通量。

- **4.1 非定常项 + PISO**：隐式 theta 时间格式、瞬态输运、共享 `Momentum`/`Pressure`/`GridOperators` 原语与 `solvePiso`；与 OpenFOAM-14 的对照与结论见 [`docs/numerical.md`](docs/numerical.md)。
- **4.2 `pyfvm` Python bindings**：pybind11 snake_case API + numpy 零拷贝视图；算例脚本在 `python/examples/`，契约测试为 `pyfvm_tests`；细节见 [`docs/python.md`](docs/python.md)。
- **4.3 任意网格输入与非正交修正（a–c）**：face-first mesh abstraction 双表示（`CartesianMesh`/`UnstructuredMesh`）、SU2 reader + `.vtu` 输出、非正交/偏斜修正 + LSQ 梯度 + 可选 split；斜交梯形 NS 的 OpenFOAM 对照见 [`docs/numerical.md`](docs/numerical.md)。Gmsh reader 搁置（SU2-first；重启时共享 `MeshInput` 映射层）。
- **4.4 Application tests（阶段 A–B）**：cavity Re=100/400/1000（Ghia）、平面 Poiseuille、Stokes 振荡平板、后向台阶 Re=50/100、圆柱 Re=20/40（SU2 → `UnstructuredMesh` → SIMPLE → `.vtu`）。

当前测试基线（计数、按构建模式门控的细节）见 [`docs/tests.md`](docs/tests.md) 的「测试基线」。

### Phase 5（2026-11-01 商定，已交付）

按 5.1 → 5.2 → 5.3 顺序执行，已全部交付；✅ 条目只保留完成标记，各项的实测值、文献对照与设计要点见条目所引的 `docs/` 章节：

- ✅ **5.1 `BoundaryField` 逐面 Dirichlet 值（Option B）** — 按面 Dirichlet 值进入装配与压力边界系数，解锁空间变化 BC（Taylor–Green 精确解、抛物线入口）；先行——5.3 多数算例依赖它。设计要点见 [`docs/numerical.md`](docs/numerical.md) §BoundaryCondition。
- ✅ **5.2 AMGCL 线性求解后端** — `FVM_BUILD_AMGCL=ON`，默认关闭、既有 CI 不变。选型依据（vs Hypre）、overlay port 与工厂细节见 [`docs/math.md`](docs/math.md)。
- **5.3 更大规模/复杂算例**（按复杂度递增，均已交付；实测值与网格/文献对照见 [`docs/numerical.md`](docs/numerical.md) 与 [`docs/python.md`](docs/python.md)）：
  1. ✅ 方腔 Re=3200 @ 256×256（Ghia 对照；AMG vs BiCGSTAB-ILUT 性能 showcase，CI 只断言正确性）；
  2. ✅ 圆柱 Re=20/40 稳态改矩形域 `[-10,25]×[-10,10]`（O-4 多块生成器；对 Fornberg / Dennis & Chang 带重校准）——**Re=20 核心加密稳定性边界**见 [`docs/numerical.md`](docs/numerical.md) 圆柱节；
  3. ✅ 后向台阶 Re=389 充分发展（抛物线）入口（Armaly 1983 上带）；
  4. ✅ 斜网格抛物线入口 Poiseuille（等截面斜切通道、两端逐面抛物线速度 + 全 Neumann 解析压力）；
  5. ✅ Taylor–Green 涡（瞬态 PISO、精确 BC；网格收敛验证空间二阶，时间阶在固定 dt 下不单调、不断言）；
  6. ✅ 圆柱 Re=100 卡门涡街（瞬态 PISO + Central；断言 St、Cd_mean、Cl 振幅，ctest 跑缩短版）。

大算例（方腔 256²、涡街）标 `application` 但不进 `application_default`，保护默认 CI 时长。

Deferred/rejected：`examples/` per-case 可执行文件、JSON case 配置、按模块拆分 CMakeLists/tests/docs（条件同前）。meshgen MCP server 仍是条件触发候选（`mesh_su2` 成长为小型网格库且出现跨会话需求时再做薄封装）。修正限制器与边界显式补全按 [`docs/numerical.md`](docs/numerical.md) 登记的触发条件执行。

### Phase 6（2026-11-12 商定）：ROM

6.1 起按序交付，6.5b 为部分交付。交付日期见 [`AGENTS.md`](AGENTS.md) 的「进度台账」→ Phase 6；设计、机制与全部实测数字见 [`docs/rom.md`](docs/rom.md)（下列 § 指该文档的章节标题前缀）：

- ✅ **6.1 ROM 快照导出 + POD/DMD 离线管线** — `python/rom/` 包：版本化 npz 快照契约、均值中心化 POD、exact DMD（核心仅 numpy，不 import pyfvm）；驱动脚本的用法见 [`docs/python.md`](docs/python.md)。§快照契约、§POD、§DMD。
- ✅ **6.2 `pyfvm.assemble_momentum` 绑定** — 稳态/瞬态动量装配以 COO 三元组导出，供离线 Galerkin 投影；绑定契约见 [`docs/python.md`](docs/python.md)。§Galerkin ROM。
- ✅ **6.3 在线 Galerkin ROM（RK4）** — `GalerkinRom`（u/v 独立 POD 基、显式 RK4、压力注入口）；零压变体存在结构性压力泄漏，由此引出 6.4。§Galerkin ROM。
- ✅ **6.4 预测性压力投影 ROM** — `pyfvm.pressure_projection` 绑定 + `GalerkinRom` 投影模式（以 PISO 单 corrector 的压力半步逐 stage 供入投影压力）。§压力响应的演进。
- ✅ **6.5a 装配去重** — `return_systems=True` 一次装配同供投影与残差算子，ROM 轨迹逐位不变。§6.5a。
- **6.5b 离线预计算降阶算子（部分交付，验收熔断）** — 二次降阶右端与离线算子复原已交付（`PrecomputedGalerkinRom`，纯 numpy）；但仿射压力闭包在涡街极限环长视界失稳，基础设施仅保留作诊断。§6.5b。
- ✅ **6.5c M1 压力入基 ROM** — `pyfvm.pressure_projection_from_fields` 绑定 + `ReducedPressureRom` 逐 stage 全量压力解。§6.5c M1。
- ✅ **6.5c M2 约化压力解** — `correctPressure` 可选导出面（默认路径逐位不变）+ r_p×r_p 稠密约化压力解（`reduced_solve=True`）；轨迹门与成本门如实未达并文档化。§6.5c M2。
- ✅ **验证算例扩容** — Stokes 振荡板与后向台阶启动瞬态；顺势落地 D1 边界参数机制（`parameter_fn`）。§验证算例扩容。
- ✅ **Re 参数化 ROM（涡街）** — ν = 1/Re 经 `parameter_mu` 进联合拟合，`--re-sweep`/`--re-target` 做多 Re 联合基与 held-out 插值；含幅值衰减诊断、补救一批（定常性护栏、定常成员、sweep 默认秩 32）与补救二批（FOM 快照缓存 `--fom-cache`、`r_p` 敏感性、更密锚点）；可视化产物（`--frames`、CSV 导出）。§Re 参数化 ROM。
- ✅ **cavity 定态 Re 参数化 ROM（稳态 ROM）** — `cavity_galerkin.py`：一族稳态 FOM 解的 POD 基 + 阻尼牛顿求定态零点，预测式协议；门④如实未达。§cavity 定态 Re 参数化 ROM。
- **未立项候选**：速度基秩 `r` 的敏感性、五成员基在 95 / 105 上的表现、逐成员 end-time、「只推进 M2」的开关；针对任意时变 BC 的通用边界项因子分解；单步低于 10 ms 的 ROM——明细见 [`docs/rom.md`](docs/rom.md) §后续批次与已知问题。
- **条件触发候选**（出现稳定跨会话需求时再立项）：**meshgen MCP**（`mesh_su2` 薄封装，条件同上文 Phase 5 登记项）；**ROM 分析 MCP**（`python/rom/` 的 POD/DMD/快照分析工具封装；含长运行的 `generate_snapshots` 类工具须按 `run_case` 的后台运行/审批语义设计）。

### Phase 7（2026-12-14 登记）：神经 ROM 与神经算子

首批（7.1 非侵入式 POD-NN）已交付；其余四个方向保持候选。方向复用 Phase 6 的快照契约 v1（`u/v/p` + `cx/cy`），PyTorch 作为可选依赖（惰性 import；实现放在独立顶层包 `python/neural/`，不被 `python/rom/` 导入，也不进入默认 CI 门控）：

- ✅ **7.1 非侵入式 POD-NN（方腔定态 Re → a）** — 复用现有 POD 基，MLP 学习 log2 Re → POD 系数（`python/neural/`，不解任何方程）；与 cavity 定态 ROM 同基（17 点 Re 加密族，同时是 cavity 门④的探针）。门 1 / 3 如实未达。机制、验收门与证据见 [`docs/neural.md`](docs/neural.md)。
- **非线性流形（Autoencoder + 隐空间动力学）** — 以卷积/图自编码器替代线性 POD，压低强对流或宽 Re 范围下的可表示性地板。
- **物理 + 神经网络混合闭包** — 保留 M2 的二次算子与椭圆压力求解框架，仅用轻量网络学习截断模态闭包或跨 Re 残差修正，规避 6.5b 已证实的纯数据外推发散风险、守住长视界稳定性。
- **2D FNO（规则网格原型）** — 面向笛卡尔算例（方腔、对流-扩散、Taylor–Green、Stokes 等）的稳态或单步神经算子，优先在稳态/快算例上对照 POD-Galerkin 的离线样本成本、精度与毫秒级推理耗时；多步滚动需关注离散守恒性与长期漂移。
- **非结构网格神经算子（DeepONet / Geo-FNO / GNO）** — 覆盖圆柱涡街（O-4）与后向台阶（L 形）等 SU2 非结构算例：DeepONet 可直接消费快照中的 `(cx, cy)` 坐标，Geo-FNO 学习到规则域的坐标变形，GNO/MeshGraphNet 需接入网格邻接拓扑；须权衡长时程 FOM 采样成本。
- **未立项候选**：cavity Galerkin 的秩规则改按能量截断（密族上 `族大小 − 1` 失效）、POD-NN 的压力输出 / 瞬态形态 / 多维参数证据 / 门 1 的定义 / 超参权衡——明细见 [`docs/rom.md`](docs/rom.md) §后续批次与已知问题。

## Agent 开发环境（harness）

本仓库的 agent harness 由三个项目级 MCP server 组成：`build-and-test`、`build-and-test-wsl` 与 `openfoam`，都运行在 agent 沙箱之外，所以 WSL 与 vcpkg 操作无需逐次提权。使用时机与审批规则见 [`AGENTS.md`](AGENTS.md) 的「构建说明」与「MCP 服务器」小节（工具参数以各工具的 schema 为准），对比纪律见 [`docs/numerical.md`](docs/numerical.md) §对比纪律；各 harness 的强制手段细则与差异、手工验证、扩展规则与已知局限见 [`docs/harness.md`](docs/harness.md)。

harness 的单一出处分为三层：

- 委派策略（路由表、代码编辑的默认委派与父直接例外、文档门槛、父 agent 保留职责、ZCode 模型钉定）：`AGENTS.md` 的「子 agent 策略」。
- Agent runtime 行为（每个子 agent 的自我简报）：`.codex/agents/*.toml`、ZCode 移植 `.zcode/agents/*.md`（用 frontmatter `tools` 白名单替代 Codex 的 `sandbox_mode`，只读 agent 硬性拿不到 MCP 工具）、Claude Code 移植 `.claude/agents/*.md`（只读 agent 白名单 `Read, Grep, Glob, Bash`，硬性拿不到 MCP 与写工具）与 Antigravity 移植 `.agents/plugins/fvm-harness/agents/*.md`（`subagent: true`、`mainAgent: false`；只读 agent 白名单 `[read_file, run_command]` 硬性剥离写工具与 MCP，`fvm-docs` 白名单 `[read_file, edit_file, write_file]` 硬性剥离 shell 与 MCP）。
- 工作流阶段映射（哪个重构阶段委派给哪个 agent）：`.agents/skills/refactor-code/SKILL.md`；它只引用策略、不复述。

同一条规则出现在第二层即是缺陷：应更新 owning 层并让引用处指向它，而不是维护两份事实。

### 文件图

```text
.agents/mcp/
  build_and_test_server.py   — build-and-test MCP server（CMake/Ninja/ctest 封装；Windows 与 WSL 双注册）
  openfoam_server.py         — openfoam MCP server（WSL OpenFOAM-14 驱动）
  openfoam_fields.py         — 纯 ascii 解析 + 字段重映射（无 WSL、无 subprocess、无 I/O）
  openfoam/                  — make_of_case.sh、of_log_summary.py 等辅助脚本；tests/ 计划中
.agents/plugins/fvm-harness/
  plugin.json               — Antigravity 工作区插件清单（name: fvm-harness）
  mcp_config.json           — Antigravity：同一组 MCP server（cwd: "../../.."，不设 type/timeout）
  hooks.json                — Antigravity：PreToolUse 护栏入口
  hooks/pre_tool_guard.py   — 纯标准库 guard（deny cmake/ctest/ninja/fvm_tests；force_ask run_case）
  agents/fvm-*.md           — 上述五个子 agent 的 Antigravity 版（无第三方 model/effort 字段）
.agents/skills/refactor-code/SKILL.md — 四阶段代码改动工作流（中文）
.codex/config.toml          — MCP server 注册 + 审批模式
.codex/agents/*.toml        — fvm-explorer / fvm-implementer / fvm-reviewer / fvm-test-triage / fvm-docs（glm-5.3-flash）
.zcode/config.json          — ZCode：同一组 MCP server（`mcp.servers`）
.zcode/agents/*.md          — 上述五个子 agent 的 ZCode 版（GLM-5.3-Flash，frontmatter 用带账号前缀的完整模型 id 钉定；只读 agent 带 tools 白名单）
opencode.json               — OpenCode：skill 路径、同一组 MCP server、V2 permissions 数组（shell deny + run_case 审批）
.mcp.json                   — Claude Code：同一组 MCP server（两个 build server 设 timeout）
.claude/settings.json       — Claude Code：permissions（build-and-test 与 openfoam 只读工具 allow、run_case ask、shell deny）
.claude/agents/fvm-*.md     — 上述五个子 agent 的 Claude Code 版（钉定完整模型 ID 与 effort high；只读 agent 带 tools 白名单）
.claude/skills/refactor-code/SKILL.md — Claude Code 技能入口：只指向上面的 SKILL.md，不复述
```

五个 agent（Codex、OpenCode、ZCode、Claude Code、Antigravity）注册并访问同一份 server 实现；skills 五者共用 `.agents/skills/`（ZCode 与 Antigravity 原生扫描该目录；Claude Code 只扫描 `.claude/skills/`，由入口技能转指同一份文件）。

### 环境与配置要点

- `VCPKG_ROOT` 与 `Path` 中的 `ninja.exe` 必须在 agent 会话启动前就绪；前提与构建命令见上文“构建与测试”。
- `build-and-test-wsl` 的前提在 WSL 默认发行版内：`python3`、`cmake`、`ninja`、C++ 编译器与 Linux vcpkg（env `VCPKG_ROOT`，须在 `~/.profile` 导出——`bash -lc` 看不到 `~/.bashrc` 交互守卫后的 export）；仓库须位于 Windows 盘符下（`wsl.exe` 把 cwd 翻译为 `/mnt/<drive>/...`）。其构建目录为 `build/<config>-agent[-py]-wsl/`（与 Windows 实例隔离）；可选 env `FVM_BUILD_ROOT` 把构建根移到 WSL ext4（`/mnt/<drive>` 上构建偏慢），此时 `log_path` 为绝对路径。
- 工具副作用：`build_and_test` 写 `build/<config>-agent[-py]/`（WSL 实例写 `build/<config>-agent[-py]-wsl/`，或 `FVM_BUILD_ROOT` 下的同名目录；异步模式另写 `ctest_async.log` 与 `mcp_ctest.json`），`run_case` 在 WSL 中创建 case 目录并启动 `foamRun`，其余工具全部只读。ascii-only 限制见 [`AGENTS.md`](AGENTS.md) 的「MCP 服务器」小节。
- ZCode 侧 `.zcode/config.json` 给 Windows 实例设了 `FVM_MCP_SYNC_ONLY=1`：server 一律同步执行，不起后台 ctest（原因见 `.agents/mcp/build_and_test_server.py` 中 `SYNC_ONLY` 处的注释），因此 `test_status` 没有可轮询的对象。同步运行会超出客户端约 30 s 的工具调用超时：客户端报 `timed out after 30000ms`，**这不是失败**——server 在沙箱外照常跑完，结果落在 `build/<config>-agent[-py]/build_and_test.log`，读 ctest 汇总行即可，不要重跑；需要等待时用只读的循环检查该行（实测记录见 [`docs/harness.md`](docs/harness.md)）。
- 审批与强制手段遵循同一契约（`run_case` 需审批；`build_and_test` 与 openfoam 只读工具免批；禁止 shell 直调 `cmake`/`ctest`/`ninja`/`fvm_tests`），各 harness 的落地方式：
  - Codex：审批模式在 `.codex/config.toml`（仅 `run_case` 需审批）；三个只读子 agent 的 toml 另禁调 `build_and_test`/`run_case`。
  - OpenCode：`opencode.json` 的 V2 `permissions`——`openfoam_run_case` 为 `ask`，shell 规则 deny 直调。
  - ZCode：没有 per-tool 审批与 shell deny 机制，契约由 [`AGENTS.md`](AGENTS.md) 的行为约定承担。
  - Claude Code：`.claude/settings.json` 的 `permissions`——`mcp__openfoam__run_case` 为 `ask`（优先于 allow），其余 allow，直调命令 deny。
  - Antigravity：工作区插件的 `PreToolUse` hook（`.agents/plugins/fvm-harness/hooks.json` + `hooks/pre_tool_guard.py`）——直调返回 `deny`，`run_case` 返回 `force_ask`。
- 各 harness 的具体规则文本与注意事项（子串匹配、fail-open 等）见 [`docs/harness.md`](docs/harness.md) §强制手段（逐 harness）与 §已知局限 / 计划项；手工验证命令、扩展规则与逐家差异也在该文档。

## 文档索引

- [`docs/core.md`](docs/core.md) — core 模块：基础类型、mesh abstraction 与 field/flux 表示。
- [`docs/math.md`](docs/math.md) — math 模块：sparse matrix assembly 与 linear solver backends。
- [`docs/io.md`](docs/io.md) — io 模块：`.su2` 网格输入（`readSu2`）与 VTK `.vti`/`.vtu` 输出。
- [`docs/numerical.md`](docs/numerical.md) — numerical 模块：规则速查、算子、SIMPLE/PISO 设计与 OpenFOAM cross-check 结论。
- [`docs/python.md`](docs/python.md) — `pyfvm` bindings：机制、API、约定与测试分工。
- [`docs/tests.md`](docs/tests.md) — 测试层：ctest 三层架构、注册点、分层验证粒度、测试基线与已知坑。
- [`docs/rom.md`](docs/rom.md) — ROM：快照契约 v1、POD/exact DMD、Galerkin ROM 与压力响应的演进（投影 → M1 压力入基 → M2 约化压力解）、Re 参数化 ROM（涡街瞬态与方腔定态，含补救一批 / 二批）、已验证结论与后续候选。
- [`docs/neural.md`](docs/neural.md) — neural：定位与依赖规则（PyTorch 可选、依赖单向）、包结构、非侵入式 POD-NN（Phase 7.1）的数值设计、验收门与证据；Phase 7 后续方向的文档归宿。
- [`docs/harness.md`](docs/harness.md) — Agent harness：各 harness 的强制手段细则与差异、环境变量、手工验证、扩展规则与已知局限。
- 代码约定与 agent 工作流见 [`AGENTS.md`](AGENTS.md)。
