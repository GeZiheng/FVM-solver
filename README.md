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
- ROM（Phase 6，`python/rom/`）：快照契约 v1、POD/exact DMD、Galerkin ROM（预测性压力投影 / M1 压力入基 / M2 约化压力解）、Re 参数化 ROM（涡街瞬态与方腔定态）、定常性护栏与 FOM 快照缓存；核心仅 numpy，不 import `pyfvm`。非侵入式 POD-NN（Phase 7.1，`python/rom/nn/`，PyTorch 为可选依赖，惰性 import）。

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
                           core, no pyfvm import), rom/nn/ (non-intrusive POD-NN, optional
                           PyTorch, lazily imported), overlay-ports/python3 (empty vcpkg port:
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

- **4.1 非定常项 + PISO**：隐式 theta 时间格式（二阶精度已验证）、瞬态输运、共享 `Momentum`/`Pressure`/`GridOperators` 原语与 `solvePiso`；与 OpenFOAM-14 的对照与结论见 [`docs/numerical.md`](docs/numerical.md)。
- **4.2 `pyfvm` Python bindings**：pybind11 snake_case API + numpy 零拷贝视图；算例脚本在 `python/examples/`，契约测试为 `pyfvm_tests`；细节见 [`docs/python.md`](docs/python.md)。
- **4.3 任意网格输入与非正交修正（a–c）**：face-first mesh abstraction 双表示（`CartesianMesh`/`UnstructuredMesh`）、SU2 reader + `.vtu` 输出、非正交/偏斜修正 + LSQ 梯度 + 可选 split；斜交梯形 NS 的 OpenFOAM 对照在 NC=8 时 L2 `4.5e-4`（[`docs/numerical.md`](docs/numerical.md)）。Gmsh reader 搁置（SU2-first；重启时共享 `MeshInput` 映射层）。
- **4.4 Application tests（阶段 A–B）**：cavity Re=100/400/1000（Ghia）、平面 Poiseuille、Stokes 振荡平板、后向台阶 Re=50/100、圆柱 Re=20/40（SU2 → `UnstructuredMesh` → SIMPLE → `.vtu`）；ctest `-L application` 共 8 项。

当前测试基线（计数、按构建模式门控的细节）见 [`docs/tests.md`](docs/tests.md) 的「测试基线」。

### Phase 5（2026-11-01 商定，已交付）

按 5.1 → 5.2 → 5.3 顺序执行，已全部交付；✅ 条目只保留完成标记，设计要点与证据见各条目所引的 `docs/` 章节：

- ✅ **5.1 `BoundaryField` 逐面 Dirichlet 值（Option B）** — 按面 Dirichlet 值进入装配与压力边界系数，解锁空间变化 BC（Taylor–Green 精确解、抛物线入口）。先行——5.3 多数算例依赖它。设计要点见 [`docs/numerical.md`](docs/numerical.md) §BoundaryCondition。
- ✅ **5.2 AMGCL 线性求解后端** — `FVM_BUILD_AMGCL=ON` 默认关闭、既有 CI 不变。选型依据（vs Hypre）、overlay port 与工厂细节见 [`docs/math.md`](docs/math.md)。
- **5.3 更大规模/复杂算例**（按复杂度递增）：
  1. ✅ 方腔 Re=3200 @ 256×256（Ghia 对照；AMG vs BiCGSTAB-ILUT 性能 showcase——性能数据记录进 [`docs/numerical.md`](docs/numerical.md)，CI 只断言正确性）；
  2. ✅ 圆柱 Re=20/40 稳态改矩形域 `[-10,25]×[-10,10]`（O-4 多块生成器，`polar_ogrid` 退役；对 Fornberg / Dennis & Chang 带重校准）— 2026-11-10 完成；网格研究、文献锚偏移讨论与 **Re=20 核心加密稳定性边界**见 [`docs/numerical.md`](docs/numerical.md) 圆柱节；
  3. ✅ 后向台阶 Re=389 充分发展（抛物线）入口（Armaly 1983 上带）— 2026-11-10 完成；Armaly 约定 `μ=2/389` 对齐后实测 x_r/h=8.10（2D 文献簇 8.2–8.6 / 实验 7.9），n=16→24 漂移 0.09%；
  4. ✅ 斜网格抛物线入口 Poiseuille（等截面斜切通道、两端逐面抛物线速度 + 全 Neumann 解析压力）— 2026-11-03 随 5.1 提前完成；实测斜面 Dirichlet-p 的 `Cb` 无补全偏移，见 [`docs/numerical.md`](docs/numerical.md)；
  5. ✅ Taylor–Green 涡（瞬态 PISO、精确 BC、64²→128²→256² 网格收敛验证二阶精度）— 2026-11-10 完成；固定小 dt 下 64²→128² 实测空间阶 2.31；时间方向受 dt²/h 类混合项限制不单调（不断言），误差分解矩阵见 [`docs/numerical.md`](docs/numerical.md)；
  6. ✅ 圆柱 Re=100 卡门涡街（同矩形域生成器，瞬态 PISO + Central；断言 St（文献带 ≈0.164–0.167）、Cd_mean、Cl 振幅；ctest 跑缩短版，完整收敛研究由脚本参数承担）— 2026-11-10 完成；CI 缩短版实测 St=0.159 / Cd_mean=1.369 / Cl_amp=0.351 全落 2D 文献簇。

大算例（方腔 256²、涡街）标 `application` 但不进 `application_default`，保护默认 CI 时长。

Deferred/rejected：`examples/` per-case 可执行文件、JSON case 配置、按模块拆分 CMakeLists/tests/docs（条件同前）。meshgen MCP server 仍是条件触发候选（`mesh_su2` 成长为小型网格库且出现跨会话需求时再做薄封装）。修正限制器与边界显式补全按 [`docs/numerical.md`](docs/numerical.md) 登记的触发条件执行。

### Phase 6（2026-11-12 商定）：ROM

6.1 起按序交付，6.5b 为部分交付；执行状态（交付日期、证据位置）见 [`AGENTS.md`](AGENTS.md) 的「进度台账」→ Phase 6：

- ✅ **6.1 ROM 快照导出 + POD/DMD 离线管线** — `python/rom/` 包（`SnapshotCollector`/版本化 npz 快照契约 v1、均值中心化 POD、exact DMD、可选绘图；核心仅 numpy，不 import pyfvm）+ `test_rom.py` 7 用例（自动进 `pyfvm_tests`，TG 冒烟端到端）+ 探索驱动脚本 `taylor_green_rom.py`/`vortex_shedding_rom.py`（不注册 application 层）；C++ 内核与 CMake 零改动。DMD St 只诊断不断言；契约与算法细节见 [`docs/rom.md`](docs/rom.md)，脚本用法见 [`docs/python.md`](docs/python.md)。
- ✅ **6.2 pyfvm 绑定 A/b → 侵入式 Galerkin 离线投影** — `pyfvm.assemble_momentum`（稳态/瞬态装配以 COO 三元组返回，避免 scipy 硬依赖；C++ 内核零改动）；theta 分离恒等式 $A_{\mathrm{tr}} = \theta\,A_{\mathrm{sp}} + \mathrm{diag}(\rho V/\mathrm{dt})$ 由契约测试锁定，设计与证据见 [`docs/rom.md`](docs/rom.md)（2026-11-13 完成）。
- ✅ **6.3 在线 ROM 积分（RK4）与对照 FOM 轨迹验证** — `python/rom/galerkin.py`（`GalerkinRom`：u/v 独立 POD 基、稠密 SPD $M_r = \Phi\,\mathrm{diag}(\rho V)\,\Phi^{\top}$、显式 RK4、oracle pressure 注入口）+ 双变体驱动 `taylor_green_galerkin.py`（零压 vs oracle 精确压力）+ 诊断驱动 `vortex_shedding_galerkin.py`（只诊断不断言）+ `test_rom.py` 4 用例；C++ 内核零改动。核心结论：TG 16² 单步一致性 0.0067，oracle 变体稳定在 FOM 离散地板（0.0091，oracle|FOM=0.0065），零压变体误差线性漂移（T=0.3→0.182、T=1.0→43%，对 dt_rom/4 与 32² 网格不变）——确认为结构性压力泄漏，预测性压力投影留作候选；实测与设计见 [`docs/rom.md`](docs/rom.md)（2026-11-13 完成）。
- ✅ **6.4 预测性压力投影 ROM（2026-11-14 完成）** — `pyfvm.pressure_projection` 绑定（冻结场上一次稳态压力修正 = PISO 单 corrector 压力半步，C++ 内核零改动）+ `GalerkinRom` 投影模式（逐 stage 经 pressure 注入口供入投影压力；瞬态对角变体 `projection_dt` 覆盖 Pe≫2 稳态对角不定的场合）。TG 16² 泄漏降 ~8×（零压 0.182 → 投影 0.0229，接近 oracle 地板 0.0091）；Re 参数化 ROM 已于 2026-11-24 交付（见下方 ✅ 条目）。设计/机制/证据见 [`docs/rom.md`](docs/rom.md) §压力响应的演进。
- ✅ **6.5a 装配去重（2026-11-15 完成）** — `pressure_projection` 融合入口（`return_systems=True`：一次稳态装配同时供投影与残差算子导出，C++ 数值内核零改动），ROM 轨迹与去重前**逐位一致**（契约测试锁定）；投影变体每步成本 −16~30%（TG 相对 FOM 6.62×→4.81×），dt_rom 放大 4× 无精度损失（4×dt_rom 后 ≈1.2× FOM）。成本表与 dt_rom 曲线见 [`docs/rom.md`](docs/rom.md) §压力响应的演进。
- **6.5b 离线预计算降阶算子（2026-11-16 部分交付，验收熔断）** — 零压降阶右端 Central 下严格二次、离线机器精度复原（留出 1.4e-13；分级扰动采样解决低维吸引子设计欠定），`PrecomputedGalerkinRom` 纯 numpy 0.2 ms/步；但**仿射压力闭包在涡街极限环长视界失稳**（T=250 于 t≈2.25 发散；dt 减半失稳时刻不变、闭包关闭即稳定、岭收缩/子空间投影仅延后 223→822→~4400 步——机制为常数雅可比离流形外推正反馈）。基础设施保留（docstring 声明 UNSTABLE、仅诊断用），回退路线立为 6.5c。失败形态定量与裁决见 [`.agents/plans/phase6-5b-offline-reduced-operators.md`](.agents/plans/phase6-5b-offline-reduced-operators.md) 变更记录与 [`docs/rom.md`](docs/rom.md) §后续批次。
- ✅ **6.5c M1 压力入基 ROM（2026-11-17 完成）** — `pyfvm.pressure_projection_from_fields` 绑定（外部 Rhie–Chow 场直调 `correctPressure`，C++ 数值内核零改动，同输入同方程 3.6e-12/8.4e-14）+ 单元场系数精确重构（a_P 仿射/r_np 二次，留出 1.1e-12）+ `ReducedPressureRom` 逐 stage 全量压力解（源项 g₀+G·Ψᵀ(p−p̄)；两处 D3 修订：压力基取投影解快照、g₀ 必须作用）。涡街 T=250：err|FOM 尾 20% 均值 **0.0087**（投影 0.0021、零压 0.1173）、St **0.1600**（FOM 0.1593，与投影一致）、std(a₁) **2.646**（投影 2.668）、**15000 步全程稳定**（闭包 225 步发散的对照）；成本 67–106 ms/步 = 1.5–2.3× vs 投影（154–175），残差成本即全量压力解。机制与证据见 [`docs/rom.md`](docs/rom.md) §压力响应的演进。
- ✅ **6.5c M2 约化压力解（2026-11-18 完成，两项门槛如实未达并文档化）** — `correctPressure` 可选导出面 `PressureSystemExport*`（唯一触 `Pressure.cpp` 的改动；导出**未消元** N×N 第一遍系统、默认路径逐位不变——均值中心化 POD 测试空间自行消去纯 Neumann 零空间，一条契约统一两族 BC）+ 绑定 `pressure_projection_from_fields(return_systems=True)` + `ReducedPressureRom(reduced_solve=True)`（`A_r = Ψ A_p Ψᵀ`、`b_r = Ψ(b_p − A_p p̄)`、r_p×r_p 稠密解、COO 模式缓存）。涡街 T=250（r=16、r_p=16）：err|FOM **0.0040**（M1 0.0087）、St **0.1600**（FOM 0.1593，与 M1 四位一致）、15000 步稳定、成本 **29.5 ms/步 = M1 的 2.0×**；**轨迹门（vs M1 ≤1e-3 → 实测 7.3e-2，r_p=24 上探 2.3e-2，地板=crossOut 状态依赖+Galerkin-vs-L² 累积而非截断单项——两轨迹在同一极限环上）与成本门（<10 → 29.5，逐 stage 地板=场重构+C++ 导出+numpy 投影）未达，裁定与分解见 [`docs/rom.md`](docs/rom.md) §压力响应的演进（M2 小节）；执行记录：[`.agents/plans/phase6-5c-m2-reduced-pressure-solve.md`](.agents/plans/phase6-5c-m2-reduced-pressure-solve.md)。
- ✅ **验证算例扩容（2026-11-20 完成）** — Stokes 振荡板（纯 Neumann 真实算例 + 时变 BC + 近满降阶）与后向台阶启动瞬态（定态吸引子 + 分离流 SU2 几何）补齐 ROM 验证的中间形态；顺势落地 6.5b 登记的 **D1 边界参数机制**（γ(t)=cos(ωt) 作为已知坐标并入二次拟合：离线 `parameter_samples`/`parameter_bc` 贯穿采样侧、在线 `parameter_fn` 逐 stage 求值，默认路径逐位不变——Re 参数化 ROM 的最小实例）；机制排序完整谱：Stokes 四变体同档（∇p≈0 仅剩离散泄漏）、BFS 零压失锁（err 1.91）而投影/M1/M2 全部恢复（err ~0.024、x_r 偏差 ≤0.44%）；执行期发现投影变体的 RK4 稳定边界（2.5–5× FOM dt）与 holdout 度量细化（消失分量伪影）；证据见 [`docs/rom.md`](docs/rom.md) §验证算例扩容，执行记录：[`.agents/plans/phase6-rom-validation-cases.md`](.agents/plans/phase6-rom-validation-cases.md)。
- ✅ **Re 参数化 ROM（2026-11-24 完成，6.4 登记项收尾）** — ν = 1/Re 复用 γ 机制的单一已知坐标槽位（`parameter_mu`：value→μ、与 `parameter_bc` 恰好其一配对；rhs 对 (a, ν) 二次多重线性 → 联合二次设计机器精度复原，零 C++/绑定改动），驱动 `vortex_shedding_galerkin.py` 的 `--re-sweep`/`--re-target` 在多个 Re 上联合拟合（union POD 基）、held-out 插值 Re 在线推进；sweep {80,100,120} → target 110（coarse、T=250、r=16、r_p=32、M1+M2）：15000 步双变体稳定、rhs 级插值 2.2e-4、ROM St 0.1600 vs FOM 0.1640（−2.4%）；**轨迹门（err 尾段 ≤2× 固定 Re 基准 0.0087）如实未达 ~11×**（实测 0.1986；2026-12-03 诊断：ROM 幅值单调衰减到 FOM 的 75%，成因是联合 POD 基——Re=80 窗口前段的瞬态污染（主导）与插值 Re 的极限环分辨不足（残余），原"幅值正确""频率锁 Re≈100 锚"的结论已撤回，见 [`docs/rom.md`](docs/rom.md) §幅值衰减与成因）；rp16 发散教训：三吸引子压力流形使 r_p=16（能量 0.9901）于 t≈120 发散、sweep 流程默认 r_p=32（长视界验证不可省）。机制与证据见 [`docs/rom.md`](docs/rom.md) §Re 参数化 ROM；执行记录：[`.agents/plans/phase6-re-parametrized-rom.md`](.agents/plans/phase6-re-parametrized-rom.md)。**可视化产物（2026-11-26）**：sweep 流程支持 `--frames`（`reparam_` 前缀的成对 `.vtu`）并总是导出系数/误差与频谱 CSV，证据运行重跑复现——见 [`docs/rom.md`](docs/rom.md) §Re 参数化 ROM。
- ✅ **cavity 定态 Re 参数化 ROM（稳态 ROM，2026-12-03 完成，门④如实未达）** — `python/examples/cavity_galerkin.py`：POD 基取自一族稳态 FOM 解（共用网格 + npz 缓存，SIMPLE 迭代上限 6000），ν 经 `parameter_mu` 进联合拟合，定态用阻尼牛顿作为降阶稳态右端的零点求出，预测式协议（初值取相邻 sweep Re 态的 log-Re 插值，target 的 FOM 不参与）；128² sweep {100,200,400,800,1600,3200} → target 1000：target 相对 L2 速度误差 **7.75e-3**（可表示性地板 3.76e-3、直接插值相邻 FOM 态 1.65e-2），六条验收门 1/2/3/5/6 通过、门④（≤2×地板）超出 3%；零 C++/绑定/`rom` 包改动，`.vti` + CSV 产物在 `output/cavity_galerkin/`。设计与证据见 [`docs/rom.md`](docs/rom.md) §cavity 定态 Re 参数化 ROM；执行记录：[`.agents/plans/phase6-rom-visualization-cavity-re.md`](.agents/plans/phase6-rom-visualization-cavity-re.md)。
- ✅ **Re 参数化涡街 ROM 补救（2026-12-14 完成）** — 驱动 `--re-sweep` 流程新增**定常性护栏**（每个 sweep 成员与 target 运行采集后，力系数历史按 6 块对照末块的 Cl 幅值 / Cd 均值 / 周期，偏离超过 `--stationarity-tol`（默认 2%）即非零退出，不进入拟合——检测 + 拒绝，不自动裁剪；数值逻辑在纯 numpy 的 `python/rom/limit_cycle.py`，含 7 个单测）、sweep 流程 `--rank` 默认 32、对照表新增 `amp%` / `period%` / `envelope` 与 `FOM proj.` 行。证据配置改为定常两成员 sweep {100,120} → target 110（coarse、T=250、r=32、r_p=32、M1+M2）：原配置在 Re=80 即被拒（首块幅值 −24.80%）；幅值比 **98.6% / 97.9%**（旧基 75.6%）、包络 **1.000**、周期偏差 +0.09% / +0.36%；err|FOM 尾段 **M1 0.0083**（过原轨迹门③ 0.0174）、**M2 0.0438**（门③的 2.5 倍，来自约化压力解多出的周期偏差所累积的相位）。代价：Re 覆盖自 80–120 收窄到 100–120，r=32 的推进成本 155.4 / 112.9 ms/步；更密锚点、M2 的 `r_p` 敏感性、FOM 快照缓存三项已由补救二批承接（见下条）。复现旧证据须 `--rank 16 --stationarity-tol 0`。机制与证据见 [`docs/rom.md`](docs/rom.md) §Re 参数化 ROM → 补救；执行记录：[`.agents/plans/phase6-re-param-remedy.md`](.agents/plans/phase6-re-param-remedy.md)。
- ✅ **Re 参数化涡街 ROM 补救二批（2026-12-19 完成）** — 承接补救一批留下的三项未决（[`docs/rom.md`](docs/rom.md) §Re 参数化 ROM → 补救）。**FOM 快照缓存**交付：`python/rom/fom_cache.py`（纯 numpy）+ `--re-sweep` 流程 opt-in 的 `--fom-cache`——缓存文件 = 契约 v1 npz + 力系数历史三键，键 = (Re, grid, dt, T, 快照节拍, 力系数节拍, rho) + `cache_version`，读语义只有命中 / 未命中 / 报错（不静默重算），升版规则钉死"改数值必升版"；保真对照：R2 证据配置冷 / 热启动的过滤后 stdout 均与 R2 日志 41 行逐行相同，实测 R2 配置冷启动 143 min → 热启动 70 min。**`r_p` 敏感性**：`r_p`=64 补救证据配置上 M2 的原轨迹门③（M1 0.0048、M2 0.0100 均 ≤ 0.0174，A1–A3 保持）。**更密锚点**（R2 协议下 Re=90 被护栏拒绝 → 改 T=300、窗口 [150,300]、`r_p`=64；Re=80 纳入后可作成员）：三个 held-out target（95 / 105 / 85）的幅值 / 周期 / 包络门全过，但轨迹门未稳定通过（95 上 M1 未过、105 与 85 上各有一变体未过），**覆盖声明不写**；`r_p`=128 的三条诊断表明它**不是一般性的补救**（只在 95 上把两个变体都带过门），但让 M1 与 M2 彼此吻合——剩余误差为两者共有，指向 r=32 的速度联合基。机制、表格与逐门裁决见 [`docs/rom.md`](docs/rom.md) §Re 参数化 ROM → 补救二批；执行记录：[`.agents/plans/phase6-re-param-tail.md`](.agents/plans/phase6-re-param-tail.md)。
- **未立项候选**（补救二批登记，2026-12-19）：速度基秩 `r` 的敏感性（`r_p`=128 诊断指向的共同剩余误差）、五成员基在 95 / 105 上的表现、逐成员 end-time、「只推进 M2」的开关——明细见 [`docs/rom.md`](docs/rom.md) §后续批次与已知问题。
- **条件触发候选**（Phase 6 后续工作，出现稳定跨会话需求时再立项）：**meshgen MCP**（`mesh_su2` 薄封装，条件同上文 Phase 5 登记项）；**ROM 分析 MCP**（`python/rom/` 的 POD/DMD/快照分析工具封装；含长运行的 `generate_snapshots` 类工具须按 `run_case` 的后台运行/审批语义设计；出现稳定跨会话需求时再评估）。

### Phase 7（2026-12-14 登记）：神经 ROM 与神经算子

首批（7.1 非侵入式 POD-NN）已于 2026-12-21 交付；其余四个方向保持候选。方向复用 Phase 6 的快照契约 v1（`u/v/p` + `cx/cy`），PyTorch 作为可选依赖（惰性 import，不进入 `python/rom/` 核心与默认 CI 门控）：

- ✅ **7.1 非侵入式 POD-NN（方腔定态 Re → a，2026-12-21 完成）** — 复用现有 POD 基，MLP 学习 log2 Re → POD 系数（`python/rom/nn/`，PyTorch 可选、惰性 import，不解任何方程）；驱动 `cavity_pod_nn.py` 与 `cavity_galerkin.py` 同基（17 点 Re 加密族）、共享 FOM 缓存，该加密族同时是 cavity 定态 ROM 门④（[`docs/rom.md`](docs/rom.md) §cavity 定态 Re 参数化 ROM）的探针。128²、17 点族 → held-out target 1000，r=16（预登记）：靶点误差 **3.555e-3**（中位）、地板 7.612e-5、插值基线 4.216e-3、同基 Galerkin M1 7.593e-3——门 1 / 3 如实未达、2 / 4 / 5 通过；r=8（诊断）：3.333e-3 对同基 Galerkin M1 3.222e-3（相差 3%）、门 3 通过；LOO 15 / 15 折优于插值。门④探针结论：cavity 门④原未达是**稀疏族效应**（同一秩 r=5：六点族 2.06× → 17 点族 1.58×）；密族上默认秩规则 `族大小 − 1` 失效，**秩须按能量截断**（登记为候选）。机制、验收门与证据见 [`docs/rom.md`](docs/rom.md) §非侵入式 POD-NN。
- **非线性流形（Autoencoder + 隐空间动力学）** — 以卷积/图自编码器替代线性 POD，压低强对流或宽 Re 范围下的可表示性地板。
- **物理 + 神经网络混合闭包** — 保留 M2 的二次算子与椭圆压力求解框架，仅用轻量网络学习截断模态闭包或跨 Re 残差修正，规避 6.5b 已证实的纯数据外推发散风险、守住长视界稳定性。
- **2D FNO（规则网格原型）** — 面向笛卡尔算例（方腔、对流-扩散、Taylor–Green、Stokes 等）的稳态或单步神经算子，优先在稳态/快算例上对照 POD-Galerkin 的离线样本成本、精度与毫秒级推理耗时；多步滚动需关注离散守恒性与长期漂移。
- **非结构网格神经算子（DeepONet / Geo-FNO / GNO）** — 覆盖圆柱涡街（O-4）与后向台阶（L 形）等 SU2 非结构算例：DeepONet 可直接消费快照中的 `(cx, cy)` 坐标，Geo-FNO 学习到规则域的坐标变形，GNO/MeshGraphNet 需接入网格邻接拓扑；须权衡长时程 FOM 采样成本。

## Agent 开发环境（harness）

本仓库的 agent harness 由三个项目级 MCP server 组成：`build-and-test`、`build-and-test-wsl` 与 `openfoam`。三者都运行在 agent 沙箱之外，这是 WSL 与 vcpkg 操作无需逐次提权就能工作的原因。`build-and-test-wsl` 用 WSL 的 `python3` 启动**同一份** `build_and_test_server.py`（`wsl.exe -e bash -lc "exec python3 .agents/mcp/build_and_test_server.py"`），用于在本地复现 Linux 构建路径（如 CI 才会暴露的 `-fPIC` 链接问题）。使用时机与审批规则见 [`AGENTS.md`](AGENTS.md) 的「构建说明」与「MCP 服务器」小节（工具参数以各工具的 schema 为准），对比纪律见 [`docs/numerical.md`](docs/numerical.md) §对比纪律。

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
- `build-and-test-wsl` 的前提在 WSL 默认发行版内：`python3`、`cmake`、`ninja`、C++ 编译器与 Linux vcpkg（env `VCPKG_ROOT`，须在 `~/.profile` 导出——`bash -lc` 看不到 `~/.bashrc` 交互守卫后的 export）；仓库须位于 Windows 盘符下（`wsl.exe` 把 cwd 翻译为 `/mnt/<drive>/...`）。其构建目录为 `build/<config>-agent[-py]-wsl/`（与 Windows 实例隔离，异步 marker 带 `host` 字段互不误回收；无 `host` 字段的旧格式 marker 视为异宿主、不回收）；可选 env `FVM_BUILD_ROOT` 把构建根移到 WSL ext4（`/mnt/<drive>` 上构建偏慢），此时 `log_path` 为绝对路径。
- `FVM_OF_ALLOWED_ROOTS` 是冒号分隔的绝对 WSL 路径，用于扩大 `run_case` 允许的 `template`/`root` 根；候选路径在 WSL 内经 `realpath` 规范化，符号链接与 `..` 无法逃逸。该检查不是 TOCTOU-free 的；威胁模型是混淆的 agent，不是本地竞争者。
- 工具副作用：`build_and_test` 写 `build/<config>-agent[-py]/`（WSL 实例写 `build/<config>-agent[-py]-wsl/`，或 `FVM_BUILD_ROOT` 下的同名目录；异步模式另写 `ctest_async.log` 与 `mcp_ctest.json`，无 `host` 字段的旧格式 marker 视为异宿主、不回收），`run_case` 在 WSL 中创建 case 目录并启动 `foamRun`，其余工具全部只读。ascii-only 限制见 [`AGENTS.md`](AGENTS.md) 的「MCP 服务器」小节。
- `build_and_test` 返回结构化 JSON：成功含 `ok`/`config`/`build_dir`/`stage`/`tests`/`report`；失败附 `first_error`（按 CMake > ninja `FAILED:` > MSVC `error C<n>` > `error:` > ctest 的优先级取首行）、截断的 `tail` 与 `log_path`——完整未截断 transcript 只写入构建目录的 `build_and_test.log`。`run=application/all` 默认后台执行（`wait=false`，规避客户端 ~300s 工具调用超时）：立即返回 `stage=test-async`，随后轮询 `test_status` 直到 `finished`/`timeout`/`stale`，终态字段与同步路径同构。`run=application` 默认跑 `application_default` 标签子集（5 条，成员在 `CMakeLists.txt`，与 CI 默认一致）；`full=true` 跑整层，或用 `tests` 正则传给 `ctest -R`（子串匹配需 `$` 锚定；空匹配经 `--no-tests=error` 显式失败；与 `full` 互斥）。
- `build_and_test` 另有可选参数 `cmake_args`（字符串，默认空）：仅接受 `-D<NAME>=<VALUE>` 形式的 token（空白分隔、逐个校验），合法则追加到 cmake configure 命令末尾，非法 token 直接报错——ON 模式选项（如 `-DFVM_BUILD_AMGCL=ON`）的验证通道。
- ZCode 侧 `.zcode/config.json` 给 Windows 实例设了 `FVM_MCP_SYNC_ONLY=1`：server 一律同步执行，不起后台 ctest（原因见 `.agents/mcp/build_and_test_server.py` 中 `SYNC_ONLY` 处的注释：该 harness 会把脱离的后台孙进程卡在解释器启动处，请求期内的子进程不受影响），因此 `test_status` 没有可轮询的对象。同步运行会超出客户端约 30 s 的工具调用超时：客户端报 `timed out after 30000ms`（2026-12-18 实测，`build_and_test(Release, python=true, run=unit)`，ctest 实际 44 s），**这不是失败**——server 在沙箱外照常跑完，结果落在 `build/<config>-agent[-py]/build_and_test.log`，读 ctest 汇总行（`100% tests passed, 0 tests failed out of N` 与 `Total Test time`）即可，不要重跑；需要等待时用只读的循环检查该行。
- `run_status` 的状态为 `running` / `finished` / `failed` / `stale` / `unknown`；`stale` 表示启动器进程已死且没有 `.exitcode`（例如 server 重启），需要重跑 case。启动器 PID 记录在 case 目录的 `.launcher_pid`（`kill -0` + `/proc/<pid>/cmdline` 含 case 路径双重校验，防 PID 复用）。
- 审批模式记录在 `.codex/config.toml`：当前仅 `run_case` 需要审批；`build_and_test`（含 WSL 实例）免批（副作用仅限仓库内 `build/`、`FVM_BUILD_ROOT` 覆盖指定的构建根与各自 vcpkg 缓存，且持久 implementer 工作流依赖无人工介入的中间编译检查），`openfoam` 的只读工具默认免批；三个只读子 agent（fvm-explorer/fvm-reviewer/fvm-test-triage）的 toml 另有"禁调 `build_and_test`/`run_case`"的指令。OpenCode 侧在 `opencode.json` 对齐同一契约：V2 `permissions` 数组中 `openfoam_run_case` 为 `ask`、其余 openfoam 工具走默认放行，shell 规则 deny 一切 `cmake`/`ctest`/`ninja`/`fvm_tests` 直调（强制走 `build-and-test` MCP 工具）。ZCode 侧在 `.zcode/config.json` 注册同一组 server 并自动连接，但没有 per-tool 审批与 shell deny 机制：`run_case` 需确认改由 AGENTS.md 的行为约定承担（ZCode 会话中调用 `run_case` 前先征得用户同意），shell 直调 cmake/ctest 的禁令同样以 AGENTS.md 指令为准。Claude Code 侧在 `.claude/settings.json` 用 permissions 强制同一契约：`mcp__openfoam__run_case` 为 `ask`（ask 优先于 allow），`build-and-test`（含 WSL 实例）的全部工具与 openfoam 六个只读工具为 `allow`，直调 `cmake`/`ctest`/`ninja`/`*fvm_tests*` 的 Bash 与 PowerShell 命令为 `deny`。Antigravity 侧通过工作区插件 `.agents/plugins/fvm-harness/hooks.json` + `hooks/pre_tool_guard.py`（`PreToolUse`）对齐同一契约：`run_command` 直调 `cmake`/`ctest`/`ninja`（含复合命令与引号路径）或含 `fvm_tests` 返回 `deny`，`call_mcp_tool`（lazy）与 `mcp_*`（eager）两种形态下命中 `openfoam` `run_case`（含插件前缀 `fvm-harness_openfoam`）返回 `force_ask`，其余工具放行。
- openfoam 字段映射假定结构网格：`nx*ny` 必须等于网格单元数，`grid[j][i] = cell j*nx+i`，面通量从 OpenFOAM 的 owner→neighbour 约定转换到本项目的 `+x/+y` 约定。
- Claude Code 侧的三处差异：`.mcp.json` 注册的 server 首次使用须在会话里批准一次（`claude mcp list` 即使在会话里已批准后仍可能显示 Pending approval，连接状态以会话内 `/mcp` 为准），`permissions.allow` 在工作区信任后生效；主会话里超过两分钟的 MCP 调用自动转为后台任务，结果以任务通知返回（子 agent 内的调用保持阻塞），server 单线程，重复调用只会排队重跑；两个 build server 因此注册 `timeout: 21600000`（毫秒）——Claude Code 对 stdio server 默认 30 分钟无响应即按空闲中止，而 server 在构建/测试期间不发 progress，per-server `timeout` 同时是空闲判定下限与单次调用硬上限，取 6 h ≥ server 自身同步路径上限之和（env 300 s + configure 1800 s + build 1800 s + 同步 application 14400 s），保证总由 server 先返回结构化结果。
- Antigravity 侧的差异：工作区插件 `.agents/plugins/fvm-harness/` 中的 MCP server 会自动加插件前缀命名（实测为 `fvm-harness_build-and-test`、`fvm-harness_build-and-test-wsl`、`fvm-harness_openfoam`）；`mcp_config.json` 仅接受 `command`/`args`/`cwd`/`env`/`disabled`/`variables`（不支持 `type`/`timeout`），三者统一设 `"cwd": "../../.."` 解析到仓库根，且不设 `FVM_MCP_SYNC_ONLY=1`（保持 `run=application/all` 后台异步 + `test_status` 轮询）；`agents/fvm-*.md` 不写第三方 `model:`/`effort:` frontmatter，由父 agent 在调用 `invoke_subagent` 时通过 `Model="flash"` 选择轻量档位（Orchestrator 模式下阶段 2 由执行模型直接改代码，不叠套 `fvm-implementer`，只读与文档子 agent 仍按需委派做上下文/权限隔离）；Antigravity 单条规则文件上限为 24,000 字节，`AGENTS.md` 须保持在 24 KB 以内以免末尾被静默截断。
- ZCode 模型钉定探针验证：ZCode 的钉定在 2026-12-11 改指 `account:bigmodel-individual-coding-plan/GLM-5.3-Flash$high`（主机上已没有 `bigmodel-api` 这个 provider），当日已在全新会话中验证五个孪生定义各做一次无工具探针全部完成，`model_usage` 中最新 `query_source='subagent'` 行均写入预期的 `provider_id`/`model_id` 与 `variant=high`（该测量不覆盖 Codex 一侧）。agent 定义在会话启动时只读取一次，账号、钉定或档位变更后须在全新会话跑一次无工具探针，并在 ZCode 本地的 `~/.zcode/cli/db/db.sqlite` 的 `model_usage` 表核实（查私有副本——先把 `db.sqlite`、再把 `db.sqlite-wal` 复制到临时目录；对在线库以 `?immutable=1` 打开会忽略 `-wal` 文件）。钉定可写 ZCode 已配置的任意账号，账号失效时以 provider-not-found 报错；历史与探针记录见 `.agents/notes/zcode-model-pin.md`。

### 手工验证

harness 自身还没有自动化测试（计划覆盖字典解析器、`extract_fields` 重映射、`of_log_summary.py` fixture，以及一个 CI job）。当前手工验证：

```powershell
python -m py_compile .agents\mcp\build_and_test_server.py .agents\mcp\openfoam_server.py .agents\mcp\openfoam_fields.py
# 纯函数冒烟：直接导入模块，不需要 WSL
python -c "import sys; sys.path.insert(0, r'.agents/mcp'); import openfoam_fields, openfoam_server; print('import ok')"
# Claude Code 侧
python -m json.tool .mcp.json > $null; python -m json.tool .claude\settings.json > $null
claude plugin validate .claude\agents
claude plugin validate .claude\skills
claude mcp list                    # 项目 server 可能显示 Pending approval，连接状态以会话内 /mcp 为准
# 子 agent 实际模型：会话内 /tasks 的行，或 %USERPROFILE%\.claude\projects\<project>\<session>\subagents\agent-*.meta.json 的 model 字段
# Antigravity 侧
python -m json.tool .agents\plugins\fvm-harness\plugin.json > $null; python -m json.tool .agents\plugins\fvm-harness\mcp_config.json > $null; python -m json.tool .agents\plugins\fvm-harness\hooks.json > $null
python -m py_compile .agents\plugins\fvm-harness\hooks\pre_tool_guard.py
```

marker 宿主隔离自检（伪造异宿主 running marker，确认本宿主忽略）：

```powershell
python -c "import sys, json; sys.path.insert(0, r'.agents/mcp'); import build_and_test_server as b; d=b.REPO_ROOT/'build'/'probe-agent-wsl'; d.mkdir(parents=True, exist_ok=True); (d/'mcp_ctest.json').write_text(json.dumps({'state':'running','host':'wsl'}), encoding='utf-8'); print('foreign marker ignored:', b._find_running_marker() is None)"
```

build-and-test 的分层与异步路径（`run=unit` 同步、`run=application` 后台 + `test_status` 轮询、并发启动拒绝、未轮询句柄回收、`stale` 检测）通过 stdio JSON-RPC 驱动脚本手工验证，脚本不入库（位于 gitignored 的 `build/` 下）。

真实数据回归：对一个已有 case（如 16x16 的 `mcptest_*`）以 `nx=ny=16` 运行 `extract_fields`，要求零警告。

### 扩展规则

- 新的 MCP 工具与其 schema 一起加进所属 server；可复用的 OpenFOAM 文本解析放进 `openfoam_fields.py`，且必须保持无 WSL/subprocess/I/O，以维持可单测性。
- server 保持纯标准库 Python、stdio 上的换行分隔 JSON-RPC；`.codex/config.toml`、`opencode.json`、`.zcode/config.json`、`.mcp.json` 与 `.agents/plugins/fvm-harness/mcp_config.json` 注册的入口（`python .agents/mcp/<server>.py`）必须始终可用。
- harness 源码仅 ASCII；面向 agent 的文档跟随所在文件的语言（中文以外的术语保留英文）。

### 已知局限 / 计划项

- 只读子 agent 的本地命令受沙箱约束，但 MCP 工具在沙箱外运行；Codex 侧已通过 toml 指令禁调 `build_and_test`/`run_case`（软约束），硬性的 per-agent 工具白名单待 Codex 机制验证后再引入。ZCode 侧已通过 `.zcode/agents/*.md` 的 `tools: [Read, Bash]` 白名单硬性裁剪（MCP 工具与写工具均不可见），Bash 只读语义仍靠 agent 指令约束。
- `build-and-test-wsl` 首次 vcpkg 引导在慢网络下可能超过 configure 的 1800s 超时（实测：vcpkg 自带的 Linux cmake ~62MB 直连 ~8KB/s 即触发）。该引导是一次性的，且文件可预置：在 Windows 侧（有代理）下载同名文件放入 `~/vcpkg/downloads/` 即被 vcpkg 按 SHA 校验直接采用（本次的 cmake/doctest/eigen/pybind11/patchelf 均以此方式完成）；`VCPKG_DOWNLOADS` 亦可指向共享缓存。已缓存后 WSL 构建与 Windows 同量级。
- Claude Code 侧同理：`.claude/agents/fvm-*.md` 的 `tools: Read, Grep, Glob, Bash` 白名单硬性裁剪（MCP 与写工具不可见），Bash 只读语义仍靠 agent 指令约束。shell deny 中 `*fvm_tests*` 是子串匹配（与 `opencode.json` 的 `*fvm_tests*` 相同），会连带拦下命令文本里含该字样的任何 Bash 命令（包括提到 `pyfvm_tests` 的；Read/Grep 工具不受影响）；Bash/PowerShell deny 只匹配命令文本，路径形式或 `sh -c` 包裹不受限，不是安全边界。
- Antigravity 侧同理：只读子 agent 通过 `tools: [read_file, run_command]` 硬性剥离写工具与 MCP，只读 `run_command` 语义靠简报约束；工作区 `PreToolUse` hook（`pre_tool_guard.py`）在脚本异常、超时或非严格 camelCase JSON 输出时会 **fail open**（放行），且同样只检查 `CommandLine` 文本（不构成安全沙箱边界）；子 agent 的 `fvm_tests` 子串检查同样会拦下含该字样的 `run_command`。

## 文档索引

- [`docs/core.md`](docs/core.md) — core 模块：基础类型、mesh abstraction 与 field/flux 表示。
- [`docs/math.md`](docs/math.md) — math 模块：sparse matrix assembly 与 linear solver backends。
- [`docs/io.md`](docs/io.md) — io 模块：`.su2` 网格输入（`readSu2`）与 VTK `.vti`/`.vtu` 输出。
- [`docs/numerical.md`](docs/numerical.md) — numerical 模块：规则速查、算子、SIMPLE/PISO 设计与 OpenFOAM cross-check 结论。
- [`docs/python.md`](docs/python.md) — `pyfvm` bindings：机制、API、约定与测试分工。
- [`docs/tests.md`](docs/tests.md) — 测试层：ctest 三层架构、注册点、分层验证粒度、测试基线与已知坑。
- [`docs/rom.md`](docs/rom.md) — ROM：快照契约 v1、POD/exact DMD、Galerkin ROM 与压力响应的演进（投影 → M1 压力入基 → M2 约化压力解）、Re 参数化 ROM（涡街瞬态与方腔定态，含补救一批 / 二批）、非侵入式 POD-NN（Phase 7.1）、已验证结论与后续候选。
- 代码约定与 agent 工作流见 [`AGENTS.md`](AGENTS.md)。
