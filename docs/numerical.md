# numerical 模块说明

`fvm::numerical` 命名空间，实现标量输运方程的有限体积离散，将对流、扩散、源项和边界条件装配为线性系统 $A\phi = b$；并在此之上实现不可压缩 Navier-Stokes 方程：稳态用 SIMPLE，瞬态用 θ 时间格式 + PISO。这是求解器的数值核心。所有算子与 SIMPLE/PISO 核心均接收 `const Mesh&`，结构网格与非结构网格走同一条代码路径。

控制方程（标量输运；动量方程见 [Momentum](#momentum)；源项按单位体积给出）：

$$\nabla \cdot (\rho\mathbf{u}\phi) = \nabla \cdot (\gamma \nabla \phi) + S(\phi), \qquad S(\phi) = S_c + S_p\phi$$

对单元 $P$ 做有限体积积分后得到离散形式（$\sum_f$ 遍历 $P$ 的相邻面）：

$$\underbrace{\sum_f F_f \phi_f}_{\text{convection}} = \underbrace{\sum_f D_f (\phi_N - \phi_P)}_{\text{diffusion}} + \underbrace{(S_c + S_p \phi_P) V_P}_{\text{source}}$$

## 规则速查（求解器数值规则，自 `AGENTS.md` 迁入）

以下 11 条是改动求解器前必须知道的规则，2026-12-20 自 `AGENTS.md`「关键设计决策」逐字迁入（那里只留架构不变量与指向本节的触发指针）；每条末尾指向本文件的推导与证据。规则变更时同步更新本节。

- **源项遵循 Patankar 约定**：按单位体积的 `S(phi) = Sc + Sp*phi`，`Sp <= 0` 由异常强制（见 §TransportEquation）。
- **SIMPLE（同位网格 + Rhie–Chow）**：Gauss 形式的压力源项 `sum_f p_f S_f`；松弛后的对角项从已 finalize 的矩阵副本读取；`d = V/a_P` 插值到面并投影到 `S_f` 上；持久面通量先用无压的 `phiHbyA` 覆盖，再原地修正；逐面的 `C`/`Cb` 只推导一次，按面存储，由修正步读回（见 §Momentum 与 §Pressure）。
- **压力方程是针对绝对压力装配的**：`A p = b`，`b = -sum_f outward(phiHbyA_f) + sum_Dirichlet C_b p_b`——右端项符号写错会形成正反馈并导致发散（见 §Pressure）。
- **边界面通量与内部面同源**：边界上的 `phiHbyA` 用无压的 `uHat`（或 Dirichlet 速度值），`p_b` 进入右端项，压力项随后再作用到通量上——那里绝不用 `uStar`（见 §Pressure）。
- **纯 Neumann 压力使用参考单元消元**：去掉单元 0 并钉住 `p_0 = p_old(0)`（保持 CG 的 SPD 性）；封闭域在入口处必须通过 `checkFluxCompatibility`；`correctPressure` 在每个 corrector 上都对 `phiHbyA` 重新平衡（见 §Pressure 与 §Convection）。
- **时间积分是隐式 theta 格式**（`TimeTerm{rho, dt, scheme}`；`dt <= 0` 表示稳态）；ddt 项位于共享动量算子内部，`solveSimple` 传入 `TimeTerm{}`（见 §TimeScheme）。
- **瞬态动量要求 `relaxation == 1`**；ddt 对角项 `rho V/dt` 是 `a_P` 的一部分，所以 `d = V/a_P` 在瞬态下是一致的（见 §Momentum）。
- **`correctPressure` 用*未松弛*的已解压力重构通量与速度**（`u = uHat - d grad(p_solved)`，物理的 p 边界条件）：存储的 `p` 可以是松弛过的，而速度取完整的修正；没有 `cumulativeVelocityCorrection` 开关，也没有顺序约束（见 §修正与收敛判据）。
- **SIMPLE/PISO 复用同一个预测/修正（predictor/corrector），并且 PISO 必须在 corrector 之间刷新 Rhie–Chow 数据**：第一个之后的每个 corrector 之前都要 `refreshUHat(pred, velocity)`；`solvePiso` 拒绝 `nCorrectors < 2`（见 §Piso）。
- **逐面边界值经 `valueAt(face)` 解析**：`setValues(patch, type, values)` 按 `mesh.patchFaces(patch)` 顺序写入全局面索引存储（O(1) 查找），未设置则回退 patch 常量；Dirichlet 为面值 `phi_b`，Neumann 为 `d(phi)/dn`，BC 类型仍为 patch 级，所有边界使用方统一经 `valueAt` 读取（见 §BoundaryCondition）。
- **非正交/偏斜修正默认开启，笛卡尔网格上恒为零**：扩散交叉项 `X = gamma*(k·G)` 只进 RHS；压力用 `crossP = rho*(dUf*R.x*S.x + dVf*R.y*S.y)`，每个 corrector 做 `nNonOrthogonalCorrectors+1` 次求解，仅末次写通量；偏斜修正仅用于 Central 对流与内部质量通量插值，梯度取 LSQ。`nonOrthSplit` 选内部 `(alpha,k)` 组合（默认 `MinimumCorrection`，可选 `OverRelaxed`）；`nonOrthogonalDiffusion` 仅控显式交叉项 `X` 与 `crossP`。边界与 Dirichlet-p 系数 `C_b` 恒取 over-relaxed（与扩散 `beta_f` 一致）；旋转正交网格只要 `dUf != dVf` 仍保留各向异性 `crossP`，绝不因 `maxNonOrthogonality ≈ 0` 跳过；非正交网格单步对照须待 corrector 数收敛。驱动器在非正交角 `> 70°` 或偏斜度 `|s|/|d| > 1` 时由 `meshQualityWarning` 警告，并拒绝负 `nNonOrthogonalCorrectors`（见 §Diffusion、§Convection、§Pressure、§修正与收敛判据、§对比纪律）。

## 网格抽象与几何系数

- **红线**：`src/numerical` 不得包含 `CartesianMesh.h`；数值代码只见 `const Mesh&`。装配循环为"所有全局内部面一次 + 按 patch 遍历所有边界面一次"，不再逐单元访问东/北/西/南。
- **方向约定**：$\mathbf S_f$ 相对 owner 外向；内部 $\phi_f>0$ 表示 owner → neighbour，边界 $\phi_b$ 为 owner 外向通量。内部面矩阵贡献由 `faceOwner/faceNeighbour` 给出，不需要坐标方向假设。
- **派生几何**由 `MeshGeomCache` 提供（定义见 [core.md](core.md)）。离散中实际使用的系数及其在笛卡尔网格上的退化形式：

| 系数 | 通用公式 | 均匀笛卡尔退化 |
| ------ | ---------- | ---------------- |
| 内部扩散 $\alpha_f$ | minimum-correction（默认）：$(\mathbf S_f\cdot\mathbf d)/(\mathbf d\cdot\mathbf d)$；over-relaxed（`NonOrthSplit::OverRelaxed`，含退化下限）：$(\mathbf S_f\cdot\mathbf S_f)/\max(\mathbf S_f\cdot\mathbf d,\ 0.05\lVert\mathbf S_f\rVert\lVert\mathbf d\rVert)$，$\mathbf d=x_N-x_P$ | 两形式同为 $S_f/d_{PN}$ |
| 边界扩散 $\beta_f$ | $(\mathbf S_f\cdot\mathbf S_f)/(\mathbf S_f\cdot\boldsymbol\delta),\ \ \boldsymbol\delta=x_f-x_P$ | $S_f/d_{Pb}$ |
| 插值权重 $g_f$ | $\lVert x_f-x_N\rVert/\lVert x_P-x_N\rVert$ | $1/2$ |
| 边界质量通量 | $F_b=\rho (u_b\mathbf S_x+v_b\mathbf S_y)$ | 与旧的分量/面规则一致 |

边界速度 $u_b/v_b$ 取该 patch 的 Dirichlet 条件经 `valueAt(face)` 解析的面值；未给定时取 owner 值（零梯度）。非正交分解中的 $\mathbf k_f=\mathbf S_f-\alpha_f\mathbf d_f$ 已由扩散矩阵的隐式正交部分和显式交叉项共同使用：矩阵保持正交扩散形式，$\mathbf k_f$ 只产生进入右端的 deferred-correction 项。

## BoundaryCondition：边界条件

- `BCType { Dirichlet, Neumann }`：Dirichlet 给定边界面值 $\phi_b$；Neumann 给定外法向导数 $g = \mathrm{d}\phi / \mathrm{d}n$。
- `BoundaryField(mesh)` 按 mesh 的 patch 存储边界条件，默认全部为零通量 Neumann（$g=0$）。
- `BoundaryField::East/North/West/South` 常量仅对 `CartesianMesh` 的 patch 顺序有效（$0/1/2/3$）；非结构网格以 `patchName/patchFaces` 为准。
- `set/get` 对越界 patch 抛异常；同一 patch 上所有边界面共享一个条件。
- 逐面值 API：`setValues(patch, type, values)` 按 `mesh.patchFaces(patch)` 遍历序把 `values` 散射进全局面下标存储（`valueAt(face)` 为 O(1)）；长度不符抛 `std::invalid_argument`。
- `valueAt(face)` 先取该面的逐面值；未设置时回退 patch 常数。内部面抛 `std::invalid_argument`。未调用 `setValues` 时，`valueAt(face)` 与 patch 常数处处相等，默认装配路径零变化。
- 逐面值语义与 BC 语义一致：Dirichlet 值为该面 $\phi_b$，Neumann 值为该面外法向导数 $\mathrm{d}\phi/\mathrm{d}n$；BC type 仍是 patch 级。
- divergence、LSQ 梯度、对流边界速度与入流 RHS、扩散边界 RHS、压力 `phiHbyA` 与 Dirichlet-p 的 `C_b·p_b` 等全部边界消费点统一经 `valueAt(face)` 取值。

## GridOperators：公共离散算子

存放跨方程复用的离散算子。目前提供单元中心 Gauss 梯度（`cellGradient`）与最小二乘梯度（`leastSquaresGradients`）。GG 梯度仍被动量方程的压力梯度源与压力修正的速度重建共同使用：

$$(\nabla \phi)_{P,d} = \frac{1}{V_P} \sum_f \sigma_{Pf} \phi_f S_{f,d},\qquad
\sigma_{Pf}=\text{+1 if } P=\mathrm{owner}(f) \text{, -1 if } P=\mathrm{neighbour}(f)$$

内部面 $\phi_f$ 取线性插值 $g_f\phi_P+(1-g_f)\phi_N$（均匀网格为算术平均/中心差分）；边界面 Dirichlet 取给定值、Neumann 取 $\phi_P$（零法向梯度）。求和直接使用 $\mathbf S_f$，按 owner/neighbour 关系统一符号。

### 最小二乘单元梯度

`leastSquaresGradients` 逐单元组装 $2\times2$ 法方程。约束行按面来源加权：内部面取 $(\mathbf d_f,\phi_N-\phi_P,w=1/\lVert\mathbf d_f\rVert)$；Dirichlet 面取 $(\boldsymbol\delta_f,\phi_b-\phi_P,w=1/\lVert\boldsymbol\delta_f\rVert)$；Neumann 面给方向约束 $(\hat{\mathbf n},g_n,w=1)$。斜交网格上它比 GG 更适合构造面插值修正；非正交/skewness 修正与压力子迭代共用该算子。法方程奇异（约束共线等退化邻域）时，该单元回退 GG `cellGradient`，不抛异常。原有 GG 算子和它的既有消费方保持不变。

设计意图：把这类"任何 solver 都可能要用的网格算子"集中为公共接口（`include/`），后续如 `divergence` 等直接加入即可被其他 solver 复用。

**GG 与 LSQ 的精度分工**（2026-10-27 登记）：GG 的精度命门是**偏斜**而非非正交——面值精确时 GG 对线性场在任何网格（含非正交）都精确（散度定理），但内部面值来自两心线性插值，面心偏离插值点 $\mathbf s_f$ 时面值误差为 $\nabla\phi\cdot\mathbf s_f$，偏斜比固定时随加密**不消失**（相对误差 $O(1)$）；零偏斜的均匀剪切网格上 GG 仍线性精确。LSQ 对线性场在任意网格（偏斜/非正交/非结构）精确，光滑场 $O(h)$。因此显式修正项全部用 LSQ；速度重构沿用 GG 是**刻意的对照合同**——OpenFOAM 的重构即 `U = HbyA - rAtU*fvc::grad(p)`（`correctPressure.C:116`）走 `gradSchemes`，本项目对照 case 用 `Gauss linear`。将来偏斜网格案例若显示重构滞后，可加 `GaussLinear|LeastSquares` 选项并重新对照取证（LSQ 的收益：偏斜网格上线性精确、与修正项口径统一；代价：偏离 OF 默认合同、边界稀疏 stencil 噪声、一次额外梯度扫）。

## Diffusion：扩散项装配

装配算子 $-\nabla \cdot (\gamma \nabla \phi)$。

### 内部面：隐式正交项与显式交叉项

面扩散系数取两侧单元值的**算术平均** $\gamma_f = (\gamma_P + \gamma_N) / 2$，传导率使用几何系数：

$$D_f = \gamma_f \alpha_f,\qquad \alpha_f=\frac{\mathbf S_f\cdot\mathbf d}{\mathbf d\cdot\mathbf d}$$

在均匀笛卡尔网格上 $\alpha_f=S_f/d_{PN}$，公式精确退化为旧中心差分。对每个内部面，向矩阵插入对称四项：

```
A(P,P) += D_f      A(P,N) −= D_f
A(N,N) += D_f      A(N,P) −= D_f
```

内部面按全局编号只遍历一次，每对相邻单元恰好贡献一次。正交部分保持矩阵对称；显式非正交交叉扩散修正见下文。

4.3c 加入内部面非正交分解的显式交叉扩散，并可通过 `CorrectionOptions::nonOrthSplit` 选择 `NonOrthSplit::MinimumCorrection`（默认）或 `NonOrthSplit::OverRelaxed`。该选项**永远决定内部面 $(\alpha,k)$ 隐式对**；`nonOrthogonalDiffusion=false` 只关闭显式交叉项，不把内部系数改回 minimum。因此关闭修正 + over 是"over 隐式、无修正"的新组合。

选定 $\mathrm{Sel}\in\{\min,\mathrm{or}\}$ 后，令 $\mathbf G_f$ 为 LSQ 单元梯度的线性插值：

$$D_f=\gamma_f\alpha_{\mathrm{Sel}},\qquad
X_f=\gamma_f\,(\mathbf k_{\mathrm{Sel}}\cdot\mathbf G_f),\qquad
\mathbf k_{\mathrm{Sel}}=\mathbf S_f-\alpha_{\mathrm{Sel}}\mathbf d_f .$$

两种 split 的 $(\alpha,k)$ 由 `MeshGeomCache` 的**参数化访问器**给出（`NonOrthSplit` 枚举定义在 core，与访问器同处）：

$$\alpha_{\min}=\frac{\mathbf S_f\cdot\mathbf d_f}{\mathbf d_f\cdot\mathbf d_f},\qquad
\alpha_{\mathrm{or}}=\frac{\mathbf S_f\cdot\mathbf S_f}
{\max(\mathbf S_f\cdot\mathbf d_f,\ 0.05\lVert\mathbf S_f\rVert\lVert\mathbf d_f\rVert)},\qquad
\mathbf k=\mathbf S_f-\alpha\,\mathbf d_f .$$

即 `innerCoef(face, split)` / `nonOrthCorrection(face, split)`（默认参数 `MinimumCorrection`）；装配时传入同一个 `split`，配对关系在结构上成立。系数从 cache 已存的 $\mathbf S_f,\mathbf d_f$ 现算（约十次浮点运算，远低于周边装配成本），不再单独存储。over 的分母下限沿用 OpenFOAM mesh 级退化面防护的先例。$\mathbf G_f$ 来自调用方提供的冻结显式场 `explicitPhi`；该场未提供时 $X_f$ 保持惰性。$X_f$ 不进入矩阵，只进入右端：`b(O) += X_f`，neighbour 侧取相反符号。因此两种 split 的矩阵都是对称 Laplace 型，保持关闭显式修正时的正定性（纯 Neumann 时仍为半正定）。边界面不加交叉项：Dirichlet 的 over 型 $\beta_f$ 与 Neumann 通量公式在两种模式下都保持原状。正交网格上 $\mathbf k_{\mathrm{Sel}}=0$，$\alpha_{\min}=\alpha_{\mathrm{or}}$，从而 $X_f$ 恒为零。

### 边界面

- **Dirichlet**（$\phi = \phi_b$）：用单元中心到面中心的向量 $\boldsymbol\delta=x_f-x_P$ 构造边界传导率（笛卡尔网格上即半距 $d_{Pb}$）

  $$D_b = \gamma_P \beta_f,\qquad \beta_f=\frac{\mathbf S_f\cdot\mathbf S_f}{\mathbf S_f\cdot\boldsymbol\delta},\quad \boldsymbol\delta=x_f-x_P$$

  均匀笛卡尔网格上 $\beta_f=S_f/d_{Pb}$。$\phi_b$ 与 $g$ 均按 `valueAt(face)` 逐面解析。

  ```
  A(P,P) += D_b,   b(P) += D_b·φ_b
  ```

  即将通量 $D_b (\phi_P - \phi_b)$ 的未知部分留在矩阵、已知部分移入右端项。

- **Neumann**（$\mathrm{d}\phi / \mathrm{d}n = g$，外法向）：通量已知，整体移入右端项，不触碰矩阵：

  $$b_P \mathrel{+}= \gamma_P g S_f$$

### 矩阵性质

仅有 Dirichlet/Neumann 边界时正交扩散矩阵对称半正定；存在至少一个 Dirichlet patch 时为对称正定（SPD），可用 CG 求解。非正交交叉扩散是显式项且只进入 `b`，不改变上述矩阵对称性或正定性。

## Convection：通量构造与对流项装配

装配算子 $\nabla \cdot (F \phi)$。OpenFOAM 风格的设计：**面质量通量 $F$ 由调用方以 `FaceFluxField`（见 [core.md](core.md)）显式提供**，装配器不再自行插值速度——对流、连续性方程与标量输运由此共用同一套通量。

### 通量构造函数

若干自由函数把单元中心速度场转为面通量场（$F_f = \rho \mathbf{u}_f\cdot\mathbf S_f$）：

| 函数 | 内部面 | 边界面 | 适用场景 |
|------|--------|--------|----------|
| `interpolateCellVelocityFlux(mesh, velocity, rho, corrections)` | $\mathbf{u}_f$ 取线性插值；`skew_interpolation` 开启时内部分量加 LSQ skew 修正 | owner 单元中心速度 | "给定速度场"的独立输运问题（无速度 BC 可用） |
| `computeMassFlux(mesh, velocity, rho, bcU, bcV, flux, corrections)` | 同上 | patch Dirichlet 的 $u_b/v_b$，未给定时取单元速度（零梯度），再投影到 $\mathbf S_b$ | 有速度边界条件时的底层填充函数（对应 OpenFOAM 的 `createPhi.H`）；**原地填充**（`FaceFluxField` 不可赋值） |
| `initializeMassFlux(mesh, velocity, rho, bcU, bcV, bcP, flux, corrections = {})` | — | — | `solveSimple`/`solvePiso` 的共享入口：先 `computeMassFlux`，纯 Neumann 压力时再 `checkFluxCompatibility`——把"建通量 + 封闭域相容性检查"合成一步 |
| `hasDirichletPressure(bcP)` | — | — | 判定压力方程是否已正定（任一 patch 为 Dirichlet 压力即无需参考单元）；被 `initializeMassFlux` 与 `correctPressure` 共用 |
| `checkFluxCompatibility(flux, relTol)` | — | 检查边界净流出量是否为零（相对容差 `relTol * Σ\|F_b\|`，默认 1e-10），不满足则抛 `std::runtime_error` | 纯 Neumann 压力（封闭域）问题的相容性检查（对应 OpenFOAM 的 `adjustPhi`）；`initializeMassFlux` 按需调用，也可由调用方直接用于自检 |

返回值/填充结果遵守 `FaceFluxField` 约定：内部面 owner → neighbour 为正，边界面 owner 外向为正。`assembleConvection` 的边界面通量即存储的 $F_b$。

### 面值的两种插值格式

`ConvectionScheme` 枚举选择面上面值 $\phi_f$ 的取法（$F_f$ 直接读自通量场，内部面正方向即 $P \to N$）：

**Upwind（一阶迎风）**——面值取上游单元的值：

```
F_f > 0（流向 P→N）：φ_f = φ_P  →  A(P,P) += F_f,  A(N,P) −= F_f
F_f < 0（流向 N→P）：φ_f = φ_N  →  A(N,N) −= F_f,  A(P,N) += F_f
```

特点：无条件有界、保持对角占优，精度 $O(h)$。是默认的稳健选择。

**Central（二阶中心）**——面值取线性插值 $\phi_f = g_f\phi_P+(1-g_f)\phi_N$（均匀网格为算术平均），记 $h_P=F_f g_f$、$h_N=F_f(1-g_f)$：

```
A(P,P) += h_P  A(P,N) += h_N
A(N,P) −= h_P  A(N,N) −= h_N
```

特点：精度 $O(h^2)$，但在网格 Peclet 数较大时可能产生非物理振荡（无有界性保证）。

### skewness 面插值修正

对内部面定义 skew 向量 $\mathbf s_f=x_f-(g_f x_O+(1-g_f)x_N)$。`skew_interpolation` 开启时，用 LSQ 梯度的线性插值 $\mathbf G_f$ 把线性面值补到真实面心：

$$\phi_f=g_f\phi_O+(1-g_f)\phi_N+\mathbf G_f\cdot\mathbf s_f .$$

该修正作用于 `assembleConvection` 的 **Central** 内部分支和 `interpolateCellVelocityFlux`/`computeMassFlux` 的内部速度分量（对流对 $\phi$ 修正产生 `b(O) -= F_f(\mathbf G_f\cdot\mathbf s_f)`，`b(N)` 取反号；通量构造对 $u$、$v$ 分别修正）。Upwind 的上游单元心面值、边界面以及 Rhie–Chow 的 `uHat` 插值不加 skew 修正。正交网格上 $\mathbf s_f$ 恒为零；默认开启不改变既有正交回归。

### 边界面处理

边界面通量 $F_b$ 按流向分三种情况：

| 情况 | 处理 | 含义 |
|------|------|------|
| $F_b > 0$（出流） | `A(P,P) += F_b` | 面值由单元值外插（迎风），通量未知留在矩阵 |
| $F_b < 0$（入流）+ Dirichlet | `b(P) −= F_b·φ_b` | 入流携带 `valueAt(face)` 解析的已知值，通量完全已知移入右端项（注意 $F_b < 0$，故为减量） |
| $F_b < 0$（入流）+ Neumann | `A(P,P) += F_b` | 假设法向零梯度，面值取 $\phi_P$ |

## TransportEquation：标量输运装配

### EquationSystem

```cpp
struct EquationSystem {
    SparseMatrix A;   // 未 finalize
    Vector b;         // 已置零
};
```

返回的矩阵**未 finalize**，允许调用方继续插入（如自定义源项），求解前需调用 `A.finalize()`。

### assembleTransport 的装配流程（稳态）

1. 构造 `EquationSystem`（`b` 置零，`A` 为空的三元组状态）；
2. 调用 `assembleDiffusion` 累加扩散贡献；
3. 调用 `assembleConvection` 累加对流贡献（同一 `bc` 作用于两个算子；通量由调用方传入——可以是 `solveSimple` 输出的守恒通量，也可以是 `interpolateCellVelocityFlux` 构造的一次性通量）；
4. 源项按 **Patankar 线性化**处理 $S(\phi) = S_c + S_p \phi$（单位体积）：
   - 常数部分：$b_c \mathrel{+}= S_c(c) V$；
   - 线性部分：$A_{cc} \mathrel{+}= -S_p(c) V$，**要求 $S_p \le 0$**（隐式处理增强对角占优；$S_p > 0$ 会破坏对角占优导致迭代求解发散，故逐单元检查并抛 `std::invalid_argument`）。

### assembleTransientTransport 的装配流程（瞬态，θ 格式）

设稳态空间算子装配为 $A_{sp}$、右端为 $b_{sp}$（即 `assembleTransport` 的结果），瞬态方程在时间步 $n \to n+1$ 上按 θ 格式离散：

$$\frac{V}{\Delta t}\left(\phi^{n+1} - \phi^n\right) + \theta L(\phi^{n+1}) + (1-\theta) L(\phi^n) = b_{sp}$$

其中 $L(\phi) = A_{sp}\phi - b_{sp}$ 为对流+扩散空间算子，整理为关于 $\phi^{n+1}$ 的线性系统：

$$\left(\theta A_{sp} + \frac{V}{\Delta t} I\right)\phi^{n+1} = \frac{V}{\Delta t} \phi^n - (1-\theta) A_{sp} \phi^n + b_{sp}$$

- $\theta = 1$：Backward Euler（一阶）；$\theta = 1/2$：Crank–Nicolson（二阶）。
- 实现：先按稳态装配一次得到未 finalize 的 $A_{sp}$，复制后 finalize 以求显式项 $A_{sp}\phi^n$；再对原矩阵调用 `SparseMatrix::scale(theta)` 并插入 $\frac{V}{\Delta t}I$ 对角，右端按上式组装。
- 约定：对流所用面通量在整步内**冻结**（标量输运的常规做法）；源项 $(S_c, S_p)$ 视为步内常量。

### 装配的累加语义

`assembleDiffusion` / `assembleConvection` 均**向既有的 (A, b) 累加**而不清零——这是刻意设计：`assembleTransport` 借此组合多个算子，用户也可先装配标准算子再叠加自定义项。若需全新系统，调用方须自行清零（`A.setZero()`、`b.setZero()`）。

## TimeScheme：时间离散

`TimeScheme.h` 定义隐式 θ 族时间格式（header-only）：

```cpp
enum class TimeScheme { Euler, CrankNicolson };   // theta = 1.0 / 0.5
Scalar thetaOf(TimeScheme);

struct TimeTerm {           // dt <= 0 表示稳态
    Scalar rho = 1.0;       // 动量方程中守恒量为 rho·u
    Scalar dt  = 0.0;
    TimeScheme scheme = TimeScheme::Euler;
    bool   active() const;  // dt > 0
    Scalar theta()  const;
};
```

- 标量输运直接传 `TimeScheme`（其 ddt 系数为 $V/\Delta t$，无需密度）；
- 动量方程用 `TimeTerm`（ddt 系数为 $\rho V/\Delta t$）——同一个结构被 `assembleMomentum`/`predictMomentum` 共享，`dt <= 0` 时完全退化为稳态（供 SIMPLE 使用）。

<a id="momentum"></a>
## Momentum：动量方程装配与预测子

不可压缩 Navier-Stokes（$\rho$、$\mu$ 为常数）：

$$\nabla \cdot (\rho \mathbf{u} \mathbf{u}) = -\nabla p + \nabla \cdot (\mu \nabla \mathbf{u}), \qquad \nabla \cdot \mathbf{u} = 0$$

采用**同位网格**（速度、压力均存单元中心）+ **Rhie-Chow 插值**抑制压力棋盘格振荡。本节的算子被 SIMPLE 与 PISO 共用。

### 公开 API

| 类型 | 说明 |
|------|------|
| `MomentumAssembly` | 单分量动量装配结果：`system`（含压力源与松弛）、`diag`（对角 $a_P$）、`rhsNoPressure`（不含压力源的右端项，供 Rhie-Chow 使用） |
| `MomentumPrediction` | 动量预测结果：`momU`/`momV`（两分量装配）、`uStar`/`vStar`（预测速度）、`uHatU`/`uHatV`（$\hat{u} = H/a_P$）、`dU`/`dV`（$V/a_P$） |

### assembleMomentum：单分量动量装配

复用 `assembleDiffusion`（$\gamma = \mu$）与基于通量场的 `assembleConvection`（对流通量直接取持久通量场，与连续性方程共用同一通量），再累加：

**压力梯度源**——用 [GridOperators](#gridoperators公共离散算子) 的 Gauss 形式（而非纯中心差分），使 Dirichlet 压力边界值参与梯度计算（压力驱动流的必要条件）：

$$b_P \mathrel{-}= \sum_f p_f S_{f,d}$$

内部面 $p_f=g_f p_P+(1-g_f)p_N$；边界面 Dirichlet 取给定值、Neumann 取 $p_P$。速度重建使用同一个广义 Gauss 梯度；对 neighbour 侧的面按 $\mathbf S_f$ 的 owner 外向约定翻转符号。

**稳态分支（`time.active() == false`）——Patankar 亚松弛**（$\alpha$ = `relaxation`）：

```
A(P,P) /= α
b(P)   += (1-α)/α · a_P⁽⁰⁾ · φ_old(P)
```

其中 $a_P^{(0)}$ 为松弛前对角元。实现上通过"复制未冻结矩阵 → finalize 副本 → 从 `native()` 读对角"获得 $a_P^{(0)}$，再向原矩阵插入对角增量。注意入参 `velocity` 在此仅承担 $\phi_{old}$ 一个角色（对流速度来自通量场）。

**瞬态分支（`time.active() == true`）——θ 格式 ddt 项**（$\theta$ = `time.theta()`，$\rho V/\Delta t$ 为 ddt 对角）：

$$\left(\theta A_{sp} + \frac{\rho V}{\Delta t} I\right) u^{n+1} = \frac{\rho V}{\Delta t} u^n - (1-\theta) A_{sp} u^n + b_{sp} - (\nabla p^n) V$$

- $A_{sp}$ 为对流+扩散空间算子；压力梯度按 $p^n$ **显式**进入右端（$\theta$ 只作用于空间算子），$b_{sp}$ 以全权重进入右端以保证 $\theta = 1$ 极限回到 Backward Euler。
- 关键：ddt 对角 $\rho V/\Delta t$ 计入 $a_P$，于是 Rhie–Chow 的 $d = V/a_P$ 自动是瞬态一致的（对应 OpenFOAM 的 `rAU = 1/UEqn.A()`）。
- **约束**：瞬态分支要求 `relaxation == 1`（欠松弛是稳态 SIMPLE 的手段，不用于 PISO），否则抛 `std::invalid_argument`。

### predictMomentum：预测子

装配并求解 u/v 两个分量，再计算 Rhie–Chow 数据（对应 OpenFOAM `UEqn.H`）。求解出 $\mathbf{u}^*$ 后，定义剔除压力贡献的速度（内部 `computeUHat`，利用 `SparseMatrix::native()` 做 Eigen 稀疏运算）：

$$\hat{u}_P = \frac{b^{np}_P - \sum_{N \ne P} A_{PN} u^*_N}{a_P}, \qquad d_P = \frac{V_P}{a_P}$$

其中 $b^{np}$ 即 `rhsNoPressure`。返回 `MomentumPrediction`。

## Pressure：绝对压力方程与修正子

`correctPressure` 执行一次压力修正（对应 OpenFOAM-14 的 `applications/modules/incompressibleFluid/correctPressure.C`，即旧版 `pEqn.H`）：写入**无压力**预测通量 `phiHbyA` → 装配并求解**绝对压力** $p$ → 就地重建面通量、单元中心速度与压力。返回 `CorrectorResult`。

**可选系统导出**（Phase 6.5c M2，`PressureSystemExport*` 尾参，默认 `nullptr` 行为逐位不变）：非空时装配完压力方程后**早退不解**——把未消元的 $N\times N$ 算子与第一遍右端（显式 crossP 项取传入压力状态；闭域 adjustPhi 已运行）写入导出结构后返回，`pressure`/`velocity` 不被写入，`du/dv/dpMax` 保持 0，`maxImbalance` 为全空间残差 $\max|b-Ap_{\text{old}}|$。**导出恒为未消元系统**（纯 Neumann 族不执行参考单元消元）：均值中心化 POD 测试空间与常向量正交，投影 $\Psi A_p \Psi^{\top}$ 自行消去零空间，常数偏移对投影系数不可见——一条契约同时服务 Neumann/Dirichlet 两族（调用方为 pyfvm 的 `pressure_projection_from_fields(return_systems=True)`，约化求解公式与证据见 `docs/rom.md` §压力响应的演进）。$n_{\text{NonOrthCorrectors}}>0$ 的校正环在导出模式下塌缩为第一遍（该口径与 correctors=0 的求解路径装配同一方程）。

### Rhie–Chow 面通量与预测通量

压力方程使用的面通量为：

$$F_f = \rho \overline{\hat{u}}_f\cdot\mathbf S_f - C_f (p_N - p_P)$$

其中 $\overline{\hat u}_f$、$\overline d^U_f$、$\overline d^V_f$ 均按 $g_f$ 插值，$\mathbf d=x_N-x_P=(d_x,d_y)$，

minimum split 的内部系数为

$$C_f^{\min}=\rho \frac{\overline d^U_f d_x S_{f,x}+\overline d^V_f d_y S_{f,y}}{\mathbf d\cdot\mathbf d}.$$

均匀笛卡尔网格上它退化为 $\rho \bar d_f S_f/\delta_{PN}$（x 面用 u 方程对角，y 面用 v 方程对角）。

边界面与内部面**同源**，$\boldsymbol\delta=x_f-x_P$：

$$C_b=\rho \frac{d_P^U S_{f,x}^2+d_P^V S_{f,y}^2}{\max(\mathbf S_f\cdot\boldsymbol\delta,\ 0.05\lVert\mathbf S_f\rVert\lVert\boldsymbol\delta\rVert)},\qquad
F_b = \rho (\hat{u}\cdot\mathbf S_f)_b - C_b (p_b - p_P)$$

Dirichlet 压力 patch 使用上式；Neumann 压力 patch 不加压力项。两种 `nonOrthSplit` 下 $C_b$ 都是不变的 over-relaxed 形式（2026-10-22 采纳，此前为分量投影 minimum-correction 型，二者在正交面上恒等）：隐式边界梯度取 $(p_b-p_P)\,\mathbf S_f/(\mathbf S_f\cdot\boldsymbol\delta)$，与扩散边界系数 $\beta_f$ 同型、与 OpenFOAM 边界 `nonOrthDeltaCoeffs` 一致；分母下限防退化面。笛卡尔网格上 $C_b$ 退化为 $\rho d_P S_f/d_{Pb}$。

速度分量 $(\hat u\cdot\mathbf S_f)_b$ 在 Dirichlet 速度边取给定值，否则取 $\hat{u}_P$（零梯度），保证壁面无穿透。

装配时先把**无压力部分** $F^{\hat u}_f \equiv \rho \overline{\hat u}_f\cdot\mathbf S_f$（OpenFOAM 的 `phiHbyA = fvc::flux(HbyA)`）逐面写入持久通量场，压力项整体由方程未知量 $p$ 承担。这份 $F^{\hat u}$ 同时是右端来源、封闭域 `adjustPhi` 的操作对象、以及求解后通量重建的基准——OpenFOAM 里它是局部量 `phiHbyA`，本项目因 `FaceFluxField` 不可赋值而复用持久通量场作缓冲，最后就地修正成守恒通量。

> **不能**用 $u^*_P$ 代替 $\hat{u}_P$：$u^*$ 含旧压力的*单元中心*梯度，而这里要的是**面法向** RC 通量；边界通量必须与内部面同源（Dirichlet 速度边取给定值，否则取 $\hat u_P$）。旧版曾因边界面误用 $u^*$ 而与右端不自洽，每次修正重复计入整段边界压降，修正子迭代因此发散。

### 压力方程（绝对压力形式）

把 $F_f = F^{\hat u}_f - C_f (p_N - p_P)$ 代入单元连续性 $\sum_f F_f = 0$，得到关于**新压力**（绝对压力）的方程

$$A p = b, \qquad b_P = -\sum_f \text{outward}\big(F^{\hat u}_f-\mathit{crossP}_f\big) + \sum_{\text{Dirichlet}} C_b p_b$$

> **符号约定**：右端第一项是预测通量净流出的**负值**，第二项对所有 Dirichlet 压力 patch 的边界面求和。若符号写反，压力方程会形成正反馈，速度场迅速发散。

**非正交交叉压力通量**：对当前压力 $p_k$ 计算 LSQ 梯度，并按 `nonOrthSplit` 取与 $C_f$ 同族的投影。minimum 使用

$$\mathbf R_f^{\min}=\mathbf G_f-\frac{\mathbf G_f\cdot\mathbf d_f}{\mathbf d_f\cdot\mathbf d_f}\mathbf d_f;$$

over 使用

$$C_f^{\mathrm{or}}=\rho\frac{\overline d^U_f S_{f,x}^2+\overline d^V_f S_{f,y}^2}{\operatorname{denom}},\qquad
\operatorname{denom}=\max(\mathbf S_f\cdot\mathbf d_f,\ 0.05\lVert\mathbf S_f\rVert\lVert\mathbf d_f\rVert),$$

$$\mathbf R_f^{\mathrm{or}}=\mathbf G_f-\frac{\mathbf G_f\cdot\mathbf d_f}{\operatorname{denom}}\mathbf S_f.$$

minimum 下 $C_f^{\min}$ 与 $\mathbf R_f^{\min}$ 共用 $\mathbf d_f\cdot\mathbf d_f$，over 下二者共用同一个带下限的 $\operatorname{denom}$；这是补全恒等式的硬约束。交叉通量仍为

$$\mathit{crossP}_f=\rho\left(\Delta u_f R_{f,x}S_{f,x}+\Delta v_f R_{f,y}S_{f,y}\right),$$

其中 $\Delta u_f/\Delta v_f$ 是 Rhie–Chow 的面插值投影系数。`nonOrthogonalDiffusion` 只门控 `crossP` 和扩散 $X$，不改变 `nonOrthSplit` 选择的隐式系数。边界面不加交叉项。

**「正交网格上 crossP 恒为零」的精确表述**（2026-10-27 登记推导）：正交（$\mathbf S_f=\alpha_f\mathbf d_f$）时两种 $\mathbf R_f$ 退化为同一向量且 $\mathbf R_f\cdot\mathbf d_f=0$，但 `crossP` 是**分量加权和**而非点积，利用 $\mathbf R_f\perp\mathbf d_f$ 可化简为

$$\mathit{crossP}_f=\rho\,\alpha_f\,(\Delta v_f-\Delta u_f)\,R_{f,y}\,d_{f,y}.$$

本项目迁移率按分量插值（$\Delta u_f\ne\Delta v_f$ 常见，如强单方向对流），因此**旋转正交**网格（$\mathbf d_f$ 两个分量都非零）上 `crossP` 非零：隐式项把标量 $\Delta p_f$ 乘以混合系数，u/v 分量间的分配在 $\Delta u_f\ne\Delta v_f$ 时是错的，`crossP` 正是把错配部分搬回正确方向的**各向异性补全项**；隐式 $C_f\Delta p_f$ 与 `crossP` 之和仍严格等于张量迁移率面通量 $\rho(\Delta u_f G_{f,x}S_{f,x}+\Delta v_f G_{f,y}S_{f,y})$（数值例：45° 旋转正交网格、$\nabla p=(0,g)$、$\Delta u_f=1$、$\Delta v_f=2$ 时隐式 $1.061g$ + 显式 $0.354g$ = 目标 $1.414g$）。`crossP` 仅在**笛卡尔**网格（每个面的 $\mathbf d_f$ 只有一个分量）或各向同性迁移率（$\Delta u_f=\Delta v_f$，即 OpenFOAM 的标量 $r_{AU}$）下恒为零。**工程警示**：不能按「maxNonOrthogonality≈0 即跳过」来优化压力 `crossP`；对扩散 $X$（$\mathbf k_f=0$）与 skew 修正（$\mathbf s_f=0$）这样做是安全的。

`CorrectionOptions{nonOrthogonalDiffusion=true, skewInterpolation=true, nNonOrthogonalCorrectors=0, nonOrthSplit=NonOrthSplit::MinimumCorrection}` 是全装配函数与两个驱动的 trailing 默认参数；`nonOrthogonalDiffusion` 同时控制扩散 `X` 和压力 `crossP`。

`nNonOrthogonalCorrectors = n` 时，每个 SIMPLE 压力修正或 PISO 压力修正内部做 $n+1$ 次压力求解：每次求解前刷新 $p_k$ 的 LSQ 梯度和 `crossP`，以有效通量 $F^{\hat u}_f-\mathit{crossP}_f$ 装配求解 $p_{k+1}$。只有最后一次子迭代把内部通量写回持久 `phi`；边界面仍按既有 Dirichlet/Neumann-p 规则处理。子循环全部结束后才做压力松弛（如有），速度重构继续使用未松弛的最终解与 GG 梯度。`n < 0` 被拒绝；驱动入口经 `meshQualityWarning(mesh)`（`numerical/MeshQuality.h`，返回字符串便于测试）在最大非正交角超过 $70^\circ$ 或最大偏斜比 $\lVert\mathbf s_f\rVert/\lVert\mathbf d_f\rVert$ 超过 1 时向 stderr 输出建议性警告，阈值是带默认值的函数参数。

装配规则：

- 内部面：`A(P,P) += C_f, A(N,N) += C_f, A(P,N) -= C_f, A(N,P) -= C_f`（SPD Laplace 型）；
- Dirichlet 压力 patch：`A(P,P) += C_b`，边界值 $p_b$ **直接进右端**（`b(P) += C_b·p_b`）——不再需要 $p'$ 的镜像边界条件；
- Neumann 压力 patch：无矩阵贡献，只有 $F^{\hat u}_b$ 进入右端。

**与增量形式（$p'$）的等价性**：把 $p$ 写作 $p_{\text{old}} + p'$，则 $A p' = b - A p_{\text{old}} = -m$，其中 $m_P$ 正是旧形式的预测净流出量（$-m + A p_{\text{old}} \equiv b$ 是恒等式）。两种写法组装同一个矩阵、解出同一个修正量；绝对形式的收益是右端直接就是 `div(phiHbyA)`，不必形成"旧压力梯度 − 矩阵系数"的相消差，右端的量级（因此 CG 相对残差容差的含义）也由此明确。

**奇异性处理——参考单元消元**：所有压力 patch 均为 Neumann 时矩阵奇异（零空间为常向量）。此时消去 0 号单元并把它钉在**旧值** $p_0 = p_{\text{old},0}$（等价于旧形式的 $p'_0 = 0$，压力水平不漂移），被消掉的第 0 列对邻居行的贡献移到右端，得到 $n-1$ 阶 SPD 系统；存在 Dirichlet 压力 patch 时系统本已正定，保留全部单元（由 `hasDirichletPressure` 判定）。压力方程用 CG 求解，动量方程用 BiCGSTAB（对流使矩阵非对称）。

**封闭域相容性（OpenFOAM adjustPhi）**：纯 Neumann 压力时压力项改变不了边界净流出量——内部面两两抵消，Neumann 边界又无压力项——因此 $F^{\hat u}$ 的边界净通量必须为零。不满足时方程不相容，参考单元消元会静默违反被消元单元（0 号）的连续性并累积误差。装配时先把残余净通量按"单位面积修正量相同"摊到"法向速度未给定"的边界面：判断主导分量 $|S_x|\ge|S_y|$ 时看 u，否则看 v；该分量无 Dirichlet 约束的面才可调整。**同一调整同步进入右端**；存在 Dirichlet 压力 patch（开放域）时不做调整。入口处的 `checkFluxCompatibility` 保留为防御性检查。

### 修正与收敛判据

**通量重建**（对应 OpenFOAM `phi = phiHbyA - pEqn.flux()`）：在已写入的 $F^{\hat u}$ 上就地减去压力项——内部面与 Dirichlet 压力 patch（外法向）分别为

$$F_f \leftarrow F^{\hat u}_f - C_f (p_N - p_P), \qquad F_b \leftarrow F^{\hat u}_b - C_b (p_b - p_P)$$

Neumann 压力 patch 的边界通量保持 $F^{\hat u}_b$。由于右端与重建用的是**同一份**（封闭域下还经过 `adjustPhi` 调整的）$F^{\hat u}$，$A p = b$ 精确等价于"修正后每单元净流出量为零"，该步之后通量场在**压力求解器精度内严格离散守恒**；下一轮/下一步动量装配直接使用该通量。

**系数 $C_f$ / $C_b$ 只在一处产生**：装配阶段把它们按全局面存入一个数组，重建阶段直接读取。方程与它的修正在结构上因此不可能因两处重复的公式而失配（早期版本正是装配与重建各算一遍，均匀网格上恰好相等，一旦网格或离散改写就会静默偏离）。

**压力与速度重建**：压力场按松弛更新 $p \leftarrow p + \alpha_p (p_{\text{sol}} - p_{\text{old}})$，而速度和面通量用**未松弛**的解 $p_{\text{sol}}$ 重建：

$$\mathbf{u}_P \leftarrow \hat{\mathbf{u}}_P - d_P (\nabla p_{\text{sol}})_P$$

梯度用广义 Gauss 形式（几何插值权重；neighbour 侧按 owner 外向 $\mathbf S_f$ 翻转符号），Dirichlet 压力边界直接取 $p_b$。稳态 SIMPLE 下这恒等于旧的增量写法 $u^*_P - d_P(\nabla p')_P$：因为 $\hat u = u^* + d\nabla p_{\text{old}}$，而 $\nabla p_{\text{sol}} - \nabla p_{\text{old}}$ 在 Dirichlet 边上取零、在 Neumann 边上取零梯度，正是原来 $p'$ 的镜像边界。PISO 下 $\alpha_p = 1$，$p_{\text{sol}}$ 就是存储压力，因此多个修正子自然累积。这条重建要求**每个附加修正子前刷新 $\hat u$**（$\hat u = H(u)/a_P$）：若冻结 $\hat u$，第二个修正子的右端会退化成上一次修正留下的求解器残差，修正子循环在第一次之后就到达不动点。为什么第一个修正子与 SIMPLE 的增量写法等价，见"Piso：瞬态驱动"的"PISO 里的三个速度"。

> **松弛次序（与 OpenFOAM 的差异）**：本项目速度/通量用未松弛解、只有存储压力吃 $\alpha_p$（Patankar 写法）；OpenFOAM-14 的 `correctPressure()` 先 `p.relax()` 再算 `U = HbyA - rAU·grad(p)`，速度修正也被 $\alpha_p$ 阻尼（通量仍在 relax 之前取，故同样守恒）。两者都是合法 SIMPLE 变体，本项目保留前者以维持既有测试标定；PISO（$\alpha_p = 1$）下二者无差别。

> **顺序要求已消解**：早期版本要求"压力先整体更新、再重建速度"，因为那时的速度重建读的是就地更新的压力场梯度 $\nabla p$——若与压力更新写在同一循环里，重建只能看到"前面单元已更新、后面仍是旧值"的半成品场，梯度会错到量级失真（实测某单元 $(\nabla p)_x = -58.4$，完整更新后为 $+2.42$）。绝对压力形式下速度重建读的是只读的 $p_{\text{sol}}$ 场，该顺序约束在结构上不再存在。修正后与 OpenFOAM-14 的逐格偏差见下文"与 OpenFOAM-14 的定量一致性"。

## Simple：稳态 SIMPLE 驱动

`solveSimple` 为主入口：`velocity`/`pressure` 以 in-out 方式传入（初值 → 收敛解），`flux`（`FaceFluxField&`）为出参。入口用 `initializeMassFlux` 初始化通量（`computeMassFlux` + 纯 Neumann 压力时的 `checkFluxCompatibility`）。迭代体只做三件事：

1. `predictMomentum(..., TimeTerm{}, momSolver)`——稳态动量预测（`dt = 0`，走 Patankar 松弛分支）；
2. `correctPressure(..., relaxationP, ...)`——单次压力修正（解绝对压力；压力场松弛 $\alpha_p$，速度/通量用未松弛解重建）；
3. 残差与收敛判断。

收敛判据（三者同时小于 `SimpleConfig::tolerance`）：

- 连续性——压力方程在旧压力处的初始残差，即该次修正要消除的质量不平衡：

  $$\max_P \frac{|r_P|}{F_{ref}}, \qquad r_P = b_P - (A p_{\text{old}})_P$$

  与旧写法的 $\max_P|m_P|$ 等价。纯 Neumann 时被消元的 0 号行按矩阵的行冗余关系（各列和为零）$r_0 = -\sum_{P \neq 0} r_P$ 还原后一起参与取最大。参考通量与参考长度为

  $$F_{ref} = \rho \cdot \max\lVert\mathbf{u}\rVert \cdot h_{ref}, \qquad h_{ref} = \sqrt{\sum_P V_P / N}$$

  $h_{ref}$ 在方形单元上等于旧的 $(dx+dy)/2$；
- 速度：$\max_P |\Delta u| / \max\lVert\mathbf{u}\rVert$（$v$ 同理）。

| 类型 | 说明 |
|------|------|
| `SimpleConfig` | `maxIterations`、`tolerance`、`relaxationU`/`relaxationP`、`scheme`、`solverConfig`（动量方程线性求解器）、`pressureSolverConfig`（压力方程线性求解器，默认 eigen CG）、`corrections`（`CorrectionOptions`）、`verbose` |
| `SimpleResiduals` | 每次迭代的残差快照：`continuity`、`u`/`v`、`pressure` |
| `SimpleResult` | `converged`、`iterations`、`history` |

动量与压力线性求解器经 `fvm::math::makeLinearSolver` 按 `solverConfig` / `pressureSolverConfig` **独立**分派（backend × method，见 `docs/math.md`）。两字段不设置时与历史硬编码（eigen BiCGSTAB + eigen CG）逐位一致；注意压力**不再继承** `solverConfig` 的容差/迭代数——需要紧压力内解的用例必须显式设置 `pressureSolverConfig`。

## Piso：瞬态驱动

`solvePiso` 复用共享的 `predictMomentum` / `correctPressure`，每个时间步执行**一次动量预测 + `nCorrectors` 次压力修正**，不使用欠松弛（对应 OpenFOAM `PISO`）：

1. 入口 `initializeMassFlux` 初始化持久通量（`createPhi` + 封闭域 `adjustPhi` 式相容性检查）；
2. 每个时间步：
   - `predictMomentum(..., 1.0, time, momSolver)`，`time = TimeTerm{rho, dt, timeScheme}`（θ 格式 ddt）；它同时给出 $u^*$ 与 $\hat u_1 = H(u^*)/a_P$；
   - 第一个修正子：`correctPressure(..., 1.0, ...)`——解绝对压力；$\alpha_p = 1$ 时存储压力就是解；
   - 之后每个修正子：**先用当前速度重算 $\hat u = H(u)/a_P$**（`refreshUHat`，等价于 OpenFOAM 每个修正子开头的 `HbyA = rAU*UEqn.H()`），再调用 `correctPressure`；
3. 持久通量跨时间步复用，保持守恒。

| 类型 | 说明 |
|------|------|
| `PisoConfig` | `dt`、`nSteps`、`nCorrectors`（**必须 ≥ 2**，`solvePiso` 会拒绝更小的值——单修正子在一次扫掠后就到达不动点并发散）、`timeScheme`、`scheme`、`solverConfig`（动量）、`pressureSolverConfig`（压力，默认 eigen CG，独立分派，同 `SimpleConfig`）、`corrections`（`CorrectionOptions`）、`verbose` |
| `PisoStepInfo` | 每步诊断：`time`、`continuity`（修正后真实连续性误差）、`maxSpeed` |
| `PisoResult` | `steps`、`history` |

### PISO 里的三个速度

多修正子的正确性依赖三者严格区分（OpenFOAM 里 $u^*$ 与 $u$ 是同一个 `U` 场被就地覆盖，本实现拆成独立变量，因此刷新步骤必须显式写出）：

| 量 | 代码 | 定义 | 更新时机 | 作用 |
|---|---|---|---|---|
| 预测速度 $u^*$ | `pred.uStar` | 解动量方程 $A u = b_{np} - V\nabla p^{\text{old}}$ | 每个时间步一次 | 给 $\hat u_1$ 提供求值点（$\hat u_1 = u^* + d\nabla p^{\text{old}}$）；修正子里不再直接使用 |
| 无压力速度 $\hat u$（HbyA） | `pred.uHatU/uHatV` | $\hat u = H(u)/a_P$ | 步初一次（用 $u^*$），之后每个附加修正子前用当前 $u$ 重算 | 组装无压力预测通量 $F^{\hat u} = \rho \hat u_f\cdot\mathbf S_f$，即压力方程右端 |
| 修正速度 $u$ | `velocity` | $u = \hat u - d\nabla p_{\text{sol}}$（未松弛解） | 每个修正子末尾 | 本步输出、下一步初值、重算 $\hat u$ 的输入 |

索引 $k$ 为修正子编号（$k \ge 1$）：

$$\hat u_1=\frac{H(u^*)}{a_P},\quad \hat u_{k+1}=\frac{H(u^{(k)})}{a_P},\qquad
F^{\hat u}_k=\rho \hat u_{k,f}\cdot\mathbf S_f\ \Rightarrow\ b_k\ \Rightarrow\ p^{(k)}$$

$$u^{(k)}=\hat u_k-d \nabla p^{(k)} \qquad (\alpha_p = 1)$$

绝对压力形式下，第 $k$ 个修正子的右端**不显含** $p^{(k-1)}$（纯 Neumann 时只通过参考钉值 $p_0 = p^{(k-1)}_0$ 进入），每个修正子都是对当前 $\hat u_k$ 重新解一次绝对压力；这与"每次都要用上一步的压力重算 $m$"的增量写法在代数上等价。

**为什么第一个修正子与 SIMPLE 的增量写法等价**：动量方程按"对角 + 非对角"拆开并移项

$$a_P u_P + \sum_N A_{PN}u_N = b_{np,P} - V(\nabla p)_P
\quad\Longleftrightarrow\quad
u_P = \underbrace{\frac{b_{np,P}-\sum_N A_{PN}u_N}{a_P}}_{\hat u_P} - d_P (\nabla p)_P,$$

也就是说 $u=\hat u-d\nabla p$ 只是动量方程的**移项**（代码里 $b_{np}$ 即 `rhsNoPressure`：含 ddt 与松弛源，不含压力源），而它成立的**前提是 $u$ 恰为该 $\nabla p$ 下的动量解**。$u^*$ 正是 $p^{(0)}$ 的动量解，所以

$$\hat u_1 = u^* + d\nabla p^{(0)} \Longrightarrow u^{(1)} = \hat u_1 - d\nabla p^{(1)} = u^* - d\nabla {p'}^{(1)}$$

对 $k\ge2$ 这个前提不再成立：$u^{(k-1)}$ 不是 $p^{(k-1)}$ 的动量解，两者相差残差 $R=-\sum_N a_N\big(u^{(k-1)}_N-u^{(k-2)}_N\big)$（即被冻结的非对角耦合），所以必须用当前的 $\hat u_k$ 重新解绝对压力并以 $u^{(k)}=\hat u_k-d\nabla p^{(k)}$ 重建速度——这正是"每个附加修正子前刷新 $\hat u$"的原因，也是 $k\ge2$ 的路径与"只做一次增量修正再叠加"不同的根源。

> **状态（2026-10，已修复并通过测试）**：PISO 已实现并验收（`tests/test_piso.cpp` 已启用在 CMake 中；全量 50 用例 / 3271 条断言通过）。排查共修复**四处**缺陷——`correctPressure` 内三处（边界面预测通量未与内部面同源、封闭域边界净通量不平衡、压力更新与速度重建的顺序）加 `solvePiso` 驱动循环一处（**未在每个附加修正子前用当前速度重算 $\hat u$**）。标量瞬态路径（`assembleTransientTransport`，`tests/test_transient.cpp`）已验证时间阶数正确。四条不变量与 OpenFOAM-14 的定量对照见下文"PISO 与 OpenFOAM 的对照结论"。
>
> **2026-10-07 重构**：压力方程由 $p'$ 增量形式改为 OpenFOAM 式的**绝对压力形式**（右端 `div(phiHbyA)`、Dirichlet 压力值直接进右端；`bcPrime` 与 `cumulativeVelocityCorrection` 已删除）；两者代数等价，推导见上文"压力方程（绝对压力形式）"。重构后全量测试仍为 50 用例 / 3271 断言全绿，单步指纹与 OpenFOAM 一致（数值见下文"与 OpenFOAM-14 的定量一致性"）。

## 方腔 Re=3200 与线性求解器性能对照（5.3-1）

### 算例设置与外容差放宽

`python/examples/cavity.py --re 3200`：256×256 笛卡尔网格，`relax_u = 0.7` / `relax_p = 0.3`，Central 对流，内解 1e-9 / 2000 次。**外层收敛判据放宽到 2e-5**（其余 Re 保持 1e-6）：3000 迭代实测（5595 s）u/v 缩放残差停在 1.25e-5 / 1.14e-5——残差由**角区慢模**主导（底角/顶角次生涡的缓慢发展），而体区中心线剖面已 Ghia 收敛（盖面区误差从 128² 的 2.0e-2 降到 256² 的 1.2e-2，O(h)）；残差轨迹外推 2e-5 于约 2560 迭代穿过，迭代上限 3000。阈值 (L-inf 9e-2, L2 3.7e-2) = 3000 迭代观测 (3.7e-2 / 1.55e-2) × 1.2 停点滞后 × 2。128² 松弛探针：relax_u 0.7 优于 0.5（同预算剖面误差 2.1e-2 vs 2.6e-2），且 0.7 下残差单调无振荡。

### Ghia (1982) Re=3200 表的 y=0.4531 伪值

u 表 (y=0.4531) 原印刷值 −0.86636 是**文献级伪值**（Tomczak 2021, arXiv:2108.13241 明确标注异常；物理上夹在邻居 −0.04272 / −0.24427 之间不可能，且破坏跨 Re 单调趋势 −0.10648(1000) → −0.07404(5000)），在两份独立复现中同错，属原始论文级广泛转录错误。处置沿用 Re=400 v 表勘误先例（`cavity.py` 内注释）：以本求解 256² 收敛值 **−0.07585** 修正入表（128² 交叉验证：relax 0.7/0.5 下 −0.07802 / −0.07316），并把该站点从 u 误差度量中剔除（`ANOMALOUS_STATIONS_U`）——修正值来自本求解，保留在度量内会自指。v 表 (x=0.2344) 同位序号是合法参考值，不剔除。

### 固定外迭代的线性求解器性能对照

协议：256² Re=3200，固定 300 个 SIMPLE 外迭代（`tolerance = 0` 关闭提前停机）、内解 1e-9、同一初值——五配置外轨迹完全一致（终态 u 残差同为 5.07e-3），墙钟差即线性求解器成本差。i7 桌面单线程实测：

| 配置（动量 / 压力） | wall (s) | 相对基线 |
| --- | --- | --- |
| eigen BiCGSTAB / eigen CG（基线） | 557.4 | 1.00× |
| eigen BiCGSTAB / eigen BiCGSTAB-ILUT | 400.6 | 0.72× |
| eigen BiCGSTAB-ILUT / eigen CG | 665.3 | 1.19× |
| eigen BiCGSTAB / amgcl CG | 180.9 | 0.32× |
| amgcl BiCGSTAB / amgcl CG | 172.1 | 0.31× |

结论：此规模成本由**压力方程主导**（压力换单项即 0.32×，动量全换 AMGCL 仅再省 0.01×）；ILUT 对压力有效（0.72×）、对动量反效果（1.19×，逐外迭代重分解的 setup 成本超过迭代节省）；AMGCL 工厂无状态、每次 solve 重建层级（`docs/math.md`），在此规模仍全场最优。**CI 不含任何计时断言**——上表是单机记录，性能 showcase 由脚本参数承担（`cavity.py --backend/--method/--p-backend/--p-method`）。

### SIMPLE 收敛判据下的轨迹依赖（实测发现）

`tests/test_simple.cpp` 的独立求解器配置用例：(a) 默认方法对与 (b) 方法互换两路径均收敛到精确 Poiseuille 剖面（同一物理容差），但两收敛场交叉差（du 3.3e-4 / dp 9.3e-3）与**内解精度无关**（内解 1e-6 与 1e-9 下完全相同）——这不是线性求解器噪声，而是 SIMPLE 收敛判据（残差 < tol 即停）下不同 Krylov 路径停在各自慢模轨迹上的残余差异。交叉一致性界因此取 2e-3 / 5e-2 并在用例内注释；对精度敏感的对照应以物理误差（vs 精确解）而非路径间差值为准。

## 圆柱矩形域稳态算例与 Re=20 核心加密稳定性边界（5.3-2，2026-11-10）

### 算例设置

`python/examples/cylinder.py`：矩形域 `[-10,25]×[-10,10]`（blockage 1/20），D=1 圆柱。网格为 `mesh_su2.cylinder_rectangle_grid` 的 O-4 多块拓扑：极坐标核心（圆 r0=0.5 → 方形 `[-3,3]²`，均匀方位角 + 逐射线等比径向，45° 射线精确落角点，最外圈解析贴合方形）+ 8 个轴对齐张量块（4 条带 + 4 角块，1-D 等比拉伸、方形侧细）。全部块间界面经共享坐标池逐点共形。BC：入流 Dirichlet u=1、出流 p=0、上下远场 Dirichlet u=1（对称 BC 对照仅降 Cd 0.25%，见下）、圆柱无滑移。Central + SIMPLE（0.7/0.3，内解 1e-9，外容差 1e-6）。网格档位（n_theta×n_r + 外围 W/E/N/S）：coarse 64×28+16/24/16/16、medium 96×40+24/36/24/24、fine 96×40+32/48/32/32（**fine 只加密外围**，原因见稳定性边界）。

### 网格研究与阈值带

| 量 | coarse | medium | fine(外围) | 核心方向 Richardson | 文献锚 |
|---|---|---|---|---|---|
| Cd (Re=40) | 1.6007 | 1.6064 | 1.6066 | ≈1.611（128×56 核心收敛点 1.6096） | Fornberg 1980: 1.550；Dennis & Chang 1970: 1.522 |
| L_w/D (Re=40) | 1.750 | 1.953 | 1.953 | ≈2.2（128×56 收敛点 2.098） | D&C 2.28；C&B 1977 实验 2.13 |
| Cd (Re=20) | 2.1547 | 2.1638 | 2.1639 | （核心 fine 不可用，见下） | Fornberg ~2.00；D&C ~2.05 |
| L_w/D (Re=20) | 0.848 | 0.870 | 0.870 | 同上 | ~0.9 |

CI（medium）断言带：Cd(40)∈[1.45,1.72]、Cd(20)∈[1.95,2.30]、L_w/D(40)∈[1.80,2.65]。余量对 coarse→medium 漂移：Cd(40) 27×/20×、Cd(20) 23×/15×；L_w 下界距 medium 值 0.15（加密方向使尾迹变长，下界风险方向保守）。

**实测 Cd 比文献锚高 ~4% 的归因**：有限域（1/20 blockage）+ 远场速度 Dirichlet 的组合效应。证据：①上下边改对称 BC（u Neumann + v Dirichlet 0）只降 0.25%（1.6023 vs 1.6064），排除"BC 类型"主导；②旧 r=15 极坐标 O-grid 同方案 Cd≈1.562——其出流半圆的 p=0 边界在 θ≈±90° 处**切于流线**，起侧面泄压作用、压低形阻，属旧域伪影；新域平面入流/出流在拓扑上更干净。有限域 Dirichlet 远场的 Cd 上偏是文献中该类设置的常见量级（矩形域 + 速度远场的已发表 FVM 值多在 1.60–1.65）。

### Re=20 下核心加密的稳定性边界（实测，机理未定）

稳态 SIMPLE 外迭代在 **Re=20 + 核心网格超过 96×40** 时失稳；Re=40 全档（含 128×56）正常。隔离矩阵（外围均 medium 档、0.7/0.3、Central，除非另注）：

| 核心网格 | Re=20 结果 |
|---|---|
| 64×28（coarse） | 收敛 223 迭代 |
| 96×40（medium） | 收敛 430 迭代 |
| 96×48 / 96×64 | 发散（外迭代 ~3 步起残差增长，~90 步后线性求解器弃） |
| 112×48 / 128×56 | 发散；h=2.0 仍发散 |
| 128×40 | 有界极限环（continuity ~0.35 振荡 4500+ 迭代不收敛不爆炸） |
| 96×40 × 外围 fine | **收敛 434 迭代**（= 现 fine 档） |

**已排除假设（不要重复试错）**：降松弛（0.5/0.25、0.35/0.2、0.4/0.25、0.3/0.15 均不救，增长率与松弛无关 → 排除经典 SIMPLE 慢模放大）；换 Upwind（dp 残差反而指数爆炸 → 排除对流格式）；动量换 ILUT（同样发散 → 排除预条件）；`nNonOrthogonalCorrectors=1`（不救）；壁面单元尺寸（旧 O-grid 在同壁面切向间距 0.0245 的 128×80 下 Re=20 收敛过）；网格质量（最差非正交 43.1°、最差偏斜 0.493，均低于 driver 告警线，远低于已登记限制器话题的 70° 阈）。爆源定位（场尸检）：核心方形角部交界区（如 (2.3,−2.5) 一带）。机理开放——5.3-6 涡街（Re=100，瞬态 PISO）在同一拓扑上的行为将是下一步证据；若届时复现，再开专项调查（候选方向：角部交界单元的 Rhie–Chow d 插值与 45° 非正交显式补全的交互）。

### 尾迹长度判据

去极坐标几何假设：统计 `x>0.5 且 |y|≤0.25 且 u<0` 的最大质心 x，减 0.5（后驻点起算，与旧口径一致）。0.25 ≈ Re=40 回流泡半宽的 2/3，medium 档覆盖中轴附近 1–2 排单元；仅 Re=40 断言。

## Taylor–Green 精确边界瞬态算例（5.3-5，2026-11-10）

`python/examples/taylor_green.py`：`[0,π]²`、ν=0.1、T=1 的衰减单模 TG，四边逐面
Dirichlet 精确 u/v/p（解析值），逐步 `n_steps=1` PISO（CN、Central、2 corrector）。
断言空间二阶（64²→128²）。

**BC 时间层对照（64²/128²/256²，dt=0.01/0.005/0.0025）**：BC 取 t^{n+1}（隐式算子时刻）
全面优于 t^{n+θ}（误差约减半）；uv 的 BC 时序主导该差异，p 的时序影响微弱。脚本采用
t^{n+1}。

**时间/空间误差分解（实测矩阵）**：

| 协议 | 结果 | 结论 |
|---|---|---|
| dt∝h（0.01/0.005/0.0025） | 比值 2.83→2.65→…（表观阶 ~1.4） | 存在 dt²/h 类混合项（瞬态 Rhie–Chow 家族截断） |
| 固定 dt=0.01 加密 h | 误差不降反微升（比值 0.89） | 时间误差主导、不随 h 收敛 |
| 固定 h=64²、dt 减半 | 比值 2.13→1.15，更小 dt 反而回升 | 每步投影累积项 ∝ 步数，时间方向非单调 |
| **固定 dt=0.00125 加密 h** | **64²→128² 比值 4.96（阶 2.31）** | **空间二阶成立——CI 断言此对** |
| 同上至 256² | 128²→256² 比值 2.07（阶 1.05） | 256² 处时间项追上空间项 |
| 256²、dt 减半（6.25e-4） | E: 1.875e-5 → 9.21e-6（÷2.04） | **停滞为时间项**：E≈c·dt 线性，空间项在该档 <1e-6 |

**误差模型（实证拟合）**：E ≈ 空间项（dt→0 极限，64²→128²→256² ≈ 1.7e-4 → 1.9e-5 →
<1e-6，不慢于二阶）+ **一阶时间项 c·dt，其系数随网格加密放大（~dt/h² 型，瞬态
Rhie–Chow / 压力投影截断家族）**。dt∝h 时该混合项 ~1/h 表现为一阶——实测表观阶
~1.4 的来源；固定小 dt 协议下它在 64²/128² 可忽略（空间项主导）、在 256² 追平。

**已排除假设**：线性求解器噪声（1e-10 内解，ncorr=3 无变化 8.08e-5 vs 8.16e-5）、
BC 时序（矩阵首行）、Euler/CN 混淆（CN 全程）。**开放问题**：一阶时间项的精确形式
（d=V/a_P 在 a_P 由 ρV/dt 主导时的界面插值截断为首要候选）；CI 断言空间阶 + 绝对
上限，时间阶不断言、`--full` 的 256² 点只报告。

## 圆柱 Re=100 卡门涡街（5.3-6，2026-11-10）

`python/examples/vortex_shedding.py`：复用 5.3-2 矩形域网格与远场 BC，Re=100 瞬态
PISO（CN、Central、2 corrector），确定性反对称种子 v=1e-3·sin(πx/6)·e^{−r²}（网格与
BC 完全对称，必须显式播种）。Cl(t)/Cd(t) 逐 10 步采样，后 60% 时段窗口取
St（Cl 峰间隔均值）、Cd_mean、Cl 振幅。coarse（CI，dt=0.01/T=250，24 峰）实测
St=0.1593、Cd_mean=1.3689、Cl_amp=0.3505，全部落在 2D 文献簇（St 0.164–0.167、
Cd 1.32–1.40、Cl 0.30–0.38；coarse 的 St 低 ~3% 属预期网格偏移）。断言带
St∈[0.145,0.185]、Cd∈[1.20,1.55]、Cl_amp∈[0.25,0.45]。medium 完整研究
（dt=0.005/T=300，30 峰）实测 St=0.1651、Cd_mean=1.3796、Cl_amp=0.3476——coarse→medium
漂移 St +0.006 / Cd +0.011 / Cl_amp −0.003，medium 值落在文献带中心。瞬态 PISO 在
Re=100 无 5.3-2 稳态 SIMPLE 的核心加密稳定性问题（时间步进阻尼外迭代病理）。

## 4.3a：网格抽象与零数值变化验证


本次重构只改变网格表示与几何系数来源，不改变笛卡尔网格上的离散公式：

| 环节 | 旧均匀网格公式 | 现通用公式 | 笛卡尔退化 |
|------|----------------|------------|------------|
| 内部扩散 | $\gamma_f S_f/d_{PN}$ | $\gamma_f\alpha_f$ | 相等 |
| 边界扩散 | $\gamma_P S_f/d_{Pb}$ | $\gamma_P\beta_f$ | 相等 |
| 面插值 | $1/2$ | $g_f$ | 相等 |
| 边界通量 | x/y 面分别取 u/v 分量 | $(u_b,v_b)\cdot\mathbf S_b$ | 相等 |
| Rhie–Chow $C_f$ | $\rho\bar d S_f/\delta_{PN}$ | 投影到 $\mathbf S_f$ 的通用式 | 相等 |
| SIMPLE 参考尺度 | $(dx+dy)/2$ | $\sqrt{\sum V_P/N}$ | 方形单元相等 |

验证结果：

- 既有 C++ 断言全部原样通过（最终 63 个 test case / 4695 个断言），`pyfvm_tests` 14 项通过；
- `tests/test_mesh_dual.cpp` 用 `makeStructuredMesh` 与 `CartesianMesh` 表示同一结构网格，验证拓扑/几何/通量以及 diffusion、convection、transport、transient、gradient 装配等价（容差 `1e-12`）；
- 耦合路径也做了双表示覆盖：`assembleMomentum` 的 u/v、松弛 0.7/1.0、稳态与瞬态 Euler 共 8 种组合在 `1e-12` 内一致；端到端 `solveSimple` 通道流（east Dirichlet 压力）在两种表示下一致到 `1e-8`；
- `tests/test_unstructured.cpp` 覆盖手工三角形网格的体积/中心/面积向量（两三角形拼成正方形时 $\alpha=3$、$\beta=3$）、非正交面对（$\mathbf k\ne0$ 且 $\mathbf k\cdot\mathbf d=0$、$\alpha>0$）、派生非正交/skewness 诊断，以及构造器的非法输入拒绝。

4.3b 的 `.vtu` 输出已完成；4.3c 的显式交叉扩散修正、压力非正交子循环、skewness 面插值修正、LSQ 梯度和可选内部 split（`NonOrthSplit`）已完成。Gmsh `.msh` 读取仍为可选后续。

## 与 OpenFOAM 实现的对比

以 OpenFOAM-14 的 `incompressibleFluid` 模块（`correctPressure.C` / `momentumPredictor.C`）为参照。两者数学上是同一算法，差异集中在公式写法、数据结构与工程化程度上。

### 对比纪律

对照结论有效的先决条件（自 `AGENTS.md` 迁入，2026-10）：

- 先钉死对比契约：网格、物性、离散格式、全部边界条件、`dt`、求解器容差、算法设置（如 `nCorrectors`）；
- 先做**单步对比**（`end_time == dt`），检查 `p(0,0)` 与进口 `phi/S` 到求解器容差量级；
- 一个目录一种配置（绝不以不同设置复用 case 目录）；
- `nCorrectors = 1` 与 `= 2` 都要跑；
- `openfoam` MCP 的 `summarize_log` 给出逐步残差表，其中*第二次* p 求解的 `res_p` 是判断额外的 corrector 确实在推进的指纹；
- 非正交/斜交网格上，单步结论必须在 **corrector 收敛限度**下复核：不同隐式/显式 split（本项目 min-correction+crossP vs OF over-relaxed+corrected）有不同的迭代轨迹；线性场固定点严格相同，一般场固定点差为 $O(h^2)$，NC=2 的双方都可能是未收敛中间态（见「斜交网格对照」节，2026-10-22）；
- 绝不放宽测试容差来掩盖差异；
- 结论（含证据与已排除的假设）记录在本文档，不写进 `AGENTS.md`。

### PISO 与 OpenFOAM 的对照结论（2026-10）

本项目的 PISO 与 OpenFOAM-14 做过逐单元/逐面、单步与多步的对照（参照算例 `~/OpenFOAM/gzh1057-14/run/pisoPoiseuille`：16×16、$\nu=1$、$\Delta t=0.02$、进出口 `fixedValue p`、进出口 U 零梯度、上下壁 no-slip、迎风、Euler、纯 PISO）。复现与对照用 `openfoam` MCP server（工具清单见 `AGENTS.md`）；被排除的假设见下一小节。

**必须维持的四条不变量**（本体见上文对应小节，这里只列"必须做什么"）：

1. 边界面预测通量 $F^{\hat u}_b$ 与内部面**同源**（Dirichlet 速度边取给定值，否则零梯度），不能用 $u^*$ 的单元中心梯度；
2. 纯 Neumann 压力域必须对 $F^{\hat u}$ 的边界净通量做**再平衡**，且同一调整同步进入方程右端；
3. 压力方程右端与通量重建用**同一份**（调整后的）$F^{\hat u}$；速度与通量用未松弛解重建，只有存储压力吃松弛；
4. 每个附加修正子前**用当前速度重算 $\hat u = H(u)/a_P$**；冻结它等价于 `nCorrectors = 1`（推导见上文"PISO 里的三个速度"）。

**与 OpenFOAM-14 的定量一致性**（同网格/边界/Δt、单时间步、冲动启动）：

| 单步 Poiseuille | 本项目 | OpenFOAM-14 |
|---|---|---|
| `nCorrectors = 1` | $p(0,0)=2.20767079142$；进口 $\varphi/S=-0.0155562368675$ | $p(0,0)=2.20767079142$；$\varphi/S=-0.0155562368832$ |
| `nCorrectors = 2` | $p(0,0)=1.11519142929$；$\varphi/S=-0.00568435008099$ | $p(0,0)=1.11519143114$；$\varphi/S=-0.00568435009419$ |

一次修正后一致到 $\sim10^{-11}$，两次后 $\sim10^{-9}$（即 OpenFOAM 的 p 求解容差量级）。**单修正子在两边同样发散**：OpenFOAM 纯 PISO `nCorrectors = 1` 在 $t=0.5$ 时 $\max u_x=-2.3\times10^{10}$，`nCorrectors = 2` 为 0.12352 —— 所以"$n_{\text{correctors}}\ge2$"是算法本身的要求，不是本实现的缺陷。

同一单步的逐格偏差：$\max|\Delta u| \approx 5\times10^{-11}$、$\max|\Delta v| \approx 1\times10^{-11}$、$\max|\Delta p| \approx 8\times10^{-9}$（均为求解器容差量级）。

**瞬态验收**：突启 Couette $\max|u-u_{\text{exact}}|=2.0\times10^{-3}$（限值 $2\times10^{-2}$）、瞬态 Poiseuille 相对 $L_2$ 误差 $5.3\times10^{-3}$（限值 $8\times10^{-2}$）、$Q=0.08398\approx1/12$、连续性 $2.1\times10^{-16}$。

### 斜交网格对照（已解决，2026-10-21 起 10-22 收口）

4.3c 后（含 split 选项）C++ doctest 为 100 个 test case（4.3c 前 85），`pyfvm_tests` 仍为 22 项（4.3c 前 19；Python 侧只扩展既有用例断言）。斜交修正的内部验收通过：线性场扩散通量精确；剪切三角形 manufactured 解在修正开启时收敛阶为 $1.7\sim2.3$，关闭时低于 $1.5$；LSQ 梯度对线性场精确；$\Delta t=0.002$ 时压力子迭代从 `sub=8` 到 `sub=16` 的 $p(0,0)$ 变化约 $2.4\times10^{-8}$，已到收敛平台。

**split 固定点测试**（`tests/test_diffusion.cpp`："split fixed points agree exactly for linear fields only"）用剪切三角形 deferred sweep 检查两种模式。该 fixture 的全部边界面都非正交（斜边约 $26.5^\circ$、水平边约 $63.4^\circ$）；Dirichlet 边界会带来 $O(h)$ 切向误差，因此线性场用全 Neumann 精确法向梯度，并在比较前移除纯 Neumann 解的自由均值。结果为：min 与 over 均值平移后一致到 $1\times10^{-8}$，且都重现解析线性场。二次场的 LSQ 面梯度不满足 $\mathbf G_f\cdot\mathbf d_f=\Delta\phi_f$，两个收敛解的差不超过 $2\times10^{-2}$，对应上述 $O(h^2)$ split 依赖。

**正交基线复验**：unit square $16\times16$、入口 $p=1$、出口 $p=0$、壁面 no-slip、Euler + upwind、$\Delta t=0.02$ 单步，求解容差 $10^{-9}$：

| 量 | 本项目 | OpenFOAM-14 | 差 |
|---|---:|---:|---:|
| $p(0,0)$ | 1.1151914293 | 1.11519143114 | $1.8\times10^{-9}$ |

这确认网格、边界、物性和时间格式映射未因 4.3c 破坏。

**梯形收缩通道 NS 对照（2026-10-22 解决）**。算例为 bilinear 梯形（$16\times16$，壁面倾角约 $16.7^\circ$），OpenFOAM `blockMesh` 与本项目 SU2 同参数生成。结论分两段：

- $\Delta t=0.02$ 的冲击瞬态使算例刚化：OpenFOAM 自身 NC=1 与 NC=2 的 $p(0,0)$ 差达 $O(10)$，且 NC=2 十步发散（$p\to-5522$、Co$\to15$）——该参数区没有可靠参考解，不可用于对照。
- $\Delta t=0.002$ 场光滑，但 NC=2 双方差约 $6\%$ 的 $L_2$。**根因是 corrector 滞后与 $O(h^2)$ split 依赖的叠加，不是符号或离散合同错误**：两边用不同的隐式/显式 split（本项目 minimum-correction 隐式 + `crossP`，OpenFOAM over-relaxed 隐式 + corrected snGrad 显式项），显式项都用上一个 corrector 的场求值（滞后一步），因此迭代轨迹不同——NC=2 时双方都处于各自轨迹的未收敛中间态。提高 corrector 数后迭代滞后消失，剩余的 $4.5\times10^{-4}$ 与一般场固定点的 $O(h^2)$ split 依赖同源：

| 配置（$\Delta t=0.002$） | $p(0,0)$ | 距 OF(NC=8) 的 $L_2$ |
|---|---:|---:|
| OpenFOAM NC=8 | 0.98522 | — |
| 本项目修正开启 NC=8 | 0.98514 | **$4.5\times10^{-4}$** |
| 本项目修正开启 NC=16 | 0.98499 | $1.2\times10^{-3}$ |
| OpenFOAM NC=2 | 0.9009 | —（未收敛中间态） |

边界系数 $C_b$ 的 A/B（同 NC=8）：over-relaxed 形式 $L_2=4.5\times10^{-4}$，旧分量投影形式 $8.8\times10^{-4}$——它不是主因，但 over-relaxed 一致更近，且与扩散边界 $\beta_f$ 同型，已采纳（见上文 Pressure 节）；正交面上两形式恒等，正交回归不受影响。

### 已排除的假设（不要重复试错，2026-10）

对照中验证过、**不是**差异原因的假设（都在同一套瞬态通道/库埃特算例上做过单步与多步对照）：

- `ddtCorr`（动量的 `EulerDdtScheme::fvcDdtPhiCorr`）：逐字实现后无改善——其限幅器在"通量—速度失配与通量同量级"处把该项关闭，`stats` 显示几乎处处为零。
- `pimple.consistent()`：在 OpenFOAM 侧显式设 `consistent no`，对照结果与本项目**逐位相同**。
- 壁面压力 BC（`fixedFluxPressure` vs `zeroGradient`）：两种都稳定，不是差异点。
- 动量方程去掉压力梯度源、或加 PIMPLE 外层迭代：前者改变不动点、后者不属于 PISO 定义，都不是差异原因。

真正的根因是漏掉了每个附加修正子前的 `HbyA = rAU*UEqn.H()` 刷新（上文"必须维持的四条不变量"第 4 条）。

### 公式形式：绝对压力（本项目已采用）

| | 本项目 | OpenFOAM |
|---|--------|----------|
| 压力方程 | `A p = b`，$b = -\sum_f \text{outward}(F^{\hat u}_f-\mathit{crossP}_f) + \sum C_b p_b$，直接解**新压力** | `fvm::laplacian(rAtU, p) == fvc::div(phiHbyA)`，同样直接解**新压力** |
| 边界条件 | 直接复用 p 的物理边界（Dirichlet 值进右端、Neumann 零梯度） | 直接复用 p 的 patch 边界条件 |
| 通量重建 | 在持久通量场上就地修正（式见上文"修正与收敛判据"） | `phi = phiHbyA - pEqn.flux()` |

**为什么改**：右端可以直接由 `div(phiHbyA)` 装配，不必形成"旧压力梯度 − 矩阵系数"的相消差，也不再需要 $p'$ 的镜像边界对象（与 $p'$ 的等价性推导见上文"压力方程（绝对压力形式）"）。重构前本项目用的是 $p'$ 形式；当时排查一度怀疑两种形式会导致多修正子路径不同，**最终确认与公式形式无关**——差别来自驱动循环是否按修正子刷新 $\hat u$（OpenFOAM 因为 `H()` 读矩阵当前 `psi_` 而自动刷新），见上文"PISO 与 OpenFOAM 的对照结论"。

### 公式形式：非正交通量的隐式/显式分裂（2026-10-23，2026-10-26 更新）

非正交面上两边都把通量拆成"隐式（进矩阵）+ 显式（deferred，用上一迭代场求值）"，但拆法不同（分解家族见 Ferziger & Perić；over-relaxed 由 Muzaferija & Perić 1997 提出）：

| | 本项目（内部可选，默认 minimum-correction） | OpenFOAM（over-relaxed） |
|---|---|---|
| 内部隐式系数 | $\alpha_{min}=\lVert\mathbf S\rVert\cos\theta/\lVert\mathbf d\rVert$（默认，小）；$\alpha_{or}=(\mathbf S\cdot\mathbf S)/\max(\mathbf S\cdot\mathbf d,0.05\lVert\mathbf S\rVert\lVert\mathbf d\rVert)$（可选，大） | $\alpha_{over}=\lVert\mathbf S\rVert/(\lVert\mathbf d\rVert\cos\theta)$（大） |
| 内部显式修正向量 | 默认 $\mathbf k_{min}\perp\mathbf d$，$\lVert\mathbf k_{min}\rVert=\lVert\mathbf S\rVert\sin\theta$；可选 $\mathbf k_{or}=\mathbf S-\alpha_{or}\mathbf d$ | $\mathbf k_{over}\perp\mathbf S$，$\lVert\mathbf k_{over}\rVert=\lVert\mathbf S\rVert\tan\theta$ |
| 显式项梯度来源 | LSQ 单元梯度插值（4.3c） | Gauss linear（GG）插值 |
| 压力迁移率加权 | 分量式：$d_{U,f},d_{V,f}$ 各自插值、各乘各的 $\mathbf S$ 分量 | 标量式：$r_{AU}$ 插值成一个数 |
| 边界 Dirichlet 系数 | 两种 `nonOrthSplit` 下都是 $C_b$ over-relaxed（与 $\beta_f$ 同型，2026-10-22 起） | over-relaxed（`nonOrthDeltaCoeffs` 下限） |

无下限公式之比 $\alpha_{min}/\alpha_{or}=\cos^2\theta$（$17^\circ$ 面上约差 $9\%$）。四条恒等性必须区分：

1. **正交网格**：$\theta=0\Rightarrow\mathbf k\equiv0$、$\alpha_{min}=\alpha_{over}$——两套公式逐位相同（正交单步对照到求解器容差的原因；此为几何量 $\alpha,\mathbf k$ 层面的结论，压力 `crossP` 在旋转正交网格上仍含各向异性补全项，见「压力方程（绝对压力形式）」一节）；
2. **不动点（有精确条件）**：两个内部 split 的解相同，当且仅当面梯度满足 $\mathbf G_f\cdot\mathbf d_f=\Delta\phi_f$。LSQ 对线性场精确，因此线性场两模式严格恒等；一般场的固定点差为

   $$\sum_f \gamma_f(\alpha_{or}-\alpha_{min})(\mathbf G_f\cdot\mathbf d_f-\Delta\phi_f),$$

   是 $O(h^2)$ 的 split 依赖项，与 OpenFOAM 对照 NC=8 的 $4.5\times10^{-4}$ 残余同源（新增 deferred-sweep 测试锁定的正是这一层）；
3. **迭代中间态**：显式项滞后一个迭代求值，不同分裂给出不同迭代矩阵和不同轨迹；线性场收敛到同一固定点，一般场收敛到相差上述 $O(h^2)$ 项的固定点。
4. **内部面 vs 边界面**：内部面有显式补全项 $k\cdot G$，任意 $\alpha$ 与 $k=S-\alpha d$ 都只是把同一全梯度通量重新记账；边界面没有这个补全项（本项目与 OpenFOAM 的 `corrVecs` 均为零），$C_b/\beta_f$ 形式就是边界通量本身，因此两种形式的不动点不同。over 对纯法向梯度在任意倾斜面上精确；minimum 会把该法向通量乘 $\cos^2\theta$（$17^\circ$ 损失约 $8\%$，$70^\circ$ 损失约 $88\%$）且没有补全项补偿。over 加分母下限仍保证系数恒正并给锚定力保留下限；OpenFOAM 边界即 over，扩散 $\beta_f$ 与之同型。因此本项目的边界在两种 `nonOrthSplit` 下都保持 over；若将来要边界可选，必须先引入边界显式补全（$k_b\cdot\nabla\phi_b$ 的单侧边界梯度重构），这是已登记的后续题。**实测证据（2026-11-03，斜切通道 Poiseuille，`python/examples/skewed_poiseuille.py`）**：把 Dirichlet-p 放在倾角 $\arctan 0.3\approx16.7^\circ$ 的斜端面上，收敛解的剖面偏移约 $7\%$，与 $h$ 无关、随倾角正弦放大（n=16→32 误差不降），且剪切增大后 SIMPLE 发散；改为两端逐面速度 + 全 Neumann 解析压力后误差降为 $O(h)$（Dirichlet-u 切向截断，系数小），入口通量与离散解析和精确相等。这正是边界补全缺失的直接后果，为登记后续题提供优先级证据。

第 3 条就是"斜交网格对照"一节 NC=2 差异的来源。实测（梯形网格、$\Delta t=0.002$）：NC=2 时双方距各自固定点基本等距（$L_2$ 7.1e-2 vs 7.4e-2），互距 9.6e-2；NC=8 时互距降到 4.5e-4。多步运行把每步迭代截断误差几何冲刷（我方 NC2−NC8 的 $L_2$：单步 7.1e-2 → 10 步 1.4e-3 → 200 步 2.5e-6，OpenFOAM 同样）；发展流阶段双方残余约 1e-2 的差属于两个二阶格式间的 $O(h^2)$ 正常距离，与迭代路径无关。
**已登记后续题：修正限制器（limited correction，2026-10-27 登记、暂缓）**：deferred correction 的显式/隐式比约为 $\tan\theta$（$45^\circ\to1$、$70^\circ\to2.75$、$85^\circ\to11.4$），$\theta\gtrsim70^\circ$ 的病态网格上外迭代/正确子迭代可能极慢或发散；OpenFOAM 的 `limited` snGrad/laplacian 用 $l\in[0,1]$ 混合系数截断显式项换稳定（$l=1$ 全修正，$l=0$ 纯 over 隐式）。当前无此类网格（斜交梯形对照在 $l=1$ 下已收敛，$L_2$ 4.5e-4@NC=8），且已有 OverRelaxed split（隐式恒正）与 `nNonOrthogonalCorrectors`（刷新滞后）两个部分缓解，故不加；出现真实病态网格案例时再加，默认 $l=1$ 保持既有行为与全部测试不变。

### 数据结构与核心环节

| 环节 | 本项目 | OpenFOAM |
|------|--------|----------|
| 动量对角 | `MomentumAssembly.diag` 显式导出 | `rAU = 1.0/UEqn.A()` |
| 非压力速度 | `computeUHat`：$(b^{np}_P - \sum_{N\ne P} A_{PN} u_N)/a_P$；步初用 $u^*$ 求值，之后每个附加修正子前用当前 $u$ 重算（`refreshUHat`）；装配右端的 `phiHbyA` 取 $\rho \hat u_f\cdot\mathbf S_f$ | `HbyA = rAU * UEqn.H()`；`phiHbyA = fvc::flux(HbyA) + rAUf·ddtCorr(...)`；`H()` 用矩阵当前持有的 `psi_`，因此每个修正子自动重算 |
| 瞬态算法 | PISO：一次预测 + `nCorrectors` 次修正，无欠松弛；每个附加修正子前重算 $\hat u$ | PISO / PIMPLE，`nCorrectors`/`nOuterCorrectors` |
| 奇异性 | 参考单元**消元**（钉住 0 号单元旧压力，矩阵缩一维，严格 SPD） | `pEqn.setReference(refCell, refValue)`：软钉，`b_ref += A_ref,ref·p_ref; A_ref,ref *= 2`，矩阵尺寸不变 |
| 封闭域相容性 | `checkFluxCompatibility`：入口检查边界净通量，不平衡则抛异常 | `adjustPhi` 强制边界净通量为零（自动修正而非报错） |
| 松弛 | 稳态 Patankar 动量松弛；压力场 `p += α_p(p_sol − p_old)`，速度/通量用未松弛解；瞬态无松弛 | `UEqn.relax()`；`p.relax()` 在 `U = HbyA − rAU·grad(p)` 之前；另有 SIMPLEC 选项 |

### 值得借鉴与不宜照搬

**值得借鉴**（尚未实现，按对本项目的价值排序）：

1. **SIMPLEC 选项**——仅需改对角系数 $d = 1/(a_P - \sum_N a_N)$，教学上可直接对比迭代数差异。
2. **PIMPLE 外层迭代**（`nOuterCorrectors > 1`，每个外层重新解动量方程）——大 Courant 数时的标准做法，是修正子数不够用时的正解。（`ddtCorr` 已排除，见上文"已排除的假设"。）
3. 次要项：动量预测开关、按场独立的收敛阈值。

**不宜照搬**：`setReference`（消元法更干净、矩阵更小）；patch/fvMatrix 重型抽象层（为非结构网格通用性付的代价，教学项目会淹没算法主线）。本项目已采纳受控的非正交修正形式：`nNonOrthogonalCorrectors` 默认为 0（一次压力求解），需要时按上述子循环开启；不再把它表述为“仅当引入斜交网格才有意义”的未采纳项。
