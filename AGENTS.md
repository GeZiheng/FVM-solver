# AGENTS.md

## Project State

A ledger, not a changelog: one line per item, evidence in `docs/` and the plan changelogs. Add a line when a plan is delivered; results, lessons and verdicts go to the docs.

- **Delivered** (status of 2026-12-05): phases 1–4.2 and 4.3a–c; application phases A–B (cavity vs Ghia, planar Poiseuille, Stokes oscillating plate, backward-facing step, cylinder); Phase 5 — 5.1 per-face Dirichlet in `BoundaryField`, 5.2 AMGCL backend (`FVM_BUILD_AMGCL=ON`), 5.3 validation cases (cavity Re=3200, cylinder Re=20/40 on the O-4 multiblock mesh, backward-facing step Re=389, skewed channel, Taylor–Green transient, Re=100 vortex shedding) with OpenFOAM-14 cross-checks — evidence `docs/numerical.md`, `docs/python.md`. Phase 6: see **Next Phase**.
- **Open items outside Phase 6**: Re=20 cylinder core-refinement stability frontier; Taylor–Green temporal order non-monotone at fixed dt (open mechanism) — `docs/numerical.md`.
- **Tests** (hand-maintained baseline; README points here): last recorded green 2026-12-05 — 118 C++ cases (115 + 3 AMGCL, which exist only in the `FVM_BUILD_AMGCL=ON` build), `pyfvm_tests` 82, application layer 13 entries (5 in `application_default`). ROM example drivers are not registered in the application layer.
- **Capabilities & layout**: see `README.md`. No C++ demo executable.
- **Solver structure**: reusable `predictMomentum` / `correctPressure` primitives (`Momentum`/`Pressure`); `Simple`/`Piso` are thin drivers — extend the primitives, not the loops.
- **PISO**: working (`tests/test_piso.cpp`); invariants and cross-check evidence: **Key Design Decisions** + `docs/numerical.md` (via the `openfoam` MCP server).

## Skills (`.agents/skills/`, shared by Codex, OpenCode, ZCode and Claude Code)

All four agents load the project skills from `.agents/skills` (Codex: project skill root; OpenCode: `skills.paths` in `opencode.json`; ZCode: native `.agents/skills` scan; Claude Code scans only `.claude/skills/`, so `.claude/skills/refactor-code/SKILL.md` is an entry stub that tells it to read the same file). Use them:

- **`refactor-code`** — every planned change to this project's code goes through its four phases (plan → edit → review → docs). Phase 1 must present a plan and wait for the user's confirmation before any code is touched.

There is no OpenFOAM skill: cross-check mechanics live in the `openfoam` MCP server, conclusions in `docs/numerical.md`.

## Subagent Policy

This section is the single source of truth for delegation (routing table, code-edit default, docs gate, read-only triggers, session shape, parent-owned work, model-pin rules). The same five briefs run on three harnesses — Codex (`.codex/agents/*.toml`), ZCode (`.zcode/agents/*.md`) and Claude Code (`.claude/agents/*.md`) — and each agent's model pin and tool restrictions live in its definition file, never restated here. **Delegation is the default** (user decision 2026-11-29): Phase-2 code edits go to `fvm-implementer` and the Phase-3 review to `fvm-reviewer`, and a code edit the parent performs itself needs a one-line reason in the plan; documentation updates pass the docs gate and read-only agents the triggers below. Runtime behaviour lives in the agent files; the `refactor-code` skill only maps workflow phases to agents, never restating policy.

**Model pins — verify, never assume.** The `model:` frontmatter must be the fully-qualified id (`providerId/modelId$level` in ZCode; a full model id plus `effort: high` in Claude Code) — never an alias that resolves outside the repo, never `inherit`: `inherit`, an empty value, and **any unparseable value — a bare name such as `GLM-5.3-Flash$max` — silently take the session model**. Without an explicit level the sub-agent's effort follows the session's current effort; ZCode and Claude Code pin it to `high` (user decision 2026-12-01), the Codex toml sets none. The ZCode pins were verified on 2026-12-05 — a no-tool probe of each of the five twins completed with zero tool calls and every `query_source='subagent'` row named `bigmodel-api` / `GLM-5.3-Flash` at `variant=high`; the Codex side is not covered by that measurement. Agent definitions are read once at session start, so a pin edit takes effect only in the next session: after any account, pin or level change, run a no-tool probe in a fresh session and confirm in ZCode's local `~/.zcode/cli/db/db.sqlite` table `model_usage` (query a private copy — copy `db.sqlite` first, then `db.sqlite-wal`, into a scratch directory; a live `?immutable=1` open ignores the `-wal` file) that the new `query_source='subagent'` row names the intended `provider_id`/`model_id` and `variant`. The pin may name any account configured in ZCode, not only the session's; an account that is no longer configured fails loudly with provider-not-found — never trade that for an accidental `inherit`. History, measurements and probe records: `.agents/notes/zcode-model-pin.md` (the notes directory is git-ignored, so a local file).

| Task class | Default agent | Mode |
| --- | --- | --- |
| Code-edit groups under an approved plan (refactor Phase 2) — the default executor | `fvm-implementer` | serialized, disjoint write scopes |
| Structural/style review of the whole diff (Phase 3 only) — the default reviewer | `fvm-reviewer` | may run in parallel |
| Gate-passing documentation updates (Phase 4) | `fvm-docs` | serialized |
| Build / ctest / binding / OpenFOAM log triage (trigger-gated) | `fvm-test-triage` | may run in parallel |
| Read-only fact-finding answering one specific question (trigger-gated) | `fvm-explorer` | may run in parallel |

**Code-edit default** — every Phase-2 step group is executed by `fvm-implementer`; the Phase 1 plan labels each group's executor and records a one-line reason for any group the parent executes itself. The parent edits code itself only for a **trivial mechanical edit** (no design content and a few changed lines: a one-line ctest registration, a rename, a docstring fix), a **spawn failure** after a retry (failure and fallback recorded in the plan), or a **user instruction** for that group. Three rules keep the default safe:

- **Design stays with the parent**: formulas, sign/index conventions, boundary handling, and every call site are fixed by the plan and carried by the brief; an uncovered detail is a stop-and-report question, not a child decision. The brief carries the design, not the final code — the child writes the code.
- **Findings go back to the child**: defects from the parent's gate review and answers to stop-and-report questions are queued to the same `fvm-implementer` session; the parent patches code itself only under the trivial-edit rule.
- **Latency is accepted**: one round trip costs a measured floor of ~40 s and ~1k parent-side coordination tokens, and the October benchmark (`.agents/notes/fvm-implementer-benchmark.md`) found parent-direct faster on small work; the user chose sub-agent execution anyway so that execution runs on the flash model and the parent context stays with design and review. Do not re-litigate this with the benchmark.

**Docs gate** — `fvm-docs` runs the Phase-4 update when it touches >= 3 files, or >= 2 files with >= 100 changed lines, or applies one pattern at >= 3 call sites; otherwise parent-direct with a one-line reason. The docs gate measures edits — read-only agents use the triggers below (normal in-policy delegations, never gate overrides).

**Read-only triggers** — `fvm-explorer`: >= 2 independent read-only questions fan out while the parent advances the critical path (Phase 1 planning is the natural slot), or a whole-file / cross-module / multi-doc sweep (> ~150 lines) where only the distilled conclusion matters; blocking questions are parent-direct, solver-sensitive numerical-design reading is first-hand (headers, signatures, narrow windows). `fvm-test-triage`: the structured report (`first_error` / `tail` / `summarize_log`) is not self-explanatory and full-log or multi-cycle triage would flood parent context, triage parallels parent work, or the Phase-2 fuse rule routes a stalled group there; a single obvious failure read straight from the report is parent-direct. Each read-only dispatch must outweigh the fixed overhead; when in doubt, parent-direct — for code edits the default is reversed (see above).

**Session shape** — one approved plan, one persistent `fvm-implementer` session: spawn once with the step-group overview plus the first brief, feed later groups as queued messages, review each group's diff (`git diff --stat`, then the touched hunks) before the next, close when the plan is done — never respawn per group. Give flash sub-agents fresh context and a self-contained brief, never `fork_context` (it inherits the parent model and whole context); close every sub-agent once done (completed agents keep occupying a concurrency slot).

**Reviewer rule** — `fvm-reviewer` is the ungated exception and the default reviewer: exactly once per diff, on the whole diff, Phase 3 only. A provider/quota spawn failure is retried after the reset and recorded in the plan; the parent reviews in its place only when the user says not to wait. Phase-2 gate reviews are the parent's own quick pass; a stalled group goes to the fuse rule (triage it yourself or via `fvm-test-triage`), never to a mid-Phase-2 reviewer.

**Briefs & reports** — briefs carry scope files, interface/invariants, the call-site list, the validation instruction, and the trivial details the child may decide. Reports: <= 150 words (changed files, validation status, deviations, risks); long material goes to `.agents/notes/<topic>.md`, the report returns summary plus path. Batching trial: up to 3 disjoint porter-class groups per message, one combined report; otherwise one brief per gate review.

**Parent-owned work** — requirements analysis, decomposition, architecture, numerical design decisions, conflict resolution, final integration, and final review of solver-sensitive code (SIMPLE/PISO, pressure correction, Rhie–Chow, flux reconstruction, boundary flux logic); delegable only with a design-complete brief. A flash child escalates ambiguity, repeated test failures, numerical-risk findings, or cross-module changes instead of deciding them; parallel children never edit overlapping files.

**Measured non-levers** (do not re-litigate without new data): reasoning-effort overrides (A/B: 40 s vs 41 s), respawning the implementer per group, removing stop-and-report.

### Token discipline (the parent context is the scarce resource)

- Run one refactor phase per parent session; state handed across phases or across agent sessions goes through `AGENTS.md` / `docs/`, never through conversation history.
- Prefer an `fvm-explorer` distillation over the parent reading whole files; when the parent must read, read headers, signatures or narrow line windows, and run `git diff --stat` before any full diff.
- `build_and_test` reports success compactly by default (`quiet=true`); pass `quiet=false` only when triaging a failure needs the full transcript.

## Architecture

- The code is organized into `core`, `math`, `io`, and `numerical` modules, with optional `pyfvm` bindings and `doctest` coverage in `tests/`.
- The numerical stack is mesh-generic; `Momentum`/`Pressure` are reusable primitives and `Simple`/`Piso` are thin drivers.
- The strict inter-module dependency rule is kept in **Naming Conventions** below.

Full directory layout: see README.md (Project Structure).

## Naming Conventions

- **Strict sub-namespaces**: `fvm::core`, `fvm::math`, `fvm::io`, `fvm::numerical`; each module has its own `include/` + `src/`.
- Cross-module dependencies use `using` declarations for brevity (e.g. `math` uses `fvm::core::Scalar`). Declare them **inside the module's own namespace**, never at global scope: a global-scope `using` injects the alias into every translation unit that includes the header, hides missing includes (each header must list the aliases it actually uses), and collides with Eigen/pybind11 internals (measured: 269 MSVC C4459 warnings). A using-declaration imports one name only — it does not nest the other namespace.
- **Dependency rule**: `core` → nothing; `math` → core (+ Eigen); `io` → core; `numerical` → core + math. Inside `numerical`: `Momentum` → Diffusion/Convection/GridOperators/TransportEquation/TimeScheme; `Pressure` → Momentum/GridOperators; `Simple`/`Piso` → Momentum/Pressure/Convection (they own the linear solvers). Do not introduce cycles.
- **Source files stay pure ASCII** (MSVC C4819); docs are Chinese, code comments English.
- **Commit messages are English**, conventional-commit style (`feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:`, optional `(scope)`); imperative subject line, no trailing period.

## Build Instructions

Human-facing prerequisites and the canonical manual CMake/CTest commands are in README.md (Build & Test); use them only when the MCP tool is unavailable.

**IMPORTANT for agents:** use the `build-and-test` MCP tool instead of shelling out to `cmake`/`ctest`/`ninja` — it runs **outside** the agent sandbox (vcpkg writes under `$VCPKG_ROOT`). Options: `config` Release/Debug, `target` all/fvm_tests/pyfvm, `run` none/unit/application/all (`unit` = ctest `-LE application`, fast; `application` = ctest `-L application`, requires `python=true`; the old `tests` value aliases `all`), `python` true/false, `quiet` true/false, `wait` true/false, `cmake_args`（可选字符串，仅 `-D<NAME>=<VALUE>` token，追加到 configure；ON 模式验证用，例如 `-DFVM_BUILD_AMGCL=ON`） (defaults: Release, all, unit, false, true, inferred — synchronous for `none`/`unit`, background for `application`/`all`). `python=true` builds the bindings into the separate `build/<config>-agent-py` directory; ctest there also runs `pyfvm_tests`. In a code-modification workflow use the defaults unless the step says otherwise (refactor Phase 2's grouped validation is the exception; the `refactor-code` skill owns that granularity); confirm options first when the user asks for a build/test directly. Python case scripts need no sandbox escape.

## MCP Servers

Two project-scoped stdio JSON-RPC servers (plain-stdlib Python): `build-and-test` and `openfoam`, registered in `.codex/config.toml` / `opencode.json` / `.zcode/config.json` / `.mcp.json` (Claude Code) and running **outside** the agent sandbox — that is what makes WSL and vcpkg access work. Prefer them; manual fallback commands: README.md (Build & Test). Harness internals (file map, env vars, verification rules): README.md, "Agent 开发环境（harness）".

### build-and-test (`.agents/mcp/build_and_test_server.py`)

Two tools, `build_and_test(...)` and `test_status()` configure, build and run layered ctest; options and defaults: **Build Instructions** above. It deliberately runs no arbitrary scripts — binding regression lives in `pyfvm_tests`. The ZCode registration sets `FVM_MCP_SYNC_ONLY=1` (`.zcode/config.json`): that harness wedges the detached background grandchildren at interpreter startup, so every run executes synchronously there — `test_status` is unused, a long run blocks the single-threaded server until it finishes, and when the client's tool call times out (~30 s) the server still completes and the result is read from `build_and_test.log`; sync application runs use `FVM_MCP_SYNC_RUN_TIMEOUT` (default 14400 s) instead of the 1800 s unit cap.

**WSL twin**: `build-and-test-wsl` runs the same script with the WSL `python3` (`wsl.exe -e bash -lc "exec python3 .agents/mcp/build_and_test_server.py"`) to reproduce the Linux build path locally (e.g. `-fPIC` link issues) before CI. Same two tools and auto-approval; build dirs are suffixed `-wsl` (or live under `FVM_BUILD_ROOT` for ext4 speed), async markers carry a `host` field so the two instances never reap each other's stale runs. Prerequisites inside the default distro: `python3`, `cmake`, `ninja`, a C++ toolchain and Linux vcpkg (env `VCPKG_ROOT`, exported in `~/.profile` — `bash -lc` never sees interactive-only `.bashrc` exports); missing pieces are a stop-and-report condition, not something to install autonomously.

### openfoam (`.agents/mcp/openfoam_server.py`)

The single entry point for OpenFOAM-14 reference checks (structured JSON; parameters live in the tool schemas). Beyond the tool schemas, three points of know-how:

- `run_case` — fresh timestamped case dir, starts `foamRun` in the background; the run lives only as long as the MCP server process — never restart the agent session mid-run.
- `summarize_log` — per-step residual table; `res_p` of the *second* p solve is the fingerprint that the extra corrector is really advancing.
- `extract_fields` — ascii cases only; `writeFormat binary` rejected.

Comparison discipline (full protocol: `docs/numerical.md` §对比纪律): fix the contract first; **single step** first (`end_time == dt`, `p(0,0)` + inlet `phi/S` to solver tolerance); one configuration per directory; `nCorrectors = 1` and `= 2`; never loosen tolerances.

Only `run_case` needs the user's approval — ask before calling it; `build_and_test` and the read-only `openfoam` tools are auto-approved. ZCode has no per-tool approval mechanism, so its sessions honor that contract behaviorally. Per-harness enforcement (OpenCode shell-deny, Claude Code `.claude/settings.json` ask/deny rules) and hardening: README "Agent 开发环境（harness）". Helper scripts (`.agents/mcp/openfoam/`) are the human fallback. Never modify the OpenFOAM source tree or an existing case directory.

## Key Design Decisions

Rules only; derivations and evidence: `docs/<module>.md` (mainly `docs/numerical.md`). Keep in sync with design changes.

- **LinearSolver is abstract** (`createEigenBiCGSTAB` / `createEigenCG` / `createEigenSparseLU` / `createEigenBiCGSTABILUT`); `makeLinearSolver(cfg)` dispatches on the orthogonal `backend` × `method` pair (method also has the eigen-only `"bicgstab_ilut"`; unknown pairs throw `invalid_argument`, the amgcl family on an OFF build throws `runtime_error` before the method check). Consumers: the pyfvm single-system entries and, since 5.3-1, `Simple`/`Piso` — momentum `solverConfig`, pressure `pressureSolverConfig`, independent fields; unset = bit-identical to the old hardcoded factories, and the pressure no longer inherits `solverConfig` tolerances (all repo examples set it explicitly). The AMGCL backend exists behind `FVM_BUILD_AMGCL=ON`（`createAmgclCG` / `createAmgclBiCGSTAB`，overlay port `ports/amgcl`，TU 级 `AMGCL_NO_BOOST`）；Hypre remains a subclass + factory exercise. **SparseMatrix wraps Eigen** and exposes only `insert`, `finalize`, `native()` (`docs/math.md`).
- **Mesh abstraction is face-first**: `fvm::core::Mesh` exposes unified interior/boundary face ids and patch topology; `CartesianMesh` and `UnstructuredMesh` implement it; cells stay cell-centered. Numerical code sees only `const Mesh&` — `src/numerical` must not include `CartesianMesh.h` — while `CartesianMesh` keeps its structured convenience layer (`docs/core.md`).
- **Mesh/flux conventions are owner-relative**: `S` points outward from the owner; interior `phi > 0` means owner→neighbour and boundary `phi` is owner-outward; patches stay east/north/west/south (0/1/2/3); structured VTK output uses `.vti` ImageData, unstructured uses `.vtu` UnstructuredGrid (node counts 3/4/other → VTK types 5/9/7; field names XML-escaped) (`docs/core.md`).
- **Dual-representation regression discipline**: `makeStructuredMesh` + `tests/test_mesh_dual.cpp` lock geometry, operators, coupled momentum assembly, and end-to-end SIMPLE equivalence (`docs/numerical.md` §4.3a).
- **SU2 mesh input is strict and marker-ordered**: `io::readSu2` maps a 2D SU2 ASCII file onto `MeshInput` and delegates topology validation to `UnstructuredMesh`; marker file order is the patch order, and every off-contract variant is rejected (`docs/io.md`).
- **Assembly accumulates**: `assembleDiffusion`/`assembleConvection` add into `(A, b)` without zeroing; `assembleTransport` owns the full assembly and returns an unfinalized `EquationSystem` (`docs/numerical.md`).
- **Flux is first-class** (OpenFOAM `phi`): assemblers take a `FaceFluxField`, never a velocity field; build it with `interpolateCellVelocityFlux` or `computeMassFlux` (`docs/core.md`).
- **Source terms follow Patankar**: `S(phi) = Sc + Sp*phi` per unit volume, `Sp <= 0` enforced by exception (`docs/numerical.md`).
- **`SolverConfig::tolerance` is a relative residual** `|Ax-b|/|b|`; the BiCGSTAB wrapper scales Eigen's tolerance by `|b|` and checks convergence itself — never rely on `solver.info()` (`docs/math.md`).
- **SIMPLE (collocated + Rhie–Chow)**: Gauss-form pressure source `sum_f p_f S_f`; relaxed diagonal read from a finalized matrix copy; `d = V/a_P` interpolated to faces and projected on `S_f`; the persistent flux is overwritten with the pressure-free `phiHbyA` and corrected in place; per-face `C`/`Cb` are derived once, stored per face, and read back by the correction (`docs/numerical.md` §Pressure).
- **Pressure equation is assembled for the absolute pressure**: `A p = b`, `b = -sum_f outward(phiHbyA_f) + sum_Dirichlet C_b p_b` — a wrong RHS sign creates positive feedback and blows up (`docs/numerical.md`).
- **Boundary face fluxes are same-sourced as the interior**: boundary `phiHbyA` uses the pressure-free `uHat` (or the Dirichlet velocity value), `p_b` enters the RHS, and the pressure term is applied to the flux afterwards — never use `uStar` there (`docs/numerical.md`).
- **Pure-Neumann pressure uses reference-cell elimination**: drop cell 0 and pin `p_0 = p_old(0)` (keeps CG SPD); closed domains must pass `checkFluxCompatibility` at entry; `correctPressure` rebalances `phiHbyA` on every corrector (`docs/numerical.md`).
- **Time integration is an implicit theta scheme** (`TimeTerm{rho, dt, scheme}`; `dt <= 0` means steady); the ddt term lives inside the shared momentum operator, and `solveSimple` passes `TimeTerm{}` (`docs/numerical.md` §TimeScheme).
- **Transient momentum requires `relaxation == 1`**; the ddt diagonal `rho V/dt` is part of `a_P`, so `d = V/a_P` is transient-consistent (`docs/numerical.md`).
- **`correctPressure` reconstructs flux and velocity from the *unrelaxed* solved pressure** (`u = uHat - d grad(p_solved)`, physical p BCs): stored `p` may be relaxed while the velocity takes the full correction; there is no `cumulativeVelocityCorrection` flag and no ordering constraint (`docs/numerical.md` §修正与收敛判据).
- **SIMPLE/PISO reuse the same predictor/corrector, and PISO must refresh the Rhie–Chow data between correctors**: `refreshUHat(pred, velocity)` before every corrector after the first; `solvePiso` rejects `nCorrectors < 2` (`docs/numerical.md` §Piso).
- **Per-face boundary values resolve through `valueAt(face)`**: `setValues(patch, type, values)` scatters values in `mesh.patchFaces(patch)` traversal order into a global face-indexed store (O(1) lookup); `valueAt` returns the per-face value or falls back to the patch constant, so the default path is bit-identical to before. Dirichlet values are face values phi_b, Neumann values are face normal derivatives d(phi)/dn; the BC type stays patch-level, and every boundary consumer (divergence/LSQ gradients, convection boundary velocity and inflow RHS, diffusion boundary RHS, pressure phiHbyA and C_b*p_b) reads through `valueAt` (`docs/numerical.md` §BoundaryCondition).
- **Non-orthogonal/skewness corrections are on by default and are identically zero on Cartesian meshes**: diffusion cross-term `X = gamma*(k·G)` is RHS-only (matrix symmetry/SPD unchanged, no boundary correction); pressure uses `crossP = rho*(dUf*R.x*S.x + dVf*R.y*S.y)` with `nNonOrthogonalCorrectors+1` solves per corrector and only the final sub-iteration writing flux; skew correction applies only to Central convection and interior mass-flux interpolation; LSQ gradients supply correction gradients. `nonOrthSplit` always selects the interior `(alpha,k)` pair (`MinimumCorrection` by default, `OverRelaxed` optional); `nonOrthogonalDiffusion` gates only the explicit cross terms (diffusion `X` and pressure `crossP`). The two interior splits match exactly only when `G·d = Δφ` (LSQ-exact linear fields); otherwise their fixed points differ at O(h²). Boundaries stay over-relaxed in both modes because they have no explicit completion term. The Dirichlet-p boundary coefficient `C_b` is over-relaxed (`rho*(dU*Sx^2 + dV*Sy^2)/max(S.delta, 0.05|S||delta|)`), consistent with the diffusion boundary `beta_f`; on non-orthogonal meshes a single-step cross-check is only meaningful at converged corrector counts (split-dependent intermediate states, `docs/numerical.md` §斜交网格对照). On rotated-orthogonal meshes pressure `crossP` keeps an anisotropy-completion term whenever `dUf != dVf`, so never skip it based on `maxNonOrthogonality ≈ 0` (diffusion `X` and skew terms are exactly zero there, `docs/numerical.md` §压力方程). Drivers warn via `meshQualityWarning` (non-orthogonality > 70°, skewness `|s|/|d| > 1`) and reject negative `nNonOrthogonalCorrectors` (`docs/numerical.md` §4.3c).

## Next Phase (Phase 6)

Roadmap (single source of truth): see README.md §路线图 → Phase 6. This section tracks execution progress only — do not restate the roadmap here.

Plans and changelogs: `.agents/plans/phase6-*.md`; design and evidence: `docs/rom.md`.

| Batch | Delivered | Evidence |
| --- | --- | --- |
| 6.1 ROM snapshot contract + POD/DMD offline pipeline | 2026-11-12 | `docs/rom.md` |
| 6.2 `pyfvm.assemble_momentum` binding | 2026-11-13 | `docs/python.md`, `docs/rom.md` |
| 6.3 velocity-only POD-Galerkin ROM | 2026-11-13 | `docs/rom.md` §Galerkin ROM |
| 6.4 predictive pressure projection | 2026-11-14 | `docs/rom.md` §压力响应的演进 |
| 6.5a projection assembly dedup | 2026-11-15 | same |
| 6.5b offline precomputed operators — partial: the affine pressure closure is UNSTABLE (diagnostics and short horizons only) | 2026-11-16 | same |
| 6.5c M1 pressure-basis ROM | 2026-11-17 | same |
| 6.5c M2 reduced pressure solve | 2026-11-18 | same |
| Validation-case expansion (Stokes oscillating plate, BFS startup, `parameter_fn`) | 2026-11-20 | `docs/rom.md` §验证算例扩容 |
| Re-parametrized shedding ROM | 2026-11-23/24 | `docs/rom.md` §Re 参数化 ROM |
| Visualization outputs (`--frames`, CSV exports) | 2026-11-26 | `docs/rom.md`, plan changelog |
| Cavity steady Re-parametrized ROM | 2026-12-03 | `docs/rom.md` §cavity 定态 Re 参数化 ROM |

Registered, not chartered:

- Re-parametrized shedding ROM remedies: the trajectory is stable but the amplitude decays (union POD basis); per-member stationary windows, closer anchors, higher rank (`docs/rom.md` §幅值衰减与成因). Gates honestly missed there (gate 3), in 6.5c M2 (trajectory vs M1, cost) and in the cavity ROM (gate 4) are recorded in the docs, not redefined.
- General boundary-term factoring for arbitrary time-dependent BCs (the 6.5b-plan D1 item is delivered in the single-known-parameter form only, `parameter_fn`).
- Sub-10 ms/step ROM: would require attacking the M1 shared floor (field reconstruction + export assembly), outside the M2 "only `Pressure.cpp`" boundary.
- Condition-triggered candidates: ROM analysis MCP; meshgen MCP unchanged from Phase 5.
