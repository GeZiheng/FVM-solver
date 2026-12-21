# Agent harness：逐家差异、手工验证与已知局限

本文承接 [`README.md`](../README.md) §Agent 开发环境（harness）：那边保留三层单一出处模型、文件图与跨 harness 的要点；本文收各 harness 的强制手段细则与差异、环境变量、手工验证、扩展规则与已知局限。规则本体（委派策略、构建说明、MCP 服务器的使用与审批）在 [`AGENTS.md`](../AGENTS.md)。

## 强制手段（逐 harness）

同一契约：`run_case` 需审批；`build_and_test`（含 WSL 实例）与 openfoam 只读工具免批；禁止 shell 直调 `cmake`/`ctest`/`ninja`/`fvm_tests`。README 的要点只列机制与文件，各 harness 的具体规则文本如下：

- 审批模式记录在 `.codex/config.toml`：当前仅 `run_case` 需要审批；`build_and_test`（含 WSL 实例）免批（副作用仅限仓库内 `build/`、`FVM_BUILD_ROOT` 覆盖指定的构建根与各自 vcpkg 缓存，且持久 implementer 工作流依赖无人工介入的中间编译检查），`openfoam` 的只读工具默认免批；三个只读子 agent（fvm-explorer/fvm-reviewer/fvm-test-triage）的 toml 另有"禁调 `build_and_test`/`run_case`"的指令。OpenCode 侧在 `opencode.json` 对齐同一契约：V2 `permissions` 数组中 `openfoam_run_case` 为 `ask`、其余 openfoam 工具走默认放行，shell 规则 deny 一切 `cmake`/`ctest`/`ninja`/`fvm_tests` 直调（强制走 `build-and-test` MCP 工具）。ZCode 侧在 `.zcode/config.json` 注册同一组 server 并自动连接，但没有 per-tool 审批与 shell deny 机制：`run_case` 需确认改由 AGENTS.md 的行为约定承担（ZCode 会话中调用 `run_case` 前先征得用户同意），shell 直调 cmake/ctest 的禁令同样以 AGENTS.md 指令为准。Claude Code 侧在 `.claude/settings.json` 用 permissions 强制同一契约：`mcp__openfoam__run_case` 为 `ask`（ask 优先于 allow），`build-and-test`（含 WSL 实例）的全部工具与 openfoam 六个只读工具为 `allow`，直调 `cmake`/`ctest`/`ninja`/`*fvm_tests*` 的 Bash 与 PowerShell 命令为 `deny`。Antigravity 侧通过工作区插件 `.agents/plugins/fvm-harness/hooks.json` + `hooks/pre_tool_guard.py`（`PreToolUse`）对齐同一契约：`run_command` 直调 `cmake`/`ctest`/`ninja`（含复合命令与引号路径）或含 `fvm_tests` 返回 `deny`，`call_mcp_tool`（lazy）与 `mcp_*`（eager）两种形态下命中 `openfoam` `run_case`（含插件前缀 `fvm-harness_openfoam`）返回 `force_ask`，其余工具放行。

## 逐 harness 差异

- ZCode 侧 `.zcode/config.json` 给 Windows 实例设了 `FVM_MCP_SYNC_ONLY=1`：server 一律同步执行，不起后台 ctest（原因见 `.agents/mcp/build_and_test_server.py` 中 `SYNC_ONLY` 处的注释：该 harness 会把脱离的后台孙进程卡在解释器启动处，请求期内的子进程不受影响），因此 `test_status` 没有可轮询的对象。同步运行会超出客户端约 30 s 的工具调用超时：客户端报 `timed out after 30000ms`（2026-12-18 实测，`build_and_test(Release, python=true, run=unit)`，ctest 实际 44 s），**这不是失败**——server 在沙箱外照常跑完，结果落在 `build/<config>-agent[-py]/build_and_test.log`，读 ctest 汇总行（`100% tests passed, 0 tests failed out of N` 与 `Total Test time`）即可，不要重跑；需要等待时用只读的循环检查该行。

- ZCode 模型钉定探针验证：ZCode 的钉定在 2026-12-11 改指 `account:bigmodel-individual-coding-plan/GLM-5.3-Flash$high`（主机上已没有 `bigmodel-api` 这个 provider），当日已在全新会话中验证五个孪生定义各做一次无工具探针全部完成，`model_usage` 中最新 `query_source='subagent'` 行均写入预期的 `provider_id`/`model_id` 与 `variant=high`（该测量不覆盖 Codex 一侧）。agent 定义在会话启动时只读取一次，账号、钉定或档位变更后须在全新会话跑一次无工具探针，并在 ZCode 本地的 `~/.zcode/cli/db/db.sqlite` 的 `model_usage` 表核实（查私有副本——先把 `db.sqlite`、再把 `db.sqlite-wal` 复制到临时目录；对在线库以 `?immutable=1` 打开会忽略 `-wal` 文件）。钉定可写 ZCode 已配置的任意账号，账号失效时以 provider-not-found 报错；历史与探针记录见 `.agents/notes/zcode-model-pin.md`。

- Claude Code 侧的三处差异：`.mcp.json` 注册的 server 首次使用须在会话里批准一次（`claude mcp list` 即使在会话里已批准后仍可能显示 Pending approval，连接状态以会话内 `/mcp` 为准），`permissions.allow` 在工作区信任后生效；主会话里超过两分钟的 MCP 调用自动转为后台任务，结果以任务通知返回（子 agent 内的调用保持阻塞），server 单线程，重复调用只会排队重跑；两个 build server 因此注册 `timeout: 21600000`（毫秒）——Claude Code 对 stdio server 默认 30 分钟无响应即按空闲中止，而 server 在构建/测试期间不发 progress，per-server `timeout` 同时是空闲判定下限与单次调用硬上限，取 6 h ≥ server 自身同步路径上限之和（env 300 s + configure 1800 s + build 1800 s + 同步 application 14400 s），保证总由 server 先返回结构化结果。

- Antigravity 侧的差异：工作区插件 `.agents/plugins/fvm-harness/` 中的 MCP server 会自动加插件前缀命名（实测为 `fvm-harness_build-and-test`、`fvm-harness_build-and-test-wsl`、`fvm-harness_openfoam`）；`mcp_config.json` 仅接受 `command`/`args`/`cwd`/`env`/`disabled`/`variables`（不支持 `type`/`timeout`），三者统一设 `"cwd": "../../.."` 解析到仓库根，且不设 `FVM_MCP_SYNC_ONLY=1`（保持 `run=application/all` 后台异步 + `test_status` 轮询）；`agents/fvm-*.md` 不写第三方 `model:`/`effort:` frontmatter，由父 agent 在调用 `invoke_subagent` 时通过 `Model="flash"` 选择轻量档位（Orchestrator 模式下阶段 2 由执行模型直接改代码，不叠套 `fvm-implementer`，只读与文档子 agent 仍按需委派做上下文/权限隔离）；Antigravity 单条规则文件上限为 24,000 字节，`AGENTS.md` 须保持在 24 KB 以内以免末尾被静默截断。

## 环境变量

- `FVM_OF_ALLOWED_ROOTS` 是冒号分隔的绝对 WSL 路径，用于扩大 `run_case` 允许的 `template`/`root` 根；候选路径在 WSL 内经 `realpath` 规范化，符号链接与 `..` 无法逃逸。该检查不是 TOCTOU-free 的；威胁模型是混淆的 agent，不是本地竞争者。

- `FVM_BUILD_ROOT`、`FVM_MCP_SYNC_ONLY`：见 [`README.md`](../README.md) §环境与配置要点。

## 手工验证

异步 marker 带 `host` 字段：本宿主只回收自己的 marker，无 `host` 字段的旧格式 marker 视为异宿主、不回收——下面的自检验证的就是这一点。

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

## 扩展规则

- 新的 MCP 工具与其 schema 一起加进所属 server；可复用的 OpenFOAM 文本解析放进 `openfoam_fields.py`，且必须保持无 WSL/subprocess/I/O，以维持可单测性。
- server 保持纯标准库 Python、stdio 上的换行分隔 JSON-RPC；`.codex/config.toml`、`opencode.json`、`.zcode/config.json`、`.mcp.json` 与 `.agents/plugins/fvm-harness/mcp_config.json` 注册的入口（`python .agents/mcp/<server>.py`）必须始终可用。
- harness 源码仅 ASCII；面向 agent 的文档跟随所在文件的语言（中文以外的术语保留英文）。

## 已知局限 / 计划项

- 只读子 agent 的本地命令受沙箱约束，但 MCP 工具在沙箱外运行；Codex 侧已通过 toml 指令禁调 `build_and_test`/`run_case`（软约束），硬性的 per-agent 工具白名单待 Codex 机制验证后再引入。ZCode 侧已通过 `.zcode/agents/*.md` 的 `tools: [Read, Bash]` 白名单硬性裁剪（MCP 工具与写工具均不可见），Bash 只读语义仍靠 agent 指令约束。
- `build-and-test-wsl` 首次 vcpkg 引导在慢网络下可能超过 configure 的 1800s 超时（实测：vcpkg 自带的 Linux cmake ~62MB 直连 ~8KB/s 即触发）。该引导是一次性的，且文件可预置：在 Windows 侧（有代理）下载同名文件放入 `~/vcpkg/downloads/` 即被 vcpkg 按 SHA 校验直接采用（本次的 cmake/doctest/eigen/pybind11/patchelf 均以此方式完成）；`VCPKG_DOWNLOADS` 亦可指向共享缓存。已缓存后 WSL 构建与 Windows 同量级。
- Claude Code 侧同理：`.claude/agents/fvm-*.md` 的 `tools: Read, Grep, Glob, Bash` 白名单硬性裁剪（MCP 与写工具不可见），Bash 只读语义仍靠 agent 指令约束。shell deny 中 `*fvm_tests*` 是子串匹配（与 `opencode.json` 的 `*fvm_tests*` 相同），会连带拦下命令文本里含该字样的任何 Bash 命令（包括提到 `pyfvm_tests` 的；Read/Grep 工具不受影响）；Bash/PowerShell deny 只匹配命令文本，路径形式或 `sh -c` 包裹不受限，不是安全边界。
- Antigravity 侧同理：只读子 agent 通过 `tools: [read_file, run_command]` 硬性剥离写工具与 MCP，只读 `run_command` 语义靠简报约束；工作区 `PreToolUse` hook（`pre_tool_guard.py`）在脚本异常、超时或非严格 camelCase JSON 输出时会 **fail open**（放行），且同样只检查 `CommandLine` 文本（不构成安全沙箱边界）；子 agent 的 `fvm_tests` 子串检查同样会拦下含该字样的 `run_command`。
