---
name: refactor-code
description: 代码重构/修改的四阶段工作流（制定方案 → 修改代码 → 代码审查 → 更新文档）。Use when 用户要求重构、修改代码、实现新功能、改进现有代码结构，或任何需要对已有代码做有计划改动的任务。Do NOT use for 纯问答或单行级别的微小修复。
---

# refactor-code 入口（Claude Code）

本文件只是入口，不承载工作流：Claude Code 只扫描 `.claude/skills/`，而四阶段工作流的唯一出处是仓库根目录下的 `.agents/skills/refactor-code/SKILL.md`（Codex / OpenCode / ZCode 直接加载那一份）。

1. 先用 Read 工具完整读取 `.agents/skills/refactor-code/SKILL.md`，再严格按其中的四阶段执行当前任务；仅凭上面的 description 不足以开展工作。
2. 上下文被压缩后，若阶段规则、委派门或 Git 规则的细节不完整，重新读取该文件。
3. 调整工作流只改 `.agents/skills/refactor-code/SKILL.md`；本文件的 `description` 与它保持一致。
