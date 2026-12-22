# Curriculum 开发约定

本仓库研究 SUMO 中的自动驾驶课程学习。目标远端为 [ily3000t/Curriculum](https://github.com/ily3000t/Curriculum)。

## Git 工作流

`main` 保留阶段 4F 统一横向比较，文件树以 `2b6a9ed45de86777b77c97bc4fbe6916f2a1f9fb` 为准。`research-development` 保留 4G 离线分析、4G.1 独立复验及后续通过验收的研究工作。早期阶段文档中从 `main` 开分支、合并到 `main` 的流程只描述当时的操作。

1. 工作前检查当前分支、未提交改动和远端状态。每个阶段或独立功能从已验证的 `research-development` 新建 `sky/` 分支。禁止直接在 `main` 或 `research-development` 上开发。
2. 每个完整、单一职责的原子变更单独提交。只暂存本次相关文件，检查 `git diff --cached --check` 和暂存内容。
3. 使用 Conventional Commits，写清行为和对象，例如 `feat(curriculum): schedule traffic levels by validation success`。禁止 `update code`、`fix` 等无信息的消息。
4. 完成对应测试并记录验证范围后，仅合并到 `research-development`。如使用 PR，显式选择 `research-development` 作为目标分支。未验收的工作留在阶段分支。除非用户明确要求更新稳定基线，否则不合并或推送到 `main`。大规模重构前先提交可恢复的工作状态。只在稳定且能完整复现实验的里程碑创建带说明的 tag。
5. 保留共享历史和用户改动。禁止强推、破坏性重置、重写共享 `main` 或无必要的删除操作。
6. 使用已有 GitHub 权限。认证失败或无权限时停止重试，不改凭据。保留本地提交，给出按当前分支状态可执行的手动同步命令。

## 实验管理

- 每次实验在 `runs/<run_id>/` 记录元数据，包括完整 Git SHA、解析后的配置、随机种子、实际启动命令及环境版本。使用外部代码时也要记录其来源、SHA 和本地补丁。工作区有改动时记录差异，正式实验从可恢复的提交开始。
- checkpoint、原始结果、日志、大型轨迹和第三方代码副本留在本地。可提交配置、脚本、场景定义及 `summaries/` 下必要的小型汇总。提交前逐项检查文件，避免误传凭据、模型和数据。
- 训练、验证与最终测试的随机种子和场景分开管理。分清论文报告值、预训练权重评估、独立重训和跨环境迁移。记录协议差异及失败运行。
