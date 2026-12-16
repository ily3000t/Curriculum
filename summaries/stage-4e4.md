# 4E.4 · 可信度与恢复潜力的实现验收

**无退步候选时，E3 与 [E0](stage-4e3.md) 的短训练逐项匹配。** 两组同种子均产生 142 个结束回合与一个开放回合。去掉命令中的路径差异后，285 条场景和终点记录一致。五个检查点的策略参数哈希和验证统计全部相同。末次策略哈希为 `8ba39eb8403c18bd568e36818ed4b7e46c6d62cb73d3b4cc578e5d83f54f7356`。

初筛花费 600 步，得到一个普通困难场景，复核 0 步。训练 11,400 步，其中重练 256 步，三次自然结束、一次预算截止。此例仅验证空退步池的回退路径，无法据此判断[优先级](../docs/stage-4e4.md)有无收益。

93 项测试通过，4C、4D 队列复算一致。构造的混合场景中，E1–E3 原始筛选和额外复核分别收费 80、90 步，退步候选复现 2、0、1 次，E2/E3 基础权重分别为 2、1、1.5。测试还覆盖复核不完整时的等权回退、预算截断不更新恢复潜力、类别选择与类内权重分离。

2026-12-16，E3 运行 `runs/20261216T112522.734191Z-baseline-e3`，提交 `e70b93e2e5588067afd297e67a9f684d59039733`。Windows、Python 3.10.16、PyTorch 2.5.1、CUDA 12.4、Stable-Baselines3 2.7.0、SUMO/libsumo 1.22.0。训练种子 42，验证种子 84。完整运行清单和模型留在本地。

```powershell
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.baseline --method e3 --seed 42 --device cuda --steps 12000 --interval 3000 --save-every 1000 --validation-episodes 1
$run = Read-Host '输入本次 E3 运行目录'
.\.venv\Scripts\python.exe -m curriculum.audit $run
```
