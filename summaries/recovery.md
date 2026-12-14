# SAC-GRU 课程训练恢复验证

2026-12-14，使用同一个训练种子 23，在 SUMO 中比较两条 SFL 运行。总预算 720 步，包含 600 个训练步和 120 个训练池探测步，共完成 500 次更新。第 360 个训练步完成探测后暂停，累计已计费 480 步。在独立进程中恢复，继续训练到预算用完。

## 复核结果

- 从原始场景和动作重建未完成的回合，额外运行 101 个预热步和 16 个控制步。对照经验池中的逐步观测、奖励、终止状态以及最后的观测和累计回报，全部一致。重建的 117 步单独记入恢复元数据。
- 第 400 个训练步的两个快照内，网络参数、优化器、熵系数、经验池、随机流、活动回合和课程统计一致。训练场景、回合终止和回报、三次验证及一次探测的逐回合结果也一致。
- 三个验证点的参数哈希均相同。最终策略 SHA-256 为 `86eb3bb7278a397966fc95930af4f3795212a426ff4cfaef6f02bb9b5344af82`。各自 ZIP 哈希单独校验，文件时间戳、输出路径和耗时不参与相等性比较。
- 29 项单元测试通过，包括预热期间、回合重置边界、经验池循环覆盖后的中断恢复，以及错误提交、损坏快照和观测漂移拒绝测试。
- 只验证这一软件环境和短预算协议。20 步探测上限用于检查扣费与恢复，不能据此比较课程表现。此功能限单环境 `curriculum.baseline`。中断后从最近已写完的恢复点继续，之后的进度需要重算。

## 复跑

运行代码 `3a412d351bf470bb5266a49d236a0c221a9af141`，上游 DAROM `eabd572fc0aece579e5b553bdc7af27a8b81d03a`。Windows、Python 3.10.16、SUMO/libsumo 1.22.0、PyTorch 2.5.1、CUDA 12.4、SB3 2.7.0、Gymnasium 1.2.1、RTX 4070 Laptop。比较脚本自 `9ca2e13` 起提供。重新实验时三次训练命令应使用同一提交。

```powershell
$python = '.\.venv\gpu-pilot\Scripts\python.exe'
$options = @('--method','sfl','--device','cuda','--seed','23','--steps','720','--interval','360','--validation-episodes','1','--probe-episodes','2','--probe-horizon','20','--save-every','200')
& $python -m curriculum.baseline @options
& $python -m curriculum.baseline @options --pause-after 360
$paused = Read-Host '第 2 次输出的暂停目录'
& $python -m curriculum.baseline --resume $paused
$control = Read-Host '第 1 次输出的连续训练目录'
$resumed = Read-Host '第 3 次输出的恢复目录'
& $python -m curriculum.verify_resume $control $resumed
```

| 角色 | 运行目录名 |
| --- | --- |
| 连续 | `20261214T142407.063853Z-baseline-sfl` |
| 暂停 | `20261214T142406.996583Z-baseline-sfl` |
| 恢复 | `20261214T142458.863489Z-baseline-sfl` |
