# 4G · 固定退步配额的独立诊断

在[4F](../summaries/stage-4f.md)之后冻结本方案，先完成三个诊断再决定是否改动 D2。各部分独立分支验收。保持策略、奖励、训练算法、窗口与采样规则不变。仅用开发场景，不启用正式训练种子或盲测。

## 4G.1　独立训练复验

- 新开发训练种子固定为 89、113、137、163、191、223、251、277。逐种子比较 Hard、D0、D1、D2。沿用 4F 的验证种子 84、索引 0–50，五个预算点 0、5、10、15、20 万，每组 20 万步，含实际筛选成本。每个种子仅共享本轮 10 万步 Hard 快照。原六种子用于解释已有现象，新增八种子单独判定复现，禁止根据输赢删换种子。
- 核心比较 D2 减 D1，确认相同初筛、首轮覆盖及总重练名额，另报增加的退步名额、首次选择分歧和实际控制步。两组按回合匹配，不能把实际时长或重练顺序的变化与配额分开归因。退步为空、没有改变选择或名额未用满均须报告。
- 主指标仍为五点到达率 AUC。沿用 4F 的 10,000 次配对训练种子重采样和随机种子 46001，报告 95% 百分位区间。新八种子中 AUC 差区间下界大于零且过半种子正向，才称稳定复现 AUC 增益。另报末次到达、碰撞、紧急停车、超时、FR 和任意失效，不以辅助指标替代主指标。检查逐一留出种子后的均值。旧、新两批不混用同一个区间。
- 使用同一 PyTorch 环境。首次启动时可用显存不足 2 GiB，原队列采用 CPU，现已暂停。只在原有每万训练步的保存点额外保存 11–19 万步策略，用于离线比较，禁止反馈到训练流程。每组内部使用同一设备。

### 独立 GPU 队列

原 [CPU 队列已暂停](stage-4g-offline.md#4g1-暂停记录)。GPU 复验按 `configs/stage4g-cuda.json` 从零开始，保留原 CPU 队列和暂停标记。两份配置只改变设备。本轮若显存不足则等待 GPU 资源，不回退到 CPU。以下第一条命令只用于首次启动。队列运行期间保持本项目和 DAROM 的提交、工作区与依赖不变。

```powershell
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --config configs/stage4g-cuda.json
```

在另一个终端用 `curriculum.report` 查看当前进度。全部运行完成后再使用最后一条命令复核。

```powershell
$pilot = Read-Host '输入本次 GPU 队列目录'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.report $pilot
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.stage4g $pilot
```

### 复核独立复验

[4G.1 结果与逐种子分析](../summaries/stage-4g1.md)使用的训练提交为 `0fe72baaec5fcd32ad2b100ecad856fb1b87c9a5`，分析提交为 `28ee1d867384d44701c7be102bb55f61568a901a`，上游 DAROM 为 `eabd572fc0aece579e5b553bdc7af27a8b81d03a`。训练使用 PyTorch 2.5.1、CUDA 12.4、SUMO 1.22.0、Python 3.10.16 和 RTX 4070 Laptop。CPU 离线分析只检查现有记录与权重，不启动仿真或训练。

在保留原始队列、同级运行目录及 DAROM 环境的干净工作区中，运行以下命令可复核现有输出。

```powershell
$pilot = 'runs/20261221T083821.569892Z-pilot'
$analysis = 'runs/20261222T080816.043669Z-stage4g-replication-analysis'
.\.venv\Scripts\python.exe -m curriculum.stage4g_offline $pilot --replication --verify $analysis
```

省略 `--verify $analysis` 会新建带有环境、版本、输入摘要及命令的离线分析目录。`--replication` 只接受本次完整 GPU 队列，默认模式仍只接受 [4F 历史队列](stage-4g-offline.md)。两批分别抽样和判定。`summary.json` 中 `decision` 给出两个判据与联合判定，`seeds` 保存实际重练、权重匹配和逐种子结果，`pooled` 保存场景转换计数，`paired` 和 `sensitivity` 保存不确定性分析。

## 4G.2　中期变化分解

在两批种子中分别分解 15 万和 20 万预算步的到达数差。D0 减 Hard 表示筛选占用更新的影响，D1 减 D0 表示等次重练的变化，D2 减 D1 表示调整配额的变化。报告 10→15 万和 15→20 万新增到达与丢失到达、各自相对贡献、同一种子从落后到领先的次数以及重练完成时间。检查反超是否跨种子出现，区分相对落后和自身绝对下降。

新增种子在 11–19 万实际训练步逐万比较同样 51 条车流。优先核对 Hard 和 D0 同训练步参数是否一致。把密集轨迹与等预算的五点结果分开呈现。补充诊断为描述性分析，不选择最优检查点，不将个别点位的变化视为稳定趋势。

## 4G.3　失败类型与新车流

冻结后对两批的 Hard、D0、D1、D2 以及原批的 SUMO 迁移版 SFL 评估同样的 100 条新 Hard 车流（diagnostic 分区，种子 470，索引 0–99），保留 15、20 万两个预算点。固定延迟输入、关闭控制器、CPU 确定性推理。新场景仅作开发诊断。同步核对原验证面板，不混合两个面板。

逐车流形成四终点配对矩阵，分别看跨方法差异及同方法 15→20 万变化。报告失败转到达、到达转失败、碰撞与紧急停车双向切换，超时独立列出。区分减少碰撞、净增到达和失败类型替换。辅助比较双方都到达时的耗时与记录的绝对 jerk，注明成功子集的选择限制。以训练种子为不确定性单位，避免把同一策略下的重复场景当独立训练。

### 4G.3 分析与后续决策

根据 4G.1 的结果先做 4G.3，暂缓 4G.2 的密集评估。每个面板、每批训练种子分别计算各方法两两对照及各自的时间变化。行表示起点，列表示终点，差值取终点减起点。按训练种子等权，沿用 4F 的配对重采样 10,000 次和随机种子 46001。若某个种子没有共同到达，整组条件耗时和 jerk 差记为未定义。新面板只有两个预算点，不能复算五点 AUC。

补充探索沿用之前在验证面板 84 做的分组。在每个预算点，按 4F 六个 Hard 策略的未到达次数分为 0 次、1–2 次、3–6 次。仅用 4G.1 八个 Hard 策略估计各组失败率。若新面板 20 万步高组减零组的配对 95% 区间下界为正且多数种子同向，15 万步均值也同向，则进入 4H.1 检查初始观测的预测价值。否则暂停本条研究路线。这个决策规则在仿真进行中、查看新结果前确定，属于开发探索。相同车流绑定了同一延迟序列，不能凭组间差异归因于交通几何。禁止将面板或分组用于驾驶策略训练。

### 复算 4G.3

保留两份原始队列及引用的同级目录。第一段命令从已审计的预算权重生成新面板。使用与旧验证相同的 PyTorch 2.5.1 环境，策略由 CPU 加载并确定性推理。每个工作进程独占一个 libsumo 会话。若复用已有评估，跳过第一段的最后一行。

```powershell
$f = 'runs/20261217T045437.910047Z-pilot'
$g = 'runs/20261221T083821.569892Z-pilot'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.stage4g3 $f $g --workers 12
```

以下分析自动重审两个队列、预算权重、原验证记录、新车流、初始观测、延迟序列和同参数策略的一致性。`summary.json` 的 `diagnostic`、`validation` 分别保存两块面板，每块再按 `4f`、`4g1` 分开。`across_methods` 下的 `d2-d1` 以 D1 为行、D2 为列，`over_time` 以 15 万步为行、20 万步为列。事件顺序见 `events`。`persistence` 保存补充分组结果。

```powershell
$traffic = 'runs/20261222T124415.825260Z-stage4g3-traffic'
.\.venv\Scripts\python.exe -m curriculum.stage4g3_analysis $f $g $traffic
$analysis = Read-Host '输入分析命令打印的运行目录'
.\.venv\Scripts\python.exe -m curriculum.stage4g3_analysis $f $g $traffic --verify $analysis
```
