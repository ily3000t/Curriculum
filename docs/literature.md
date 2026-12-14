# 自动驾驶课程学习｜论文、代码与基线选择

调研日期为 2026-12-14。研究对象暂定为一辆匝道自车学习如何汇入主路，其他车辆由 SUMO 驱动。筛选时优先考虑同一驾驶任务、能定位训练和评估入口、能独立改变场景分布这三点。控制信号灯、匝道放行率或整条路网吞吐的论文不作为自车驾驶基线。

**推荐先读 DAROM、Chen、SFL、CL4AD。** 前两篇分别回答“如何在 SUMO 中做合流”和“简单任务预训练能否帮助困难合流”。后两篇用来设计自动选场景的对照。原作者的成绩只用来检查复现，方法排名要在同一驾驶策略和同一测试集上重新测量。

下表中的 GitHub 链接固定到本次查询的版本，便于后续检出。已核对论文、仓库及关键入口，尚未运行上游训练。固定版本便于追溯，无法据此断定作者发表时使用了完全相同的代码。

## 一、SUMO 中可落地的驾驶任务

| 论文与版本 | 作者代码与入口 | 适用性及代价 |
| --- | --- | --- |
| [Tabrizian 等，DAROM，arXiv v5，2026](https://arxiv.org/html/2403.11852v5) | [DAROM](https://github.com/amin-tabrizian/DAROM/tree/eabd572fc0aece579e5b553bdc7af27a8b81d03a) · `train_sac_delay.py`、`evaluate_sac_delay.py`、`sumo_files/` | **首选复现。** 单车 SAC 联合控制，含 GRU、三档流量、延迟分布、预训练权重。可把交通密度直接作为课程变量。研究原题是延迟鲁棒性，课程是本项目新增的实验变量。先处理路径、种子和评估差异。 |
| [Lubars 等，Combining Reinforcement Learning with Model Predictive Control for On-Ramp Merging，2021](https://arxiv.org/abs/2011.08484) | [RL-MPC-LaneMerging](https://github.com/jlubars/RL-MPC-LaneMerging/tree/d60087f511e7a551e27c4e9fdd87f87f8a84b406) · [实验配置说明](https://github.com/jlubars/RL-MPC-LaneMerging/blob/d60087f511e7a551e27c4e9fdd87f87f8a84b406/configs/README.md) | **同场景备选。** 可分别复现 ST 规划、DDPG 和组合策略，验证跨车流迁移。作者要求 SUMO 1.7.0 并需编译 Cython。应隔离旧环境，避免把规划器收益归给课程。 |
| [Driver Dojo，2022](https://arxiv.org/abs/2207.11432) | [driver-dojo](https://github.com/seawee1/driver-dojo/tree/afadeb84dbd1ec044e9453da24d3d36c63ac80a7) · `Sem-God-HighwayEntry-v0`、`training_scripts/ppo.py` | **环境备选。** 原生 SUMO，支持程序生成道路和交通，适合验证未见道路拓扑上的迁移。切换后要重建各组对照，不能混用 DAROM 的成功标准。 |

## 二、直接研究驾驶课程的工作

| 论文 | 代码与环境 | 该借鉴什么 |
| --- | --- | --- |
| [Chen 等，Deep Multi-Agent Reinforcement Learning for Highway On-Ramp Merging in Mixed Traffic，T-ITS 2023](https://arxiv.org/abs/2105.05701) | [MARL_CAVs](https://github.com/DongChen06/MARL_CAVs/tree/f3da7870d739ae716fe1d0f3794fb23ab7565fe7) · 改版 HighwayEnv | **固定课程来源。** 从简单合流策略迁移到难任务。仓库可见 `MARL/run_mappo.py`、`configs/configs_ppo.ini`（相对 MARL）及 `traffic_density`。README 提到 MAA2C，但该版本的 MARL 顶层未见相应训练入口。迁移密度顺序到单车 SAC 时标为手工课程对照。 |
| [Brunnbauer 等，Scenario-Based Curriculum Generation for Multi-Agent Autonomous Driving，2024 预印本](https://arxiv.org/abs/2403.17805) | [scenario-based-curriculum-design](https://github.com/AutonomousDrivingExaminer/scenario-based-curriculum-design/tree/82d01008bdef6a27e35c3a0198cf68b0d2b736bf) · CARLA / MATS-Gym，`training/train_plr.py` | **最接近驾驶场景自动选择的公开实现之一。** 研究场景参数、回放与双课程设计，比较 DR 和 PLR。先参考场景采样接口。原版依赖多车和 CARLA，README 的克隆名与当前仓库名不同。 |
| [Koprulu 等，Scaling Curriculum Learning For Autonomous Driving，2026 预印本](https://arxiv.org/html/2608.22549v1) | [论文给出的匿名实现入口](https://anonymous.4open.science/r/gpudrive-37D3/README.md) · GPUDrive | **重点对照文献。** 在 PLR 中比较基于成功、遗憾和行为真实性的打分，包含安全完成判据。匿名页面未能核实文件或 SHA，仅作方法参考。单车单回合只有 0 或 1，必须跨重复试验估计成功率。 |
| [Sheng 等，CurricuVLM，2025](https://arxiv.org/abs/2502.15119) | [CurricuVLM](https://github.com/zihaosheng/CurricuVLM/tree/98013343f546722fa2401c3742043eeadecf3391) · MetaDrive，`gpt_RLtrain.py` | 根据策略弱点生成个性化场景。适合借鉴失败类型分析。额外的模型、数据和场景生成开销使第一轮比较较难解释。 |

另有三篇值得追踪，本轮未核实到与论文匹配的可运行作者仓库，不计入已确认的代码对。

- [Peng 等，Reward-Driven Automated Curriculum Learning，IROS 2024](https://arxiv.org/abs/2403.13674) 以周车数量划分课程，按奖励调节抽样权重。若选择无信号路口，可优先参考这篇。
- [Abouelazm 等，Automatic Curriculum Learning for Driving Scenarios，2025](https://arxiv.org/abs/2505.08264) 比较了自适应驾驶场景与固定场景、域随机化，适合参考实验分组。
- [Safety-Regulated Curriculum Multi-Agent Reinforcement Learning for Cooperative On-Ramp Merging in Heterogeneous Traffic，2026](https://ieeexplore.ieee.org/abstract/document/11683561) 研究多车合流中逐步收紧安全约束。后续写创新点时要区分“改变训练场景抽样”和“改变优化约束”。

## 三、可以移植的课程算法

| 论文 | 作者实现 | 建议 |
| --- | --- | --- |
| [Rutherford 等，No Regrets，NeurIPS 2024](https://arxiv.org/abs/2408.15099) | [Sampling for Learnability](https://github.com/amacrutherford/sampling-for-learnability/tree/8b14e2ec07b38dc33a9df476b84faa2f3ca5fd3b) · `sfl/` | **首选自动课程对照。** SFL 对候选任务多次试跑，以成功率 p 计算 p(1−p)，保留高分任务并混入随机任务。适合有明确成功事件的合流。原工作讨论确定性二值任务，SUMO 的车流噪声与额外试跑都需要单独处理。 |
| [Jiang 等，Prioritized Level Replay，ICML 2021](https://proceedings.mlr.press/v139/jiang21b.html) | [level-replay](https://github.com/facebookresearch/level-replay/tree/ccecf452ee3342217ece964aaf10c2831625f9b3) · `level_replay/level_sampler.py` | **第二个自动对照。** 按学习信号与距离上次访问的时间重新选场景。原版的优势估计依赖具体策略算法。SAC 改用 TD 误差或成功率要另标变体，并保留 SAC 自己的经验回放机制。 |
| [Portelas 等，Teacher algorithms for curriculum learning of Deep RL，CoRL](https://proceedings.mlr.press/v100/portelas20a.html) | [teachDeepRL](https://github.com/flowersteam/teachDeepRL/blob/747cda2b903f57859e64e1c9225afcfa1bf07bbd/teachDRL/teachers/algos/alp_gmm.py) | **连续参数阶段纳入。** ALP-GMM 在任务空间寻找绝对学习进度较大的区域。若只有三档密度，直接维护每档成功率更清楚。开放连续车流、间隙等变量后才有充分理由拟合混合模型。 |
| [Klink 等，Curriculum Reinforcement Learning via Constrained Optimal Transport，ICML 2022](https://proceedings.mlr.press/v162/klink22a.html) | [CurrOT 论文分支](https://github.com/psclklnk/currot/tree/0177522bb21b7a5aef30144b03d37ac992c99801) · `deep_sprl/teachers/spl/currot.py` | 适合有明确目标分布和合理任务距离的场景。原仓库注明 `icml` 用于论文复现，默认分支已优化。任务距离与性能阈值都会引入额外调参。 |

### 选择结论

1. **先复现驾驶策略。** 用 DAROM-GRU 的预训练检查点重评，再从头训练，分别核对论文表 III 的 Hard 行。方便把环境错误与训练偏差分开。
2. **再比较课程。** 固定同一 SAC-GRU，在 Hard 直接训练、均匀抽样、固定递进和 SFL 迁移版之间比较。SFL 适合有限的候选任务，结果也容易解释。密度连续化后优先补 ALP-GMM，有足够场景池时补 PLR。
3. **最后提出方法。** 如果只用 p(1−p) 或把碰撞纳入成功定义，SFL 与 CL4AD 都已有相关工作。优先检验“稳定地学不会”和“仍在进步”这两类中等成功率任务有无差异，同时记录策略对外部控制器的依赖。

### 代码使用边界

固定 SHA 是阅读和复现实验的起点。DAROM 该版本的根目录未见单独的许可证文件，[PLR 许可证](https://github.com/facebookresearch/level-replay/blob/ccecf452ee3342217ece964aaf10c2831625f9b3/LICENSE) 标注 CC BY-NC 4.0。项目只提交自己的适配、配置和脚本，外部源码、权重与结果分开存放。复制或对外分发上游内容前核对相应许可。
