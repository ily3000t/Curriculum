# 首篇复现清单｜DAROM

核对对象为 [论文 v5，2026-05-27](https://arxiv.org/html/2403.11852v5)、[作者项目页](https://amin-tabrizian.github.io/DAROM/) 和 [master 快照](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/README.md) `eabd572fc0aece579e5b553bdc7af27a8b81d03a`。以下来自源码静态检查，未安装作者依赖、加载权重或执行仿真。训练前需保存上游 SHA、路由文件哈希、适配补丁与本项目 SHA。

## 先明确要复现的数字

首轮对准表 III 中 **Hard + DAROM-GRU**。训练采用 SAC，学习率 3×10⁻⁵，批大小 512，预算 700 万步。均匀延迟范围为 0 至 20 个仿真步，每步 0.1 秒。按文中 500 回合、3 个随机种子的评估说明，先复核 3 组各 500 回合。作者未在这段说明中给出可还原的全部种子，必须记录自选值。对同一权重重复评估与独立训练多个策略要分别计数。

| 表 III 的 Hard 行 | 成功率 | 碰撞率 | 未合流率 | 用途 |
| --- | ---: | ---: | ---: | --- |
| DAROM-GRU | 99.80% | 0.00% | 0.20% | 优先核对已发布权重与评估环境 |
| DAROM-GRU w/o SC | 97.60% | 2.40% | 0.00% | 核对控制器影响，先确认训练与评估中开关的具体位置 |
| No Encoder | 97.41% | 0.13% | 2.46% | 后续核对编码器消融 |

以上均为**作者报告值**。原文讨论段把 No Encoder 的 2.46% 写成碰撞率，表 III 将其列在未合流率。引用以表头为准，复现用逐回合终止原因复算。即使观察到零次碰撞，也要保留总回合数与区间。

## 论文与发布代码的差异

| 位置 | 本次查到的行为 | 复现前的处理与验收 |
| --- | --- | --- |
| [环境重置](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/src/merging.py) | 路径写死为 `/home/amin/OnRamp`，输出文件名固定为 `tripinfo.xml`。每次重置会关闭当前 TraCI 连接。 | 相对上游根目录解析路径，每次运行独立工作目录。训练与评估分进程隔离，验证评估结束后训练回合可以正常继续。 |
| [环境随机性](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/src/merging.py) 和 [延迟采样](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/src/wrapper.py) | 启动使用 `--random`，重置传入的种子没有直接用于 SUMO。背景车参数和延迟均使用 NumPy 全局随机流。 | 按 [SUMO 随机性说明](https://sumo.dlr.de/docs/Simulation/Randomness.html) 使用显式 `--seed`。记录车流、驾驶行为、延迟和策略的种子。分别保存随机流或预生成场景清单，验证同一动作序列两次重放的发车和延迟一致。标记为可复现性适配。 |
| [训练脚本](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/train_sac_delay.py) | 默认 1000 万步、编码器 `None`、在线 W&B，SAC 指定 CUDA。回调中每 10 万步做 51 回合验证。 | 显式设置 `--total_timesteps 7000000 --encoder_mode GRU --delay_mode uniform --wandb_mode disabled`，先核验日志回调兼容性。保存最后权重和验证最优权重，测试集不能用于选权重。 |
| [评估脚本](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/evaluate_sac_delay.py) | 默认延迟 `bursty`，`USE_SAFETY=True`，`n_runs=3`，每组 501 回合，环境构造传入 42。 | 表 III 优先显式指定 `DELAY_MODE=uniform`，使用 500 回合和独立的评估种子清单。另留 501 回合原脚本口径供排查。其他延迟分布单列为表 V 检查。 |
| [仿真入口](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/sumo_files/mergingP.sumocfg) 与 [配置](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/config.yaml) | 默认配置只指向 `mergingP.rou.xml`。YAML 中的 `mode` 无法证明切换了交通难度。 | 通过实际路由文件切换和记录难度。不要覆盖原文件。用每车道计划发车参数及实际发车数双重验证。 |
| [终止统计](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/evaluate_sac_delay.py) | 脚本分别统计到达、碰撞、超时、紧急停车。平均 jerk 来自带符号差分。 | 保存四类原始计数和未知终止数。核实未合流定义后再汇总。复刻表格时保留带符号 jerk，项目舒适性指标另报平均绝对 jerk，单位 m/s³。 |
| [依赖](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/requirements.txt) | 多数包只有最低版本或没有固定版本。 | 在隔离环境验证 SB3 权重格式、PyTorch、Gymnasium、TraCI 与 SUMO 配套关系，导出实际版本。上游未固定的组合不得宣称与原机相同。 |

## 三档车流如何对应

下表来自路由中按 `departLane` 从 0 到 4 排列的 `probability`，论文表 II 的车道从 1 开始编号。默认路由和 Hard 路由在此次读取中内容相同。

| 路由 | 五条车道的发车概率参数 | 表 II 中对应流量，辆/小时/车道 |
| --- | --- | --- |
| [Easy](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/sumo_files/mergingP_easy.rou.xml) | 0.10、0.10、0.10、0.10、0.10 | 360、360、360、360、360 |
| [Medium](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/sumo_files/mergingP_medium.rou.xml) | 0.20、0.19、0.19、0.19、0.19 | 720、684、684、684、684 |
| [Hard](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/sumo_files/mergingP_hard.rou.xml) / [默认](https://github.com/amin-tabrizian/DAROM/blob/eabd572fc0aece579e5b553bdc7af27a8b81d03a/sumo_files/mergingP.rou.xml) | 0.41、0.38、0.38、0.38、0.38 | 1394、1460、1390、1374、1490 |

Hard 的文件参数乘 3600 与论文各车道数字不逐一相等。第一轮保留作者发布文件，记录插入受阻、观测窗口与实测流量。若另建精确匹配表 II 的路由，单列敏感性实验，避免悄悄替换基线。还需确认作者训练各档时是否共用权重，默认文件只能表明代码启动时选了哪档。

## 复现顺序与停止条件

1. **静态核验。** 对上游原始文件做哈希。核实模型来源、载入方式及其与观测空间的兼容性。将路径和元数据适配与影响行为的改动分开提交。
2. **冒烟检查。** 每档先跑 10 回合，验证自车出现、环境重置、延迟边界、控制器开关、互斥的终止类别及固定动作重放。出现连接串扰、种子失效或计数不闭合时先修复。
3. **权重重评。** 用 `GRU-uniform-delay_best.zip` 重评 Hard，固定场景清单并计算不确定性。若结果不同，按路由、延迟、控制器、版本和终止映射逐项排除。只声明评估复核。
4. **独立重训。** 先短跑测每秒步数、显存和总耗时，再按原预算从头训练并复核表 III 的目标行。重训前冻结复现容差和选模规则，保留偏差记录。算力只够短预算时明确标为缩减实验，完整复现仍待完成。
5. **进入课程比较。** 能复跑目标协议、解释主要偏差，且各组可共用同一代码路径后，再改任务抽样。若上游依赖或场景无法核对，记录未解决项，切换到备选环境重新建立同环境基线。
