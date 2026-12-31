# Curriculum · SUMO 自动驾驶课程学习

首个任务是单车匝道合流，研究不同训练场景顺序能否让同一个驾驶策略更早学会在密集车流中安全到达。

**[5B.1B 固定名额选场比较](summaries/stage-5b1b.md)**　八种子、273 个可调整名额。风险优先和新近成功优先各覆盖 64 个后来失效的原场景，原顺序覆盖 54 个。没有候选稳定超过全部指定对照，结束本轮预测式选场。新增训练和仿真均为零。[预定方案](docs/stage-5b1b.md) · [五种规则](summaries/stage-5b1b-methods.csv) · [配对差值](summaries/stage-5b1b-contrasts.csv)

**[5B.1 新近成功与后期失效](summaries/stage-5b1.md)**　八个种子、1170 个训练场景、3510 次冻结策略评估，新增训练 0 步。新近成功组的后期失效率在同风险档内平均高出 14.19 个百分点，但加入这条信息未降低留出种子的平均预测误差。暂缓用它单独决定换场优先级。[冻结方案](docs/stage-5b1.md) · [逐种子结果](summaries/stage-5b1-seeds.csv) · [三档风险](summaries/stage-5b1-strata.csv)

**[5A.7 把一半换场练习改为历史重练](summaries/stage-5a7.md)**　八个开发种子，复用已有记录。混合 Cycle 比 Fresh-Cycle 全程低 0.141 个百分点，3 胜 5 负。15 万步时两组都成功的 514 个组合中，末次分别保住 437 和 458 个。保留 Fresh-Cycle 为首选。[配对成绩](summaries/stage-5a7-driving.csv) · [同一车流的去向](summaries/stage-5a7-traffic.csv)

**[5A.6 十三种课程统一驾驶评估](summaries/stage-5a6.md)**　9600 个新评估回合，新增训练 0 步。Continuous 全程比 Cycle 低 0.531 个百分点，2 胜 6 负，未达到预设提升标准。Fresh-Cycle 全程和末次到达率最高。Cycle 碰撞率最低，同时紧停率偏高。Window 保持率最高。[逐种子成绩](summaries/stage-5a6-metrics.csv) · [配对比较](summaries/stage-5a6-contrasts.csv) · [失败转换](summaries/stage-5a6-failures.csv)

**[5A.5 固定比例混合课程正式训练](summaries/stage-5a5.md)**　八个种子、三种调度全部训练完成。共享 13 万步快照后新增 192 万训练步。每条专项经验平均抽取次数为 Cycle 166.20、Window 125.15、Continuous 99.26。[逐种子训练明细](summaries/stage-5a5.csv) · [实际训练成本](summaries/stage-5a5-costs.csv)

**[5A.4 混合课程 GPU 短程验收](summaries/stage-5a4.md)**　种子 617 的三种调度和恢复对照共新增 17500 个控制步。每组历史重练和同风险换场各 375 步，三组在每个风险档共同访问 2 对场景。共享训练状态和中断恢复通过核验。[实际抽取次数](summaries/stage-5a4.csv) · [训练成本](summaries/stage-5a4-costs.csv)

**[5A 固定混合课程的离线验收](summaries/stage-5a3.md)**　八个种子、三种调度，H 历史重练和 B 同风险换场各 7500 步。4616 次 SUMO 重置核对通过，24 组离线调度配额均一致。[冻结协议](docs/stage-5a.md) · [预算测算](summaries/stage-5a1.md) · [场景池](summaries/stage-5a2.md) · [逐种子数据](summaries/stage-5a3.csv)

**[4K 周期练习与十方法比较](summaries/stage-4k8.md)**　24 组训练与 13600 个评估回合已完成。Fresh-Cycle 全程 53.672%，末次到达 77.875%、碰撞 20.250%。Natural-Cycle 对 Hard 全程八种子全胜，独立仿真步数接近 Hard。三种周期组相对原方法均未达到预设门槛。[预注册方案](docs/stage-4k.md) · [逐种子数据](summaries/stage-4k7-metrics.csv) · [时机与换场](summaries/stage-4k7.md) · [本地交互报告](summaries/stage-4k8.html)

**[4J 离线诊断与研究决策](summaries/stage-4j5.md)**　Fresh 末次相对 Hard 多到达 23 次，Natural 中期优势主要来自保持。排除同种子和同车流后，13 种分组都没有超过固定 Fresh。[逐场景转换](summaries/stage-4j3.md) · [交通特征](summaries/stage-4j4.md) · [本地交互报告](summaries/stage-4j5.html)

**[4I 固定八种子的七方法比较](summaries/stage-4i5.md)**　Fresh 全程到达率最高（53.1875%），比 SFL 迁移版高 7.797 个百分点。对 Hard 和 Replay 分别高 0.828 和 0.141 个百分点，均未达到预设门槛。保留 Fresh 为候选，换场的独立收益尚未证实。相同仿真开销上限下，Natural 在可用快照中到达率最高。[冻结协议](docs/stage-4i.md) · [训练记录](summaries/stage-4i3.md) · [逐种子数据](summaries/stage-4i5.csv) · [复算测试](tests/test_stage4i5_summary.py)

**[4H.6D 固定八种子的四方法比较](summaries/stage-4h6d.md)**　Natural 在 15 万步时到达率最高（74.25%），全程比 Hard 高 0.797 个百分点，末次到达率降至 72.75%。Fresh 全程和末次到达率数值最高。保留 Natural 的局部优势，继续以 Hard 为基线。[训练与成本](summaries/stage-4h6c.md) · [逐种子数据](summaries/stage-4h6d.csv)

后续开发固定训练种子 304、309、329、361、363、392、426、440，见[开发协议](curriculum/development.py)。在诊断面板 473 上按种子配对，先看全程到达率曲线面积，再看末次到达率和碰撞率。沿用这组数据的比较仅用于开发。

**[4H.6B 自然随机重练](summaries/stage-4h6b.md)**　两组短程 GPU 训练均完成 1 万控制步和 9,900 次更新。自然重练从已有训练场景中无放回抽取，恰好用满 750 步，无额外候选池。工程验收通过，尚未验证性能。

**[4H.6A 自然车流复测](summaries/stage-4h6a.md)**　八颗种子都观察到持续失效，1.5 万步静态预算检查通过。首次成功优先未能改善覆盖，建议先试自然随机重练。上一阶段保存在 [research-4h.5](https://github.com/ily3000t/Curriculum/tree/research-4h.5)。

**[4H.5D 研究决策](summaries/stage-4h5d.md)**　保留 Hard，暂停扩展同风险换场，暂不追加随机新车流消融。按 10 万步共同策略分组，Replay 对 Hard 的全程平均到达率 AUC 增益来自保持原有成功。候选准备和配对仅占本批共享运行时间的 0.64%。

**独立复验**　按 [4H.5 协议](docs/stage-4h5.md)完成[八种子与新面板隔离核验](summaries/stage-4h5a.md)、[24 组训练](summaries/stage-4h5b.md)和[未见车流评估](summaries/stage-4h5c.md)。Matched Fresh 末次到达率最高（76.25%），全程到达率 AUC 相对 Hard 提高 0.00828，相对 Replay 提高 0.00141。两项均低于预定的 0.010，95% 区间均跨零。保留 Hard 基线。

**同风险换场与重复练习**　经 [4H.4A 配对](summaries/stage-4h4a.md)、[4H.4B 试跑](summaries/stage-4h4b.md)及 [4H.4C 训练核验](summaries/stage-4h4c.md)，[4H.4D 未见车流对照](summaries/stage-4h4d.md)发现 Matched Fresh 对 Replay 的到达率 AUC 一胜一平，未通过主判据。相对 Hard 两种子均领先，优势集中在 15 万步。这两颗历史种子未计入 4H.5。

**场景难度与学习进步**　[4H.1](summaries/stage-4h1.md) 用历史训练首帧拟合风险排序。[4H.2](summaries/stage-4h2.md) 在第二批新车流上复核得到末次失败排序 ROC AUC 0.667。高风险组相对低风险组的净进步差区间跨零。保留风险分层用于诊断，暂停按高风险优先采样。

**新车流诊断**　[4G.3](summaries/stage-4g3.md)在 100 条新车流上复核 124 个预算检查点。独立八种子中，D2 比 D1 末次多到达 8 次，比 Hard 少 23 次。固定配额优势仍不稳定。相同车流与延迟组合的失败在不同策略中重复出现。

**分支约定**　[`main`](https://github.com/ily3000t/Curriculum/tree/main) 固定在 [4F 统一横向比较](summaries/stage-4f.md)的文件版本。[`research-development`](https://github.com/ily3000t/Curriculum/tree/research-development) 保留 [4G 离线分析](summaries/stage-4g-offline.md)和 [4G.1 独立复验](summaries/stage-4g1.md)。后续每个阶段从 `research-development` 建立独立分支，验收后合并回 `research-development`，暂不更新 `main`。详见[开发约定](AGENTS.md)。

**进展**　阶段 1 通过环境验证。阶段 2 已完成[作者权重重评](summaries/darom-hard.md)和[短预算独立重训](summaries/training-pilot.md)，尚未完成论文预算重训。阶段 3 已完成四组、两种子的 160 万步预实验。[阶段 4A](summaries/stage-4a.md)完成跨延迟复核。[阶段 4A.1](summaries/stage-4a1.md)发现训练碰撞能降低退步候选的筛选成本，但只找回 10/26 个候选。[阶段 4B](summaries/stage-4b.md)已接入两种重练采样器并完成短程验收。[阶段 4C](summaries/stage-4c.md)完成六组配对训练。固定 Hard 的平均到达率曲线面积最大，退步加权在两个开发种子上均未优于普通重练。

**早期结果**　[阶段 4D](summaries/stage-4d.md)完成两个新开发种子的五组配对实验。固定退步配额相对等次重练改善了两个种子的学习曲线面积和成功转碰撞率。按失败程度动态选择退步场景未带来进一步的面积收益。

## 运行环境检查

已验证 Windows x64、Python 3.10.16 和本机 SUMO 1.22.0。将 `SUMO_HOME` 指向含 `bin/sumo.exe` 的安装目录。在仓库根目录执行以下 PowerShell 命令。已有上游检出时跳过克隆，先检查版本与本地改动。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
git clone --no-checkout https://github.com/amin-tabrizian/DAROM.git external/DAROM
git -C external/DAROM checkout --detach eabd572fc0aece579e5b553bdc7af27a8b81d03a
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m curriculum.smoke --seed 11 --episodes 10
```

[冒烟记录](summaries/smoke.md)包括固定控制输入、跨进程重放和两种 SUMO 接口的一致性检查。运行时保留上游源码原状，通过适配层指定路径、路由与独立的车流、驾驶行为和通信延迟随机流。

## 重评 DAROM 作者权重

下列命令使用同一批 Hard 场景及均匀延迟，先开启、再关闭作者的控制器。每组 3 个独立车流种子，每个种子 500 回合。可用 `--episodes 5 --seeds 11` 做快速检查。

```powershell
.\.venv\Scripts\python.exe -m curriculum.evaluate --episodes 500 --seeds 101 211 307 --workers 3 --safety
.\.venv\Scripts\python.exe -m curriculum.evaluate --episodes 500 --seeds 101 211 307 --workers 3 --no-safety
```

将两次打印的运行目录按开启、关闭顺序传给 `python -m curriculum.compare <on_dir> <off_dir>`。脚本核对场景、权重哈希、环境版本、每个终止事件、汇总值与无干预回合的轨迹。请使用同一虚拟环境执行。

默认使用 libsumo。加 `--backend traci` 可用独立 SUMO 进程复查。自训的同架构权重可通过 `--checkpoint <path.zip>` 评估。加载器只读取策略张量，严格匹配网络结构。默认作者权重另外核对固定 SHA-256。

## 在 Hard 上从头训练

运行 `python -m curriculum.train --steps 1000 --seed 42 --validate-every 500 --validation-episodes 3` 可以检查参数更新、跨进程验证和权重保存。请先激活目标环境，或直接用对应的 Python 可执行文件。

本机 CPU 环境使用 `requirements.txt`。GPU 试跑复用了已有的 Python 3.10、PyTorch 2.5.1 和 CUDA 12.4 环境。以下命令在已有可用 CUDA PyTorch 的前提下，从该解释器创建单独的 GPU 环境。它会继承父环境中可见的包，独立保存本地覆盖版本。先检查 GPU 依赖，再运行 1 万步测试。

```powershell
python -m venv --system-site-packages .venv/gpu-pilot
.\.venv\gpu-pilot\Scripts\python.exe -m pip install --ignore-installed --no-deps eclipse-sumo==1.22.0 traci==1.22.0 sumolib==1.22.0 libsumo==1.22.0 stable-baselines3==2.7.0 gymnasium==1.2.1 cloudpickle==3.1.1
.\.venv\gpu-pilot\Scripts\python.exe -m pip check
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.train --steps 10000 --seed 42 --device cuda --validate-every 2500 --validation-episodes 10
```

训练和验证都关闭控制器，延迟为 0 至 20 步的均匀分布。验证使用独立进程和固定场景，按到达率、平均回报依次选出 `best.zip`，另存 `final.zip`。`training.jsonl` 保存训练场景、随机流及启动参数，`validation.json` 记录每次验证结果。可把权重路径传给上方重评命令。权重包含优化器状态，未保存完整经验池或仿真现场，无法精确断点续训。

论文预算配置为 `--steps 7000000 --seed 42 --device cuda --validate-every 100000 --validation-episodes 51`。完整预算尚未执行。

## 课程机制短跑

先看[四组运行记录](summaries/baseline-smoke.md)。固定同一个训练种子、验证场景和总预算，每次从相同初始化开始。以下 PowerShell 循环逐组运行，避免多个进程同时占用显卡。

```powershell
foreach ($method in 'hard','uniform','staged','sfl') {
    .\.venv\gpu-pilot\Scripts\python.exe -m curriculum.baseline --device cuda --steps 4000 --interval 2000 --seed 11 --validation-episodes 5 --probe-episodes 2 --probe-horizon 300 --method $method
    if ($LASTEXITCODE -ne 0) { throw "Failed: $method" }
}
```

将四个打印出的运行目录作为参数传入 `python -m curriculum.audit <dir1> <dir2> <dir3> <dir4>`。脚本校验代码和环境、初始网络参数、场景清单、权重哈希及探测步数，复算验证曲线和归一化面积。每组目录含 `curve.json`、`summary.json`、训练回合日志及每个检查点的原始记录。默认 CPU 环境也可运行，将解释器换成 `.venv\Scripts\python.exe` 并设置 `--device cpu`。

四组分别对应 B0 固定 Hard、B1 均匀随机、B2 按预算分三段递进和 B3 可学习性抽样。B3 在首个区间均匀采样，以后在每个中间检查点用独立训练探测池估计每档 p。选择 p(1−p) 最大的档位，平分时随机破局，混入 20% 均匀采样。探测产生的动作计入总交互预算，不进入经验池。选择的档位从下一个新回合生效。验证使用独立进程，不会重置训练仿真。探测上限只对探测生效，达到上限仍未完成按该次探测失败处理。

检查探测上限是否漏计成功，可执行 `python -m curriculum.probe_replay <sfl_dir> --budget 2000`。填写相应 SFL 运行目录与其中一个中间检查点的预算。工具校验原始轨迹后运行到自然终止，记录完整回合的成功数、得分和成本。复核只读取训练探测池，独立保存输出。

要检查选档对探测长度的敏感性，使用 `curriculum.train` 的完整运行目录。下列命令对各检查点使用相同的 30 个训练探测场景，运行到自然终止并复算两个截断上限。[探测成本和选档结果](summaries/probe-calibration.md)将这项离线分析与在线课程训练分开报告。

```powershell
$trainDir = Read-Host '输入 curriculum.train 打印的运行目录'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.calibrate $trainDir --episodes 10 --horizons 300 1500
```

## 两种子的四组预实验

[预实验配置](configs/pilot.json)按种子 11、23 依次运行固定 Hard、均匀随机、固定递进和 SFL。每组 20 万预算步，其中 SFL 的训练池探测也扣费。每 5 万步验证 51 个固定 Hard 场景，另含第 0 步。每次探测每档 10 回合，上限 1,500 步。共 8 组，独立最终测试集未启用。

```powershell
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --config configs/pilot.json
```

只有一个队列能持有本机运行锁。每组都从干净的同一提交启动，训练期间请保留该检出和依赖版本。要先跑短流程，可用 `.\.venv\Scripts\python.exe -m curriculum.pilot --config configs/pilot-smoke.json`。[队列验证记录](summaries/pilot-queue.md)说明了中断位置和预算。

打印的 `Pilot` 目录下，`queue.json` 保存每次启动命令、进程号和运行目录。`report.md` 在任务切换时更新。每个种子的四组都通过核对后，结果才进入 `summary.json`。随时查看最近一次进度记录可用以下命令。

```powershell
$pilot = Read-Host '输入 Pilot 目录'
.\.venv\Scripts\python.exe -m curriculum.report $pilot
```

需要暂停整个队列时，在该目录创建名为 `PAUSE` 的空文件。训练完成下一次快照后退出。确认原进程和训练子进程均已退出，再将该文件改名。意外中断时也可用相同的恢复命令。队列重新核对已完成组，未完成组优先从最近可用快照继续，无快照时从头重跑。GPU 预实验使用以下命令。

```powershell
$pilot = Read-Host '输入 Pilot 目录'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --resume $pilot
```

## 暂停和恢复课程训练

`curriculum.baseline` 默认每 10,000 个训练控制步及每次中间验证与探测完成后保存恢复点。`progress.json` 每 500 个训练步报告进度，最近一次可恢复的步数以 `resume.json` 为准。仅加载自己在本机生成的快照。独立的 `curriculum.train` 入口仍只保存权重和优化器。

```powershell
$run = Read-Host '输入 baseline 运行目录'
New-Item -ItemType File -Path (Join-Path $run 'PAUSE')
```

到下一个恢复点后，`run.json` 的状态变为 `paused`。若训练已经意外中断，确认进程已退出且有 `resume.json` 后也可恢复。使用原始 Git 提交、同一依赖环境和 SUMO 场景，执行以下命令。配置从源运行继承，恢复结果写入新目录。

```powershell
$run = Read-Host '输入包含 resume.json 的源运行目录'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.baseline --resume $run
```

[连续训练与中断恢复的对照](summaries/recovery.md)涵盖真实 SUMO 回合重放、模型参数、优化器、经验池、探测和验证记录。

## 阶段 4A　跨延迟退步诊断

在[配对设计](docs/stage-4a.md)中，冻结两次 B0 训练的 8 份权重。按同一车流的第一条延迟筛选，再用另外两条复核。见[复核结果](summaries/stage-4a.md)。没有重新训练或启用最终测试集。

下列命令在项目根目录执行。第一步使用原始预实验的本地目录、两次 Hard 训练目录及其日志与权重。使用相同环境时可重算全部 1,536 个回合。第二步读取采集目录与原始权重，复算分组、重采样区间和探测成本，不启动新仿真。

```powershell
$pilot = 'runs/20261214T143255.491653Z-pilot'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.stage4a $pilot --workers 4
$diagnostic = Read-Host '输入上一步打印的 stage4a-delay 目录'
.\.venv\Scripts\python.exe -m curriculum.replication $diagnostic
```

原始 B0 由训练提交 `51468a3` 的 `configs/pilot.json` 生成。新机器需先按该历史提交的说明生成独立预实验或使用原始目录。重训得到的权重不保证与原件逐位相同。

## 阶段 4A.1　训练碰撞筛选

使用上节同一预实验目录与两次 Hard 训练的日志、权重，无需先运行 4A。按[筛选协议](docs/stage-4a1.md)重放第 10 万和 15 万步前的训练场景。第一条 Python 命令运行 SUMO，第二条核验原始记录并计算筛选费用与均匀抽样期望。见[结果和局限](summaries/stage-4a1.md)。

```powershell
$pilot = 'runs/20261214T143255.491653Z-pilot'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.stage4a1 $pilot --workers 4
$replay = Read-Host '输入上一步打印的 stage4a1-replay 目录'
.\.venv\Scripts\python.exe -m curriculum.screening $replay
```

## 阶段 4B　在线筛选与重练

`m1` 对经当期策略重放仍碰撞的场景等概率重练，`m2` 对上期到达的候选赋予两倍抽样权重。两组都只读取本次训练日志，均从头训练。筛选从交互预算扣费。具体规则见[阶段协议](docs/stage-4b.md)，试跑、恢复和局限见[验收记录](summaries/stage-4b.md)。

使用已配置的 GPU 环境，以下命令复跑两组 8,000 步检查。另一组短程检查将种子、总预算、间隔和保存周期依次换为 23、5600、1400、700。每次的 `--steps` 必须等于四倍 `--interval`。原四组基线队列保持不变。

```powershell
$python = '.\.venv\gpu-pilot\Scripts\python.exe'
foreach ($method in @('m1','m2')) {
    & $python -m curriculum.baseline --method $method --device cuda --seed 42 --steps 8000 --interval 2000 --validation-episodes 1 --save-every 1000
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $method" }
}
$run = Read-Host '输入任一已完成的运行目录'
.\.venv\Scripts\python.exe -m curriculum.audit $run
```

`curve.json` 记录每个检查点的训练步与已花费筛选步，`screen` 记录随后一轮筛选的开销和入池原因，`exposure` 记录新车流、重练及其中退步场景的累计回合数和重练控制步。运行记录保留在 `runs/`。

## 阶段 4C　等预算配对训练

[预先指定的方案](docs/stage-4c.md)比较固定 Hard（B0）、普通重练（M1）和退步加权重练（M2）。[结果与逐场景配对分析](summaries/stage-4c.md)同时报告末次碰撞、紧急停车和上期到达后转为碰撞的比例。这里只使用开发验证集。

在干净的工作区中按需选择一条启动命令。CPU 短队列只核验流程，每组 480 步。GPU 队列每组 20 万步，包含两种子共六组。

```powershell
.\.venv\Scripts\python.exe -m curriculum.pilot --config configs/stage4c-smoke.json
```

```powershell
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --config configs/stage4c.json
```

用启动时打印的队列目录查询进度。完成后运行最后一条命令，对照每组训练、筛选及逐场景验证记录重新计算并核对 `summary.json`。中断时沿用上文的 `PAUSE` 和 `--resume` 流程，使用启动时的提交和 Python 环境。

```powershell
$pilot = Read-Host '输入本次 4C 队列目录'
.\.venv\Scripts\python.exe -m curriculum.report $pilot
.\.venv\Scripts\python.exe -m curriculum.stage4c $pilot
```

## 阶段 4D　固定候选池与训练反馈

按[配对诊断方案](docs/stage-4d.md)，每个新训练种子先从头练固定 Hard 到预算中点，保留一份完整快照。同一种子的 B0、D0、D1、D2、D3 从该快照继续。D0–D3 各自完成相同的单次筛选并扣费。D2 与 D3 的类别顺序和名额相同，D3 根据已经结束的训练回合优先重练尚未恢复的退步场景。

在干净的工作区中按需选择一个队列。CPU 检查只验证流程。

```powershell
.\.venv\Scripts\python.exe -m curriculum.pilot --config configs/stage4d-smoke.json
```

GPU 开发队列使用种子 37、59。每组 20 万预算步，十组名义预算合计 200 万步。共享各自的前 10 万步后，实际执行 120 万训练与筛选步，另计验证、预热及恢复重放。

```powershell
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --config configs/stage4d.json
```

查看进度和完成后复算的命令如下。队列内 B0 的首次 `paused` 是生成公共快照的计划停点，队列会自动继续。保留该快照和全部子运行目录供复核。手动暂停和恢复沿用上文的 `PAUSE` 与 `--resume` 流程，必须保留原提交和环境。

```powershell
$pilot = Read-Host '输入本次 4D 队列目录'
.\.venv\Scripts\python.exe -m curriculum.report $pilot
.\.venv\Scripts\python.exe -m curriculum.stage4d $pilot
```

`summary.json` 的 `shared_prefix` 指向同一种子的公共快照，`allocation` 区分计划名额和实际完成次数，`diagnosis.changed_regression_slots` 使用从 1 开始的重练序号标出 D2 和 D3 选到不同场景的位置。`feedback_identifiable` 表示完成了规定次数且场景选择确有变化，不能据此断言性能提升。

## 阶段 4E　可信度、退化类型和实际重练预算

[分阶段方案](docs/stage-4e.md)将离线诊断与训练分开。[4E.1 结果](summaries/stage-4e1.md)显示原始退步标签有区分力，追加复核的独立增益不确定。

4E.1 需要本机已完成的 4C、4D 队列及其子运行。使用打印出的回放目录做分析，再用分析目录复算。回放固定为 CPU 确定性推理，使用训练环境的依赖版本。

```powershell
$q4c = Read-Host '输入 4C 队列目录'
$q4d = Read-Host '输入 4D 队列目录'
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.stage4e1 $q4c $q4d --workers 4
$panel = Read-Host '输入 4E.1 回放目录'
.\.venv\Scripts\python.exe -m curriculum.confidence $panel
$analysis = Read-Host '输入 4E.1 分析目录'
.\.venv\Scripts\python.exe -m curriculum.confidence $analysis --verify
```

[4E.2](summaries/stage-4e2.md)从同一回放诊断到达后不同失败的转换，不改变训练器。`$panel` 指向 4E.1 的回放目录。

```powershell
.\.venv\Scripts\python.exe -m curriculum.stage4e2 $panel
$endpoints = Read-Host '输入 4E.2 分析目录'
.\.venv\Scripts\python.exe -m curriculum.stage4e2 $endpoints --verify
```

[4E.3 控制步预算](docs/stage-4e3.md)分别限制普通困难和退步场景的重练步数。[短程验收及命令](summaries/stage-4e3.md)说明如何核对实际使用量和预算截断。

[4E.4 复核和优先级](docs/stage-4e4.md)分开比较复核成本、可信度和恢复潜力。[短程验收](summaries/stage-4e4.md)核对无退步候选时的行为。

[4E.5 七组消融](docs/stage-4e5.md)在两个开发种子上比较 Hard、D0、D2 和 E0–E3。[结果](summaries/stage-4e5.md)列出各组 AUC、退步率、预算与实际选择。D2 的平均 AUC 最高。完整方法 E3 相对 Hard 的末次到达率更高，但曲线面积较低。

按需运行 CPU 短队列或 GPU 开发队列。队列使用同一个本机锁，请逐个运行。用本次打印的队列目录生成报告和复算。

```powershell
.\.venv\Scripts\python.exe -m curriculum.pilot --config configs/stage4e5-smoke.json
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --config configs/stage4e5.json
$pilot = Read-Host '输入本次 4E.5 队列目录'
.\.venv\Scripts\python.exe -m curriculum.report $pilot
.\.venv\Scripts\python.exe -m curriculum.stage4e5 $pilot
```

`summary.json` 中每个种子的 `screening` 列出原始费用、额外费用和逐条复核证据，`matching_step_use` 检查 E0–E3 的分类实付步数。`contrasts` 中的 `regressions.changed_positions` 从 1 开始，只比较双方都执行的退步重练，`extra_starts` 另列尾部次数差。选择相同时不能判断更改优先级的收益。

## 阶段 4F　同种子横向比较

[实验设计](docs/stage-4f.md)固定六个训练种子、每组 20 万步和相同 51 条 Hard 验证场景。比较 B0–B3、D0–D2、E0。[结果与配对区间](summaries/stage-4f.md)显示，D2 在八组中平均末次到达率最高，Hard 的平均 AUC 最高。对 SFL 的 AUC 增量达到预设条件，碰撞率上界未满足要求。

可先运行 CPU 短队列。GPU 完整队列须在项目和外部代码均干净时单独启动。用各自的队列目录复算。

```powershell
.\.venv\Scripts\python.exe -m curriculum.pilot --config configs/stage4f-smoke.json
.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.pilot --config configs/stage4f.json
$pilot = Read-Host '输入 4F 队列目录'
.\.venv\Scripts\python.exe -m curriculum.report $pilot
.\.venv\Scripts\python.exe -m curriculum.stage4f $pilot
```

`summary.json` 中 `seeds` 保存各组曲线与配对差值，`means` 和 `differences` 按训练种子等权平均，`paired` 给出按训练种子重采样的区间、单侧上界和正负差次数。每组只在相应种子下比较，不合并历史结果。

## 阶段 4G　固定退步配额的独立复验

[4F 离线复算](docs/stage-4g-offline.md)覆盖全部 48 组运行。[逐种子报告](summaries/stage-4g-offline.md)分解了 D2 相对 D1 的末次优势、相对 Hard 的中期差距、紧急停车与碰撞转换，以及实际重练步数。

[4G.1 独立复验](docs/stage-4g.md)已完成 8 个新种子 × 4 种方法的 32 组 GPU 运行。[复验结果](summaries/stage-4g1.md)显示，D2 对 D1 的 AUC 差为 +0.000306，95% 区间覆盖零，未达到稳定复现标准。D2 末次比 D1 少碰撞 8 次、多紧停 7 次，多到达 1 次。Hard 在八个种子上的 AUC 均高于 D2。

## 先看哪些文件

| 想了解的内容 | 文档 |
| --- | --- |
| 每一步做什么、如何验收、需要多少计算 | [分阶段实验计划](docs/plan.md) |
| 哪些论文有配套代码、为什么选择这些基线 | [论文与代码对照表](docs/literature.md) |
| 第一篇论文如何复现、有哪些默认值容易出错 | [DAROM 复现核对清单](docs/darom-audit.md) |
| 如何提交代码、隔离结果和记录实验 | [开发约定](AGENTS.md)、[自动检查与实测](summaries/repository-checks.md)、[运行记录模板](templates/run.json) |

## 推荐路线

1. 在 SUMO 中重评 [DAROM](https://arxiv.org/html/2403.11852v5) 作者发布的 GRU 权重。通过环境核验后从头训练，复核表 III 中的 Hard 结果。
2. 保持 SAC-GRU 和评价标准一致，对照直接练 Hard、均匀随机、从易到难和 [SFL](https://arxiv.org/abs/2408.15099) 自动选场景。固定顺序参考 [Chen 等的合流研究](https://arxiv.org/abs/2105.05701)。跨平台迁移的结果独立标注。
3. 根据基线失败类型决定是否增加学习进度与控制器干预信号。优先比较相同交互预算下的 Hard 学习曲线面积，同时公开末次碰撞率与干预率。只对实际领先的指标、预算和场景下结论。

## 实验记录

实验入口要求本项目与上游工作树干净，每次自动在 `runs/<run_id>/` 保存 `run.json`、场景种子清单、依赖版本及本地输出。记录完整 SHA、解析后的参数、启动命令、运行状态及偏差。失败时保留错误日志。

第三方源码放在 `external/`，模型、日志与原始输出保存在忽略目录。只提交小型必要汇总到 `summaries/`。
