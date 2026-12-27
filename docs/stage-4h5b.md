# 4H.5B　八种子训练队列

使用[冻结协议](stage-4h5.md)和[注册记录](../summaries/stage-4h5a.md)。每颗种子执行 Hard、Replay、Matched Fresh。训练入口重新计算全部注册配置和隔离性，随后检查各组的 Git 提交、原始场景、策略、完整快照和账本。每个种子通过复核才进入下一个。验证面板留到 4H.5C，训练期间不评估。

## 启动一次

在保留 4H.1 和 4H.5A 本地目录的干净提交上运行。以下命令每次均创建新队列，不用于查询进度。

```powershell
$ranking = 'runs/20261222T125926.323583Z-stage4h1-initial-risk'
$registration = 'runs/20261226T053524.330248Z-stage4h5a-protocol'
.\.venv\gpu-pilot\Scripts\python.exe -u -m curriculum.stage4h5b $ranking $registration --start
```

## 查询、停止及复核

启动时打印的队列路径下保存 `queue.json`。`verified` 列出已通过完整核验的训练种子。`planned` 只记录 4H.5A 的预检与预算，不代表训练已完成。`active_seed` 和 `active_arm` 标识当前工作。`runs` 映射到同级单种子目录。每个方法的 `progress.json` 中 `steps` 为含共享前缀的逻辑训练步，Replay 和 Fresh 各自从 10 万步继续。队列状态为 `completed` 后才能判读全队列复核。

运行期间保持代码提交、工作区和依赖环境不变。若需安全暂停，在队列目录创建空文件 `PAUSE`。每次启动新组前和训练保存点检查该文件。每 1 万步保存完整状态。暂停或失败保留已有运行及日志，`--start` 不会从已有进度自动续跑。

```powershell
$queue = Read-Host '输入需要复核的已完成队列目录'
.\.venv\Scripts\python.exe -m curriculum.stage4h5b $ranking $registration --verify $queue
```

复核只在 CPU 上读取已有记录，不执行新训练或测试。
