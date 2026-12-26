# 4H.5A　复验注册与验收记录

[协议](../docs/stage-4h5.md)在运行提交 `780a9b2c0dc321a4cd263e7acd42273ffb56391f` 上完成注册。种子 392、329、361、304、309、440、426、363 各训练三组，预期 24 组、480 万逻辑控制步、320 万实际训练动作。未使用前一轮的模型、评价结果或正式留出种子开始训练。

- 训练侧枚举 408,192 条潜在流，逐项核对 SUMO、驾驶行为与延迟子种子。与历史面板和新面板共 451 条场景未发现相应种子交叉。新面板仅保留 diagnostic 473 的前 100 条 Hard 车流。场景清单 SHA-256 为 `d65bdecb13c7f2d0df9793f177a747b0fd9bdb7fc9f0e77dcf6934540dc2c830`。
- 注册只生成标识，没有启动 SUMO 仿真、训练或评测。160 项测试及原 4H.4D 的全链路历史复算通过。注册文件在另一进程中重读，核对原方案、队列顺序和隔离性通过。运行环境为 Python 3.10.16、NumPy 2.2.6、PyTorch 2.8.0 CPU、SUMO 1.22.0、SB3 2.7.0。
- 每个干预方法的第二轮用 15,000 个实际控制步，主对照 Fresh 减 Hard。机制对照 Fresh 减 Replay 须独立判定。禁止合并上轮两种子的成绩。

```powershell
$ranking = 'runs/20261222T125926.323583Z-stage4h1-initial-risk'
$registration = 'runs/20261226T053524.330248Z-stage4h5a-protocol'
.\.venv\Scripts\python.exe -m curriculum.stage4h5a $ranking --verify $registration
```
