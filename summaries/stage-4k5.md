# 4K.5　固定八种子正式训练

在 `ee20489` 执行 `.\.venv\gpu-pilot\Scripts\python.exe -m curriculum.stage4k5 runs/20261229T121529.158034Z-stage4k1-registration runs/20261229T122853.682508Z-stage4k4-pilot --start`，队列位于 `runs/20261229T123551.706246Z-stage4k5-training`。全量复核命令为 `.\.venv\Scripts\python.exe -m curriculum.stage4k5 runs/20261229T121529.158034Z-stage4k1-registration runs/20261229T122853.682508Z-stage4k4-pilot --verify runs/20261229T123551.706246Z-stage4k5-training`。逐组运行索引、输入哈希和配置见队列的 `queue.json` 和各运行的 `run.json`。

24 组完成，队列耗时 47437 秒。复用每组前 10 万步。新增 240 万步，重置与分叉恢复另计，新增仿真总计 3868285 步。每组每段都有实际专项动作，两段合计 15000 步，第一段范围 7502～7691 步。两配对组先练相同 192 个 A，每种子首轮步数相同。各档共同访问 25～35 对。

24 组共读取 1228800000 条经验，实测索引顺序、逐槽计数和抽取时间和均与分叉复算相符。全部保留 15 万、20 万正式快照、两次专项结束和 17.5 万步诊断快照，另保存 16 份首轮 A 结束快照。共 136 份。成绩留待统一面板评估。
