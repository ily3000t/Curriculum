# 4K.1　协议与来源核验

在 `2ca8601` 运行 `.venv\Scripts\python.exe -m curriculum.stage4k1`，结果位于 `runs/20261229T121529.158034Z-stage4k1-registration`。用同一命令追加 `--verify runs/20261229T121529.158034Z-stage4k1-registration` 可从原始记录重新核验。

八份正式分叉与一份独立工程分叉均可读取。八组各 192 对场景按原候选重新配对，八组历史顺序按原回合重建，均与历史记录相符。训练增加 24 × 100000 步，另计工程验收。此处只核验输入，尚无周期训练效果。详见[预注册方案](../docs/stage-4k.md)。
