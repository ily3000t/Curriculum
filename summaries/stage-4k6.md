# 4K.6　统一面板评估

在 `e82371d` 运行 `.\.venv\Scripts\python.exe -m curriculum.stage4k6 runs/20261229T121529.158034Z-stage4k1-registration runs/20261229T122853.682508Z-stage4k4-pilot runs/20261229T123551.706246Z-stage4k5-training --evaluate`。按 Natural、Replay、Fresh 顺序，使用 `.\.venv\Scripts\python.exe -m curriculum.stage4k6 runs/20261229T121529.158034Z-stage4k1-registration runs/20261229T122853.682508Z-stage4k4-pilot runs/20261229T123551.706246Z-stage4k5-training --verify runs/20261230T015457.311552Z-stage4k6-natural runs/20261230T015739.721574Z-stage4k6-replay runs/20261230T020030.613036Z-stage4k6-fresh` 复核。

固定 473 号开发面板，每份策略 100 条相同车流。40 份 Natural-Cycle、48 份 Replay-Cycle、48 份 Fresh-Cycle，共 13600 个回合、3681591 个仿真步。15 万和 20 万步合计 4800 个正式评估回合，其余 8800 个仅作诊断。前三个共同验证点沿用原记录。无训练更新，未使用测试集。
