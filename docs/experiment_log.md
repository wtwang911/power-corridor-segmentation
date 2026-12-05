# 实验日志

| 实验 | 目的与证据 | 结果 |
|---|---|---|
| [geometry_analysis_v1](../experiments/geometry_analysis_v1/README.md) | 比较验证集三类的局部几何分布 | 三尺度六特征的统计表及六张图已复核 |
| [pseudo_label_pilot_v1](../experiments/pseudo_label_pilot_v1/README.md) | 比较单尺度与至少两票一致 | 全候选点覆盖率 45.99%，Tower 召回率 29.84% |

两项使用 splits_v1，原始运行时的项目 Git 哈希、命令行历史均未记录。本次复跑使用 Python 3.11.17 和根目录 requirements.txt；几何与投票流程无随机采样。由标签 `v1.0.0` 定位复核代码，运行步骤见版本说明。

后续在 experiments/<新编号>/README.md 记录实验目的、算法版本、运行前 `git rev-parse HEAD`、数据划分与校验清单、依赖版本、设备、种子、配置、完整命令、评估范围及指标定义、结果路径、结论与局限；将摘要追加到本表，同时更新 CHANGELOG。

## 2026-12-05 · pseudo-v2.0

运行 `20261205_193447_107705` 使用 splits_v1（数据版本 v1.0）的三个验证场景。归档代码由 `pseudo-v2.0` 定位。运行命令为 `/home/wwt/.venvs/whu-randla/bin/python scripts/pseudo_label/pilot_rules_v2.py`。K=64，Tower 来源限于 200700；补充仅作用于 Ignore，要求高差 ≥1.5 m 且竖直程度 ≥0.4 或散乱度 ≥0.12。V2-B 在候选点上的 Tower F1 为 76.58%，Precision 为 80.30%，未达到 85% 目标。逐场景表现、跨类别导线局限及复核说明见[实验总结](../experiments/pseudo_label_v2/20261205_193447_107705/README.md)。

## 2026-12-05 · pseudo-v3.0

- **V3-A** 在冻结验证集对照 Full、Candidate、SameSemantic 的 K=16/32/64。Candidate K64 在 0923 找回 251 个真实导线点，Full K64 为 17 个。总体 Precision / Recall / F1 为 95.15% / 82.50% / 88.37%。[运行 `20261205_194615_469157`](../experiments/neighborhood_ablation_v3/20261205_194615_469157/README.md)
- **V3-B** 对 200700 使用 Full K64，对 200601、200900 使用 Candidate K64。SemanticAware 总体 Precision / Recall / F1 为 95.19% / 82.39% / 88.33%，较 Candidate 少 25 个误报和 67 个命中。[运行 `20261205_195002_743384`](../experiments/neighborhood_v3b/20261205_195002_743384/README.md)

两项使用 `splits_v1`（数据版本 `v1.0`），归档代码由 `pseudo-v3.0` 定位。运行命令、实际配置、指标口径和复跑验证见对应总结。下一阶段计划对比连通分量、方向一致性和杆线空间关联。

## 2026-12-05 · pseudo-v4.1

V4-A 使用 `splits_v1`（数据版本 `v1.0`）的三个验证场景，在固定原始 200700 导线预测的前提下，对 200601 和 200900 的提议点比较 0.5、1.0、2.0 m 连通分量筛选。分量保留阈值为至少 8 点且水平跨度至少 2 m。0.5 m 的总体 Precision / Recall / F1 / Macro Recall 为 96.61% / 82.31% / 88.89% / 66.76%，跨类别 Precision 为 19.39%。CoreOnly 总体 F1 为 89.38%。完整 V2 杆塔模块集成和 RandLA-Net 训练仍待开展。

归档代码由 `pseudo-v4.1` 定位。执行 `/home/wwt/.venvs/whu-randla/bin/python -B scripts/pseudo_label/connectivity_v4a.py`。基线重现和全部三份 CSV 的独立复核均通过。参数、逐场景指标与限制见总结。[运行 `20261205_200019_962931`](../experiments/connectivity_v4a/20261205_200019_962931/README.md)
