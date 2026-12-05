# 实验日志

| 实验 | 目的与证据 | 结果 |
|---|---|---|
| [geometry_analysis_v1](../experiments/geometry_analysis_v1/README.md) | 比较验证集三类的局部几何分布 | 三尺度六特征的统计表及六张图已复核 |
| [pseudo_label_pilot_v1](../experiments/pseudo_label_pilot_v1/README.md) | 比较单尺度与至少两票一致 | 全候选点覆盖率 45.99%，Tower 召回率 29.84% |

两项使用 splits_v1，原始运行时的项目 Git 哈希、命令行历史均未记录。本次复跑使用 Python 3.11.17 和根目录 requirements.txt；几何与投票流程无随机采样。由标签 `v1.0.0` 定位复核代码，运行步骤见版本说明。

后续在 experiments/<新编号>/README.md 记录实验目的、算法版本、运行前 `git rev-parse HEAD`、数据划分与校验清单、依赖版本、设备、种子、配置、完整命令、评估范围及指标定义、结果路径、结论与局限；将摘要追加到本表，同时更新 CHANGELOG。
