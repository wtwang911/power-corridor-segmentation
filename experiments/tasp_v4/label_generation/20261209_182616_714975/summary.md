# TASP-4 · 正式训练伪标签生成

先逐点复现 J3-50 与 J3-75。两者在三个验证场景和五个范围的完整混淆矩阵一致。按原冻结划分对 21 个训练景运行一次 Tower 优先传播。使用 V5.1、原始 Tower seed 与历史 L0 分数，3B 双向关联及人工核查未进入生成。

| 版本 | 原始点 | Background | Tower | Line | Ignore | 新增 Tower | 新增 Line | 冲突 Tower 优先 | 前景监督占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TASP-4A | 47,908,813 | 47,172,844 | 62,028 | 65,939 | 608,002 | 7,358 | 9,571 | 239 | 0.2671% |
| TASP-4B | 47,908,813 | 47,172,844 | 62,028 | 71,939 | 602,002 | 7,358 | 15,571 | 818 | 0.2796% |

## 训练景集中度

| 版本 | 类别 | 最大贡献景 | Top1 | Top3 | 零新增场景 |
|---|---|---|---:|---:|---:|
| TASP-4A | new_tower | 1318 | 41.10% | 83.34% | 3 |
| TASP-4A | new_line | 1318 | 34.89% | 83.17% | 4 |
| TASP-4B | new_tower | 1318 | 41.10% | 83.34% | 3 |
| TASP-4B | new_line | 1318 | 32.09% | 79.44% | 3 |

42 个训练输出均逐点回读。Tower 新增索引完全一致，A 新增 Line 是 B 的子集。2408 的 69,581 个无效点在两版均为 Ignore、来源 255、权重 0；未变更的旧标签、权重及来源逐点一致。训练景统计的是标签分布和监督覆盖，训练数据没有精细真值。
新增监督权重为 0.5，独立加载器已在 CPU 验证 E2 中有效标签权重为 1。后续可先用 E2 比较数据版本，再在 E3 检验监督权重。

训练抽样导出 6 个 PLY。位置与颜色见抽检清单，结果均待人工抽查。

- TASP-4A 正式训练标签 `/home/wwt/projects/power-corridor/data/processed/pseudo_labels_tasp_v4a/20261209_182616_714975`
- TASP-4B 正式训练标签 `/home/wwt/projects/power-corridor/data/processed/pseudo_labels_tasp_v4b/20261209_182616_714975`
- 裁决与原分数、验证掩码摘要及训练抽检 `/home/wwt/projects/power-corridor/data/processed/tasp_v4_audit/20261209_182616_714975`

[验证门](baseline_reproduction.json) · [冻结规则](frozen_rules.json) · [逐景](scene_label_statistics.csv) · [完整性](label_integrity_audit.csv) · [集中度](class_concentration.csv) · [输出摘要](output_hashes.json)
