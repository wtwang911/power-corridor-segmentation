# pseudo_label_pilot_v1 · 几何规则验证

同一验证集上比较 K16、K32、K64 及三尺度中至少两票一致的预测，未通过阈值或投票者记 255。Background 要求平面度 ≥0.65、竖直程度 ≤0.20、高差 ≤0.45；Tower 要求线性度 ≥0.45、竖直程度 ≥0.80、高差 ≥1.00；Line 要求线性度 ≥0.80、平面度 ≤0.15、竖直程度 ≤0.20。每个尺度均先检查六特征有限性。

| ALL_VAL / all_candidates / MultiScale | Precision | Recall | F1 |
|---|---:|---:|---:|
| Background | 99.67% | 42.36% | 59.46% |
| Tower | 73.51% | 29.84% | 42.45% |
| Line | 96.79% | 55.02% | 70.16% |

合并三个场景的有效候选点后计数，人工 Ignore 排除；Coverage 为获得非 Ignore 预测的比例（45.99%），已赋标签准确率为 96.30%。Tower 的低召回率提示后续应比较分尺度阈值与空间约束的增益。逐场景及各尺度详见 [pilot_metrics.csv](pilot_metrics.csv)。本轮未输出 IoU/mIoU。复跑命令见 [版本说明](../../docs/version_history.md)。
