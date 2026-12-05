# 数据集与评估边界

WHU-Urban3D ALS 的冻结版本见 [split_manifest.json](../data/processed/splits_v1/split_manifest.json)。21 个训练场景使用原始 semantics，3 个验证场景（0923、1116、2428）和 7 个测试场景使用人工 fine_labels。场景编号保留前导零。划分清单还记录了排除场景及空间邻近检查。

标签为 0 Background、1 Tower、2 Line、255 Ignore。10 个精标场景共 23,000,838 点，统计见 [label_statistics.json](../data/processed/fine_labeled_v1/label_statistics.json)。补标验收见 [核查报告](../data/processed/test_manual_annotate/audit_reports/all_supplement_audit_20261205_140355.json)。

恢复项目时按 README 位置放回本地 H5；在根目录运行 `sha256sum -c data/manifests/frozen_inputs_v1.sha256` 核对冻结场景及精标文件。早期候选划分和二分类短跑记录仅供历史追溯。
