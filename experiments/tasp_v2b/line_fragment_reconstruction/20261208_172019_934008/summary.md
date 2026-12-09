# TASP-2B · 导线片段结构重建

1116 为主要结构开发场景，2428 用作稀疏辅助开发。0923 缺少真实塔和可观测连接，按同规则用于背景干扰鲁棒性诊断。它已参与此前开发。TOPOLOGY_DEV 合并 1116 与 2428，ALL_VAL 合并三景。
F0 沿用原始种子片段。F1 沿用 G3 合格成员并按原始编码保留诱导连通部分，作为 F2–F4 同源对照。各组一轮互斥配对，路径 A 与 B 分别计算。连接质量仅有几何和点级代理。

## 主拓扑范围的 Electric 片段

| 组 | 片段数 | 连接数 | 近邻平行风险 | 异类边 / 有效边 | 合格真 Line | 点级 Precision |
|---|---:|---:|---:|---:|---:|---:|
| F0 | 5,714 | 0 | 0 | 0 / 0 | 26,699 | 98.83% |
| F1 | 1,928 | 0 | 0 | 0 / 0 | 39,719 | 94.75% |
| F2 | 1,266 | 662 | 428 | 1 / 662 | 34,408 | 94.94% |
| F3 | 1,510 | 418 | 0 | 0 / 418 | 39,719 | 94.75% |
| F4 | 1,515 | 413 | 0 | 0 / 413 | 39,719 | 94.75% |

## F4 固定候选的关联证据

| 范围 | 真值范围 | 支撑方式 | 旧 TASP-1C | G3 | F4 有效 / 总数 |
|---|---|---|---:|---:|---:|
| TOPOLOGY_DEV | true_line | inclusive | 70 | 817 | 849 / 1595 |
| TOPOLOGY_DEV | true_tower | inclusive | 148 | 1718 | 1469 / 5575 |
| TOPOLOGY_DEV | downward_d_line_errors | inclusive | 11 | 104 | 103 / 233 |
| TOPOLOGY_DEV | true_line | leave_one_out | 70 | 817 | 844 / 1595 |
| TOPOLOGY_DEV | true_tower | leave_one_out | 148 | 1718 | 1522 / 5575 |
| TOPOLOGY_DEV | downward_d_line_errors | leave_one_out | 11 | 104 | 102 / 233 |
| TOPOLOGY_DEV | true_line | reference | 70 | 817 | 226 / 1595 |
| TOPOLOGY_DEV | true_tower | reference | 148 | 1718 | 241 / 5575 |
| TOPOLOGY_DEV | downward_d_line_errors | reference | 11 | 104 | 44 / 233 |
| ALL_VAL | true_line | inclusive | 70 | 817 | 849 / 1595 |
| ALL_VAL | true_tower | inclusive | 148 | 1718 | 1469 / 5575 |
| ALL_VAL | downward_d_line_errors | inclusive | 11 | 104 | 103 / 233 |
| ALL_VAL | true_line | leave_one_out | 70 | 817 | 844 / 1595 |
| ALL_VAL | true_tower | leave_one_out | 148 | 1718 | 1522 / 5575 |
| ALL_VAL | downward_d_line_errors | leave_one_out | 11 | 104 | 102 / 233 |
| ALL_VAL | true_line | reference | 70 | 817 | 226 / 1595 |
| ALL_VAL | true_tower | reference | 148 | 1718 | 241 / 5575 |
| ALL_VAL | downward_d_line_errors | reference | 11 | 104 | 44 / 233 |

参考口径重建了排除全部固定查询行的 KNN 方向、G3 和片段连接。直接包含查询点的分数仅用于自证审计。排除单点的口径仍可使用其他局部片段点。
固定候选的 AUC/AP 用 Tower 作正类。配对评价仅使用两个对照均有效的同一批点。路径合并只用于离线汇总，取两类片段的证据并集及最高强度。
潜在扩充范围为粗语义候选缓存中的 V5 Ignore。200700 为主范围，200900、200601 单独诊断。
所有统计均为开发集分析，原 V5.1 伪标签和 Tower 结果沿用冻结状态。

[片段消融](fragment_ablation_metrics.csv) · [逐连接](fragment_connection_statistics.csv) · [证据覆盖](line_evidence_coverage_comparison.csv) · [同样本区分度](tower_vs_line_discriminability.csv)
[自证审计](self_support_audit.csv) · [潜在恢复](eligible_line_recovery.csv) · [可复跑配置](config.json)

## 实测解读

- **片段连接收益。**主拓扑范围的 200700 中，F4 完成 413 对互斥连接，片段由 1,928 降至 1,515。F1、F3、F4 的合格真 Line 均为 39,719，点级精确率均为 94.75%。本轮未插入新成员。F3、F4 都清除了距离组中 428 条以切线与横向位移定义的平行风险边，F4 比 F3 少接受 5 对。F2 有一条已标注异类端点边，F3 和 F4 未观察到同类代理错误。并行线路的物理实例合并风险仍待核验。
- **自证与独立性。**F4 的固定候选有 1,874 点参与完整片段构建，包含查询自身时有 1,426 个有效证据直接取自身作锚。留一计算仍有 1,472 个有效查询使用所属片段的其他点。重建独立参考后，与固定候选片段成员的重叠为 0。留一与独立参考覆盖分别为真 Line 844、226，真 Tower 1,522、241，向下 Line 误报 102、44。相对同口径 F1，F4 的严格独立真 Line 和向下覆盖各少 1 点。
- **区分能力。**全体固定候选的 F4 ROC-AUC/AP 由含自身的 0.6541/0.8365，到留一的 0.6261/0.8331、独立参考的 0.5489/0.7953。在留一与旧 G3 共同有效的 1,469 个 Tower 和 721 个 Line 上，ROC-AUC 从 0.5099 到 0.4988，AP 从 0.6865 到 0.6898。独立参考与旧 G3 共有 207 个 Tower、178 个 Line，ROC-AUC 从 0.5290 到 0.4475，AP 从 0.5306 到 0.5376。
- **潜在扩充。**TOPOLOGY_DEV 中，F4 对 Electric 的 V5 Ignore 提议，路径 A 为 1,179 个真 Line、536 个真 Tower，Precision 68.75%。路径 B 为 2,002 个真 Line、1,010 个真 Tower、40 个背景，Precision 65.60%。两路在同一点可能重叠。0923 的跨编码 200900 仅作诊断，路径 B 提议含 412 个真 Line 和 11,365 个背景，Precision 3.50%。该场景的 Electric 路径 B 建议 58 点，均为背景。

当前可以保留方向和位移约束用于片段连接诊断。独立参考覆盖、塔线区分度及路径 A/B 的建议误报均不足以支持正式导线传播或替换塔线竞争证据。仍可开展限定路径 A 的离线对照，前提是先核验物理导线连接和独立支撑质量。

首次运行 `20261208_171646_388036` 在离线区分度表汇总时因字段重名停止。更正汇总字段后另建本次运行，三场景各四份被冻结的片段、边及点级证据逐字节一致。旧运行保留，最终通过九份 PLY 与原始索引的复验。[首次停止记录](../20261208_171646_388036/result.json)

原索引、片段图、查询证据和局部 PLY 位于 /home/wwt/projects/power-corridor/data/processed/tasp_v2b/20261208_172019_934008。
