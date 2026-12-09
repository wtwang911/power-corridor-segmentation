# 人工点云核查记录

记录于 2026-12-09。来源为研究者提供的 CloudCompare 上下文点云截图初筛。连接样本使用已导出的 [5 米与 10 米上下文点云清单](/home/wwt/projects/power-corridor/data/processed/tasp_v2c/20261209_130247_329097/connection_review_context/README.md)。

## 导线片段连接初筛

| 样本 | 初步判断 | 截图观察 |
|---|---|---|
| 1116_edge_0035 | Unknown | 其他旋转视角存在横向偏移 |
| 1116_edge_1059 | Unknown | 多条平行线投影重叠 |
| 1116_edge_0918 | Likely_correct | 局部延伸连续 |
| 1116_edge_1096 | Likely_correct | 局部走向一致 |
| 1116_edge_1357 | Suspected_incorrect | 片段疑似混入多个平行线状结构 |
| 1116_edge_1952 | Suspected_incorrect | 存在跨平行导线连接风险 |
| 2428_edge_0001 | Unknown | 周围结构复杂 |
| 2428_edge_0029 | Unknown | 疑似面状结构边缘干扰 |
| 2428_edge_0009 | Unknown | 杆线邻近关系复杂 |
| 2428_edge_0006 | Unknown | 多条线状结构难以区分 |

合计 Unknown 6 个、Likely_correct 2 个、Suspected_incorrect 2 个。全部保留 PENDING_HUMAN_REVIEW，正式结论字段保留原值。Likely_correct 仅表示截图中观察到的局部连续性。这 10 个样本仅供人工复核和分析片段混线风险，物理连接准确率仍缺少正式真值。

## 三个塔线冲突区域

- **1116_near_line_endpoint**。多种线状结构交叉，局部方向与空间邻近不足以判断类别。
- **1116_tower_body_linear_proxy**。可见纵向和斜向杆件形态，支持研究塔身整体结构约束。
- **1116_upper_transverse_crossarm_proxy**。疑似横担与外部导线过渡区域，具体边界尚不明确。

上述三条以 Observation_only 存入初筛字段，用于记录几何观察。TASP-3B 的另外 5 个潜在塔线关系延续待审，截图初筛字段留空。

## 研究边界与执行记录

- 保留 TASP-2B、TASP-3A 的全部结果，研究重点放在杆塔空间包络、垂直结构连续性、导线外向延伸及潜在塔线支撑。
- 后续核查重点查看片段内部混入不同平行导线的风险，复杂的平行导线实例重建留在本轮研究范围之外。
- 截图观察单独归档，阈值拟合、训练标签生成和样本编号专用规则均排除这些观察。正式物理连接精度评价排除这 10 个截图筛查样本。
- 原定 TASP-3B 冻结实验已完成。当前核验运行状态为 PASS，四个基线精确复现。该运行的参数、预测及结果在本记录之前已落盘，其冻结清单和预测摘要一致。

[补充核查 CSV](connection_review_manifest.csv) · [原冻结核查清单](../connection_review_manifest.csv) · [TASP-3B 结果](../result.json)
