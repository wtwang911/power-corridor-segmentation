# TASP-2B 导线片段结构重建

1116 是主要拓扑结构开发场景，2428 用于稀疏设施辅助开发。0923 缺少真实塔、导线高度碎片化，保留为结构缺失和背景干扰鲁棒性场景。0923 已参与此前方法开发。冻结的训练、验证与测试划分沿用，评价分别给出三景、`TOPOLOGY_DEV`（1116+2428）和 `ALL_VAL`（三景）。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2b/run_experiment.py --stage self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2b/run_experiment.py --stage pilot
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2b/run_experiment.py --stage finish --run-id <试跑编号>
```

## 片段和连接

- F0 用 G0 原 V5 种子片段。F1 沿用完整 G3 的合格成员，按 200700、200900、200601 保留各自的诱导连通部分。若 G3 分量包含多个原始编码，F1 拆分，禁止跨原始编码和跨种子路径连接。原 G3 计数和证据另行复核。
- 路径 A 含旧 V5 Line seed，路径 B 无旧种子。F2–F4 在同一 F1 初始节点与端点半径内选边。F2 按距离，F3 加外向端点切线一致性、端点位移对齐和横向及高程约束，F4 再检验合并宽度、残差、方向稳定性及竞争性分叉。任一原片段在每组仅参加一次配对。
- 保存片段的点数、主轴、端点、外向局部切线、原种子比例、全段横幅、占据率和残差。二次模型仅在足够覆盖的片段上作附加残差诊断。状态分别记录缺失、拟合失败、结构不合理和有效。端点真值异类边仅用于事后代理评价，物理导线身份验证仍缺标注。

## 三种关联口径

包含查询点的关联只用于量化自证。留一关联排除查询索引的最近邻和局部拟合贡献，并记录点仍属于同片段的情况。参考口径从完整参考点云删除全部 7,846 个固定查询行，重算方向和 G3，再重建片段图和局部拟合。历史宽松候选的几何资格作为共同输入。固定候选的主对照仅采用原始 200700。额外建议集涵盖几何候选缓存中 V5 Ignore 的三类原编码，按编码和种子路径分开。

在全部组合的候选、关联和图写入并核验哈希后才读精标。结果保存于 `experiments/tasp_v2b/line_fragment_reconstruction/<编号>/`。片段和边 JSON、建议与证据 NPZ、每景 F1/F2/F4 PLY 与偏移保存在 `data/processed/tasp_v2b/<编号>/`。成员及端点使用原始索引，旧标签、网络和已有 Tower 结果沿用。

最终运行编号 `20261208_172019_934008`。[实验总结与产物索引](../../experiments/tasp_v2b/line_fragment_reconstruction/20261208_172019_934008/summary.md)
