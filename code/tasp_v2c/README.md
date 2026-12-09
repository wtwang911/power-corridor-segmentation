# Reliable Seed-Guided Line Propagation

仅对原始有效 200700 且 V5 为 Ignore 的点生成开发集建议。1116 和 2428 构成 TOPOLOGY_DEV，ALL_VAL 另含 0923。0923 曾参与方法开发，这里用于同规则的背景干扰和结构缺失评价。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2c/run_experiment.py --self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2c/run_experiment.py
```

- L0 沿用 TASP-2A 实际使用的任一尺度宽松几何候选。L1 按原 Line seed 三维距离及原连接尺度做四档一次传播。
- L2-D 在同一距离档使用局部参考拟合、有效横向距离及纵向延伸。L2-DA 再检查全点云候选方向。局部参考只有原始 V5 Line seed。横向宽度、拟合残差及具有纵向重叠的横向双带用于筛除可能的并线。
- L3-F1/F4 沿用已冻结的路径 A。即使留一，候选仍可能参与参考片段构建。L2 的候选 PCA 仅为单独的方向特征，参考拟合成员使用独立原种子。
- 先落盘提议、分数和 F4 人工核查样本，再读取精标。精确率以有效真值为分母，监督覆盖分别报告全点与有效精标口径。等量和同召回在共同可达集合上按固定分数排序。90% 和 95% 工作点只报告完备的同分组边界。
- 与 TASP-1 D 组 2 倍尺度的交集仅用于冲突诊断，比对各自的分数分布。每组 Line 指标来自 V5 单独加入该组 Line 建议。F4 复核 PLY 按几何指标抽样，核查标签保留待人工确认。

输出位于 `experiments/tasp_v2c/line_propagation/<编号>/`，点级 NPZ 及人工核查 PLY 位于 `data/processed/tasp_v2c/<编号>/`。固定旧标签、原始数据和数据划分沿用。

实际运行编号为 `20261209_130247_329097`。[实验总结与产物索引](../../experiments/tasp_v2c/line_propagation/20261209_130247_329097/summary.md)
