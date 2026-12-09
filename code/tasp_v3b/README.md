# TASP-3B 塔线双向几何支撑

本轮复现 J0 和 J3-50／75／100，以 75% 作为主要工作点。1116 和 2428 为 TOPOLOGY_DEV，0923 用同规则检查背景干扰。原冻结划分沿用，报告逐景与两个合并范围。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v3b/run_experiment.py --self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v3b/run_experiment.py
```

## 参考及消融

Tower 参考使用原始种子的已有分量和层截面，结合最少点数、相邻高度支持和截面距离。每一分量仅为局部结构区域。Line 参考使用原 V5 Line seed 构成的 TASP-2B F0 局部片段，按长度、横向宽度和残差做几何资格检查。Tower Expansion 和 L0 建议均不参与参考。

共用端点半径和候选索引。B1 只使用塔种子与导线端点空间邻近。B2 在本地点符合塔截面与高度连续条件时，再检查有无几何相容端点关系。B3 使用外部导线轴距、局部方向和沿轴覆盖，同时检查到关联塔层截面的间隙。B4 在单向有效时同向裁决，双向同时有效且在塔核心内时优先 Tower，其余沿基线。场景截断和几何未决保留 unknown。端点关系表示候选支撑，物理连接仍待人工检查。

所有预测和核查样本先落盘并验证哈希，随后打开精标。对相同新增数量和共同可达新增真阳性按类分别比较，原裁决按其冻结分数优先，改判点按各自证据强度排序。保存旧 10 个导线连接、3 个标签冲突区域及新几何关系的独立记录类型。局部 PLY 中蓝色、青色分别标记塔端参考点和导线端点。

报告在 `experiments/tasp_v3b/bidirectional_support/<编号>/`，点级成果在 `data/processed/tasp_v3b/<编号>/`。结果适用于开发集诊断。

实际运行编号为 `20261209_161400_602821`。[实验总结、消融和核查索引](../../experiments/tasp_v3b/bidirectional_support/20261209_161400_602821/summary.md)
