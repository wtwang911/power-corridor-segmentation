# TASP-1C 塔线竞争关联

复用 TASP-1 的 7,846 个候选以及 TASP-0 的 V5 种子、关联特征与无标签种子空间尺度。0923、1116、2428 用作冻结开发集。D 与 DH 的四个固定档和零竞争逐点复现，传播建议仅作用于 V5 Ignore。全部竞争决定落盘并核验哈希后才打开精标。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1c/run_experiment.py --self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1c/run_experiment.py
```

## 证据与竞争口径

逐场景以 V0 Tower 和 Line 连接半径作为各自的 sigma。全域最近导线距离可用于评价，但有效竞争证据同时要求在两个 Line sigma 内，局部导线拟合有效，处于原覆盖或延伸范围，且轴正交距离不超过一个 Line sigma。其他情况标为 unknown，竞争惩罚为零。方向角保留为诊断特征。

R_T 和 R_L 为按各自 sigma 归一化距离的高斯关联得分。C_TL 为 R_T 减去 lambda 乘有效 R_L。分数为负时拒绝旧 D 或 DH 建议，继续保留 Ignore。DC 按竞争分数排序。DHC 以原 DH 的联合距离与高度激活强度扣除相同导线惩罚排序，拒绝仍依据同一个 C_TL。lambda 为 0 时保留原排序、同分顺序与固定掩码。

同新增量、同新增真阳性的比较只在共同可达范围内进行。精标只用于统计排名前缀和 PLY 着色。报告包含各族及全部方法的共同范围、每档固定结果、已拒绝的真 Line 和真 Tower、缺导线证据组以及 1116 分量诊断。

结果位于 `experiments/tasp_v1c/tower_line_competition/<编号>/`。点级 NPZ 和 1116 的 DC／DHC 两份局部 PLY 位于 `data/processed/tasp_v1c/<编号>/`，PLY 展示预设 2 倍距离、lambda 为 1 的原传播范围。点级文件保留 orig_idx 和坐标偏移。实验只调整一轮 Tower 建议。

本次实际运行编号为 `20261208_160612_663409`。[完整报告与结果索引](../../experiments/tasp_v1c/tower_line_competition/20261208_160612_663409/summary.md)
