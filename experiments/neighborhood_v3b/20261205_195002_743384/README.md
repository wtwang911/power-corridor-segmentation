# V3-B · 语义自适应邻域与 0923 导线错误诊断

运行编号 `20261205_195002_743384`。使用冻结数据集 `splits_v1`（版本 `v1.0`）的 0923、1116、2428 三个验证场景，与 V3-A 使用相同候选类别和导线阈值。以下结果仅衡量验证集候选点的导线伪标签质量。最终测试集精度和完整场景分割性能尚未在本实验中评估。

## 混合策略

| 原始语义类别 | SemanticAware 邻域 |
|---|---|
| 200700 | Full K64 |
| 200601、200900 | Candidate K64 |

脚本从 V3-A 的逐场景 CSV 读取 Full K64 的 `electric_only` 和 Candidate K64 的 `other_candidates`，在每个场景中合并两个互斥范围的 TP、FP、FN 后计算指标。Full 与 Candidate 对照分别取 V3-A 对应方法在 `all_candidates` 的 K64 结果。[实际运行配置](config.json) · [V3-A 实验](../../neighborhood_ablation_v3/20261205_194615_469157/README.md)

## 总体结果

Precision、Recall、F1 从三个验证场景合计的 TP、FP、FN 计算。Macro Recall 和 Macro F1 分别是三个场景 Recall 与 F1 的等权平均。

| 方法 | Precision | Recall | F1 | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Full | 97.06% | 81.99% | 88.89% | 58.09% | 61.18% |
| Candidate | 95.15% | 82.50% | 88.37% | 69.01% | 66.93% |
| SemanticAware | 95.19% | 82.39% | 88.33% | 68.93% | 66.89% |

SemanticAware 较 Candidate 少 25 个误报，也少命中 67 个导线点。Precision 从 95.15% 小幅升至 95.19%，其余四项指标均略降，未全面优于 Candidate KNN。[总体指标](summary_metrics.csv) · [逐场景指标](scene_metrics.csv)

## 0923 点级错误诊断

空间诊断从 H5 单独重算 0923 的 **Candidate K64**，得到 **TP 251、FP 1,341、FN 468**，与 0923 对应的逐场景统计一致。PLY 按 TP、FP、FN 着色，用于在本地查看错误分布。跨类别导线候选的空间诊断中出现大量零碎的线状误报，现阶段这批预测的精确率不足以直接用作高置信度训练标签。诊断 PLY 位于本地 `data/processed/v3b_visualization/<运行编号>/`。

下一阶段计划开展 **V4 空间结构约束**对照，逐项评估连通分量、方向一致性和杆线空间关联能减少多少误报，以及会损失多少真实导线点。

## 运行与复核

从项目根目录执行。脚本读取固定的 V3-A 归档批次，写入新的统计目录和本地诊断目录。诊断查询使用 K=64、每批 4096 点和 4 个线程，未使用随机采样。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B scripts/pseudo_label/diagnose_v3b.py
```

原配置未记录 Git 提交。归档代码由 `pseudo-v3.0` 定位。使用 Python 3.11.17、NumPy 1.26.4、SciPy 1.17.1、h5py 3.16.0 在独立目录从已复核的 V3-A 数据复跑 V3-B，两份 CSV 与本地诊断 PLY 均逐字节一致。新配置的运行编号及绝对路径随运行变化，算法参数一致。[完整复核步骤](../../../docs/version_history.md#复核-v3)
