# TASP-1 杆塔结构关联传播

WHU-ALS 冻结验证场景 0923、1116、2428 用于开发集探索。候选限定为原始 200700、V5 Ignore、原始粗语义有效且存在最近 Tower seed 的点。旧 Background、Tower、Line 受逐点保护。种子保留原样，独立的 Tower expansion 从不补入种子。

TASP-0 本地缓存保存了关系、分量及来源索引。V5 没有验证集逐点预测缓存，本实验沿用 TASP-0 的原脚本与多尺度几何缓存重放 V5 预测，逐点核对种子来源，并精确匹配归档场景指标。传播决定写入三个 NPZ 后才打开精标文件。

## 运行

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1/run_experiment.py --stage self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1/run_experiment.py --stage pilot
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1/run_experiment.py --stage finish --run-id <试跑编号>
```

试跑先执行模拟验收，再冻结 1116 传播建议。完成阶段核对代码与输入哈希，计算 0923 和 2428 后统一评价。实验记录在 `experiments/tasp_v1/tower_propagation/<编号>/`，点级数据在 `data/processed/tasp_v1/<编号>/`。

## 对照口径

- D 用 TASP-0 场景 Tower 连接半径乘以 0.5、1.0、1.5、2.0。DH 额外要求最近种子高程间隙不超过同档距离的 60%。
- DHS 在适用分量的有效截面上，要求截面 XY 边界距离不超过 0.35 m，分量最近种子的水平距离不超过一个场景连接半径。缺少截面或结构适用性时沿用 DH，独立报告。候选高程和实际分量上下边界比较，轴可用性只记录。
- 等新增量对照把固定最大档内的尺度分数排序，在各组取同样长度的前缀。同召回对照按共同可达新增真阳性的固定比例报告首次命中的前缀。两类匹配点均用于离线评价，传播不使用匹配结果。新增精度排除人工 Ignore，PR 图的召回分母为符合候选条件的漏识别真 Tower。
- NPZ 含全场 V5 标签、V5 来源、稀疏候选原始索引、评分与各预设档的新增掩码。PLY 使用固定 2 倍档，按场景局部输出三组结果。颜色用于检查，字段保留 V5、传播后和人工标签；人工 Ignore 为深灰，仍未恢复的真塔优先显示为黄色。坐标偏移另有 JSON。

最终实验编号为 `20261208_154338_552455`。[实验总结与对照表](../../experiments/tasp_v1/tower_propagation/20261208_154338_552455/summary.md)

编号 `20261208_154253_620704` 保留首次 1116 试跑。最终运行的 1116 预测数组与该试跑完全一致，最终版本以 JSON 空值记录 0923 的未定义 Tower Recall。[首次试跑验收](../../experiments/tasp_v1/tower_propagation/20261208_154253_620704/pilot_check.json)
