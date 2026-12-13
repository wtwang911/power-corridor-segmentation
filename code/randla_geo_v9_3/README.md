# V9.3 多尺度几何输入长程复核

## 实验设计

M0 直接引用 [V9.0 L0](../../experiments/randla_weak_v9_0/long_training_sampling/20261212_231725_724483/interpretation.md)。M1 采用 [V8.0 F2](../randla_geo_v8_0/model_adapter.py) 的输入映射，从各自相同初始化完整训练。没有恢复历史第 5 轮后继续训练。单尺度 F1 保留为历史五轮结果。

- TASP-4A、splits_v1、S0 固定块。随机种子 42、43、44。20 轮，每轮 252 块，每块 4096 点，单块 Batch。Adam，学习率 0.001，FP32，E2 等权 CE，Ignore 255。BN momentum 0.01，不校准 BN。无增强、动态采样、类别和置信度加权或调度。
- 输入为中心化 XYZ 加 K16、K32、K64 各六维几何特征，按尺度依次排列线性度、平面度、散乱度、垂直性、高度跨度和邻域半径。邻域仅由 XYZ 计算。fc0 卷积 21 → 8，原 XYZ 权重不变，新增通道初值为零。其余 225 个同形张量与该种子历史 F0 初始化逐字节核对。
- [几何缓存](../../experiments/randla_geo_v8_0/geometry_feature_ablation/20261211_185654_436716/geometry_feature_audit.csv) 来自原始整景 XYZ。只读已验收的训练集归一化文件，对 H、R 做 log1p 及标准化，其余四维保持原值。不重算几何或重新拟合。缓存通过已归档原始 H5、特征文件、原始索引及训练输入哈希核查。训练端还按原始索引重查双精度坐标中心化。验证端检查连续原始索引、原始文件哈希及两套冻结计划逐点唯一覆盖。没有测试场景输入。
- 每轮保存模型、Adam、训练记录、按类伪标签拟合、通道权重与梯度摘要。前五轮逐步比对输入、监督、损失、梯度、参数及 Adam 哈希，逐轮核对完整状态。额外的哈希计算计入耗时。推理时按模型组共享分块输入，历史 M0 使用 V9.0 的 L0/L1 共同计时，按模型均摊，不解释为孤立测速。

## 评价范围

主指标固定为 G2 ALL_VAL 第 20 轮前景 mIoU。G2 在 1、2、3、4、5、10、15、20 轮评价，G0 在 1、5、10、15、20 轮补评。整景排除人工 Ignore 后共 6,511,006 个有效点。逐场景同时保留 0923、1116、2428、TOPOLOGY_DEV 和 ALL_VAL。历史 G0 第 2 至 4 轮只回放与 M1 完整状态一致的原始 F2 文件，单独标记 F2_audit_only，不计入正式 M1 评价、择轮和资源统计。前五轮 G2 均与 [V8.0-R](../../experiments/randla_geo_v8_0/geometry_epoch_reassessment/20261211_202830_644311/summary.md) 逐场景比较。

末三次先按种子平均第 10、15、20 轮，再计算三种子均值与样本标准差。预设轮最佳以每个种子的 ALL_VAL 选择，其他范围沿用该轮。差值始终为 M1 减 M0，错分点数减少计胜。无定义的值保持空缺。

## 输入贡献和解释边界

独立模型在 eval 下使用全部固定训练点次，以双精度计算线性响应。设 X 为拼接输入，W 为首层权重，第 g 组的线性项为 Xg Wgᵀ。使用 XᵀX/N 计算每组在 8 个输出通道的响应均方根，另给出该项与总响应的内积除以总响应平方范数。此投影包含相关通道的交叉项，可能为负。用真实首层前向按块检查各项求和与实际卷积一致。验证的是首层映射，未进行尺度消融。历史 M0 缺少单独首层梯度摘要，该字段留空。训练拟合统计仅衡量伪标签一致程度。

## 运行

在项目根目录运行，使用新的实验目录。训练结束后输入本次打印的运行编号，后续步骤仅对该新编号执行。沿用本地 V8.0、V8.0-R、V9.0 缓存、检查点及 Git 标签。

```bash
export PATH=/home/wwt/.venvs/whu-randla/bin:$PATH PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=code/randla_geo_v9_3
python -Bu "$d"/train_geometry_long.py
read -r id
python -Bu "$d"/evaluate_geometry_long.py "$id"
python -Bu "$d"/probe_projection.py "$id"
python -Bu "$d"/compare_geometry_long.py "$id"
python -Bu "$d"/verify_geometry_long.py "$id"
```

结果写入 `experiments/randla_geo_v9_3/long_geometry_ablation/<id>/`。每个新增种子的权重位于 `seed_<seed>/M1/epoch_001.pt` 至 `epoch_020.pt`，仅保留在本地。实际命令、源文件、归一化、输入、采样计划和文件摘要分别见配置、基线引用、审计文件与清单。
