# V7.5 训练与验证邻域一致性诊断

读取 V7.4 归档中 P1 的三份 RAW 末轮权重。TASP-4A、S0、XYZ 和 BN momentum 0.01 固定。G0 复用 V7 实际使用的 V6 整景核心和验证保护，精确比较历史混淆矩阵后才推进。模型始终在 eval / inference_mode 下运行。

G1 重排 G0 已中心化的同一组输入和掩膜。G2、G3 共享 4,096 点场景 KNN 与锚点，分别对 Morton 顺序和查询距离顺序施加同一固定置换。均值在 G2/G3 的共同距离顺序上计算。重复覆盖时，距离最近且包含该点的锚点负责评分，距离相同取编号较小者。局部范围使用两组的交集，整景先查全部原始点是否得到唯一归属。

先冻结预测，再按阶段从精标评分。区域分析使用 Morton 段前后各 256 行、原场景和块内 K16 重合率，以及预先固定的塔类密度代理。训练分层使用有噪声的 TASP-4A 伪标签。精确邻居身份比较包含自点。距离上的并列由实际 KDTree 返回的邻居决定。

在项目根目录执行。默认运行全部阶段，也可在 G0 已通过后使用 `--resume <运行编号>`。

```bash
PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -Bu code/randla_weak_v7_5/run_experiment.py
```

轻量报告保存在 `experiments/randla_v7_5/neighborhood_consistency/<运行编号>/`，冻结索引和逐点预测保存在 `data/processed/inference_v7_5/<运行编号>/`。

