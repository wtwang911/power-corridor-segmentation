# V9.2 伪标签置信度感知损失

## 冻结对照

C0 直接引用 V9.0 L0 的三个种子。C1 使用 TASP-4A 的逐点规则权重。C2 在每个块内把各个存在类别的权重总和恢复为该类有效点数。三者均使用块内加权交叉熵之和除以有效权重总和。跳过缺席类别，排除 Ignore，有效类别总权重为零时终止。C2 内部系数允许超过 1。没有引入频率权重、额外损失或阈值。

使用 splits_v1、S0 原始 252 块、每块 4096 点、中心化 XYZ、四层 RandLA-Net、K16、BN momentum 0.01、FP32、Batch Size 1、Adam 0.001、种子 42、43、44。每次 20 轮共 5040 步。每组从同种子的相同模型和 Adam 状态开始。初始化、采样顺序、输入与标签摘要均需匹配历史记录。数据加载及邻域构建沿用旧接口。只在单步内临时替换损失，退出即恢复。

## 来源与审计

- [V5](../../scripts/pseudo_label/generate_pseudo_v5.py) 第 68–90、128–187、212–225 行定义类别和来源。0 是候选外背景，1 是几何背景，2 是 Tower 种子，3 是 Line 种子，均为 1.0。4 是 Tower 扩充，权重 0.5。255 为 Ignore，权重 0。
- [V5.1](../../scripts/pseudo_label/repair_pseudo_v5_1.py) 第 173–175 行将无效语义点设为 Ignore、来源 255 和零权重。
- [TASP-4](../tasp_v4/joint_label_generation.py) 第 27–33 行与 [冻结规则](../../experiments/tasp_v4/label_generation/20261209_182616_714975/frozen_rules.json) 对应。5 是新增 Tower，6 是新增 Line，均为 0.5。该字段表达初始监督可靠性，无法区分历史扩充与 TASP 新增点的质量，未经过概率校准。
- 在 21 个训练场景验证原 H5 及 NPZ 哈希、原始点索引、有效语义、标签和来源映射。固定块按点次计数。C2 先用双精度归一化再转 FP32，逐块检查类别权重和，绝对误差上限 0.0003。保存实际权重分布。
- 在线 CE 和拟合率相对于伪标签。历史 C0 缺少在线来源和逐块分类损失贡献，相关字段保留空缺。单独以 eval 方式只读回放三组末轮模型在同一 S0 上的拟合，核对参数和 BN 缓冲区不变。该回放不参与模型选择。

## 复跑

在项目根目录运行。训练先完成独立模型短程验收，输出新的运行编号。后续命令仅用于该新编号，禁止指向已经归档的目录。

```bash
export PATH=/home/wwt/.venvs/whu-randla/bin:$PATH PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=code/randla_weak_v9_2
python -Bu "$d"/train_confidence.py
read -r id
python -Bu "$d"/evaluate_confidence.py "$id"
python -Bu "$d"/late_stability.py "$id"
python -Bu "$d"/probe_training_fit.py "$id"
python -Bu "$d"/compare_confidence.py "$id"
python -Bu "$d"/verify_confidence.py "$id"
```

主评价为 G2 第 20 轮 ALL_VAL 前景 mIoU。G2 评价 1、2、3、4、5、10、15、20 轮，G0 评价 1、5、10、15、20 轮。无 N2，不读测试场景。按同协议配对，报告均值、样本标准差和胜出次数。错分越少越好，预测数量仅报告方向。只在预设评价轮中选择最佳。输出在 `experiments/randla_weak_v9_2/confidence_loss_ablation/<id>/`。每个新增模型和完整 Adam 状态保留在本地 `seed_<seed>/C1/` 或 `seed_<seed>/C2/`。源代码和输入哈希按训练、评价及汇总阶段分别保存。
