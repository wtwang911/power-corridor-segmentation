# V9.1 · 平方根类别权重对照

## 固定条件

W0 直接读取标签 `randla-v9.0-long-training` 对应的 L0 历史档案和本地权重。W1 仅增加类别权重。使用 21 个训练场景的 TASP-4A 标签和同一 S0 的 252 个 4,096 点块。网络为上游 XYZ RandLA-Net，K16，BN momentum 0.01，FP32，Batch Size 1。Adam 学习率 0.001。种子 42、43、44，共 3 次从头训练，每次 20 轮，5,040 步。保持 cuBLAS、cuDNN 和严格确定性选项，不使用额外特征、置信度权重、增强、调度或动态采样。

## 运行

在 WSL 项目根目录执行，每次训练自动分配新编号。保留本地 V9.0 的权重、采样和历史依赖，逐条确认上一条命令通过后继续。

```bash
export PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1
py=/home/wwt/.venvs/whu-randla/bin/python
d=code/randla_weak_v9_1
"$py" -Bu "$d/train_weighted.py"
id=上一步输出的运行编号
"$py" -Bu "$d/audit_block_weights.py" "$id"
"$py" -Bu "$d/evaluate_weighted.py" "$id"
"$py" -Bu "$d/compare_weighted.py" "$id"
"$py" -Bu "$d/verify_weighted.py" "$id"
```

## 权重、归一化与复现

- 从 S0 每轮实际出现的点次计算 sqrt(Background 点次 / 当前类别点次)，重复点按训练暴露计数，Ignore=255 从分子、分母及梯度中排除。比值以双精度计算，直接转换到 FP32。全 Ignore 块报错。不给类别权重设置验证集搜索范围。
- 复用 V9.0 的 prepare、FixedInputs、step、BN 与哈希检查。训练时在进程内将 E2 的原交叉熵绑定到既有 class_weights 参数，退出上下文即恢复。每块按有效权重和归一化，每轮平均 252 个块损失。类别相同的纯块中，类别权重会被分母约去。
- 两个独立短程模型各走三个预定训练块，全一权重校验历史 Loss 和梯度范数，加权模型校验手工分解。正式训练重新初始化及播种；短程不计入更新总数。initial_state_audit 中 steps=0 代表初始化时刻。
- 逐项核对原始数据、标签、固定计划与块序列，检查初始化和 Adam 状态。网络输入哈希涵盖 orig_idx、XYZ、KNN、下采样和插值张量。历史 V9.0 的 L0 前五轮已与 V7.3 M2 精确复现，V9.1 再核对同一套固定块的输入与监督签名。
- training_history 中的 train_loss 是各自实际优化目标。公平比较查看 unweighted_block_ce（块均值）与 unweighted_point_ce（点次均值）。classwise_training_loss 的 mean_ce 和 pseudo_accuracy 均按该类有效点次计算，仅反映伪标签拟合。
- classwise_weight_contribution 中 weight_mass 为类别权重总量，numerator 为跨块汇总的加权 CE 分子，numerator_fraction 是对应份额。normalized_block_contribution 为逐块除以该块总权重后再平均，各类之和等于当轮优化 Loss（允许浮点归约误差）。W0 旧档案缺少逐块分类分子，该字段留空；全轮分子仍可从 W0 分类计数和均值计算。

## 验证与解释

使用 V9.0 同一整景推理入口，以原始 BN 统计、唯一点归属分别评价 G2 和 G0，精标仅用于评分。主评价为 G2 ALL_VAL 第 20 轮。G2 另评价 1、2、3、4、5、10、15 轮，G0 评价 1、5、10、15、20 轮。逐模型进行图回放与普通前向抽查，评价前后核对参数和 BN。禁止读取测试数据。误检指标的负差值代表误检减少。无定义的精度留空。

输出位于 `experiments/randla_weak_v9_1/class_balanced_loss/<编号>/`。每个 seed 子目录中的 W1 存放 20 个完整模型和 Adam 检查点、逐步诊断及预设轮次验证 JSON。W0 文件原位引用，不重复训练。逐种子、样本标准差及配对结果见 paired_improvement.csv。best_scheduled 仅在预设轮内按各组各种子的 ALL_VAL 前景 mIoU 选取，late_mean 为各自第 10、15、20 轮平均。
