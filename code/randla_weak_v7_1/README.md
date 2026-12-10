# V7.1 动态目标感知采样

S0 复用 V7.0-R 的 4A 固定采样结果。S1 从 V5.1 挑选目标中心，S2 从 TASP-4A 挑选。三组的点级监督均采用 4A，首轮逐块索引及训练顺序沿用 V7.0-R，后四轮按每景 4 Uniform、4 Tower、4 Line 重新抽取。

动态组为两类目标、Uniform、回退、12 槽洗牌和块内点顺序分设随机流。每场景建一次完整点云 KDTree，继续用 V6 的 4096 点查询、块内点重排和 XYZ 中心化。目标不足时回退到均匀中心。全 Ignore 随机块无法计算 E2 时，由该槽位独立均匀补抽并登记原中心与补抽次数。采样计划只使用训练数据，并先于验证冻结。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_1/build_sampling_plan.py
PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_1/train_dynamic.py experiments/randla_v7_1/dynamic_sampling_ablation/<运行编号>
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_1/compare_sampling_results.py experiments/randla_v7_1/dynamic_sampling_ablation/<运行编号>
```

训练器保持原 V7 更新、确定性及整景验证，并沿用 V7.0-R 的只读观测。首轮逐种子检查历史 Loss、完整混淆矩阵、可用的模型参数或 BN 摘要。种子 43 的历史固定组保留的是第 2 轮最佳权重和第 5 轮末轮权重，首轮使用已保存 BN 缓冲区摘要和 252 个块的 Loss 核对，并对两个动态组直接比对完整模型状态。

末 20 块的监督比例、梯度与 Loss 单独对照；历史种子 42 只保留可复原的块组成。关联统计使用同一种子的重复轮次供诊断。模型权重和采样索引留在本地。
