# V6 · RandLA-Net 三分类弱监督单批次验收

运行编号 `20261205_202904_213790`，归档标签 `randla-v6-smoke`。本次在冻结训练集的一个诊断块上验证数据加载、网络前向、三种损失以及 **一次 E3 优化器更新**。验收范围为训练链路的可执行性，模型分割精度和最终测试集表现尚未评估。[原始验收结果](result.json)

## 输入与网络配置

- 数据集为 `splits_v1`（版本 `v1.0`）。从训练场景 1318 读取原始坐标和 V5 本地训练伪标签批次 `20261205_201658_560350`。随机种子为 42。以 Tower Seed 为候选中心，选取含 Background、Tower、Line、Ignore 和杆塔补充点的诊断块。
- 批大小为 1，块内点数为 4,096，坐标局部中心化。块内有 Background 20 点、Tower 2,555 点（种子 834、补充 1,721）、Line 200 点和 Ignore 1,321 点。
- 输入为 XYZ，张量形状为 `(1, 3, 4096)`。4 层编码通道为 `[16, 64, 128, 256]`，各层使用 K=16 近邻、下采样比例 4，点数依次为 4096、1024、256、64、16。输出为三分类 logits，形状为 `(1, 3, 4096)`。模型参数量为 **1,236,539**。
- Adam 学习率为 0.001，使用 FP32。环境为 Python 3.11.17、PyTorch 2.10.0+cu126、CUDA 12.6，GPU 为 NVIDIA GeForce RTX 3060 Laptop GPU。单批次 CUDA 峰值已分配显存为 **130.01 MiB**，峰值保留显存为 **144.00 MiB**。

## 实际使用的上游

网络主体加载自本地 `code/randla_net_baseline/upstream`，其 `origin` 为 `https://github.com/tsunghan-wu/RandLA-Net-pytorch.git`，HEAD 为 `75adeacdb796db07e69ba990c36409c5d3ee886b`，与 `result.json` 一致。本验收使用该第三方 PyTorch 实现的 `network.RandLANet.Network`。数据读取、多层索引和损失放在本项目的 `code/randla_weak_v6/` 下，上游 Git 工作区检查为干净。[上游固定提交](https://github.com/tsunghan-wu/RandLA-Net-pytorch/commit/75adeacdb796db07e69ba990c36409c5d3ee886b)

## 损失与更新验收

| 模式 | 使用的逐点监督 | 有效点 | 有效权重和 | Loss |
|---|---|---:|---:|---:|
| E1 | 基础伪标签等权，Tower Expansion 设为 Ignore | 1,054 | 1,054.00 | 1.836142 |
| E2 | V5 完整伪标签，有效点等权 | 2,775 | 2,775.00 | 1.684577 |
| E3 | V5 完整伪标签，补充杆塔权重 0.5，其余有效点权重 1.0 | 2,775 | 1,914.50 | 1.726298 |

三项 Loss 使用同一次前向的 logits，有效监督范围或权重不同。损失数学检查通过，等权情形与 PyTorch 交叉熵一致，非等权情形与逐点计算一致。Background（0）参加监督。E3 反向传播时，Ignore（255）的直接分类梯度在 logits 上严格为零，模型梯度为有限值且至少有一个非零梯度。Adam 执行 **一次** `step()`，有 **118 个参数张量**发生变化，更新后所有参数仍为有限值。单批次 Loss 用于验收实现，E1、E2 和 E3 的训练效果仍需正式对照实验。

## 复跑

在项目根目录恢复冻结划分、场景 1318 的原始 H5、本地 V5 训练伪标签及固定的上游 checkout 后执行。每次运行写入新的编号目录。采样块 `sampled_block.npz` 仅保留在本地。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v6/smoke_check.py
```

独立临时目录复跑通过，采样块与原件逐字节一致，`result.json` 全部字段一致。参数量、有效监督点数、有效权重和以及梯度断言来自原始终端记录和复跑输出。[固定上游的配置方法](../../../../docs/version_history.md) · [V5 训练伪标签来源](../../../pseudo_label_v5/README.md)
