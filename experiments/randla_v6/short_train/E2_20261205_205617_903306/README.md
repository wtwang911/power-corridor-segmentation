# V6 · E2 三分类短周期训练

运行编号 `E2_20261205_205617_903306`，归档标签 `randla-v6-short-train`。本次是基于固定采样块的短周期诊断，完成 **5 个 Epoch、1,260 次优化器更新**。选模与结果均来自冻结验证集，最终论文实验和测试集评估仍待开展。[完成状态](result.json) · [实际配置](config.json)

## 实验配置

- **训练数据**为 `splits_v1`（数据版本 `v1.0`）的 21 个训练场景。使用 V5.1 修复后的完整伪标签，E2 对所有有效伪标签等权监督，Ignore 屏蔽，未设置额外类别权重。
- **训练块**为采样运行 `20261205_204923_312901` 的固定 252 块，每块 4,096 点，Batch Size=1。每轮仅打乱块顺序，未使用数据增强。[采样验收](../../sampling_pilot/20261205_204923_312901/README.md)
- **网络**使用中心化 XYZ 输入，四层宽度 `[16, 64, 128, 256]`，输出 Background、Tower、Line。采用 FP32、Adam、学习率 0.001、种子 42。环境为 PyTorch 2.10.0+cu126、CUDA 12.6、NVIDIA GeForce RTX 3060 Laptop GPU。训练峰值已分配显存 **139.43 MiB**。
- **验证**使用 0923、1116、2428 的完整场景。按 XY Morton 顺序划分空间块，每个原始点只计一次；尾块补点仅提供上下文。排除人工 Ignore 后计入 6,511,006 点。三个场景的混淆矩阵相加后计算 IoU，选取 Tower 与 Line 平均 IoU（Foreground mIoU）最高的一轮。

## 训练曲线与最佳模型

![E2 五轮训练损失、前景 mIoU 和各类 IoU 曲线](training_curves.png)

| Epoch | 累计更新 | 训练 Loss | 验证 Foreground mIoU | 验证三分类 mIoU |
|---:|---:|---:|---:|---:|
| 1 | 252 | 0.527536 | 11.32% | 40.66% |
| 2 | 504 | 0.334157 | 2.86% | 32.28% |
| **3** | **756** | **0.302383** | **21.83%** | **47.12%** |
| 4 | 1,008 | 0.273252 | 7.82% | 37.10% |
| 5 | 1,260 | 0.247140 | 19.02% | 44.78% |

| Epoch 3 类别 | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Background | 99.88% | 97.82% | 98.84% | 97.70% |
| Tower | 20.43% | 59.84% | 30.46% | 17.96% |
| Line | 28.76% | 70.71% | 40.89% | 25.70% |

曲线与表格使用实际历史记录。最佳 Epoch 以 Foreground mIoU 选定。五轮均保存了总体和逐场景混淆矩阵。[训练历史](history.csv) · [最佳模型记录](best.json) · [Epoch 3 验证明细](validation_epoch_003.json)

## 阶段结论与局限

训练 Loss 从 0.527536 下降至 0.247140，验证 Foreground mIoU 在 2.86% 至 21.83% 之间波动。Epoch 3 的 Tower 和 Line Precision 分别为 20.43% 和 28.76%，误报仍多。当前只有一次固定 252 块、Batch Size=1、XYZ 输入的短训结果，尚不能确定验证波动的主要原因。

在同一组完整验证场景上，由 V5 几何伪标签的 TP、FP、FN 换算得到 Tower IoU **62.04%**、Line IoU **80.79%**、Foreground mIoU **71.42%**。本次网络结果尚未超过该几何伪标签基线。V5 允许部分点保留为 Ignore，E2 网络为每个有效真值点输出三类之一；两者的输出口径需在解读时注明。[V5 完整场景指标](../../../pseudo_label_v5/val/20261205_201524_815250/summary_metrics.csv)

## 版本与核验

上游为第三方 PyTorch 实现 `tsunghan-wu/RandLA-Net-pytorch`，实际提交为 `75adeacdb796db07e69ba990c36409c5d3ee886b`。配置中的四个脚本哈希、冻结划分哈希、采样配置哈希与 21 个采样索引哈希均已核对。运行会写入新的短训目录：

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v6/train.py --mode E2 --epochs 5
```

归档前核对了五轮记录及本地检查点内的 Adam 步数，并加载本地 `best.pt` 重算 Epoch 3 完整验证。所有场景混淆矩阵和汇总指标均与归档文件一致。此次复核未重训五轮。模型权重 `best.pt`、`last.pt` 与训练输入数据仅保留在本地。[上游固定提交](https://github.com/tsunghan-wu/RandLA-Net-pytorch/commit/75adeacdb796db07e69ba990c36409c5d3ee886b)
