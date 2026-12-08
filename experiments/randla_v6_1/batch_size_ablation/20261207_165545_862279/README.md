# V6.1-B · E2 批大小等训练点次对照

批次 `20261207_165545_862279`。使用固定 252 个 V5.1 训练块、4,096 点/块、种子 42、中心化 XYZ、Adam 0.001 和 FP32。Batch Size=4，每块有效监督交叉熵先归一化，再对四块损失等权平均。验证保持 Batch Size=1 和原完整场景 Morton 分块。执行 5 轮共 **315 次更新**，累计 **5,160,960 个训练点次**。上游与各输入的校验信息见配置。[配置](config.json) · [GPU 验收](smoke_check.json)

| 最佳轮指标 | Batch Size 4 · Epoch 5 |
|---|---:|
| Foreground mIoU | 12.9791% |
| 三分类 mIoU | 40.2746% |
| Tower IoU | 12.1359% |
| Line IoU | 13.8224% |
| Tower Precision | 14.4390% |
| Tower Recall | 43.2083% |
| Line Precision | 14.2715% |
| Line Recall | 81.4568% |
| 背景误判 Tower | 52,005 |
| 背景误判 Line | 275,312 |
| 背景误检合计 | 327,317 |
| 最终训练 Loss | 0.198613 |
| 峰值已分配显存 | 516.73 MiB |

相对 Batch Size=1 基线，最佳 Foreground mIoU 下降 **8.8512 个百分点**。背景误检由 140,209 增至 327,317，且五轮背景误检范围为 92,772 至 897,950。前景 mIoU 的五轮描述性标准差较小，但本次单种子结果尚无训练稳定性改善的证据。两组训练点次相同，优化器更新次数分别为 315 和 1,260，因此该结果无法单独识别批大小对精度的影响。[逐轮历史](history.csv) · [基线对照](baseline_comparison.csv) · [详细摘要](summary.md)

复跑命令为 `/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v6_1b/train_batch_ablation.py --batch-size 4`，程序创建新的运行目录。检查点仅留在本地。
