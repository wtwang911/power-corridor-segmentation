# 历史 V6 与 V7-A 训练口径核对

| 项目 | 历史 V6 E2 | V7-A |
|---|---|---|
| 网络及环境记录 | 上游 `75adeacdb796db07e69ba990c36409c5d3ee886b`，Torch 2.10.0+cu126，CUDA 12.6，RTX 3060 Laptop | 同上，额外记录 cuDNN 91002 |
| 输入和监督 | V5.1、252 个固定块、中心化 XYZ、KNN=16、四层、E2 等权交叉熵、Ignore=255 | 同一标签与采样文件摘要，复用 V6 输入与损失函数 |
| 优化及分块 | Adam 0.001，Batch=1，五轮；每轮由 `SeedSequence([42, epoch])` 生成排列 | 同一规则，另外持久化点索引与轮次排列摘要 |
| 初始化与随机状态 | 在入口对 Python、NumPy、Torch CPU、CUDA 播种后在 CPU 构建模型，再移至 CUDA；未保存初始权重哈希或各步随机状态 | 每组重新播种、CPU 初始化后移至 CUDA，训练前重放随机种子，保存初始化哈希，并在正式训练前做两次 20 步独立探针 |
| 确定性 | 源码设置 cuDNN deterministic=True、benchmark=False；配置未记录严格确定性、cuBLAS 工作区、TF32 开关或 PYTHONHASHSEED 的实际运行值 | 同样的两项 cuDNN 设置，另启用严格确定性、cuBLAS `:4096:8`、关闭 TF32、PYTHONHASHSEED=42 |
| 验证与选模 | V6 XY Morton 整景分块，精标 Ignore 排除，三景总体前景 mIoU 最高轮 | 直接调用同一 V6 验证，另汇总 TOPOLOGY_DEV |
| 实际最佳前景 mIoU | 21.8303%（第 3 轮） | 10.1724%（第 3 轮） |

现有档案记录了上述差异，缺少历史逐步输入、RNG、梯度以及初始权重等证据。现有证据无法确定精度差异由哪项因素造成。V7.0 的短程逐位通过仅覆盖该探针的 20 步。

[历史 V6 配置](../../../randla_v6/short_train/E2_20261205_205617_903306/config.json) · [历史 V6 训练记录](../../../randla_v6/short_train/E2_20261205_205617_903306/history.csv) · [V7 配置](config.json) · [初始化审计](initial_state_audit.json)
