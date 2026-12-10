# V7.3 BatchNorm momentum 对照

采用 TASP-4A 和 S0 固定采样，比较 M0=0.99、M1=0.1、M2=0.01。模型实例化后仅修改 36 个 BN 的 momentum，保持旧训练器的初始化、损失、Adam、固定块及逐轮选模。种子 42 的同组控制通过后继续种子 43 和 44。

记录每步输入、监督、Loss、梯度指纹、可学习参数、非 BN 状态和 Adam 指纹。每轮保存完整模型和优化器。N2 使用 V7.2 的冻结训练集索引，从每个 M0 检查点单独恢复副本。仅在同一轮三个组的非 BN 状态一致时共享 N2 推理结果。

```bash
PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_3/train_momentum_ablation.py
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_3/compare_results.py <运行目录>
```

[PyTorch 2.10 更新规则](https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm1d.html) · [TensorFlow 1.15 移动均值实现](https://github.com/tensorflow/tensorflow/blob/v1.15.0/tensorflow/python/keras/layers/normalization.py#L438)
