# V7.0-R 配对随机种子对照

从已归档 V7.0 成功记录复用种子 42，再依次执行种子 43、44 各三组。CUDA、cuBLAS、TF32、学习率、损失、邻域及验证沿用原协议。正式训练前保存三组共享的初始化哈希、Adam 空状态参数组和每轮采样顺序。种子之间仅改变模型随机种子及训练块排列。

```bash
PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_multiseed/run.py
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_multiseed/summarize.py experiments/randla_v7/label_version_multiseed/<实际运行编号>
```

原 V7.0 的训练步、损失、优化器和验证函数保持原样。外部观察器仅读取模型输出、梯度与 BN 缓冲区，运行时间含观察开销。训练期塔线冲突基于伪标签，验证期冲突基于精细标签。种子 42 缺失的运行时诊断在 CSV 留空，最优及末轮 BN 取自原模型权重。各轮跨种子均值使用样本标准差，配对差值保留每个种子和实际轮次。
