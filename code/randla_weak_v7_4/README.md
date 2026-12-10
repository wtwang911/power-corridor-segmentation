# V7.4 固定 BN momentum 的伪标签对照

P0、P1、P2 分别使用 V5.1、TASP-4A、TASP-4B。三个种子均固定 momentum=0.01，复用 S0 索引、RandLA-Net 原始结构、E2 和 V7.3 的训练入口。P1 使用经过 SHA-256、模型配置与初始状态复核的 V7.3 M2 检查点。

原始 BN 为主要评价协议。固定训练集 N2 在 30 个新检查点的独立副本上执行，P1 的 15 次 N2 评价来自同参数的 V7.3 M0。两协议独立汇总。所有历史权重的直接比较以实存轮次为准，V7.3 受控重跑作为 P1 的补充证据。

```bash
PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_4/train_label_ablation.py
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_4/compare_labels.py <运行目录>
```
