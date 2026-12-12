# V8.1 几何感知语义上下文交互

R0 为冻结 XYZ 基线。R1 和 R2 使用相同两分支及残差结构。R1 向两分支分配相同的平均前景概率，R2 分别分配 Tower 和 Line 概率。两组采用同样的脱离梯度、空间归一、零距离掩膜及绝对支持量门控。GSCI 使用上游 fc3 的实际 32 维输入，并复用一次 fc3 前向的 logits。新增残差头零初始化，几何关系只从已存在的 XYZ K16 计算。高权重是网络邻域支持，物理塔线连接尚待验证。

按顺序在项目根目录执行。补评仅加载保存的 V8.0 检查点，逐轮 G2 复用 V7.5 冻结计划。

```bash
OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -Bu code/randla_relation_v8_1/reassess_v80.py
OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -Bu code/randla_relation_v8_1/train81.py experiments/randla_geo_v8_0/geometry_epoch_reassessment/<补评运行编号>
```

V8.1 主要口径为固定 Epoch 5 G2。G0 与两协议最佳轮作为补充。G2 末轮诊断冻结基础与最终预测后再使用人工精标分层。R2 的残差关闭结果来自联合训练的基础头。检查点与逐点诊断数据均保留在本地。
