# V7.2 BatchNorm 校准

从 V7.1 的归档标签定位通过验收的运行，核对九组 best 和 last 文件的 SHA-256、轮次、监督、采样和模型构造。N0 先复现全部原始混淆矩阵和精度字段。完整状态哈希相同的检查点共享实际推理，表中保留原有逻辑身份。

N1 沿用冻结的 252 个训练块。N2 按原验证用的 XY Morton 逻辑划分训练场景，在每景 12 个等宽区间的中点选块。两组都只读取 21 个训练场景的 XYZ，固定遍历顺序。S0 的三个末轮模型额外核对 N1 逆序。

校准时仅 BN 处于 train，动量临时设为 None，重置后进行 252 次无梯度前向，随后复原动量和 eval 模式。累计更新的方差按批次汇总。校准参数及其他状态逐字节核对，验证期间检查 BN 哈希。

```bash
PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_2/run_experiment.py
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v7_2/compare_results.py <运行目录>
```

权重位于运行目录的 `weights/`，原始点索引位于 `data/processed/bn_calibration_v7_2/`。按采样组和检查点类型分别汇总三个配对种子。
