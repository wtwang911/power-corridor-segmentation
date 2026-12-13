# V9.0 长程训练与动态目标感知采样对照

主要指标预先固定为第 20 轮 G2 ALL_VAL 前景 mIoU。每次从种子 42、43 或 44 初始化，训练 20 轮，每轮 252 个 4,096 点块，单次 5,040 次 Adam 更新。XYZ、四层 RandLA-Net、K16、Batch Size 1、FP32、学习率 0.001、BN momentum 0.01、Ignore 255、TASP-4A 等权 E2。关闭调度、增强、类别和置信度加权，无 PCA 附加输入、GSCI 或 N2。该预算不能证明已收敛。

## 在项目根目录运行

```bash
export OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42
py=/home/wwt/.venvs/whu-randla/bin/python
d=code/randla_weak_v9_0
"$py" -Bu "$d/build_training_plan.py"
# 将下行替换成此次 PLAN_PASS 打印的全新目录名
id=运行编号
"$py" -Bu "$d/train_long.py" "$id"
"$py" -Bu "$d/evaluate_checkpoints.py" "$id"
"$py" -Bu "$d/compare_long.py" "$id"
"$py" -Bu "$d/compare_exposure.py" "$id"
"$py" -Bu "$d/verify_run.py" "$id"
```

仅在上一阶段通过后继续。使用实际工程的 WSL、历史标签档案和本地点级文件。计划与暴露审计共用 V7.1 的采样函数，建图和中心选择仅使用 splits_v1 的 21 个训练场景。L0 每轮重复 S0，L1 首轮使用 S0，第 2–20 轮使用以 V5.1 定义目标中心池的 S1。每场景 Uniform、Tower、Line 各四个请求，目标不足时沿用 UniformFallback。每个场景和用途的随机流独立，共享训练槽位置换。比较前五轮中心及点序与历史计划，按场景和原始索引累计唯一点。中心池用于抽样，两组监督均使用 TASP-4A。

训练入口复用 V7 初始化、输入构建和原始 E2，V7.3 的 BN 设定、固定块缓存及状态检查。初始化后再次重设四个随机流，与 V7.3 对齐。有限性检查合并为每步梯度范数和拼接后的参数检查。类别 CE 和正确率只读，反映对伪标签的拟合。每轮写入独立检查点和 Adam 状态。训练计时包含逐块输入构建及只读诊断，不含事先加载、固定块缓存、验证、权重写盘。显存为进程内 PyTorch 峰值分配量。

V7.4 P1、V8.1 R0 来源为 V7.3 M2。L0 前 5 轮和 L1 首轮逐步复核输入、监督和 Loss，逐轮复核完整模型与 Adam 状态。独立的评价进程调用 V8.1 的 FrozenBlocks 和 evaluate，沿用 V7.5 冻结分块、点序、中心、归属和 V7 评价口径。G2 评价第 1、2、3、4、5、10、15、20 轮，G0 仅评价第 1、5、10、15、20 轮。每点唯一归属，精标 Ignore 排除。按协议和种子共享推理输入，分别计算各模型的预测。验证期间检查参数及 BN 哈希，抽样比较 CUDA 图回放与普通前向。验证仅使用 0923、1116、2428。测试场景不参与。

## 产物

- `experiments/randla_weak_v9_0/long_training_sampling/<运行编号>/` 下的 `seed_<种子>/L0`、`L1` 各保存 20 份 `epoch_###.pt`、训练步日志、分类拟合记录、BN 摘要及预设轮次验证 JSON。
- `data/processed/sampling_v9_0/<运行编号>/` 下的 fixed 保存 21 份 S0 文件。各 seed 目录的 S1 各保存 21 份第 2–20 轮计划。
- `config.json` 的 protocol 复用历史环境元数据，实际命令及哈希见顶层字段、`training_config.json`、`baseline_reproduction.json` 及 `result.json`。不上传权重及索引。
- `seed_comparison.csv` 给出每个种子的 G2 同轮结果和累计训练开销。`mean_std_comparison.csv` 与 `paired_improvement.csv` 按 G2、G0 和场景独立汇总，比例按 0 到 1 存储。差值为 L1 减 L0，误检类指标降低为改善。late_mean 先在同个种子内平均第 10、15、20 轮。best_scheduled 在预设轮次中按 ALL_VAL 择轮后沿用到各场景。缺失指标不计入对应统计。
- 覆盖率以 47,908,813 个原始点或对应来源的全部标签为分母。累计集中度按实际监督点次计算，top3_share 为前三场景占比，HHI 为 21 个场景占比平方和。样本标准差采用 n−1 分母。

