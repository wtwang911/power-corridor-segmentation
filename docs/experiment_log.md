# 实验日志

| 实验 | 目的与证据 | 结果 |
|---|---|---|
| [geometry_analysis_v1](../experiments/geometry_analysis_v1/README.md) | 比较验证集三类的局部几何分布 | 三尺度六特征的统计表及六张图已复核 |
| [pseudo_label_pilot_v1](../experiments/pseudo_label_pilot_v1/README.md) | 比较单尺度与至少两票一致 | 全候选点覆盖率 45.99%，Tower 召回率 29.84% |

两项使用 splits_v1，原始运行时的项目 Git 哈希、命令行历史均未记录。本次复跑使用 Python 3.11.17 和根目录 requirements.txt；几何与投票流程无随机采样。由标签 `v1.0.0` 定位复核代码，运行步骤见版本说明。

后续在 experiments/<新编号>/README.md 记录实验目的、算法版本、运行前 `git rev-parse HEAD`、数据划分与校验清单、依赖版本、设备、种子、配置、完整命令、评估范围及指标定义、结果路径、结论与局限；将摘要追加到本表，同时更新 CHANGELOG。

## 2026-12-05 · pseudo-v2.0

运行 `20261205_193447_107705` 使用 splits_v1（数据版本 v1.0）的三个验证场景。归档代码由 `pseudo-v2.0` 定位。运行命令为 `/home/wwt/.venvs/whu-randla/bin/python scripts/pseudo_label/pilot_rules_v2.py`。K=64，Tower 来源限于 200700；补充仅作用于 Ignore，要求高差 ≥1.5 m 且竖直程度 ≥0.4 或散乱度 ≥0.12。V2-B 在候选点上的 Tower F1 为 76.58%，Precision 为 80.30%，未达到 85% 目标。逐场景表现、跨类别导线局限及复核说明见[实验总结](../experiments/pseudo_label_v2/20261205_193447_107705/README.md)。

## 2026-12-05 · pseudo-v3.0

- **V3-A** 在冻结验证集对照 Full、Candidate、SameSemantic 的 K=16/32/64。Candidate K64 在 0923 找回 251 个真实导线点，Full K64 为 17 个。总体 Precision / Recall / F1 为 95.15% / 82.50% / 88.37%。[运行 `20261205_194615_469157`](../experiments/neighborhood_ablation_v3/20261205_194615_469157/README.md)
- **V3-B** 对 200700 使用 Full K64，对 200601、200900 使用 Candidate K64。SemanticAware 总体 Precision / Recall / F1 为 95.19% / 82.39% / 88.33%，较 Candidate 少 25 个误报和 67 个命中。[运行 `20261205_195002_743384`](../experiments/neighborhood_v3b/20261205_195002_743384/README.md)

两项使用 `splits_v1`（数据版本 `v1.0`），归档代码由 `pseudo-v3.0` 定位。运行命令、实际配置、指标口径和复跑验证见对应总结。下一阶段计划对比连通分量、方向一致性和杆线空间关联。

## 2026-12-05 · pseudo-v4.1

V4-A 使用 `splits_v1`（数据版本 `v1.0`）的三个验证场景，在固定原始 200700 导线预测的前提下，对 200601 和 200900 的提议点比较 0.5、1.0、2.0 m 连通分量筛选。分量保留阈值为至少 8 点且水平跨度至少 2 m。0.5 m 的总体 Precision / Recall / F1 / Macro Recall 为 96.61% / 82.31% / 88.89% / 66.76%，跨类别 Precision 为 19.39%。CoreOnly 总体 F1 为 89.38%。完整 V2 杆塔模块集成和 RandLA-Net 训练仍待开展。

归档代码由 `pseudo-v4.1` 定位。执行 `/home/wwt/.venvs/whu-randla/bin/python -B scripts/pseudo_label/connectivity_v4a.py`。基线重现和全部三份 CSV 的独立复核均通过。参数、逐场景指标与限制见总结。[运行 `20261205_200019_962931`](../experiments/connectivity_v4a/20261205_200019_962931/README.md)

### 0.5 m 连通分量诊断

分量表共 347 行，覆盖三个验证场景和三种连接距离。0.5 m 时共有 147 个分量，筛选保留 19 个。其中 2 个完全由真实导线点组成，另外 17 个完全由误报点组成。筛选共去除 748 个误报，同时损失 47 个正确预测点。[分量统计 CSV](../experiments/connectivity_v4a/20261205_200019_962931/component_statistics.csv)

| 0923 分量 ID | 组成 | 点数 | 水平跨度 | 筛选结果 |
|---|---|---:|---:|---|
| 65 | 真实导线 | 167 | 7.825 m | 保留 |
| 70 | 真实导线 | 37 | 3.354 m | 保留 |
| 76 | 真实导线 | 47 | 1.201 m | 剔除 |
| 93 | 全部误报 | 198 | 11.269 m | 保留 |

筛选前，3 个真实导线分量的点数和水平跨度中位数分别为 47 和 3.354 m，144 个误报分量的相应中位数为 3 和 0.295 m。0923 的分量 76 满足 8 点门槛，因水平跨度不足 2 m 被整个剔除。误报分量 93 的点数和跨度均超过所有真实导线分量。两类分量在较大尺度上有重叠，继续提高门槛可能先损失真实导线。真实导线分量仅 3 个，现有样本不足以确定通用阈值。CSV 未记录分量主方向和离地高度，方向一致性仍待验证。

跨类别导线的点级 Precision 经筛选后仅为 19.39%，当前恢复点的可靠性不足以作为高置信度训练标签。后续讨论建议保留 V4-A 作消融对照，暂缓 V4-B 方向一致性和 V4-C 杆线空间关联，优先验证 V5 伪标签置信度建模。

## 2026-12-05 · pseudo-v5.0

V5 使用 `splits_v1`（数据版本 `v1.0`）和 Full K64 特征，以原始 200700 内的 CoreOnly 导线种子、V2-A 杆塔种子和 V2-B 杆塔补充生成完整场景伪标签。两类种子和背景的初始监督权重为 1.0，杆塔补充为 0.5，Ignore 为 0。原始运行时的 HEAD 是 `0468a8dae652e27953534092bccb6fff97de0bc3`，归档代码由 `pseudo-v5.0` 定位。运行命令为 `/home/wwt/.venvs/whu-randla/bin/python -B scripts/pseudo_label/generate_pseudo_v5.py --split val` 或 `--split train`。

验证运行 `20261205_201524_815250` 的完整场景 Background、Tower、Line F1 分别为 99.44%、76.58%、89.38%。训练运行 `20261205_201658_560350` 的 21 个场景均通过验收。训练数据有明显类别不平衡，7 个场景缺少 Line 伪标签，3 个场景贡献 95.31% 的 Line 伪标签。Tower Expansion 占 Tower 的 65.14%。后续 E1–E3 将分别验证新增杆塔标签和置信度加权的训练效果。[配置、运行记录与对照计划](../experiments/pseudo_label_v5/README.md)

## 2026-12-05 · randla-v6-smoke

在 `splits_v1`（数据版本 `v1.0`）训练场景 1318 上，使用 V5 训练批次 `20261205_201658_560350` 和固定种子 42，抽取 4,096 点诊断块。第三方 PyTorch 上游为 `tsunghan-wu/RandLA-Net-pytorch` 的 `75adeacdb796db07e69ba990c36409c5d3ee886b`。四层三分类网络参数量 1,236,539，CUDA 峰值已分配显存 130.01 MiB、峰值保留显存 144.00 MiB。

E1、E2、E3 在一次前向上的 Loss 分别为 1.836142、1.684577、1.726298。E3 的 Ignore 点直接分类梯度为零，一次 Adam 更新改变 118 个参数张量。执行 `/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v6/smoke_check.py`，独立复跑与原始记录一致。本阶段只验收单批次训练链路，模型分割精度仍待评估。[运行 `20261205_202904_213790`](../experiments/randla_v6/smoke_check/20261205_202904_213790/README.md)

## 2026-12-05 · pseudo-v5.1

原始标签审计覆盖 `splits_v1`（数据版本 `v1.0`）的 21 个训练场景和 3 个验证场景。仅 2408 存在负数编码，共 69,581 个 `-9223372036854775808`。V5.1 仅将这些点改为 Ignore、权重 0、来源 255，剩余冲突为 0。修复后 47,908,813 点中，Background / Tower / Line / Ignore 分别为 47,172,844 / 54,670 / 56,368 / 624,931。

使用 `audit_invalid_labels.py` 和 `repair_pseudo_v5_1.py` 从同一 V5 父批次复跑，两个 CSV 与 21 个本地 V5.1 NPZ 均逐字节匹配。正式训练读取 V5.1；V5 继续作为可追溯父版本。此前中断的采样批次只保留局部产物。[审计批次](../experiments/invalid_label_audit/20261205_203553_331006/audit.csv) · [修复批次](../experiments/pseudo_label_v5_1/20261205_204102_433576/README.md)

## 2026-12-05 · randla-v6-sampling

运行 `20261205_204923_312901` 使用 `splits_v1`（数据版本 `v1.0`）和 `pseudo-v5.1` 修复后的训练伪标签。21 个训练场景通过数据审计，采样 252 个 4,096 点局部块，累计 1,032,192 个采样点次。实际中心类型为 Uniform 84、Tower 84、Line 53、UniformFallback 31。点次中 Background / Tower / Line / Ignore 占比为 89.68% / 3.96% / 2.06% / 4.30%。

全批含目标块 141/252（55.95%），普通随机中心子组为 4/84（4.76%）。E1、E2、E3 的无有效监督块均为 0。采用 `/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v6/sampling.py` 复跑，三份 CSV 和 21 个索引文件逐字节一致。点次包含块间重复点，正式训练与精度评估仍待开展。[采样设置与复跑记录](../experiments/randla_v6/sampling_pilot/20261205_204923_312901/README.md)

## 2026-12-05 · randla-v6-short-train

首个 E2 短周期诊断 `E2_20261205_205617_903306` 使用 `splits_v1`、V5.1 伪标签和采样批次 `20261205_204923_312901` 的固定 252 块。Batch Size=1、中心化 XYZ 输入、Adam 0.001。命令为 `/home/wwt/.venvs/whu-randla/bin/python -B code/randla_weak_v6/train.py --mode E2 --epochs 5`。

5 轮共完成 1,260 次更新，训练 Loss 由 0.527536 降至 0.247140。Epoch 3 的验证 Foreground mIoU 最高，为 21.83%，Tower / Line IoU 分别为 17.96% / 25.70%，三分类 mIoU 为 47.12%。验证波动明显，前景精确率较低，尚未超过 V5 几何伪标签基线。当前无法确定波动主因。最佳检查点的完整验证复核与记录一致，正式论文实验及最终测试仍待开展。[训练记录与曲线](../experiments/randla_v6/short_train/E2_20261205_205617_903306/README.md)

## 2026-12-07 · randla-v6.1a-diagnosis

运行 `20261207_162416_581552` 加载 E2 短训的 Epoch 3，仅推理冻结验证场景 0923、1116、2428。总体和逐场景混淆矩阵的差值均为 0，Foreground mIoU 为 21.8303%。背景误判为 Tower 和 Line 分别为 40,918 和 99,291 点，合计占全部分类错误的 83.89%。原始 200700、200601、200900 之外占背景误检的 95.76%。合计误检最多的三个编码为 200800、200101、200500。

正确与错误预测的平均最大 Softmax 概率分别为 95.56% 和 77.91%，错误预测 Q75 为 98.23%。错误分数存在明显高值尾部，单用置信度阈值不足以判断预测可靠性。后续拟分别对照 Batch Size 扩容、动态采样及困难负样本采样，目前尚无这些因素的对照结果。[运行命令、统计口径与产物](../experiments/randla_v6_1/diagnosis_v6_1a/20261207_162416_581552/README.md)

## 2026-12-07 · V6.1-B Batch Size 4

运行 20261207_165545_862279 使用 V5.1 伪标签和固定 252 个训练块。Batch Size=4，E2 等权监督，先按块归一化交叉熵，再对四块取平均。语法、模拟等价性和独立四块 GPU 单步验收通过。正式模型从种子 42 随机初始化，初始状态哈希和各轮块顺序见配置与采样顺序记录。验证复用 V6 的三个完整场景和 Batch Size=1。

5 轮共更新 315 次、累计 5,160,960 个训练点次。训练 Loss 从 0.751028 降至 0.198613，训练峰值已分配显存 516.73 MiB。最佳为 Epoch 5，Foreground mIoU 12.9791%，Tower / Line IoU 12.1359% / 13.8224%，背景误判 Tower / Line 分别为 52,005 / 275,312，共 327,317 点。V6 基线最佳 Foreground mIoU 为 21.8303%，背景误检共 140,209 点。两组点次相同，更新次数分别为 315 和 1,260。单种子短训结果不足以隔离 Batch Size、BatchNorm 与更新次数的影响。[训练记录与对照](../experiments/randla_v6_1/batch_size_ablation/20261207_165545_862279/summary.md)

## 2026-12-08 · randla-v6.1c-equal-step

V6.1-C 的完成批次为 `20261208_135741_472974`，执行 E2、Batch Size=4、20 轮、1,260 次更新、20,643,840 个训练点次。全程最佳为 Epoch 5（Foreground mIoU 18.8497%），五个匹配点最佳为 Epoch 8（10.5958%），BS1 基线最佳为 21.8303%。末轮 Foreground mIoU 9.7145%，Train Loss 0.069662。

`20261208_134353_166569` 和 `20261208_134852_053296` 在第 5 轮停止，完成批次为保留复现差值后继续的探索性运行。三次严格检查均为 FAIL，初始化哈希和前五轮采样顺序一致。相同正式训练超参数下，V6.1-B 参考与三次尝试的 Epoch 5 Foreground mIoU 分别为 12.9791%、18.8037%、11.9833%、18.8497%。数值探针显示结束状态不同，具体算子仍待核查。

Batch Size 研究阶段结束。正式训练前先做同种子确定性检查，正式对照报告多个种子的逐次指标、均值和标准差。下一阶段为 V7 TASP 拓扑关联增强伪标签，先开展 TASP-0 特征诊断。[阶段归档与诊断证据](../experiments/randla_v6_1/equal_step_ablation/README.md)

## 2026-12-08 · tasp-v0-diagnosis

使用 WHU-ALS 冻结划分 `v1.0` 的 0923、1116、2428，逐行复现 V5 完整场景、全部候选和 Electric 范围指标。先执行 `/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v0/run_diagnosis.py --stage pilot` 检查 1116，再以 `--stage finish --run-id` 完成其余两场景。保留初次 `20261208_150440_073521` 和最终 `20261208_150744_180927`。每次配置记录对应脚本哈希及输入哈希。两次逐点关联数组及缺失位置一致。

TT 三维距离覆盖 6,510 / 6,512 漏杆塔点，ROC-AUC 0.8955、AP 0.3182。截面距离 ROC-AUC 0.7737、AP 0.4821，有效正类仅 2,085 点。LL 同类种子覆盖 3,778 / 10,578 漏导线点，方向优势缺少跨场景证据。TL 有 552 个候选对，329 对两端分量多数点类别正确，实际物理连接未经验证。

0923 精标没有 Tower，V5 却生成 491 个 Tower seed。1116 的 Tower 与 Line 分量中，不超过 3 点的分别为 315 / 536 和 2,948 / 5,603。候选 B 共 123,228 点，事后精标均为 Background。TASP-0 仅生成诊断特征与可视化。[两次运行、统计口径与本地数据](../experiments/tasp_v0/diagnosis/README.md)

## 2026-12-08 · tasp-v1-tower-propagation

复用冻结划分 `v1.0`、V5 原脚本及 TASP-0 运行 `20261208_150744_180927` 的关系缓存。以 `/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1/run_experiment.py --stage pilot` 运行模拟验收和 1116 试跑，再以 `--stage finish --run-id` 完成三个场景。最终运行 `20261208_154338_552455`，初次 1116 试跑 `20261208_154253_620704`。所有传播决定先落盘再读精标。

V5 的 6,512 个漏杆塔点中，5,575 个进入本轮 7,846 个候选。其余分为受保护的 Line 841 点、Background 94 点和缺同类种子证据的 2 点。D 组 2 倍档新增 2,396 点，其中真塔 2,113、真导线 275、背景 8。Tower IoU 从 V5 的 62.0441% 到 D 的 68.7405%，DH 和 DHS 分别达到 66.2290% 和 65.1734%。

同新增 TP 978 时，D、DH、DHS 分别有 88、75、123 个误报。D 在种子下方恢复真塔 552 点，误报 234 点中有 233 个真导线；DH 恢复 315 点、误报 99 点。0923 在预设范围内无新增误报，已有错误种子仍在。结构关系在部分匹配点有益，截面规则尚无稳定收益。数据用于开发集探索，下一阶段检验导线竞争证据。[完整结果与运行索引](../experiments/tasp_v1/tower_propagation/README.md)

## 2026-12-08 · tasp-v1c-competition

运行 `20261208_160612_663409`，采用冻结划分 `v1.0` 的三个开发场景、TASP-0 种子和 TASP-1 固定 7,846 个候选。通过 `/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v1c/run_experiment.py` 完成四档距离和 λ=0、0.25、0.5、1.0 的完整对照。D、DH 及零权重逐点复现。

双类证据覆盖 309 点，1,595 个真实 Line 中仅 70 点具备有效导线关联。Tower 对 Line 的原分数 ROC-AUC 0.6789，λ=0.25 时为 0.6804；双证据子集从 0.6068 降至 0.5715。DC λ=1 拒绝 11 个真实 Line 和 56 个正确 Tower。匹配新增真阳性 2,057 时，D 和三个非零 DC 档分别误报 256、260、265、264 个 Line。

D 下方 233 个 Line 误报中 222 个缺少有效导线证据。固定最大档 DC λ=1 去掉 9 个下方 Line 误报，保留 552 个正确 Tower。现有竞争机制暂不合入现行算法，后续单独诊断导线种子发现和片段连接。[运行记录与全参数结果](../experiments/tasp_v1c/tower_line_competition/README.md)

## 2026-12-08 · tasp-v2a-line-discovery

运行 `20261208_162856_599268` 使用同一冻结验证划分。先以 `/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2a/run_diagnosis.py --stage pilot` 运行 1116，再以 `--stage finish --run-id` 完成三景。0923 A2 覆盖 189 个真实 Line，精确率 1.21%。G2、G3 各独立发现 83 点。1116 A1 宽松候选精确率 90.50%、场景召回率 98.93%。G3 宽分量由 52 降至 3，异类边由 350 降至 91，仍有许多小碎片。独立分量质量缺少稳定优势，物理对象连接无实例真值。

固定候选的真实导线旧新证据并集覆盖 831 / 1,595（52.10%），既有证据为 70 / 1,595（4.39%）。向下误识别 Line 有效证据由 11 增至 109 / 233。G3 独立分量关联 AUC 为 0.4885，且新证据覆盖大量真实塔点。本阶段未产出训练标签。

独立审计 `20261208_165319_751874` 按原始点索引纠正候选生成表和图消融表的恢复率。两张表各有 16 行改变，保留原始表及点级产物。新增种子表的恢复率、精确率的人工 Ignore 排除和证据覆盖分母通过复核。1116 A1 loose_union 的正确恢复率为 9,004 / 9,595，场景 Recall 98.93% 与该指标使用不同分母。[归档、重算命令及证据](../experiments/tasp_v2a/line_seed_discovery/README.md)

### TASP-2B 起的场景定位

实际点云观察显示 0923 无真实杆塔，只有少量路灯和碎片化导线，无法提供足够的塔线拓扑。1116 作为主要结构开发场景，2428 作为稀疏设施辅助开发场景。0923 已参与此前开发，按同一冻结规则保留为结构缺失和背景干扰鲁棒性场景。分别报告三景、`TOPOLOGY_DEV`（1116 与 2428）和 `ALL_VAL`（三景），沿用原始冻结划分与数据。
