# 变更记录

## 2026-12-14 · V10.0 与 V10.1

- [组合消融](experiments/randla_final_v10_0/final_ablation/20261213_200419_569836/summary.md) 新增 6 次训练、复用 9 次，A1 的末轮和后期均值最高，A4 缺乏稳定联合收益。保留 A1 为正式方法候选。
- [只读公平性审计](experiments/randla_final_v10_1/geometry_network_comparison/20261213_205629_049267/summary.md) 精确复现 150 份范围矩阵。报告拒绝点恢复与已正确点损伤，区分几何方法需要的粗语义与网络输入。仅开发集。
- 共享归档提交，标签为 `randla-v10.0-final-ablation` 和 `randla-v10.1-geometry-network-comparison`。模型、预测和缓存均留在本地。

## 2026-12-13 · randla-v9.3-long-geometry

- 归档 [V9.3 代码](code/randla_geo_v9_3/README.md)、[长程复核](experiments/randla_geo_v9_3/long_geometry_ablation/20261213_185327_694189/summary.md)、几何缓存审计、首层响应及逐步复现记录。60 份新增检查点与几何缓存仅保存在本地。
- F2 在预设轮各自择优时三种子均有提升，末轮前景 mIoU 从 39.2681% 降至 38.8093%，后三次均值从 44.1637% 降至 37.6874%。保留 M0 作为基础对照，M1 作为候选。

## 2026-12-13 · randla-v9.2-confidence-loss

- 归档 [V9.2 代码](code/randla_weak_v9_2/README.md)、[三种子结果](experiments/randla_weak_v9_2/confidence_loss_ablation/20261213_153926_081583/summary.md)、置信度审计、损失验收和来源分层回放。新增 120 份检查点保留在本地。
- C1、C2 在预设轮中各自择优时均有 3/3 配对优势，固定第 20 轮与后三次均值均低于 C0。继续采用等权 CE，保留 C1 为候选，完整记录 C2 种子 44 的异常。

## 2026-12-13 · randla-v9.1-class-balanced-loss

- 归档 [V9.1 代码](code/randla_weak_v9_1/README.md)、[运行记录](experiments/randla_weak_v9_1/class_balanced_loss/20261213_144446_485554/summary.md)、损失验收、逐块审计和配对统计。60 份新增检查点与 60 份引用检查点保留在本地。
- G2 第 4 轮 W1 前景 mIoU 达 50.3598%，第 20 轮却从 W0 的 39.2681% 降至 29.9701%。不采用这一类别权重，后续对照沿用 V9.0 L0。

## 2026-12-13 · randla-v9.0-long-training

- [V9.0 结果](experiments/randla_weak_v9_0/long_training_sampling/20261212_231725_724483/summary.md) 包含 6 次 20 轮训练、48 次 G2、30 次 G0 和 120 份检查点的本地校验清单。保留首次计划生成中断记录。
- 第 20 轮 G2 前景 mIoU 为 L0 39.2681%、L1 23.8671%。动态采样提高覆盖率，三个种子精度均下降。保留 L0 固定采样。

## 2026-12-12 · randla-v8.1-semantic-context

- [V8.0-R](experiments/randla_geo_v8_0/geometry_epoch_reassessment/20261211_202830_644311/summary.md) 补齐 36 次 G2 评价。F2 第 4 轮领先 F0 3.4076 个百分点，第 5 轮落后 1.0912 个百分点。
- [V8.1](experiments/randla_relation_v8_1/context_interaction_ablation/20261211_203827_058402/summary.md) 归档 6 次新训练、两套推理结果和残差诊断。固定第 5 轮 R1、R2 均未超过 R0，暂不采用 GSCI。

## 2026-12-11 · randla-v8.0-geometry-input

- 核验 45 份逐轮权重、24 份几何缓存、45 次 G0 与 9 次 G2 评价。
- 多尺度在 G2 的 Line IoU 优于单尺度，但相对 XYZ 的末轮整体收益不稳定。[实验报告](experiments/randla_geo_v8_0/geometry_feature_ablation/20261211_185654_436716/summary.md)

## 2026-12-11 · randla-v7.5-neighborhood-consistency

- 复现三个 E5 RAW 模型的 15 份历史混淆矩阵。G2 使用 3,860 块覆盖整景，Line IoU 提升 61.4678 个百分点。
- G2 同时降低杆塔召回率。保留 G0 作为历史评估协议和 G2 作为冻结推理消融。[实验总结](experiments/randla_v7_5/neighborhood_consistency/20261210_214837_973136/summary.md)

## 2026-12-10 · randla-v7.4-stable-bn-label-ablation

- 归档采用固定 BN momentum 0.01 的三种伪标签配对研究，核对 45 次 RAW、45 次 N2 及 108 份本地权重。
- TASP-4A 的 RAW、N2 末轮前景 mIoU 分别比 V5.1 提高 3.9227 和 8.9757 个百分点，各胜出 3/3。继续采用 4A 作为开发主标签。[实验总结](experiments/randla_v7_4/stable_bn_label_ablation/20261210_203513_745154/summary.md)

## 2026-12-10 · randla-v7.3-bn-momentum

- 归档九次训练、15 次 N2 校准及 63 份本地训练检查点。三种 momentum 逐步参数与 Adam 轨迹一致。
- 0.01 将末轮前景 mIoU 从 4.5616% 提高到 11.5927%，背景误检减少 80.46%。以末轮稳定性为依据采用 0.01 作为开发设置。[实验诊断](experiments/randla_v7_3/bn_momentum_ablation/20261210_191335_991232/summary.md)

## 2026-12-10 · randla-v7.2-bn-calibration

- 18 个逻辑检查点精确复现，13 个唯一模型状态，29 次独立校准与 39 条逻辑参数审计。36 个 BN 层的原始 momentum 均为 0.99。
- N1、N2 均改善九个末轮逻辑检查点的前景 mIoU。N2 降低九个最佳轮逻辑检查点的 Line IoU，校准效果依赖检查点。[结果和参数保护](experiments/randla_v7_2/bn_calibration/20261210_172805_368151/summary.md)

## 2026-12-10 · randla-v7.1-dynamic-sampling

- 归档 3 组历史固定采样和 6 组动态训练。45 次验证、18 份检查点和六组首轮复现通过核对。
- 五轮累计唯一点数从固定组 86.7 万增至动态组约 319–328 万。六组动态训练的最佳模型均来自第 1 轮固定采样。末轮导线退化持续出现，继续使用 TASP-4A 和 S0 固定采样。[实验记录](experiments/randla_v7_1/dynamic_sampling_ablation/20261209_211052_009400/summary.md)

## 2026-12-09 · randla-v7.0r-multiseed

- 归档 42、43、44 的九组配对训练。V5.1、4A、4B 的最佳前景 mIoU 均值为 15.9287%、17.0836%、16.5655%，样本标准差为 5.7452、2.7249、7.3271 个百分点。
- 4A 用作下一阶段开发基线。第 5 轮 Line IoU 九组均低于第 4 轮，八组超过 80% 真实 Line 被判作 Tower。[实验记录](experiments/randla_v7/label_version_multiseed/20261209_201336_868209/summary.md)

## 2026-12-09 · randla-v7.0-label-ablation

- 归档种子 42 的 V5.1、4A、4B 配对训练。三组共享固定采样和同一初始化，各运行五轮、1,260 次更新。20 步重复性探针通过。
- 最佳前景 mIoU 分别为 10.1724%、14.4065%、23.2766%。4B 的提升集中在 1116 和 Line，三组第 5 轮 Line IoU 均低于 0.45%。[训练记录与历史口径核对](experiments/randla_v7/label_version_ablation/20261209_191618_333746/summary.md)

## 2026-12-09 · tasp-v4-training-labels

- 按冻结划分 v1.0 生成 4A、4B。每版覆盖 21 景、47,908,813 点，两版分别新增 16,929 和 22,929 点。42 份 NPZ 逐点验收通过。两版 Tower 完全一致，4A 新增 Line 是 4B 的子集。
- J3-50 和 J3-75 的验证掩码及混淆矩阵精确复现。场景 2408 的 69,581 个无效语义点继续为 Ignore，权重 0、来源 255。[运行与审计](experiments/tasp_v4/label_generation/20261209_182616_714975/summary.md)

## 2026-12-09 · tasp-v3b-bidirectional-support

- 归档四个精确复现的基线及全部消融。J3-75 的前景 mIoU 为 78.5204%，B4 为 78.4982%。B4 未修复既有塔线错误，损伤 9 个正确 Tower。
- 78 个潜在关系中 11 个几何相容，候选有效覆盖为 23 / 12,571。正式物理核查保持待审，截图初筛单独归档。后续训练标签采用冻结的简单联合规则。[TASP-3B 归档](experiments/tasp_v3b/bidirectional_support/README.md)

## 2026-12-09 · tasp-v3a-joint-propagation

- 归档 J0–J6、两次逐字节一致的三景预测及完整同分组敏感性分析。ALL_VAL 的 J3-75 前景 mIoU 为 78.5204%，J3-50 的新增有效准确率为 89.5525%。
- 记录 L0 独占区 1,613 个真塔误报及 13 个待审核查区域。正式训练标签和物理实例连接仍待验证。[TASP-3A 归档](experiments/tasp_v3a/joint_propagation/README.md)

## 2026-12-09 · tasp-v2c-line-propagation

- 归档独立 Line seed、局部结构与既有片段的固定对照。L0 在 TOPOLOGY_DEV 新增 5,905 个真 Line，新增精确率 70.87%，Line IoU 88.20%。
- 保存 977 个原索引塔线冲突的统计和 10 个待审物理连接清单。开发集高精确率工作点仅作诊断。联合传播留待后续。[TASP-2C 归档](experiments/tasp_v2c/line_propagation/README.md)

## 2026-12-09 · tasp-v2b-fragment-reconstruction

- 归档 F0–F4、五个评价范围和首轮失败记录。TOPOLOGY_DEV 的 200700 中，F4 接受 413 对连接，片段由 1,928 降至 1,515，合格真 Line 及点级精确率与 F1 一致。
- 保存自证、留一和独立参考审计。F4 的真 Line 覆盖为 849、844、226 点，整体塔线 AUC 为 0.6541、0.6261、0.5489。[实验归档](experiments/tasp_v2b/line_fragment_reconstruction/README.md)

## 2026-12-08 · tasp-v2a-line-discovery

- 归档完整场景三尺度 PCA、导线候选方向图和证据覆盖诊断。旧、新证据并集覆盖固定空间的 52.10% 真实 Line，同时也覆盖 31.82% 的真实 Tower。
- 核查发现候选及图消融原表的漏识别恢复率误用了全部真 Line。独立更正两张表各 16 行，保留原表、点级文件及代码哈希。1116 A1 loose_union 的恢复率为 9,004 / 9,595（93.84%）。[归档与指标更正](experiments/tasp_v2a/line_seed_discovery/README.md)

## 2026-12-08 · tasp-v1c-competition

- 归档全部预设竞争档和 D／DH／零竞争逐点复现。7,846 个候选中仅 309 个具备双类证据，1,595 个真实导线候选中仅 70 个具备有效导线证据。
- 距离族在同召回对照中未稳定减少误报。2 倍距离、λ=1 使 11 个 Line 误报消失，同时拒绝 56 个真 Tower。该机制暂不合入现行算法。[TASP-1C 归档](experiments/tasp_v1c/tower_line_competition/README.md)

## 2026-12-08 · tasp-v1-tower-propagation

- 归档冻结验证集上的单轮杆塔关联传播与 1116 试跑。V5 Tower IoU 为 62.0441%，D、DH、DHS 在 2 倍距离档分别为 68.7405%、66.2290%、65.1734%。
- D 的 283 个新增误报中有 275 个真实导线点。匹配新增 TP 为 978 时，三组误报分别为 88、75、123。保留向下传播及分量误检记录，截面约束的收益尚未证实。[TASP-1 归档](experiments/tasp_v1/tower_propagation/README.md)

## 2026-12-08 · tasp-v0-diagnosis

- 归档两次 TASP-0 诊断，精确复现三个验证场景的 V5 基线。6,512 个漏杆塔点中 6,510 个具备同类种子证据，10,578 个漏导线点中 3,778 个具备同类种子证据。
- 报告 0923 错误塔种子、1116 种子碎片化及 TL 物理连接证据的局限。两次逐点关系数组一致，训练伪标签与网络保持原版本。[TASP-0 实验归档](experiments/tasp_v0/diagnosis/README.md)

## 2026-12-08 · randla-v6.1c-equal-step

- 归档 E2 Batch Size 4 的 20 轮等更新对照，完成 1,260 次更新。全 20 轮和五个匹配点最佳 Foreground mIoU 分别为 18.8497% 和 10.5958%。
- 保留三次复现 FAIL、两个提前停止的批次、GPU 数值探针和源码校验补丁。当前 Batch Size 对照阶段结束。正式训练需增加确定性检查和多种子统计，研究主线转向 V7 TASP。[阶段归档](experiments/randla_v6_1/equal_step_ablation/README.md)

## 2026-12-07 · V6.1-B Batch Size 4

- 新增独立的批大小对照入口，支持 Batch Size 1 和 4。逐块构建近邻及插值索引，逐块归约交叉熵，沿用 V6 完整场景验证。
- 完成 E2 Batch Size=4 五轮诊断，315 次更新。最佳 Epoch 5，Foreground mIoU 12.9791%。[实验对照](experiments/randla_v6_1/batch_size_ablation/20261207_165545_862279/summary.md)

## 2026-12-07 · randla-v6.1a-diagnosis

- 归档 Epoch 3 误识别来源诊断。总体及三个验证场景的混淆矩阵逐项复现，Foreground mIoU 为 21.8303%。
- 背景误检占全部分类错误的 83.89%。记录原始语义来源和高置信度误检分布。Batch Size、动态采样和困难负样本对照仍待开展。[诊断记录](experiments/randla_v6_1/diagnosis_v6_1a/20261207_162416_581552/README.md)

## 2026-12-05 · randla-v6-short-train

- 归档首个 E2 三分类短周期诊断。固定 252 个训练块，完成 5 轮、1,260 次更新。最佳为第 3 轮，验证 Foreground mIoU 为 21.83%，三分类 mIoU 为 47.12%。
- 保存逐轮验证、训练曲线与对 V5 几何伪标签基线的比较。最佳检查点重新评估与归档指标一致。正式论文训练及测试评估仍待开展。[短训记录](experiments/randla_v6/short_train/E2_20261205_205617_903306/README.md)

## 2026-12-05 · randla-v6-sampling

- 归档 V5.1 伪标签上的全训练集目标感知采样。21 个场景通过数据审计，共 252 个块和 1,032,192 个采样点次。
- 141 个块包含 Tower 或 Line 伪标签。E1、E2、E3 的无有效监督块均为 0。[采样验收](experiments/randla_v6/sampling_pilot/20261205_204923_312901/README.md)

## 2026-12-05 · pseudo-v5.1

- 修复训练场景 2408 的 69,581 个原始负数语义编码点，设为 Ignore、权重 0、来源 255。逐点核对确认其余标签、权重和来源与 V5 完全一致。
- V6 加载器和采样数据验收已切换到 V5.1。修复后剩余无效标签冲突为 0。[V5.1 修复记录](experiments/pseudo_label_v5_1/20261205_204102_433576/README.md)

## 2026-12-05 · randla-v6-smoke

- 归档 RandLA-Net 三分类数据加载、多层近邻索引和弱监督损失的单批次验收。E1、E2、E3 损失检查通过，E3 通过 Ignore 梯度屏蔽并执行一次 Adam 更新，118 个参数张量发生变化。
- 记录第三方 PyTorch 上游固定提交及复跑结果。此次验收只覆盖训练链路，分割精度仍待评估。[V6 单批次验收](experiments/randla_v6/smoke_check/20261205_202904_213790/README.md)

## 2026-12-05 · pseudo-v5.0

- 归档 V5 统一伪标签生成、按来源赋权、验证集完整场景指标与 21 个训练场景统计。训练伪标签 NPZ 保留在本地。
- 验证集 Tower F1 为 76.58%，Line F1 为 89.38%。记录类别不平衡、伪标签来源分布与 E1–E3 训练对照方案。[V5 实验总结](experiments/pseudo_label_v5/README.md)

## 2026-12-05 · pseudo-v4.1

- 归档 V4-A 跨原始类别导线连通分量消融，比较 0.5、1.0、2.0 m 三种连接距离。
- 0.5 m 将跨类别 Precision 提高至 19.39%，剔除 748 个误报并损失 47 个正确预测。总体 F1 为 88.89%，低于 CoreOnly 的 89.38%。[V4-A 实验总结](experiments/connectivity_v4a/20261205_200019_962931/README.md)

## 2026-12-05 · pseudo-v3.0

- 归档 V3-A 的三种邻域、三种尺度消融，以及 V3-B 的语义自适应策略和 0923 点级诊断。两项均使用冻结验证集候选点。
- Candidate K64 将场景平均 Recall 由 58.09% 提高到 69.01%，总体 F1 由 88.89% 降至 88.37%。SemanticAware 整体 F1 为 88.33%，下一阶段计划比较空间约束对误报和真实导线保留率的影响。[V3-A](experiments/neighborhood_ablation_v3/20261205_194615_469157/README.md) · [V3-B](experiments/neighborhood_v3b/20261205_195002_743384/README.md)

## 2026-12-05 · pseudo-v2.0

- 归档 V1-K64 错误来源诊断、V2-A 语义先验与 V2-B 杆塔补充消融。三个验证场景合并后 V2-B 的 Tower Precision / Recall / F1 为 80.30% / 73.19% / 76.58%。
- 固定运行配置与逐场景指标见 [实验总结](experiments/pseudo_label_v2/20261205_193447_107705/README.md)。

## 2026-12-05 · 首次纳入 Git

- 将现存 V0 冻结划分、类别映射、修订审计与 V1 几何分析及伪标签结果归入同一个初始快照。早期实验运行时没有项目提交号。
- 记录 V1 从 H5 到验证指标、统计和图像的独立复跑。保留早期 RandLA-Net 二分类工程实验及上游版本信息。
- 固定依赖入口、数据校验清单及后续实验记录流程。
