# 电力廊道点云弱监督精细语义分割

基于 WHU-Urban3D ALS 粗粒度标签研究 Background、Tower、Line 三分类。当前归档涵盖 V0 冻结数据集、V1 多尺度几何伪标签、[V2 语义先验与杆塔补充实验](experiments/pseudo_label_v2/20261205_193447_107705/README.md)、[V3-A 邻域构建消融](experiments/neighborhood_ablation_v3/20261205_194615_469157/README.md) 和 [V3-B 语义自适应实验](experiments/neighborhood_v3b/20261205_195002_743384/README.md)。RandLA-Net 的历史二分类短跑单独存档。V6 三分类弱监督已完成单批次验收和基于 V5.1 伪标签的全训练集目标感知采样，已归档 E2 短训、误识别诊断和两种批大小对照。V6.1-C 为探索性结果，三次严格复现均为 FAIL。当前转向 V7 TASP 拓扑关联增强伪标签研究。

| 入口 | 用途 |
|---|---|
| [冻结数据](docs/dataset_description.md) | 划分、类别映射、精标审计与本地 H5 校验 |
| [实验日志](docs/experiment_log.md) | 几何、伪标签及弱监督实验记录 |
| [V6 目标感知采样](experiments/randla_v6/sampling_pilot/20261205_204923_312901/README.md) | V5.1 数据审计、采样分布及复跑 |
| [复现与 Git 操作](docs/version_history.md) | 独立目录复跑、提交、功能分支、标签与回退 |
| [V6.1-C 等更新对照](experiments/randla_v6_1/equal_step_ablation/README.md) | 三次运行、五个匹配点与数值复现诊断 |
| [TASP-0 拓扑特征诊断](experiments/tasp_v0/diagnosis/README.md) | V5 基线复现、TT／LL／TL 关系覆盖、种子碎片化 |
| [TASP-1 杆塔结构传播](experiments/tasp_v1/tower_propagation/README.md) | 同量与同召回匹配、塔线误赋与向下传播 |
| [TASP-1C 塔线竞争](experiments/tasp_v1c/tower_line_competition/README.md) | 开发集全参数对照、导线证据缺口及误报权衡 |
| [TASP-2A 导线发现](experiments/tasp_v2a/line_seed_discovery/README.md) | 方向图、独立片段、证据覆盖与漏识别恢复率更正 |
| [TASP-2B 导线片段重建](experiments/tasp_v2b/line_fragment_reconstruction/README.md) | 一轮连接、平行风险与独立参考审计 |
| [TASP-2C 可靠种子导线传播](experiments/tasp_v2c/line_propagation/README.md) | 五范围传播、同量同召回与原索引冲突复核 |
| [TASP-3A 塔线联合传播](experiments/tasp_v3a/joint_propagation/README.md) | 冲突策略、监督质量和同分组覆盖消融 |
| [TASP-3B 双向支撑](experiments/tasp_v3b/bidirectional_support/README.md) | 关系覆盖、负向消融及独立人工初筛 |
| [TASP-4A／4B 训练伪标签](experiments/tasp_v4/label_generation/20261209_182616_714975/summary.md) | 21 个训练场景、冻结规则、逐点验收及本地复现 |
| [V7.0 RandLA-Net 标签版本对照](experiments/randla_v7/label_version_ablation/20261209_191618_333746/summary.md) | V5.1、TASP-4A、TASP-4B 的固定采样初筛及复现检查 |
| [V7.0-R 三种子标签对照](experiments/randla_v7/label_version_multiseed/20261209_201336_868209/summary.md) | 42、43、44 配对结果、末轮 Line 退化与基线选择 |
| [V7.1 动态目标感知采样](experiments/randla_v7_1/dynamic_sampling_ablation/20261209_211052_009400/summary.md) | 三种子固定与动态对照、覆盖率及末轮诊断 |
| [V7.2 BN 统计校准](experiments/randla_v7_2/bn_calibration/20261210_172805_368151/summary.md) | 原始检查点复现、训练集校准与参数保护 |
| [V7.3 BN momentum 对照](experiments/randla_v7_3/bn_momentum_ablation/20261210_191335_991232/summary.md) | 三种子逐步参数轨迹、末轮稳定性及固定 N2 |
| [V7.4 稳定 BN 标签对照](experiments/randla_v7_4/stable_bn_label_ablation/20261210_203513_745154/summary.md) | 三种子固定 0.01、N2 诊断与 TASP-4A 基线 |
| [V7.5 训练与推理邻域一致性](experiments/randla_v7_5/neighborhood_consistency/20261210_214837_973136/summary.md) | 冻结场景 KNN、点序与整景逐点评价 |
| [V8.0 全场景几何输入](experiments/randla_geo_v8_0/geometry_feature_ablation/20261211_185654_436716/summary.md) | XYZ、K64 及多尺度 PCA 的同种子双协议对照 |
| [V8.0-R 逐轮补评](experiments/randla_geo_v8_0/geometry_epoch_reassessment/20261211_202830_644311/summary.md) | F2 前四轮 G2 平均收益为正，固定末轮收益不稳定，保留为长程复核候选 |
| [V8.1 语义上下文交互](experiments/randla_relation_v8_1/context_interaction_ablation/20261211_203827_058402/summary.md) | R1、R2 末轮 G2 均低于 XYZ，保留原网络、TASP-4A 和冻结 G2 作为主对照 |
| [V9.0 长程训练与动态采样](experiments/randla_weak_v9_0/long_training_sampling/20261212_231725_724483/interpretation.md) | TASP-4A、XYZ、BN 0.01。预设第 20 轮 G2 以固定采样领先，保留 L0 |
| [V9.1 平方根类别加权交叉熵](experiments/randla_weak_v9_1/class_balanced_loss/20261213_144446_485554/interpretation.md) | 第 4 轮三种子均改善，第 20 轮背景误检显著增加，保留 V9.0 L0 等权 CE |
| [V9.2 伪标签置信度加权对照](experiments/randla_weak_v9_2/confidence_loss_ablation/20261213_153926_081583/interpretation.md) | C1 提高 1116 的杆塔 IoU，C1、C2 未改善长程综合表现，继续用 C0 等权 CE |
| [V9.3 多尺度几何输入长程复核](experiments/randla_geo_v9_3/long_geometry_ablation/20261213_185327_694189/interpretation.md) | F2 改善早期表现和 2428 的识别，末轮塔线混淆增加。保留 XYZ 对照和 F2 候选 |
| [V10.0 组合消融](experiments/randla_final_v10_0/final_ablation/20261213_200419_569836/summary.md) | 当前正式方法候选 A1 使用 TASP-4A、XYZ、等权 CE。A0 为原始监督对照，A2–A4 为消融 |
| [V10.1 几何与网络公平性审计](experiments/randla_final_v10_1/geometry_network_comparison/20261213_205629_049267/comparison_review.md) | 几何法依赖粗语义，网络原始推理只用 XYZ 或其派生量。分开报告拒绝、候选子集和额外先验 |
| [算法路线](docs/research_plan.md) | V0–V7 阶段及评估边界 |

自 TASP-2B 起，1116 用于主要拓扑结构开发，2428 用于稀疏设施辅助开发。实际点云观察显示 0923 无真实杆塔，只有少量路灯和高度碎片化的导线，适合评价结构缺失及背景干扰。0923 曾参与方法开发，继续按冻结参数评估。报告同时列出三个场景、`TOPOLOGY_DEV`（1116+2428）和 `ALL_VAL`（三个原验证场景）。原冻结数据划分继续沿用。
| [变更记录](CHANGELOG.md) | 已纳入版本管理的成果 |

在 WSL 项目根目录激活 `source ~/.venvs/whu-randla/bin/activate`。新环境使用 CPython 3.11.17 并执行 `python -m pip install -r requirements.txt`。从本地数据备份恢复 H5 后按复现说明运行。V1 参数快照见 configs/geometry/v1.json 和 configs/pseudo_label/v1.json，历史脚本直接使用源码常量。新实验在独立目录输出，避免重跑覆盖旧结果。

## 2026-10-17 工程记录

以下保留基线替换当日的环境、数据路径和验收说明。现行划分以上方冻结清单为准。


## 当前基线（2026-10-17 仓库替换后）

上游现为 **tsunghan-wu/RandLA-Net-pytorch**，commit `75adeacdb796db07e69ba990c36409c5d3ee886b`。当前运行方式见 [新基线说明](code/randla_net_baseline/README_tsunghan.md)，使用 `smoke_test_tsunghan.py`。基线父目录内旧 README、smoke_test.py 和 upstream_version.json 原样保留为历史记录，不能用于新实现。新仓库核心前向已通过，尚未训练；替换证据见 `experiments/repository_replacement_2026-10-17/`。

当前唯一开发位置：`/home/wwt/projects/power-corridor`（WSL2 Ubuntu-24.04）。

## 进入工程

PowerShell：

```powershell
wsl -d Ubuntu-24.04 --cd /home/wwt/projects/power-corridor
```

Ubuntu：

```bash
source ~/.venvs/whu-randla/bin/activate
cd ~/projects/power-corridor/code/randla_net_baseline
```

环境与当前基线使用说明见 [新基线 README](code/randla_net_baseline/README_tsunghan.md)。

## 文件放置

| 内容 | 目录 |
|---|---|
| 唯一活跃代码与依赖锁定文件 | `code/randla_net_baseline/` |
| WHU 只读 H5 工作副本 | `data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5/` |
| PowerLineSeg 预留位置，尚未取得文件 | `data/raw/powerlineseg/` |
| 后续处理结果 | `data/processed/<数据集>/<处理版本>/` |
| 哈希清单与实际划分 | `data/manifests/` |
| 原 WHU 审计副本，候选划分尚未落实 | `data/reports/whu_als_audit/` |
| 运行中的配置、日志、指标、权重和预测 | `experiments/<实验ID>/` |

本工程不包含本科旧代码、旧环境、原始压缩包或论文文献副本。H5 工作副本权限为 0444，仍须以只读方式打开；处理结果不写回 raw。

Windows 资料与原始数据主副本仍在 `E:\codex\Projects\Research\论文`，WSL 可经 `/mnt/e/codex/Projects/Research/论文` 访问。Obsidian 仍在 `E:\学仓\学仓`。完整目录规则以 Windows 工程 `docs/plans/WSL2工作目录与路径说明_2026-10-17.md` 为准。

## 记录与归档

开发和运行以本工程为准；每次实验使用独立 ID，保留配置、代码版本、数据清单与 split。阶段完成后单向复制必要结果到 Windows `experiments/<实验ID>/`，不用双向同步；继续实验使用新 ID。

本次路径验收见 [记录](experiments/path_setup_2026-10-17/README.md)：86 个 H5 复制校验通过，0814/2408 新路径 GPU 前向通过，优化器更新次数为 0，未训练。旧环境验收记录保留在 Windows，没有迁入或改写。

Ubuntu 内文件仍占 E 盘物理空间，同盘归档不等于异盘备份。Ubuntu-20.04 的 InSAR/GMTSAR 不参与本工程。
