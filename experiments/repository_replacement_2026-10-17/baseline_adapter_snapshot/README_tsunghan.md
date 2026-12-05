# 当前 RandLA-Net 基线：tsunghan-wu 实现

更新：2026-10-17。新仓库已替换，核心 GPU 前向通过；尚未训练。当前是第三方 PyTorch 实现，不宣称严格复现论文指标。

## 位置与版本

- 活跃工程：Ubuntu-24.04 `/home/wwt/projects/power-corridor`。
- 上游：`https://github.com/tsunghan-wu/RandLA-Net-pytorch.git`。
- 固定 commit：`75adeacdb796db07e69ba990c36409c5d3ee886b`，当前分支 main；不自行 pull 到其他版本。
- checkout：`/home/wwt/projects/power-corridor/code/randla_net_baseline/upstream`。
- 环境沿用 `/home/wwt/.venvs/whu-randla`，Python 3.11.17、PyTorch 2.10.0+cu126。
- 版本与原始文件哈希见 [upstream_version_tsunghan.json](upstream_version_tsunghan.json)。上游网络没有修改。

旧 `README.md`、`smoke_test.py`、`upstream_version.json` 和三份依赖文件按用户要求保留原样，属于 IDSIA 旧实现记录。**不要运行旧 smoke_test.py，也不要按旧 README 克隆回 IDSIA。当前入口是本说明和 smoke_test_tsunghan.py。**

## 进入环境与前向复查

PowerShell：

```powershell
wsl -d Ubuntu-24.04 --cd /home/wwt/projects/power-corridor
```

Ubuntu：

```bash
source ~/.venvs/whu-randla/bin/activate
cd ~/projects/power-corridor/code/randla_net_baseline
python -B smoke_test_tsunghan.py --output ../../experiments/tsunghan_manual_check_01/smoke_0814.json
python -B smoke_test_tsunghan.py \
  --h5 ../../data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5/2408.h5 \
  --output ../../experiments/tsunghan_manual_check_01/smoke_2408.json
```

输出文件已存在时脚本拒绝覆盖，请为下次复查选择新的实验 ID。脚本检查固定 commit 和干净的工作区；只读抽取 4096 点，居中并随机打乱，以 SciPy cKDTree 在 CPU 上构建 K=16 邻域。该采样只用于验收，不是正式训练采样。

当前按上游 SemanticKITTI 的四层配置 `[16,64,128,256]`、采样率 `[4,4,4,4]` 实例化，只将类别数配置为 WHU 的 12。输入为 XYZ `(B,3,N)`，输出为字典中的 `logits (B,12,N)`；不替换任何网络层。WHU 标签映射 0–11，Electric `200700 -> 9`，int64 最小值仅在内存中映射为 -100；使用标准 CrossEntropyLoss(ignore_index=-100)，保留类别 0。

两个样本 GPU 前向均通过，输出 `(1,12,4096)`，峰值 allocated 26.91 MiB；2408 样本 ignore 139 点。随机权重、无反向传播或优化器更新，不提供精度结果，也不表示训练显存。

## 运行边界

- 核心模型只需已有 PyTorch；本次没有安装依赖或编译算子，现有 56 个包版本未变。原 `requirements.lock.txt` 仍可描述现有核心验收环境，不表示原仓库全部数据/GUI 工具已兼容。
- 原数据入口只支持 SemanticKITTI 的序列、pickle KDTree 与 NPY 标签，包含写死路径，不能直接用于 WHU 或 PowerLineSeg。
- 原始数据入口需要 pandas、C++/Cython 邻域/体素扩展；当前未安装 pandas/Cython、未编译扩展，也没有 gcc/g++。这两种扩展是 CPU C++，不是 CUDA 扩展。
- 不直接运行上游 train_SemanticKITTI.py。已确认类权重二维形状、sklearn 指标调用、best checkpoint 变量拼写等问题；loss 的忽略 0 和标签减一规则也不适用于当前 WHU 映射。
- 只使用已验证的四层配置；上游附带的五层 S3DIS/Semantic3D 配置会触发解码通道不匹配。BatchNorm momentum=0.99 与原 TensorFlow 的同值含义不同，本次保持上游不变，正式实验需明确披露。
- 仓库附带的 SemanticKITTI 预训练权重没有加载；未知 PowerLineSeg 格式/标签不提前假定。

## 证据与下一步

验收证据：`../../experiments/repository_replacement_2026-10-17/`，Windows 同名归档保存相同记录与本次新增适配文件快照。

完整报告：Windows 工程 `docs/reports/randla_replacement_2026-10-17/README.md`。旧基线完整备份在 `archive/baselines/idsia_322e0f8_20261017T054425Z/`，含 tar.gz 和逐文件清单，已验证 54 个文件内容。

下一阶段在上游之外实现数据加载、可追踪划分、损失、指标和训练入口。先做单批次反向/保存重载检查，再决定完整实验。当前数据目录、旧实验记录、本科项目和环境全部保留。
