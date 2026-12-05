# WHU-ALS RandLA-Net 独立实验环境

## 当前活跃工作目录（2026-10-17 起）

本目录 `/home/wwt/projects/power-corridor/code/randla_net_baseline` 是后续唯一开发入口；Windows 同名目录保留切换前快照。迁移校验和新路径前向结果在 `../../experiments/path_setup_2026-10-17/`。新路径对 0814/2408 的前向均通过，pip check 通过；未训练。WHU 原始数据主副本在 Windows，Linux 工作副本为只读；派生数据写 `../../data/processed/`。本次只更新 README，模型、验收脚本和依赖锁文件未改动。

环境位于 WSL2 **Ubuntu-24.04**，Python 虚拟环境为 `/home/wwt/.venvs/whu-randla`。已核实该发行版的 Windows 存储位置为 `E:\WSL\Ubuntu-24.04`，因此环境也实际存放在 E 盘。环境、活跃代码、H5 工作副本和运行结果都在 WSL 的 Linux 文件系统中；Windows E 盘工作区保留原始主副本、资料和归档。Ubuntu-20.04 继续用于原有 InSAR/GMTSAR。

## 进入环境

在 PowerShell 中执行：

```powershell
wsl -d Ubuntu-24.04 --cd /home/wwt/projects/power-corridor
```

进入 Ubuntu 后执行：

```bash
source ~/.venvs/whu-randla/bin/activate
cd /home/wwt/projects/power-corridor/code/randla_net_baseline
python --version
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

退出虚拟环境：`deactivate`。无需 Conda；这里使用独立安装的 uv 管理 Python 和虚拟环境，没有修改系统 Python 或 shell 启动配置。

## 已选择的代码与依赖

- PyTorch 实现：<https://github.com/idsia-robotics/RandLA-Net-pytorch>。
- 固定 Git commit：`322e0f8f9d2c1443ae180bb4c48f3b54446546e6`，2021-11-05。
- 原始 checkout 位于 `upstream/`，保持源文件不变；版本与文件校验值见 `upstream_version.json`。
- 论文作者的 TensorFlow 实现 <https://github.com/QingyongHu/RandLA-Net> 作为结构参考。当前采用的是第三方 PyTorch 复现，不能声称已严格复现论文指标。
- Python：3.11.17；环境管理器：uv 0.13.1。
- PyTorch：`2.10.0+cu126`，来自官方 CUDA 12.6 wheel index，适用于本机 RTX 3060 Laptop GPU；Triton 3.6.0 同样来自 PyTorch 官方索引，其 wheel SHA-256 已核对。没有安装系统 CUDA Toolkit 或 Linux NVIDIA 驱动。
- 核心依赖意图见 `requirements-core.in`，解析结果见 `requirements-core.lock.txt`，实际安装的全部依赖版本见 `requirements.lock.txt`。完整锁定文件用于重建相同的 WSL Linux x86_64 / Python 3.11 环境，其中 PyTorch 使用固定的官方 wheel URL。

### 上游接口检查结果

模型主体只依赖 PyTorch、NumPy。空间邻域由 SciPy cKDTree 构建，不需要编译 torch-points-kernels 等自定义 CUDA 算子。

上游模型的输入层固定接收 XYZ+RGB 六维特征，位置编码写死 16 个邻居。WHU H5 没有 RGB，因此验收脚本仅在实例化后将输入层从 `Linear(6, 8)` 替换为 `Linear(3, 8)`；这项 XYZ 输入适配明确记录在验收 JSON 中，其余网络层使用未改动的上游模型。后续正式实验应继续记录这一适配，不能把它称为未作适配的原始模型。

原仓库 `train.py` 针对自己的 pickle/RGB 数据管线，且包含旧版 pandas `DataFrame.append`、学习率调度器 `verbose=True` 等接口。它不是本次 WHU 训练入口。本环境没有安装仅用于该原入口的 MLflow/K3D；下一阶段应在上游源码之外实现精简的 WHU H5 数据加载与训练入口。

## 环境验收

2026-10-17 实测通过：新环境能只读打开全部 86 个 H5，字段和长度检查通过，合计 200,422,884 点；`pip check` 没有依赖冲突，H5、SciPy、scikit-learn、Matplotlib 和 TensorBoard 均可导入。

| H5 文件 | 输入点数 | 输出形状 | 样本中 ignore 点数 | 前向峰值分配显存 |
|---|---:|---|---:|---:|
| 0814.h5 | 4096 | (4096, 12) | 0 | 55.54 MiB |
| 2408.h5 | 4096 | (4096, 12) | 139 | 55.54 MiB |

两次 CUDA 矩阵运算、模型前向和 loss 有限性检查都通过，原始 H5 前后 SHA-256 一致，上游 Git 工作区保持干净。模型参数量 4,993,084；以上显存是 PyTorch 统计的 eval 前向分配峰值，不包含全部进程开销，也不能据此估计完整训练显存。

```bash
python smoke_test.py --output ../../experiments/manual_forward_check_01/smoke_0814.json
python smoke_test.py \
  --h5 ../../data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5/2408.h5 \
  --output ../../experiments/manual_forward_check_01/smoke_2408.json
```

每次验收读取 4,096 个点，batch=1，执行 CUDA 矩阵运算、五层模型前向和交叉熵数值检查。已知 12 类按报告顺序映射至 0–11，Electric `200700→9`；int64 最小值仅在内存中映射为 `ignore_index=-100`。采样、居中和标签映射都不写回 H5，原始文件前后 SHA-256 必须一致。

五层输入点数为 4096、1024、256、64、16，最后一次采样到 8 点；16 邻居、各层局部最大池化和基于坐标的最近邻插值与上游数据结构一致。该采样只用于环境验收，不是正式训练采样策略。

切换前的验收证据仍在 Windows `/mnt/e/codex/Projects/Research/论文/experiments/env_smoke_2026-10-17/`：`smoke_result.json`、`smoke_2408.json`、`environment.json` 和 `pip_check.txt`。模型为随机初始化，优化器更新次数为 0；验收结果不代表任何分割精度，也不代表完整训练流程已经验证。

## 重建相同环境

在新的 Ubuntu-24.04 中，从 uv 官方固定版本安装管理器：

```bash
curl -fL https://astral.sh/uv/0.13.1/install.sh -o /tmp/uv-0.13.1-install.sh
UV_NO_MODIFY_PATH=1 UV_INSTALL_DIR="$HOME/.local/bin" sh /tmp/uv-0.13.1-install.sh
~/.local/bin/uv python install 3.11.17
~/.local/bin/uv venv --python 3.11.17 --seed ~/.venvs/whu-randla
source ~/.venvs/whu-randla/bin/activate
cd /home/wwt/projects/power-corridor/code/randla_net_baseline
python -m pip install -r requirements.lock.txt --timeout 120 --retries 10
python -m pip check
```

源码若尚未取得，在本目录执行以下命令。已存在的 checkout 不要重新克隆或覆盖：

```bash
git clone --no-checkout https://github.com/idsia-robotics/RandLA-Net-pytorch.git upstream
git -C upstream checkout --detach 322e0f8f9d2c1443ae180bb4c48f3b54446546e6
```

原始 H5 来源、数据划分和异常点仍需在正式实验记录中注明。目前优先推进环境和可运行基线；来源信息不作为本阶段的阻塞条件，当前候选划分仍不能冒称官方测试集。
