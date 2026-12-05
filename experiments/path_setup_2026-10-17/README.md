# 2026-10-17 WSL 工作目录切换验收

状态：通过。这是路径、复制完整性和环境前向验收，不是模型精度实验。

活跃工程：`/home/wwt/projects/power-corridor`，Ubuntu-24.04。环境：`/home/wwt/.venvs/whu-randla`。

## 结果

- 新基线 52 个文件在复制时 SHA-256 一致（含 Git 元数据），排除 Python 缓存；本科旧项目没有迁入或修改。
- 86 个 WHU ALS H5，总计 879,796,244 字节；复制前、复制后和前向后，Windows 来源与 Linux 工作副本哈希一致。Linux 副本权限 0444。
- 上游固定 commit 322e0f8f9d2c1443ae180bb4c48f3b54446546e6，工作区干净。应用文件仅 README 更新工作路径，模型、脚本和依赖锁文件未改动。git status 会刷新新文件系统上的 Git index 元数据，因此最终以源码哈希和 Git 干净状态核实，不要求 index 字节保持不变。
- 新目录中 0814/2408 的 GPU 前向与 loss 有限性检查均通过：4096 点，batch=1，输出 (4096,12)，峰值 allocated 55.54 MiB。2408 样本 ignore 139 点，原始输入前后哈希不变。
- pip check 通过；新 bash 会话可激活原有环境并导入 CUDA PyTorch。
- 没有安装依赖、反向传播、优化器更新、完整训练或精度评估。

## 证据

| 文件 | 内容 |
|---|---|
| `copy_verification.json` | 复制时哈希、来源与版本；README 哈希为文档更新前的快照 |
| `whu_h5_copy_2026-10-17.csv` | 全部 86 个 H5 的文件名、字节数和 SHA-256 |
| `commands.json` | 实际前向与 pip check 命令及工作目录 |
| `smoke_0814.json`、`smoke_2408.json` | 实际输入路径、标签、哈希、显存和前向结果 |
| `smoke_0814.log`、`smoke_2408.log` | 前向运行输出 |
| `pip_check.txt`、`fresh_shell.txt` | 依赖检查、新 shell 环境和 GPU 检查 |
| `final_verification.json` | 前向后全量 H5 哈希、应用文件一致性和最终状态 |

记录在 Ubuntu 本目录及 Windows `E:\codex\Projects\Research\论文\experiments\path_setup_2026-10-17` 各保存一份，归档逐文件核对；旧 `env_smoke_2026-10-17` 保持原样。

目录规则见 Windows 工程 `docs/plans/WSL2工作目录与路径说明_2026-10-17.md`。后续只在 Ubuntu 开发，阶段完成后按实验 ID 单向导出归档。

下一阶段为 WHU 训练加载与可追踪划分，先做单批次训练检查；本次尚未开始。前向显存不代表训练显存，随机初始化输出不代表分割精度。
