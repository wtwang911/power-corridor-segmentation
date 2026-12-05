# 2026-10-17 RandLA-Net 仓库替换验收

状态：替换与核心前向完成，未训练。新 upstream 为 tsunghan-wu/RandLA-Net-pytorch，commit 75adeacdb796db07e69ba990c36409c5d3ee886b，main，原始源码与工作区保持干净。

## 结果

- 旧基线完整备份并核验 54 个文件，只删除明确的 upstream 目录。
- 父目录原六个文件、历史实验、86 个 WHU 原始 H5（Windows 与 Linux）和原 56 包环境均核对保持。
- 新四层 XYZ 模型无需新增依赖即可前向。0814/2408 各 4096 点，batch=1，输出 (1,12,4096)，峰值 allocated 26.91 MiB；2408 样本 ignore=139。
- LocSE、注意力、最大池化、插值小张量检查通过；五层通道、类权重/指标/标签等限制已重现并记录，没有改上游或启动训练。

完整报告位于 Windows 工程 `docs/reports/randla_replacement_2026-10-17/README.md`；当前运行说明为活跃工程 `code/randla_net_baseline/README_tsunghan.md`。旧 smoke_test.py 只属于历史实现，不能作为当前入口。

## 文件

- replacement_execution.json / clone.log：删除边界、备份、联网与实际克隆。
- smoke_tsunghan_0814.json / smoke_tsunghan_2408.json 及 log：真实前向结果。
- test_commands.json：运行命令与退出码。
- component_checks.json：组件与问题重现。
- reference_sources/：作者固定源码及来源/hash，仅阅读未执行。
- packages_before.json / packages_after.json / pip_check.txt：包版本与一致性。
- baseline_adapter_snapshot/ / adapter_manifest.json：本次新增说明/脚本/版本元数据与当前完整环境锁定文件，均含校验值。
- final_verification.json：最终原始文件、历史记录、上游、环境和备份核验。

本目录在 Ubuntu 与 Windows `experiments/repository_replacement_2026-10-17` 各保留一份；导出逐文件校验一致。下一步是外部数据/训练适配，当前没有分割精度或训练显存结论。
