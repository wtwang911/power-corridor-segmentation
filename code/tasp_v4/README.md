# TASP-4A 与 TASP-4B 训练标签

沿用冻结划分 v1.0 和 V5.1。Tower 用原始 Tower seed 与冻结的 D 组两倍尺度。Line 用原 L0 多尺度分数和 J3-50／J3-75 的完整精度分界，按大于或等于保留整组同分。仅在原始 200700 且基线为 Ignore 的点应用一次，冲突时 Tower 优先。双向支撑和人工截图观察独立保留在上一阶段。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v4/run_generation.py --stage validate
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v4/run_generation.py --stage train --run-id <验证运行编号>
```

验证门先将三景逐点掩码落盘，再打开精标。训练阶段核对相同脚本、参数、源摘要和验证掩码。先逐点复现 V5.1 的 21 景原始标签、权重和来源，再生成两个独立目录。训练产物仅含训练景。没有 Tower 种子时，Tower 传播为空。若种子间不存在正最近邻距离，沿用原尺度的历史下界。

每个 `<场景>_pseudo.npz` 包含 uint8 标签、float32 权重、uint8 provenance 和 uint32 原始行号。来源 5、6 对应新增 Tower、Line。新增权重 0.5 为待验证监督权重。原标签、原权重和无效语义点逐点保护。候选原始索引、冻结距离、L0 分数及两档冲突标记另存于 `data/processed/tasp_v4_audit/<编号>/decisions`。

独立 `training_adapter.py` 按冻结划分读取并校验新来源。E2 对全部有效标签等权，E3 读取保存的置信权重。当前步骤只做 CPU 接口验收，训练留待后续对照。

实验位于 `experiments/tasp_v4/label_generation/<编号>/`。两套 NPZ 位于 `data/processed/pseudo_labels_tasp_v4a/<编号>/` 与 `data/processed/pseudo_labels_tasp_v4b/<编号>/`。抽检 PLY 及颜色说明位于本地审计目录。报告中的类别占比为训练伪标签分布。
