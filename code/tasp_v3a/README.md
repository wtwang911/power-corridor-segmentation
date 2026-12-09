# TASP-3A 塔线联合传播基线

复用冻结的 TASP-1 D 组 2 倍距离及 TASP-2C 的 L0、L3-F4 点级保存。1116 与 2428 为 TOPOLOGY_DEV，ALL_VAL 加入曾参与此前开发的 0923，按原验证划分分别给出五范围评价。仅原始 200700 内 V5 Ignore 点可修改，其他 V5 标签保持原值。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v3a/run_experiment.py --self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v3a/run_experiment.py
```

J0 为 V5，J1 单独增加 D，J2 单独增加 L0。J3、J4、J5 在 D／L0 交集分别采用塔优先、线优先、保留 Ignore。J6 使用 D／L3-F4 和塔优先。原 V5 provenance 与 D、L0、F4 分数保持独立，另存新增与冲突裁决 provenance。分数没有概率解释。

排序敏感性按无精标 TOPOLOGY_DEV 的 L0 分数确定。25%、50%、75% 取目标以内最大的完整同分前缀，分界对所有场景相同。100% 复用全部 L0。完整 4×4 混淆保留人工 Ignore 行，三类指标排除该行并将真实目标预测为 Ignore 计入 FN。新增准确率只评价有有效精标的新增标签。

塔线物理支撑和连接身份未在本实验核实。旧 10 份连接样本仅建立索引并补充两端切线。新增冲突 PLY 按无精标几何代理选取邻近全部已接受 F4 连接的端点、塔分量中部线状候选以及上部横向候选。局部 PLY 灰为上下文，蓝为 D 独占，橙为 L0 独占，品红为冲突，青为选中的原始行。人工核查保持待审。

CSV、JSON 和图表写入 `experiments/tasp_v3a/joint_propagation/<编号>/`。`data/processed/tasp_v3a/<编号>/` 含全场 V5 底图、原始候选索引、各组更新、provenance 和局部 PLY。每个预测由在 V5 副本上按 `orig_idx` 覆写一行 `eligible_predictions` 唯一确定。读取精标前冻结预测与样本。结果仅用于开发集评价。

最终运行编号 `20261209_132626_921689`。[实验总结、指标与核查索引](../../experiments/tasp_v3a/joint_propagation/20261209_132626_921689/summary.md)
