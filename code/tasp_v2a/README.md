# TASP-2A 导线种子发现与片段连接诊断

开发范围为冻结划分 `v1.0` 的 0923、1116、2428。复用 TASP-0 的 V5 Line 种子与分量、原缓存的 K16／K32／K64 几何，以及 TASP-1C 的 7,846 个固定原始索引。先复核 K64 的 Electric 严格导线规则。宽松候选至少在一个尺度通过预设 L、P、V，分别统计原始 200700、200900、200601。旧 Background 和 Tower 仍沿用原标签。

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2a/run_diagnosis.py --stage self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2a/run_diagnosis.py --stage pilot
/home/wwt/.venvs/whu-randla/bin/python -B code/tasp_v2a/run_diagnosis.py --stage finish --run-id <试跑编号>
```

## 冻结方法

- 缓存没有主方向，从完整原始场景建立 KDTree，使用与原缓存一致的含查询点 KNN 口径重算三个尺度方向。方向一致性采用绝对点积。K32 和至少一个次尺度需通过可靠性门槛。
- G0 沿用 V5 原种子与 TASP-0 分量。G1、G2、G3 共用同一候选顶点和半径搜索，依次使用距离、方向及位移对齐。无可靠方向的点可参加 G1。零长度边被剔除，原索引仍保留。图允许跨原始编码连接，并单独报告来源及跨编码边。
- 合格片段需要足够横向长度、纵向覆盖、受限的横截宽度和有效局部拟合。截断、植被、对象分叉和多条平行导线仍可能影响关系。分量数量与几何方向一致性属于诊断量。
- 新证据取最近合格锚点，排除查询点自身，并在局部重拟合时去掉查询点原始行。证据的短程邻近、正交距离与合理延伸口径与 TASP-1C 一致。另行评估 G3 无旧种子的独立片段。新旧配对区分度只用两种证据同时有效的同一批点。
- 精标在全部候选、图和证据文件哈希核验后打开，仅用于评价和可视化。无新的训练标签、Tower 竞争重跑或网络训练。

## 产物

轻量结果位于 `experiments/tasp_v2a/line_seed_discovery/<编号>/`。候选索引、方向、稀疏边与分量、固定候选证据位于 `data/processed/tasp_v2a/<编号>/`。各场景有三个分量着色 PLY 和一份 G3 诊断着色 PLY。诊断 PLY 含附近稀疏背景，原 V5 种子蓝、新发现真导线绿、背景误检红、杆塔误检橙、未覆盖真导线黄，精标 Ignore 为深灰。原始索引、分量号和偏移参数可复核。

实测运行编号为 `20261208_162856_599268`。[实验总结与结果索引](../../experiments/tasp_v2a/line_seed_discovery/20261208_162856_599268/summary.md)
