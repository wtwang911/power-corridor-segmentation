# V8.0 全场景多尺度几何输入消融

F0 使用 XYZ，复用 V7.4 P1 的 G0 各轮和 V7.5 冻结 G2 末轮。F1 拼接 K64 的 6 维，F2 按 K16、K32、K64 拼接 18 维。E2 监督固定为 TASP-4A，三组共用 S0 和历史初始化。新增通道零初始化，前三列和其他全部模型权重与 F0 初始模型相同。模型空间运算继续采用原始 XYZ 关系。

缓存以原始行号索引，训练只查询 S0 涉及的唯一原始点，验证查询三个场景的全部点。KDTree 支撑始终来自完整原始场景。缓存提取入口只读 H5 的 coords。G0 每轮执行，G2 固定执行末轮，评估使用保存的 RAW BN 运行统计。

在项目根目录运行。

```bash
OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -Bu code/randla_geo_v8_0/extract_full_context_geometry.py
OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=42 /home/wwt/.venvs/whu-randla/bin/python -Bu code/randla_geo_v8_0/run_v8.py <缓存运行编号>
```

实验位于 `experiments/randla_geo_v8_0/geometry_feature_ablation/<运行编号>/`。几何缓存位于 `data/processed/geometry_network_v8_0/<运行编号>/`，模型检查点随实验保存在本地。
