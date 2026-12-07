# V6.1-A · RandLA-Net 误识别来源诊断

成功批次 `20261207_162416_581552`（北京时间），归档标签 `randla-v6.1a-diagnosis`。诊断对象为 [E2 短周期训练](../../../randla_v6/short_train/E2_20261205_205617_903306/README.md) 的 Epoch 3 检查点。冻结数据版本为 `splits_v1`（`v1.0`），仅使用验证场景 0923、1116、2428。复用 V6 验证分块、随机种子、中心化 XYZ 和网络输入，以原始行号回写预测。6,511,249 个原始点均覆盖一次，排除 243 个精标 Ignore 后有 6,511,006 个评分点。优化器更新次数为 0，测试集未参与。[实际配置与文件哈希](config.json)

## 复现与误检来源

总体和三个逐场景混淆矩阵与 Epoch 3 原评估逐项一致，全部差值为 **0**。Foreground mIoU 重现为 **21.8303%**。[复现检查](reproduction_check.json) · [逐场景指标](scene_metrics.csv)

| 背景误检口径 | 点数 | 比例 |
|---|---:|---:|
| Background → Tower | 40,918 | |
| Background → Line | 99,291 | |
| 两类背景误检合计 | **140,209** | **83.89%**（分母为全部 167,140 个分类错误） |
| 原始 200700、200601、200900 之外的背景误检 | **134,268** | **95.76%**（分母为 140,209 个背景误检） |

| 最主要的原始编码 | Background → Tower | Background → Line | 合计 |
|---|---:|---:|---:|
| 200800 | 7,798 | 47,696 | 55,494 |
| 200101 | 23,662 | 17,141 | 40,803 |
| 200500 | 1,698 | 22,098 | 23,796 |

三个候选编码之外的统计对应 `other`。这个范围与仅排除 200700 的 `outside_200700` 不同。原始编码按数值分组，结果描述了错误分布，误检的成因仍待对照实验验证。[分组汇总](error_source_summary.csv) · [逐编码统计](confusion_by_raw_semantic.csv)

## 最大 Softmax 概率

| 预测结果 | 点数 | 均值 | 中位数 | Q75 |
|---|---:|---:|---:|---:|
| 正确 | 6,343,866 | 95.56% | 97.84% | 98.73% |
| 错误 | 167,140 | 77.91% | 80.88% | 98.23% |

错误预测中约四分之一的最大 Softmax 概率达到 98.23% 或更高，与正确预测的取值范围重叠。仅凭预测置信度阈值难以排除这批高置信度错误。这里的概率未经校准，阈值筛选效果尚未做对照验证。[完整置信度统计](confidence_statistics.csv)

![正确与错误预测的最大 Softmax 概率分布](confidence_distribution.png)

## 后续对照与复现

后续拟分别开展 Batch Size 扩容、动态采样和困难负样本采样对照。评估时沿用冻结验证划分，并记录前景 IoU、Precision、Recall 和背景误检。上述改动的影响仍待验证。

在项目根目录恢复本地 Epoch 3 检查点、六份验证 H5 和固定上游 checkout 后执行。程序创建新的运行目录，只有总体和逐场景矩阵均精确匹配才导出诊断产物：

```bash
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_diagnosis_v6_1/diagnose_predictions.py --self-check
/home/wwt/.venvs/whu-randla/bin/python -B code/randla_diagnosis_v6_1/diagnose_predictions.py
```

归档前已重跑模拟验收，核对归档代码、检查点、输入 H5 的 SHA-256，以及误检表与复现结果。完整 GPU 推理沿用本次已验收批次。逐点预测 NPZ 和 CloudCompare PLY 保留在本地 `data/processed/randla_diagnosis_v6_1/20261207_162416_581552/`，平移参数见配置。[详细摘要](summary.md) · [完成状态](result.json)
