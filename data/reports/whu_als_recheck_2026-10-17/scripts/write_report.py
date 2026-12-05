"""Write the rescan report and a proposal only; no training implementation."""
import csv
import json
from pathlib import Path

from audit_whu import OUT, ROOT


def read_csv(name):
    return list(csv.DictReader((OUT / name).open(encoding='utf-8-sig')))


def main():
    scan = json.loads((OUT / 'scan_summary.json').read_text())
    spatial = json.loads((OUT / 'spatial_summary.json').read_text())
    verify = json.loads((OUT / 'preparation_verification.json').read_text())
    scenes = read_csv('scenes.csv')
    electric = sorted(read_csv('electric_scenes.csv'), key=lambda r: r['h5_id'])
    counts = read_csv('global_class_counts.csv')
    mapping = scan['label_reference']
    proposal = {
        'status': 'PROPOSED_NOT_APPROVED_NOT_EXECUTED',
        'goal': 'Temporary Electric vs known-other binary pipeline validation, not tower/pole/wire classification',
        'upstream_commit': verify['baseline']['commit'],
        'raw_label_to_binary': {k: int(k == '200700') for k in mapping},
        'unknown_codes_to_ignore': list(scan['unknown_label_counts']), 'ignore_index': -100,
        'unknown_future_codes_policy': 'stop and report; never silently map to background',
        'model': {'class': 'network.RandLANet.Network', 'num_layers': 4,
                  'd_out': [16,64,128,256], 'num_classes': 2, 'upstream_modified': False},
        'candidate_split_file': 'candidate_splits.csv', 'split_is_official': False,
        'source_acquisition_scene_lineage_verified': False,
        'single_batch': {'source_h5': '0814.h5', 'split': 'train', 'points': 4096,
            'batch_size': 1, 'neighbors': 16, 'seed': 0, 'workers': 0,
            'crop': 'Try at most 32 seeded Electric-center candidates; choose a nearest-4096 crop with both valid classes; fail clearly if none',
            'sampling_purpose': 'debug only; no change to formal evaluation distribution',
            'loss': 'unweighted CrossEntropyLoss(ignore_index=-100)', 'optimizer': 'Adam',
            'learning_rate': .01, 'optimizer_steps': 1, 'pretrained_weights': False,
            'checks': ['source hashes unchanged', 'both binary classes present', 'ignore mapping fixture',
                'logits shape (1,2,4096)', 'finite loss and existing gradients',
                'at least one parameter changed after update', 'eval output finite',
                'save/reload model and optimizer; eval outputs close'],
            'training_not_yet_started': True},
        'metrics': ['confusion_matrix rows=truth columns=prediction', 'OA', 'mIoU',
                    'per-class IoU', 'Electric Precision', 'Electric Recall', 'Electric F1'],
        'evaluation_protocol': 'ignore=-100; NaN for zero denominators; exclude union=0 only from mIoU; record class support',
        'full_training_authorized': False, 'relabeling_authorized': False}
    (OUT / 'binary_experiment_proposal.json').write_text(json.dumps(proposal, ensure_ascii=False, indent=2)+'\n')
    class_table = '\n'.join(f"| {r['raw_label']} | {r['semantic_class']} | {int(r['point_count']):,} | {float(r['percent_of_all_points']):.6f}% |" for r in counts)
    electric_table = '\n'.join(f"| {r['file_name']} | {int(r['point_count']):,} | {int(r['electric_points']):,} | {float(r['electric_percent']):.6f}% | [预览](figures/{r['h5_id']}.png) |" for r in electric)
    split_table = '\n'.join(f"| {name} | {r['files']} | {r['electric_files']} | {r['points']:,} | {r['electric_points']:,} |" for name, r in spatial['candidate_split_counts'].items())
    exact = spatial['coordinate_matches'][0]
    quant = spatial['coordinate_matches'][1]
    background = scan['total_points'] - sum(scan['unknown_label_counts'].values()) - scan['electric_points']
    majority = 100*background/(background+scan['electric_points'])
    report = f'''# WHU-ALS 重新核查、人工检查材料与临时二分类方案

日期：2026-10-17。状态：**数据扫描、预览与核查表已完成；实验方案待用户确认，未执行前向、反向或优化器更新。**

## 1. 任务判断与结论

任务合理。先查清数据、再人工区分电力设施的结构，是建立有效实验的必要步骤。WHU 的混合 Electric 标签可以用于临时 Electric/Other 二分类，验证软件链路；不能直接当作大型铁塔、电线杆、导线三个类别的真值。本次没有修改标签或自动填写结构判断。

- 86 个 H5，共 **{scan['total_points']:,} 点**；35 个文件含 Electric，合计 **{scan['electric_points']:,} 点（{scan['electric_percent']:.6f}%）**。
- 未发现空文件、读取错误、NaN/Inf 坐标或 SHA-256 字节级重复文件；扫描前后 86 个文件哈希一致，并匹配之前保存的原始文件哈希。
- `2408.h5` 有 **69,581** 个 `-9223372036854775808` 语义编码。其含义不能由数值推断，仍标为未知；拟议实验只在内存中 ignore，不能说已证实是官方 ignore。
- `0060/0070` 是唯一具有正面积 XY 包围盒重叠的文件对，精确匹配 **{exact['matched_unique_xyz']:,} 个唯一 XYZ**。它们不能跨训练/验证/测试集合。
- 0814 单文件有 368,094 个 Electric 点，占全体 Electric 的 **48.788%**。点数多不等于大型输电铁塔多；其结构构成须人工核查。35 个含 Electric 文件中有 11 个少于 1,000 个 Electric 点，不能自动据此判定结构类别或可标注性。
- **大型铁塔场景数仍未确定。** 51 个没有 Electric 标签的文件也不等于已经证明物理上没有电力设施，标签完整性尚需视觉检查。

## 2. 数据与标签如何确认

数据位置：

```text
{scan['raw_directory']}
```

本次程序逐个枚举 H5 datasets，根据实际形状/类型识别三维坐标候选，根据字段名称与整型形状识别语义候选；候选不唯一会报错，不猜测。全部 86 个文件实际一致：

| 字段 | 形状 | 数据类型 | 实测说明 |
|---|---|---|---|
| coords | (N,3) | float64 | 实际坐标，逐块检查范围与有限性 |
| semantics | (N,) | int64 | 本次重新累计标签值与点数 |
| instances | (N,) | int64 | 字段存在，长度核对一致；没有把实例 ID 当成单塔/杆真值 |

H5 及字段 attributes 均无类别名称。**整数值本身不能自动说明语义**：类别名称来自本次查阅的 [WHU-ALS 官方类别表]({scan['official_label_source']})，实际文件字段/编码/数量来自当前扫描，不导入旧代码映射。官方表确认 `200700 = electric`；官网的通用 H5 示例字段名与本地文件不同，因此实际读取按本地检测结果。

所有文件按 `h5py.File(...,'r')` 打开，按 262,144 行分块检查。坐标范围、每个实际字段及压缩方式详见 `scenes.csv` 和 `schemas.json`。坐标系/单位未确立，不影响当前软件链路准备；本报告不把数值单位直接称为米。

### 全数据类别统计

比例分母为全部 {scan['total_points']:,} 点，包含未知编码；不是训练集类权重。类别名 vegetation/low_vegetation 对应官方表 veg/low veg 的显示名称。

| 原始编码 | 语义名称 | 点数 | 全部点比例 |
|---|---|---:|---:|
{class_table}

逐文件逐类别点数和比例见 [scene_class_counts.csv](scene_class_counts.csv)，共 599 行实际出现的类别组合；没有出现的类别视为 0。不要从官方整数编码直接推导连续模型 ID。

## 3. 含 Electric 标签的全部文件

这里的 H5 文件编号不是已核实的原始采集场景编号。

| 原文件 | 总点数 | Electric 点数 | 文件内比例 | 预览 |
|---|---:|---:|---:|---|
{electric_table}

完整机器可读清单：[scenes.csv](scenes.csv)、[electric_scenes.csv](electric_scenes.csv)。

## 4. 重复、空间重合与划分限制

- 全部文件 SHA-256 分组：0 组重复；结果见 `duplicate_files.csv`，空结果仍保留表头。
- 枚举 86 个文件间所有包围盒组合，仅 0060/0070 有正面积 XY 重叠；点级核对只对可能重叠的包围盒文件对执行。
- 精确匹配：{exact['matched_unique_xyz']:,} 个唯一 XYZ，占较小原文件点数 **{100*exact['matched_fraction_smaller_raw_file']:.6f}%**，占较小唯一坐标集合 **{100*exact['matched_fraction_smaller_unique_set']:.6f}%**。
- 每个相同坐标以原文件中第一行语义作代表，得到 **{exact['representative_label_disagreements']:,} 个代表标签不一致位置**。同文件重复坐标可能有多个标签，因此这不是所有标签集合的完整一致性分析，更不是重标注依据。
- 另按 `np.rint(float64_xyz/0.001)` 量化得到 {quant['matched_unique_xyz']:,} 个匹配格。0.001 为原生坐标单位，不解释为毫米。旧报告为 3,107,083 格，与本次差 83；本次乘法/除法两种 float64 公式均得到相同新值，旧实现未保存，差异原因未核实。原文件哈希一致，不能把差异归因于数据被修改；本报告以新增的精确 XYZ 比较为主要证据，保留旧报告不覆盖。
- 本次按 XY 重叠或边缘间距 ≤1 原生单位（另一轴必须重叠）重建 **58 个空间组**，重验候选划分后，跨集合空间组冲突 0、正面积 XY 重叠对跨集合 0。

同组可避免已检测重复区域跨集合，但不能仅凭包围盒宣称已证明原始采集航带/场景完全独立。未知来源继续记录，不重新要求联系数据提供方才允许推进临时实验。

0060/0070 都保留在同一候选训练组。保留二者可能让该区域重复加权，标签还有冲突；本次不擅自删文件或去重，拟议单批次检查不用这两个文件。正式统计时是否仅纳入一份，须作为单独的数据版本决策。

## 5. 人工核查材料与填写规则

入口：[人工预览画廊](index.html)；填写：[manual_review.csv](manual_review.csv)；详细规则：[人工核查说明](人工核查说明.md)。

- 35 张四视图 PNG 与 35 份二进制 PLY。PLY 总量约 **26.44 MB**，保留全部 **754,472 个 Electric 点**，每文件额外抽样最多 10,000 行作为已知非 Electric 背景。
- PLY 中橙色是原始混合 Electric 类，灰色是抽样背景。没有增加 tower/pole/wire 子标签。未知标签不画成背景，统计仍完整保留。
- 为显示稳定，PLY 坐标只在派生文件里平移并存 float32；偏移量保存在 header 与 `scene_metadata/`，每点 `source_index` 可精确回查原 H5 行。原始坐标不变。
- PNG 有全场景背景 XY、Electric XY/XZ/YZ；后三者按高度着色，不代表不同类别。为清晰显示，轴的比例独立，不能用屏幕长宽判断结构实际比例；请结合轴数值及三维 PLY。
- 人工栏包括原文件名、Electric 点数、大型铁塔、普通电线杆、导线、结构完整性、精细标注适用性、依据、核查人/日期。所有结构判断均为 **待核查**，本次没有替人判断或打分。
- 预览没看见不能直接填“否”：背景被采样，原始标签可能缺漏；不足以判断时填“不确定”，必要时回查原 H5。

Windows 导出后的 `manual_review.csv` 作为人工填写的工作表，WSL 中保留本次模板。不要两边同时填写，核查后再版本化纳入研究记录。CSV 是 UTF-8 BOM；原文件名如 `0050.h5` 保留前导零。查看原始 label 大整数列时按文本导入，避免 Excel 改写 int64 最小值。

## 6. 临时二分类方案（待确认，尚未执行）

### 目标和标签

仅验证 Electric 与其他已知类别之间的训练/评估链路，不研究塔型、不宣称能区分铁塔和电线杆，不使用本科旧指标。

| 输入标签 | 拟议模型目标 |
|---|---|
| 原始 200700 | 1：Electric 混合类 |
| 其余 11 个已核实类别 | 0：Other |
| 当前未知 int64 最小值 | -100：ignore，仅在内存中映射 |
| 以后遇到未登记编码 | 停止并报告，不静默当背景 |

保留 0 为合法 Other。使用标准 `CrossEntropyLoss(ignore_index=-100)`，不直接套用上游 SemanticKITTI 的“忽略 0、再减一”损失。

### 拟议划分

沿用的是 2026 年新审计的候选 H5 划分，不是本科泄漏实验的数据块；本次已重新核验文件哈希和 58 个空间组。候选清单见 [candidate_splits.csv](candidate_splits.csv)，每行保留原文件、当前 Linux 路径、SHA、空间组、split 与来源未知标记。

| 集合 | H5 数 | 含 Electric 的 H5 数 | 总点数 | Electric 点数 |
|---|---:|---:|---:|---:|
{split_table}

这仍是**自建 H5/空间组候选**，不是官方测试集，尚未批准成为执行中的实验划分。批准后才按原 H5 分组进行采样/切块；同一文件或空间组不跨集合。69,581 个未知点全部在候选训练集的 2408 中。

### 当前基线核查

- remote：`{verify['baseline']['repository']}`。
- commit：`{verify['baseline']['commit']}`；工作区干净，上游网络未改。
- 接口：`network.RandLANet.Network(config)`，features `(B,3,N)`，返回字典中的 logits `(B,C,N)`。
- 拟议四层 `d_out=[16,64,128,256]`、采样比 `[4,4,4,4]`、K=16，配置 `num_classes=2`；不改 `upstream` 原始网络。
- 当前 C=12 的前向是在前一任务验证的。本次只核查源码/版本，没有执行 C=2 前向或任何训练，不能把预期形状当已验证结果。
- 五层通道、BN 动量、原评价/类权重问题保持此前审查结论。新实现始终标为第三方 PyTorch 基线，不声称与官方 TensorFlow 数值完全等价。

### 批准后才执行的最小测试

1. 新增独立数据与二分类验收入口，保留现有脚本。只读用候选 train 的 `0814.h5`，seed=0、batch=1、4096 点、workers=0。最多尝试 32 个 Electric 中心，找同时含有效正负类的最近邻局部块；找不到则明确失败，不造标签或借用验证/测试数据。记录原始行索引、中心、映射、划分与版本。这只是 debug 采样，不规定正式训练分布。
2. 首先用小数组核对 label/ignore、混淆矩阵与分母规则；验证 0 不被丢弃，-100 不参与损失及指标。
3. GPU 前向，期望 `(1,2,4096)`；检查 loss 有限。随后仅一次 Adam 更新，lr=0.01、无类权重、无预训练；检查已产生的梯度有限、至少一项参数变化，记录实际训练显存。
4. 更新后 eval 前向与保存/重载检查，保存 model/optimizer state 和数据来源，重载后 eval 输出应一致；回查原始 H5 哈希及上游状态。单批次上的预测只用于链路检查，不能称为独立验证精度。
5. 成功后提交这一批次的证据，再确定少量训练/独立验证场景的短程试跑。完整训练不在本轮授权范围内。

`0814` 贡献了大量 Electric，只作为容易覆盖正类的 debug 输入，不作为输电铁塔代表场景，也不据此决定论文场景选择。

### 评价与实验记录

记录 OA、mIoU、各类 IoU、Electric Precision/Recall/F1、类别支持点数及原始混淆矩阵。类别 union=0 时 IoU 为 NaN，仅从该次 mIoU 中排除并注明；有误报而无真值时 IoU 仍为 0。Precision/Recall/F1 的零分母用 NaN，不悄悄变成漂亮的 0 或 1。

当前忽略未知点后，全预测 Other 就能得到约 **{majority:.4f}% OA**，因此 OA 高不代表学会了电力设施。正式验证要覆盖完整选定场景，不用正类中心裁剪替代真实评估分布；类权重如需引入，只从训练集统计。

配置、点索引、split、随机种子、代码/数据 SHA、日志与输出都写新实验 ID。可执行方案参数另存 [binary_experiment_proposal.json](binary_experiment_proposal.json)，status 明确为未批准、未执行。

## 7. 文件清单与安全核验

| 文件 | 内容 |
|---|---|
| scenes.csv | 全 86 个文件的点数、范围、实际字段、标签值、Electric 与异常计数、哈希 |
| scene_class_counts.csv / global_class_counts.csv | 分文件与全数据类别点数/比例 |
| electric_scenes.csv | 全 35 个含 Electric 文件 |
| duplicate_files.csv / bbox_overlaps.csv | 文件重复与数值坐标包围盒重叠 |
| cross_file_coordinate_matches.csv | 精确及量化点级匹配、代表标签分歧 |
| spatial_groups.csv / candidate_splits.csv | 新复核的空间组和待确认候选划分 |
| manual_review.csv / index.html | 人工核查工作表与画廊 |
| figures/ / pointclouds/ / scene_metadata/ | 35 张 PNG、35 个 PLY、坐标偏移和索引说明 |
| schemas.json / scan_summary.json / spatial_summary.json | 字段与统计机器可读证据 |
| quantization_method_check.json | 旧/新量化结果差异与未核实项 |
| preparation_verification.json / final_verification.json | 基线、原文件、预览完整性与导出前核验 |
| scripts/ | 本次统计、预览与报告脚本；非本科脚本 |

活跃报告目录：`{OUT}`。Windows 同名归档：`E:/codex/Projects/Research/论文/data/reports/{OUT.name}`。只有派生预览和报告被导出，没有移动原始文件，没有重新安装依赖。

**本次不修改 H5、不运行本科预处理、不批量重标注、不改 upstream，也没有执行前向/反向/优化器步骤。下一步仅在用户确认本节二分类方案后推进。**
'''
    (OUT / 'README.md').write_text(report, encoding='utf-8')
    guide = '''# 场景人工核查说明

## 从哪里开始

打开 index.html，按 Electric 点数降序浏览 35 个文件，点击图片放大；必要时打开对应 PLY 三维检查。Windows 导出的 manual_review.csv 是唯一人工填写工作表；WSL 中的是本次生成模板，不要两边同时填写。

## 怎样填写

- 大型铁塔、普通电线杆、导线：填“是 / 否 / 不确定”。当前“待核查”表示尚未看过，不能当作“否”。
- 大型铁塔：应有足够证据识别输电格构/桁架塔主体、横担等结构；点少、遮挡或只有局部线条时不强行定类，不用未核实单位设置自动高度阈值。
- 普通电线杆：应能辨认杆状支撑及其上下文；与格构塔的局部杆件、建筑边缘混淆时写“不确定”。
- 导线：核对连续或悬垂线状结构与支撑/场景的关系；直线或原 Electric 标签本身不是充分证据。
- 结构完整性：可填“较完整 / 边界截断 / 遮挡或稀疏 / 仅局部 / 不确定”，多目标情况在依据栏分别说明。
- 适合精细标注：填“是 / 否 / 待定”，说明是否可分清结构、边界和相邻类别；不要只按 Electric 点数下结论。
- 记录核查人、日期、证据是图片/PLY/原始 H5，以及尚存疑问。场景表不是点级或实例级精细标注。

## 预览有哪些限制

PLY 保留全部有限坐标 Electric 点，灰色背景仅从最多 10,000 个原始行均匀抽取。没有 Electric 标签的其他结构可能未被充分显示，预览没见到不能据此填“否”。需要否定目标存在时，应充分核查原始数据。

PLY 橙色只表示原始混合 Electric；没有自动标成铁塔、电线杆或导线。PNG 三个 Electric 投影按 Z 着色，颜色不是子类别；各轴独立缩放以显示稀疏结构，真实比例请看三维 PLY。

PLY 显示坐标 = 原始 XYZ - metadata 中 offset，再转 float32。不要用预览坐标反写原始点；用 source_index 回查原 H5 的零基行号。原始数据没有被平移或重标注。

疑似场景截断可能需要查看同空间组相邻文件；不要拼接跨训练/验证/测试文件后生成训练块。当前划分仍是待确认的自建候选。

仅凭投影无法统计可靠的独立大型铁塔数量。本轮先把“看过什么、能确定什么、不确定什么”记录清楚。
'''
    (OUT / '人工核查说明.md').write_text(guide, encoding='utf-8')
    print('Data report, review guide and unexecuted binary proposal saved.')


if __name__ == '__main__':
    main()
