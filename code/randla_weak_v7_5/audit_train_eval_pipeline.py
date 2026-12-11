"""把对照涉及的代码行为和可核对的行号随实验保存。"""
from common import PROJECT, csv_out, sha

V6 = "code/randla_weak_v6"
V7 = "code/randla_weak_v7"
NET = "code/randla_net_baseline/upstream/network"


def source_audit(out):
    evidence = [
        ("训练坐标", f"{V7}/dataset.py", 'xyz = f["coords"]', "原始 H5 坐标从冻结训练文件读取"),
        ("训练旧采样", f"{V6}/dataset.py", "rows = tree.query(", "每个中心从完整场景 cKDTree 查询 4096 个近邻"),
        ("训练场景树", f"{V6}/sampling.py", "tree = cKDTree", "每个训练场景建立一棵完整空间索引"),
        ("训练旧点序", f"{V6}/dataset.py", "rows = rows[rng.permutation", "近邻列表以采样 RNG 置换，S0 保存置换后的原始点索引"),
        ("训练 S0 块", f"{V7}/sampling.py", 'rows = f["orig_idx"]', "逐块使用冻结索引，训练时不重新筛点"),
        ("训练中心化", f"{V7}/sampling.py", "coords - coords.mean", "保留块内原序，以块的 XYZ 均值中心化后转 float32"),
        ("验证 Morton", f"{V6}/evaluate.py", "q = np.clip", "场景 XY 归一化到 16 位后按 Morton 位交织，不使用 Z"),
        ("验证稳定 Morton 顺序", f"{V6}/evaluate.py", "np.argsort(keys", "Morton 同键继续保持原始行顺序"),
        ("验证原始坐标", f"{V6}/evaluate.py", "xyz = raw['coords']", "原接口读取原始 H5 并检查精标坐标和顺序"),
        ("验证不相交评分集合", f"{V6}/evaluate.py", "target = order[start:", "Morton 连续 4096 行作为输入，边界由分块产生"),
        ("验证尾块补点", f"{V6}/evaluate.py", "order[start - (N_POINTS - count):start]", "从紧邻前序 Morton 段补点，仅为输入上下文"),
        ("验证置换与掩膜", f"{V6}/evaluate.py", "perm = rng.permutation", "场景种子 42+场景号，输入与有效掩膜同步随机置换"),
        ("验证中心化", f"{V6}/evaluate.py", "points - points.mean", "含尾块补点，按实际 XYZ 均值中心化后转 float32"),
        ("训练模型输入", f"{V7}/train.py", 'inputs = make_inputs(block["xyz"]', "训练和验证共用四层输入构造"),
        ("块内 KNN", f"{V6}/dataset.py", "tree = cKDTree(current)", "每层只在当前块的剩余点中查询 K16"),
        ("前缀下采样", f"{V6}/dataset.py", "sub_points = current[:next_n]", "按输入前缀 4096→1024→256→64→16，顺序决定保留点"),
        ("池化邻域", f"{V6}/dataset.py", "pool = neighbors[:next_n]", "池化索引由保留前缀对应的邻域产生"),
        ("上采样最近邻", f"{V6}/dataset.py", "interp = sub_tree.query", "每个当前层点对下采样点查询最近邻"),
        ("编码器池化", f"{NET}/RandLANet.py", "pool_features = pool_features.max", "按既定索引 gather 后逐邻域最大池化，前向不再次抽样"),
        ("解码器索引", f"{NET}/RandLANet.py", "interp_idx.unsqueeze(1).repeat", "解码器使用预建最近邻索引逐点 gather"),
        ("Dropout", f"{NET}/RandLANet.py", "nn.Dropout(0.5)", "模型含 Dropout；推理模式关闭"),
        ("原始 eval", f"{V6}/evaluate.py", "model.eval()", "BN 使用保存统计且 Dropout 关闭，同阶段进入 inference_mode"),
        ("验证回写", f"{V6}/evaluate.py", "idx = rows[mask]", "按原始行号和有效掩膜计分，每个原始点一次"),
        ("验证 Ignore", f"{V6}/evaluate.py", "valid = truth != 255", "评分前排除 Ignore，候选推理集仍保留原点"),
        ("历史外层验证保护", "code/randla_weak_v7_2/evaluate_calibration.py",
         "assert before==after", "V7.3与V7.4外层缓存实际构造的CPU邻域并校验推理前后BN哈希"),
    ]
    rows = []
    for item, file, needle, behavior in evidence:
        path = PROJECT / file
        hits = [(i, s.strip()) for i, s in enumerate(path.read_text().splitlines(), 1) if needle in s]
        assert len(hits) == 1, (item, hits)
        line, fragment = hits[0]
        rows.append(dict(item=item, file=file, line=line, fragment=fragment, behavior=behavior, sha256=sha(path)))
    csv_out(out / "pipeline_source_audit.csv", rows)

