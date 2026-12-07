"""V6.1-A：仅在冻结验证集诊断 Epoch 3 的误识别来源。"""

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import random
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V6 = ROOT / "code/randla_weak_v6"
sys.path.insert(0, str(V6))
from evaluate import FINE, N_POINTS, RAW, SPLITS, confusion, make_inputs, metrics, prepare_validation
from evaluate import self_check as check_v6_metrics

SCENES = ("0923", "1116", "2428")
CODES = (200700, 200601, 200900)
CLASSES = ("background", "tower", "line")
UPSTREAM = ROOT / "code/randla_net_baseline/upstream"
COMMIT = "75adeacdb796db07e69ba990c36409c5d3ee886b"
EXPECTED_CM = [[6287874, 40918, 99291], [6341, 14533, 3413], [1481, 15696, 41459]]
# 行为精标，列为预测。第 4 行是人工 Ignore，覆盖所有预测颜色。
ERROR_TYPES = np.array([[0, 1, 2], [3, 4, 5], [3, 5, 6], [7, 7, 7]], dtype=np.uint8)
COLORS = np.array([
    [160, 160, 160], [230, 36, 48], [255, 132, 26], [245, 220, 40],
    [35, 100, 235], [152, 65, 192], [42, 180, 76], [55, 55, 55],
], dtype=np.uint8)
COLOR_NAMES = [
    "correct_background", "background_to_tower", "background_to_line",
    "target_to_background", "correct_tower", "tower_line_swap", "correct_line", "ignore",
]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def locate_training():
    """以实际配置、完成状态、历史和最佳记录定位唯一的已完成基线。"""
    matches = []
    for path in sorted((ROOT / "experiments/randla_v6/short_train").iterdir()):
        if not all((path / name).is_file() for name in ("config.json", "result.json", "history.csv", "best.json")):
            continue
        cfg, result = (read_json(path / name) for name in ("config.json", "result.json"))
        if (cfg["mode"], cfg["epochs"], result.get("status"), result.get("optimizer_steps")) != ("E2", 5, "PASS", 1260):
            continue
        with (path / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        best = read_json(path / "best.json")
        row = max(rows, key=lambda item: float(item["val_foreground_miou"]))
        assert [int(r["epoch"]) for r in rows] == [1, 2, 3, 4, 5]
        assert [int(r["optimizer_steps"]) for r in rows] == [252, 504, 756, 1008, 1260]
        assert best["epoch"] == int(row["epoch"]) == 3
        assert best["foreground_miou"] == float(row["val_foreground_miou"]) == result["best_foreground_miou"]
        matches.append((path, cfg, best))
    assert len(matches) == 1, f"预期一个符合条件的完成批次，实际找到 {len(matches)} 个"
    return matches[0]


def read_semantic(sid, point_count):
    """精标未单列索引；坐标逐行一致后，再核对两份 H5 的语义和实例列。"""
    with h5py.File(RAW / f"{sid}.h5", "r") as raw, h5py.File(FINE / f"{sid}.h5", "r") as fine:
        semantic = raw["semantics"][:].reshape(-1)
        assert semantic.shape == (point_count,) and np.issubdtype(semantic.dtype, np.integer)
        assert np.array_equal(semantic, fine["semantics"][:].reshape(-1)), f"{sid}: 语义行序不一致"
        instances = raw["instances"][:].reshape(-1)
        assert instances.shape == (point_count,)
        assert np.array_equal(instances, fine["instances"][:].reshape(-1)), f"{sid}: 实例行序不一致"
    return semantic


def infer_scene(model, sid, xyz, blocks, masks):
    """沿用原评估的块、中心化、输入张量和 logits argmax，只额外采集概率。"""
    probabilities = np.empty((len(xyz), 3), dtype=np.float32)
    prediction = np.empty(len(xyz), dtype=np.uint8)
    seen = np.zeros(len(xyz), dtype=bool)
    with torch.inference_mode():
        for i, (rows, mask) in enumerate(zip(blocks, masks), 1):
            points = xyz[rows]
            centered = np.ascontiguousarray((points - points.mean(0)).astype(np.float32))
            logits = model(make_inputs(centered, "cuda"))["logits"]
            assert logits.shape == (1, 3, N_POINTS) and torch.isfinite(logits).all()
            indices = rows[mask]
            assert not seen[indices].any(), f"{sid}: 原始索引重复计分"
            seen[indices] = True
            prediction[indices] = logits.argmax(1).cpu().numpy()[0, mask]
            probabilities[indices] = logits.softmax(dim=1)[0].T.cpu().numpy()[mask]
            if i % 100 == 0 or i == len(blocks):
                print(f"{sid}：已推理 {i}/{len(blocks)} 块", flush=True)
    assert seen.all(), f"{sid}: 存在未覆盖的原始索引"
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1, atol=1e-6)
    return prediction, probabilities


def source_matrices(semantic, truth, pred):
    """为每个原始编码保留 4×3 计数，最后一行只统计被排除的 Ignore。"""
    codes, indices = np.unique(semantic, return_inverse=True)
    gt = np.where(truth == 255, 3, truth)
    packed = (indices * 4 + gt) * 3 + pred
    counts = np.bincount(packed, minlength=len(codes) * 12).reshape(-1, 4, 3)
    return dict(zip(codes.tolist(), counts))


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def counts_row(matrix):
    """所有比例均以排除人工 Ignore 后的点为分母，零分母留空。"""
    cm = matrix[:3]
    valid = int(cm.sum())
    gt = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    row = dict(points=int(matrix.sum()), valid_points=valid, ignore=int(matrix[3].sum()))
    for i, name in enumerate(CLASSES):
        row[f"gt_{name}"] = int(gt[i])
        row[f"pred_{name}"] = int(pred[i])
        row[f"pred_{name}_ratio"] = ratio(pred[i], valid)
    row.update(
        background_to_tower=int(cm[0, 1]), background_to_line=int(cm[0, 2]),
        tower_to_line=int(cm[1, 2]), line_to_tower=int(cm[2, 1]),
        tower_to_background=int(cm[1, 0]), line_to_background=int(cm[2, 0]),
        background_to_tower_rate=ratio(cm[0, 1], gt[0]),
        background_to_line_rate=ratio(cm[0, 2], gt[0]),
        background_to_target_rate=ratio(cm[0, 1] + cm[0, 2], gt[0]),
    )
    for i in (1, 2):
        name = CLASSES[i]
        tp = int(cm[i, i])
        fp, fn = int(pred[i]) - tp, int(gt[i]) - tp
        row.update({
            f"{name}_tp": tp, f"{name}_fp": fp, f"{name}_fn": fn,
            f"{name}_recall": ratio(tp, gt[i]),
            f"{name}_precision": ratio(tp, pred[i]),
            f"{name}_fpr": ratio(fp, valid - gt[i]),
        })
    return row


def grouped_counts(counts):
    """前三类与 other 互斥；Electric 外和全场是额外汇总行。"""
    empty = np.zeros((4, 3), dtype=np.int64)
    total = sum(counts.values(), empty)
    electric = counts.get(200700, empty)
    other = sum((m for code, m in counts.items() if code not in CODES), empty)
    assert np.array_equal(total, other + sum((counts.get(code, empty) for code in CODES), empty))
    return {**{str(code): counts.get(code, empty) for code in CODES},
            "other": other, "outside_200700": total - electric, "all": total}


def confidence_rows(sid, groups):
    rows = []
    for outcome, values in groups.items():
        q25, median, q75, q90 = (float(x) for x in np.quantile(values, [.25, .5, .75, .9])) if len(values) else (None,) * 4
        rows.append(dict(scene=sid, outcome=outcome, count=len(values),
                         mean=float(values.mean(dtype=np.float64)) if len(values) else None,
                         median=median, q25=q25, q75=q75, q90=q90))
    return rows


def plot_confidence(path, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = np.linspace(1 / 3 - 1e-7, 1, 35)
    fig, ax = plt.subplots(figsize=(8.3, 4.7), layout="constrained")
    for (name, values), color, style in zip(groups.items(), ("#156b77", "#b74429"), ("-", "--")):
        assert len(values)
        counts, _ = np.histogram(values, bins)
        assert counts.sum() == len(values)
        ax.stairs(100 * counts / len(values), bins, label=f"{name.capitalize()} (n={len(values):,})",
                  color=color, linestyle=style, linewidth=2)
    ax.set(title="Epoch 3 · Validation confidence", xlabel="Maximum softmax probability",
           ylabel="Points per bin (% within group)", xlim=(1 / 3, 1.005))
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, loc="upper left")
    with path.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=165)
    plt.close(fig)


def error_ids(truth, pred):
    return ERROR_TYPES[np.where(truth == 255, 3, truth), pred]


def save_scene(folder, sid, xyz, truth, pred, probabilities, offset, color_counts):
    """PLY 先用 float64 减去平移量再转 float32，原始行号随顶点保存。"""
    indices = np.arange(len(xyz), dtype=np.uint32)
    with (folder / f"{sid}_predictions.npz").open("xb") as stream:
        np.savez_compressed(
            stream, orig_idx=indices, predicted_label=pred,
            probability_background=probabilities[:, 0], probability_tower=probabilities[:, 1],
            probability_line=probabilities[:, 2], max_confidence=probabilities.max(axis=1),
        )
    ids = error_ids(truth, pred)
    assert np.array_equal(np.bincount(ids, minlength=len(COLORS)), color_counts)
    vertices = np.empty(len(xyz), dtype=[
        ("xyz", "<f4", (3,)), ("rgb", "u1", (3,)), ("orig_idx", "<u4"),
        ("predicted_label", "u1"), ("fine_label", "u1"), ("error_type", "u1"),
    ])
    vertices["xyz"] = xyz.astype(np.float64) - offset
    vertices["rgb"] = COLORS[ids]
    vertices["orig_idx"], vertices["predicted_label"], vertices["fine_label"], vertices["error_type"] = indices, pred, truth, ids
    properties = ("float x", "float y", "float z", "uchar red", "uchar green", "uchar blue",
                  "uint orig_idx", "uchar predicted_label", "uchar fine_label", "uchar error_type")
    with (folder / f"{sid}_errors.ply").open("xb") as stream:
        header = ["ply", "format binary_little_endian 1.0",
                  "comment original_xyz = stored_xyz + offset",
                  "comment offset " + " ".join(format(x, ".17g") for x in offset),
                  f"element vertex {len(vertices)}", *(f"property {p}" for p in properties), "end_header"]
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(stream)


def self_check():
    check_v6_metrics()
    truth = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 255, 0])
    pred = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 1, 2])
    semantic = np.array([200700] * 4 + [200601] * 3 + [200900] * 2 + [-1, 7])
    groups = grouped_counts(source_matrices(semantic, truth, pred))
    cm = groups["all"]
    assert np.array_equal(cm[:3], confusion(truth, pred))
    row = counts_row(cm)
    assert (row["points"], row["valid_points"], row["ignore"]) == (11, 10, 1)
    assert (row["tower_tp"], row["tower_fp"], row["tower_fn"]) == (1, 2, 2)
    assert (row["line_tp"], row["line_fp"], row["line_fn"]) == (1, 3, 2)
    assert row["background_to_line_rate"] == .5 and row["tower_fpr"] == 2 / 7
    assert counts_row(groups["other"])["ignore"] == 1
    assert counts_row(groups["other"])["tower_recall"] is None
    assert error_ids(truth, pred).tolist() == [0, 1, 2, 3, 4, 5, 3, 5, 6, 7, 2]
    stats = confidence_rows("test", {"correct": np.array([.5, .6, .7]), "incorrect": np.array([])})
    assert stats[0]["median"] == .6 and stats[1]["mean"] is None
    print("模拟验收通过：分组汇总、混淆矩阵、Ignore、误检率、颜色和置信度", flush=True)


def summarize(out, data_out, pooled_cm, scene_rows, raw_rows, group_rows, confidence):
    def pct(value):
        return "—" if value is None else f"{value:.2%}"

    lines = [
        "# V6.1-A · RandLA-Net 误识别来源诊断", "",
        f"Epoch 3 总体与逐场景混淆矩阵精确复现。Foreground mIoU 为 {metrics(pooled_cm)['foreground_miou']:.4%}。",
        "仅统计冻结验证场景；人工 Ignore 排除。原始语义编码仅作分组标签。", "",
        "## 各场景错误", "",
        "| 场景 | 背景→Tower | 背景→Line | Tower→Line | Line→Tower | Tower 漏检 | Line 漏检 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in scene_rows:
        keys = ("background_to_tower", "background_to_line", "tower_to_line", "line_to_tower", "tower_fn", "line_fn")
        lines.append(f"| {r['scene']} | " + " | ".join(f"{r[k]:,}" for k in keys) + " |")
    lines.extend(["", "漏检含目标预测为 Background 及 Tower/Line 相互误判。", "",
                  "## 原始类别误检与召回", "",
                  "| 分组 | 背景→Tower | 背景→Line | 背景→目标率 | Tower FPR | Line FPR | Tower Recall | Line Recall |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in [x for x in group_rows if x["scene"] == "ALL_VAL"] + [x for x in raw_rows if x["scene"] == "ALL_VAL"]:
        name = r.get("group", r.get("raw_semantic"))
        values = [pct(r[k]) for k in ("background_to_target_rate", "tower_fpr", "line_fpr", "tower_recall", "line_recall")]
        lines.append(f"| {name} | {r['background_to_tower']:,} | {r['background_to_line']:,} | " + " | ".join(values) + " |")
    lines.extend(["", "`other` 排除 200700、200601、200900。 `outside_200700` 包含所有非 200700 点。",
                  "背景→目标率以真实背景为分母。某类别 FPR 以该类别以外的全部有效点为分母。预测占比以有效点数为分母。", "",
                  "## 最大 Softmax 概率", "",
                  "| 预测 | 点数 | 均值 | 中位数 | Q25 | Q75 | Q90 |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for r in confidence:
        if r["scene"] == "ALL_VAL":
            lines.append(f"| {r['outcome']} | {r['count']:,} | " + " | ".join(pct(r[k]) for k in ("mean", "median", "q25", "q75", "q90")) + " |")
    lines.extend(["", "概率仅作描述性比较，校准和分类阈值均未在本实验中调整。",
                  "![正确与错误预测的最大 Softmax 概率分布](confidence_distribution.png)", "",
                  f"NPZ 与 PLY 保存于 `{data_out}`。PLY 原坐标为存储坐标加 `config.json` 中该场景的平移向量。"])
    with (out / "summary.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def run():
    training, cfg, best = locate_training()
    manifest_path = SPLITS / "split_manifest.json"
    manifest = read_json(manifest_path)
    assert tuple(manifest["splits"]["val"]) == SCENES
    assert not set(SCENES) & (set(manifest["splits"]["train"]) | set(manifest["splits"]["test"]))
    assert sha256(manifest_path) == cfg["split_manifest_sha256"]
    assert (cfg["seed"], cfg["points_per_block"], cfg["input_features"], cfg["precision"]) == (42, N_POINTS, "centered XYZ", "FP32")
    upstream_head = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    assert upstream_head == cfg["upstream_commit"] == COMMIT
    assert not subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain"], text=True).strip()
    for name, expected in cfg["code_sha256"].items():
        assert sha256(V6 / name) == expected, f"V6 文件与历史配置不一致：{name}"
    weight = training / "best.pt"
    archived_path = training / "validation_epoch_003.json"
    archived = read_json(archived_path)
    assert archived["confusion_matrix"] == EXPECTED_CM and archived["foreground_miou"] == best["foreground_miou"]
    assert torch.cuda.is_available(), "需要 CUDA 以复现训练时验证环境"

    # 限定读取的六份 H5，并核对冻结清单中的摘要。
    raw_paths = [RAW / f"{sid}.h5" for sid in SCENES]
    fine_paths = [FINE / f"{sid}.h5" for sid in SCENES]
    frozen = dict(line.strip().split(maxsplit=1)[::-1] for line in (ROOT / "data/manifests/frozen_inputs_v1.sha256").read_text().splitlines())
    h5_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in raw_paths + fine_paths}
    assert all(frozen.get(p) == digest for p, digest in h5_hashes.items())

    sys.path.insert(0, str(UPSTREAM))
    from network.RandLANet import Network

    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checkpoint = torch.load(weight, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 3 and checkpoint["config"] == cfg
    model = Network(SimpleNamespace(**cfg["model"])).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    model.eval()

    scenes = prepare_validation()
    offsets = {sid: xyz[0].astype(np.float64) for sid, xyz, _, _, _ in scenes}
    run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "experiments/randla_v6_1/diagnosis_v6_1a" / run_id
    data_out = ROOT / "data/processed/randla_diagnosis_v6_1" / run_id
    out.mkdir(parents=True, exist_ok=False)
    input_paths = [weight, archived_path, manifest_path, *(training / name for name in ("config.json", "best.json", "history.csv", "result.json"))]
    write_json(out / "config.json", dict(
        run_id=run_id, training_run=str(training), checkpoint_epoch=3, model=cfg["model"],
        dataset_version=manifest["version"], scenes=SCENES, seed=seed, seed_by_scene={s: seed + int(s) for s in SCENES},
        points_per_block=N_POINTS, input_features=cfg["input_features"], precision=cfg["precision"],
        upstream_commit=upstream_head, upstream_remote=cfg["upstream_remote"],
        code_sha256={**cfg["code_sha256"], Path(__file__).name: sha256(Path(__file__))},
        input_sha256={**h5_hashes, **{str(p.relative_to(ROOT)): sha256(p) for p in input_paths}},
        output_data_directory=str(data_out), ply_offset={s: x.tolist() for s, x in offsets.items()},
        ply_error_types={i: {"name": name, "rgb": COLORS[i].tolist()} for i, name in enumerate(COLOR_NAMES)},
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        numpy=np.__version__, h5py=h5py.__version__, python=sys.version.split()[0],
        scoring="每个原始索引覆盖一次；精标 255 不计分；预测为 logits argmax",
        alignment="坐标、原始语义及实例逐行一致；以 H5 行号作为原始索引",
        test_data_used=False, optimizer_steps=0,
    ))
    print(f"轻量输出目录：{out}", flush=True)

    scene_data, scored = {}, {}
    for sid, xyz, truth, blocks, masks in scenes:
        semantic = read_semantic(sid, len(xyz))
        pred, probabilities = infer_scene(model, sid, xyz, blocks, masks)
        cm = confusion(truth, pred)
        assert int(cm.sum()) == int((truth != 255).sum())
        scored[sid] = cm
        scene_data[sid] = (xyz, truth, semantic, pred, probabilities)
    pooled = sum(scored.values(), np.zeros((3, 3), dtype=np.int64))
    matrices = {**scored, "ALL_VAL": pooled}
    expected = {s: archived["by_scene"][s]["confusion_matrix"] for s in SCENES}
    expected["ALL_VAL"] = archived["confusion_matrix"]
    checks = {sid: dict(expected=expected[sid], actual=cm.tolist(), delta=(cm - expected[sid]).tolist(),
                        exact_match=np.array_equal(cm, expected[sid])) for sid, cm in matrices.items()}
    passed = all(check["exact_match"] for check in checks.values())
    write_json(out / "reproduction_check.json", dict(
        status="PASS" if passed else "FAIL", checkpoint_epoch=3, comparisons=checks,
        actual_foreground_miou=metrics(pooled)["foreground_miou"],
        coverage={sid: dict(scored_once=len(xyz), ignored=int((truth == 255).sum()))
                  for sid, (xyz, truth, _, _, _) in scene_data.items()},
        **({} if passed else {"investigation": {
            "source_hashes": "训练代码、冻结划分及六份 H5 的哈希已匹配",
            "checkpoint_and_environment": "检查点 Epoch、配置、上游提交已匹配；实际环境见 config.json",
            "next_check": "比较归档与实际 PyTorch/CUDA 环境并重新执行原 evaluate 入口；本批关闭后续诊断",
        }}),
    ))
    if not passed:
        print(json.dumps({s: x["delta"] for s, x in checks.items() if not x["exact_match"]}, ensure_ascii=False))
        write_json(out / "result.json", dict(status="FAIL", reason="未精确复现 Epoch 3 混淆矩阵", optimizer_steps=0))
        raise SystemExit("混淆矩阵有差异，已停止错误来源分析和大型文件导出")

    # 只有原评估完全匹配后，才计算错误来源和保存逐点产物。
    data_out.mkdir(parents=True, exist_ok=False)
    all_counts, by_scene, conf_groups = {}, {}, {}
    for sid, (xyz, truth, semantic, pred, probabilities) in scene_data.items():
        counts = source_matrices(semantic, truth, pred)
        matrix = grouped_counts(counts)["all"]
        assert np.array_equal(matrix[:3], scored[sid])
        by_scene[sid] = counts
        for code, cm in counts.items():
            all_counts[code] = all_counts.get(code, np.zeros((4, 3), dtype=np.int64)) + cm
        max_conf = probabilities.max(axis=1)
        valid = truth != 255
        matches = pred == truth
        conf_groups[sid] = {"correct": max_conf[valid & matches], "incorrect": max_conf[valid & ~matches]}
        color_counts = np.bincount(ERROR_TYPES.ravel(), weights=matrix.ravel(), minlength=len(COLORS))
        save_scene(data_out, sid, xyz, truth, pred, probabilities, offsets[sid], color_counts)
    assert np.array_equal(grouped_counts(all_counts)["all"][:3], pooled)
    by_scene["ALL_VAL"] = all_counts
    conf_groups["ALL_VAL"] = {key: np.concatenate([conf_groups[s][key] for s in SCENES])
                              for key in ("correct", "incorrect")}
    assert [len(v) for v in conf_groups["ALL_VAL"].values()] == [int(np.trace(pooled)), int(pooled.sum() - np.trace(pooled))]

    raw_rows = [dict(scene=s, raw_semantic=c, **counts_row(m)) for s, counts in by_scene.items()
                for c, m in sorted(counts.items())]
    group_rows = [dict(scene=s, group=g, **counts_row(m)) for s, counts in by_scene.items()
                  for g, m in grouped_counts(counts).items()]
    scene_rows = []
    for sid, counts in by_scene.items():
        m = grouped_counts(counts)["all"]
        scores = metrics(m[:3])
        scene_rows.append(dict(scene=sid, **counts_row(m), oa=scores["oa"], miou=scores["miou"],
                               foreground_miou=scores["foreground_miou"],
                               **{f"{name.lower()}_iou": v["iou"] for name, v in scores["classes"].items()}))
    confidence = [row for sid, groups in conf_groups.items() for row in confidence_rows(sid, groups)]
    write_csv(out / "scene_metrics.csv", scene_rows)
    write_csv(out / "confusion_by_raw_semantic.csv", raw_rows)
    write_csv(out / "error_source_summary.csv", group_rows)
    write_csv(out / "confidence_statistics.csv", confidence)
    plot_confidence(out / "confidence_distribution.png", conf_groups["ALL_VAL"])
    summarize(out, data_out, pooled, scene_rows, raw_rows, group_rows, confidence)
    write_json(out / "result.json", dict(
        status="PASS", checkpoint_epoch=3, exact_reproduction=True, metrics=metrics(pooled),
        output_experiment_directory=str(out), output_data_directory=str(data_out),
        scenes=SCENES, test_data_used=False, optimizer_steps=0,
    ))
    print(f"诊断通过：{out}\n逐点文件：{data_out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="仅运行模拟数据验收，不打开真实数据")
    args = parser.parse_args()
    self_check()
    if not args.self_check:
        run()

