
"""
V3-B：语义类别自适应邻域评价
以及0923导线伪标签错误空间诊断

不修改V1、V2和V3-A实验结果。
仅使用验证集。
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


# ==========================================
# 1. 实验路径
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

FINE = PROJECT / "data/processed/fine_labeled_v1"

PREVIOUS = (
    PROJECT
    / "experiments/neighborhood_ablation_v3"
    / "20261205_194615_469157"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = (
    PROJECT / "experiments/neighborhood_v3b"
    / RUN_ID
)

VIS = (
    PROJECT / "data/processed/v3b_visualization"
    / RUN_ID
)

OUT.mkdir(parents=True, exist_ok=False)
VIS.mkdir(parents=True, exist_ok=False)

sys.path.insert(
    0, str(PROJECT / "scripts/geometry")
)

from extract_features import compute_features

manifest = json.loads(
    (PROJECT / "data/processed/splits_v1/"
     "split_manifest.json").read_text()
)

SCENES = manifest["splits"]["val"]

assert "0923" in SCENES

assert not (
    set(SCENES)
    & set(manifest["splits"]["test"])
)


# ==========================================
# 2. 读取V3-A实验统计
# ==========================================

with (PREVIOUS / "scene_metrics.csv").open(
    encoding="utf-8-sig"
) as f:
    previous_rows = list(csv.DictReader(f))


def get_row(scene, method, scope):

    matches = [
        r for r in previous_rows
        if r["scene"] == scene
        and r["method"] == method
        and int(r["scale"]) == 64
        and r["scope"] == scope
    ]

    assert len(matches) == 1

    return matches[0]


def divide(a, b):

    return a / b if b else float("nan")


def metrics(tp, fp, fn):

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(2 * tp, 2 * tp + fp + fn)
    }


# ==========================================
# 3. 混合邻域评价
# ==========================================

methods = [
    "Full",
    "Candidate",
    "SemanticAware"
]

rows = []

for sid in SCENES:

    for method in methods:

        if method == "SemanticAware":

            selected = [
                get_row(
                    sid, "Full", "electric_only"
                ),
                get_row(
                    sid, "Candidate", "other_candidates"
                )
            ]

        else:

            selected = [
                get_row(sid, method, "all_candidates")
            ]

        tp = sum(int(r["tp"]) for r in selected)
        fp = sum(int(r["fp"]) for r in selected)
        fn = sum(int(r["fn"]) for r in selected)

        result = metrics(tp, fp, fn)

        rows.append({
            "scene": sid,
            "method": method,
            **result
        })

        print(
            f"{sid} {method:<15} "
            f"TP={tp:<6} FP={fp:<6} "
            f"P={result['precision']:.2%} "
            f"R={result['recall']:.2%} "
            f"F1={result['f1']:.2%}"
        )


# ==========================================
# 4. 总体及场景平均评价
# ==========================================

summary = []

print("\n========== 总体评价 ==========")

for method in methods:

    selected = [
        r for r in rows
        if r["method"] == method
    ]

    tp = sum(r["tp"] for r in selected)
    fp = sum(r["fp"] for r in selected)
    fn = sum(r["fn"] for r in selected)

    result = metrics(tp, fp, fn)

    macro_recall = np.nanmean([
        r["recall"] for r in selected
    ])

    macro_f1 = np.nanmean([
        r["f1"] for r in selected
    ])

    summary.append({
        "method": method,
        **result,
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1)
    })

    print(
        f"{method:<15} "
        f"P={result['precision']:.2%} "
        f"R={result['recall']:.2%} "
        f"F1={result['f1']:.2%} "
        f"Macro_R={macro_recall:.2%} "
        f"Macro_F1={macro_f1:.2%}"
    )


def save_csv(path, records):

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


save_csv(OUT / "scene_metrics.csv", rows)
save_csv(OUT / "summary_metrics.csv", summary)


# ==========================================
# 5. 0923导线错误空间诊断
# ==========================================

print("\n========== 0923错误点云提取 ==========")

sid = "0923"

with h5py.File(RAW / f"{sid}.h5", "r") as f:

    xyz = f["coords"][:]
    sem = f["semantics"][:].reshape(-1)

with h5py.File(FINE / f"{sid}.h5", "r") as f:

    fine = f["fine_labels"][:].reshape(-1)

assert len(xyz) == len(sem) == len(fine)

idx = np.flatnonzero(
    np.isin(sem, [200700, 200601, 200900])
)

candidate_xyz = xyz[idx]

tree = cKDTree(candidate_xyz)

prediction = np.zeros(len(idx), dtype=bool)

for start in range(0, len(idx), 4096):

    end = min(start + 4096, len(idx))

    distances, neighbors = tree.query(
        candidate_xyz[start:end],
        k=64,
        workers=4
    )

    features = compute_features(
        candidate_xyz[neighbors],
        distances
    )

    L, P, S, V, H, R = features.T

    prediction[start:end] = (
        (L >= 0.80)
        & (P <= 0.15)
        & (V <= 0.20)
        & np.isfinite(features).all(axis=1)
    )


# ==========================================
# 6. 区分TP、FP和FN
# ==========================================

truth = fine[idx]
valid = truth != 255

tp = prediction & (truth == 2) & valid
fp = prediction & (truth != 2) & valid
fn = (~prediction) & (truth == 2) & valid

print("TP:", tp.sum())
print("FP:", fp.sum())
print("FN:", fn.sum())

# 确认复现V3-A实验
assert int(tp.sum()) == 251
assert int(fp.sum()) == 1341
assert int(fn.sum()) == 468

print("Candidate K64复现: PASS")

error_mask = tp | fp | fn

selected_idx = idx[error_mask]

# diagnostic:
# 1 = TP
# 2 = FP
# 3 = FN

diagnostic = np.zeros(
    len(idx), dtype=np.uint8
)

diagnostic[tp] = 1
diagnostic[fp] = 2
diagnostic[fn] = 3

diag = diagnostic[error_mask]


# ==========================================
# 7. 导出诊断PLY
# ==========================================

data = np.empty(
    len(selected_idx),
    dtype=[
        ("x", "<f8"),
        ("y", "<f8"),
        ("z", "<f8"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("semantic", "<i4"),
        ("fine_label", "<i4"),
        ("diagnostic", "<i4"),
        ("orig_idx", "<i4")
    ]
)

data["x"] = xyz[selected_idx, 0]
data["y"] = xyz[selected_idx, 1]
data["z"] = xyz[selected_idx, 2]

colors = {
    1: (40, 220, 80),      # TP: 绿色
    2: (255, 45, 45),      # FP: 红色
    3: (255, 210, 30)      # FN: 黄色
}

for label, color in colors.items():

    mask = diag == label

    data["red"][mask] = color[0]
    data["green"][mask] = color[1]
    data["blue"][mask] = color[2]

data["semantic"] = sem[selected_idx]
data["fine_label"] = fine[selected_idx]
data["diagnostic"] = diag
data["orig_idx"] = selected_idx

path = VIS / "0923_candidate_K64_diagnosis.ply"

header = (
    "ply\n"
    "format binary_little_endian 1.0\n"
    f"element vertex {len(data)}\n"
    "property double x\n"
    "property double y\n"
    "property double z\n"
    "property uchar red\n"
    "property uchar green\n"
    "property uchar blue\n"
    "property int semantic\n"
    "property int fine_label\n"
    "property int diagnostic\n"
    "property int orig_idx\n"
    "end_header\n"
)

with path.open("wb") as f:

    f.write(header.encode("ascii"))
    data.tofile(f)


# ==========================================
# 8. 保存实验配置
# ==========================================

config = {
    "run_id": RUN_ID,
    "dataset_version": manifest["version"],
    "validation_scenes": SCENES,
    "previous_experiment": str(PREVIOUS),
    "scale": 64,
    "semantic_aware": {
        "200700": "Full",
        "200601": "Candidate",
        "200900": "Candidate"
    },
    "line_rule": {
        "linearity_min": 0.8,
        "planarity_max": 0.15,
        "verticality_max": 0.2
    },
    "diagnostic_scene": "0923",
    "diagnostic_ply": str(path),
    "test_data_used": False
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

print("\n========== V3-B实验完成 ==========")

print("统计结果:", OUT)
print("可视化文件:", path)
