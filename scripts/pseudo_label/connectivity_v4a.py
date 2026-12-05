
"""
V4-A：跨类别导线连通分量约束实验

原始200700导线预测保持不变。
仅对200601、200900的导线预测进行空间筛选。
精细标签只用于验证评价。
"""

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ==========================================
# 1. 路径和参数
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

FEATURE_DIR = (
    PROJECT / "data/processed/geometry_pilot_v1"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = (
    PROJECT / "experiments/connectivity_v4a"
    / RUN_ID
)

sys.path.insert(
    0, str(PROJECT / "scripts/geometry")
)

from extract_features import compute_features

RADII = [0.5, 1.0, 2.0]
MIN_POINTS = 8
MIN_SPAN = 2.0
K = 64
BATCH_SIZE = 4096
WORKERS = 4

manifest = json.loads(
    (PROJECT / "data/processed/splits_v1/"
     "split_manifest.json").read_text()
)

SCENES = manifest["splits"]["val"]

assert not (
    set(SCENES) & set(manifest["splits"]["test"])
)

metric_rows = []
component_rows = []


# ==========================================
# 2. 导线几何判别规则
# ==========================================

def predict_line(features):

    L, P, S, V, H, R = features.T

    return (
        (L >= 0.80)
        & (P <= 0.15)
        & (V <= 0.20)
        & np.isfinite(features).all(axis=1)
    )


# ==========================================
# 3. 候选点KNN导线预测
# ==========================================

def candidate_prediction(xyz, query_mask):

    pred = np.zeros(len(xyz), dtype=bool)

    if len(xyz) < K:
        return pred

    tree = cKDTree(xyz)

    query_idx = np.flatnonzero(query_mask)

    for start in range(
        0, len(query_idx), BATCH_SIZE
    ):

        batch = query_idx[
            start:start + BATCH_SIZE
        ]

        distances, neighbors = tree.query(
            xyz[batch],
            k=K,
            workers=WORKERS
        )

        features = compute_features(
            xyz[neighbors], distances
        )

        pred[batch] = predict_line(features)

    return pred


# ==========================================
# 4. 连通分量构建与筛选
# ==========================================

def connectivity_filter(
    xyz, proposal, radius, truth, sid
):

    selected = np.flatnonzero(proposal)

    kept = np.zeros(len(xyz), dtype=bool)

    if not len(selected):
        return kept

    points = xyz[selected]

    tree = cKDTree(points)

    # 距离小于radius的点之间建立连接
    pairs = tree.query_pairs(
        radius,
        output_type="ndarray"
    )

    graph = coo_matrix(
        (
            np.ones(len(pairs), dtype=np.uint8),
            (pairs[:, 0], pairs[:, 1])
        ),
        shape=(len(points), len(points))
    ).tocsr()

    n_components, component_ids = (
        connected_components(
            graph,
            directed=False
        )
    )

    accepted = 0

    for cid in range(n_components):

        local = np.flatnonzero(
            component_ids == cid
        )

        original = selected[local]

        group = points[local]

        count = len(group)

        # 水平包围盒对角线
        # 是空间跨度代理量，不是实际导线长度
        span = float(
            np.linalg.norm(
                np.ptp(group[:, :2], axis=0)
            )
        )

        # 筛选仅依赖几何信息
        passed = (
            count >= MIN_POINTS
            and span >= MIN_SPAN
        )

        if passed:
            kept[original] = True
            accepted += 1

        # 精细标签仅用于事后诊断
        labels = truth[original]

        tp = int(np.sum(labels == 2))

        fp = int(np.sum(
            (labels != 2) & (labels != 255)
        ))

        component_rows.append({
            "scene": sid,
            "radius": radius,
            "component_id": cid,
            "point_count": count,
            "horizontal_span": span,
            "accepted": passed,
            "true_line": tp,
            "false_line": fp,
            "truth_ignore": int(
                np.sum(labels == 255)
            )
        })

    print(
        f"Radius={radius:.1f}m "
        f"连通分量={n_components} "
        f"保留分量={accepted} "
        f"保留点数={kept.sum()}"
    )

    return kept


# ==========================================
# 5. 评价指标
# ==========================================

def divide(a, b):
    return a / b if b else float("nan")


def evaluate(pred, truth, mask):

    valid = mask & (truth != 255)

    tp = int(np.sum(
        valid & pred & (truth == 2)
    ))

    fp = int(np.sum(
        valid & pred & (truth != 2)
    ))

    fn = int(np.sum(
        valid & ~pred & (truth == 2)
    ))

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(
            2 * tp, 2 * tp + fp + fn
        )
    }


# ==========================================
# 6. 运行验证集实验
# ==========================================

for sid in SCENES:

    print(f"\n========== {sid} ==========")

    with h5py.File(
        RAW / f"{sid}.h5", "r"
    ) as f:

        raw_xyz = f["coords"][:]

        raw_sem = (
            f["semantics"][:].reshape(-1)
        )

    # 复用原有Full K64特征
    with np.load(
        FEATURE_DIR / f"{sid}_features.npz",
        allow_pickle=False
    ) as data:

        idx = data["orig_idx"]
        semantic = data["semantic"]
        truth = data["fine_labels"]

        scales = data["scales"]
        k_idx = np.where(scales == K)[0][0]

        full_features = (
            data["features"][:, k_idx, :]
        )

    assert np.array_equal(
        semantic, raw_sem[idx]
    )

    assert np.array_equal(
        idx,
        np.flatnonzero(
            np.isin(
                raw_sem,
                [200700, 200601, 200900]
            )
        )
    )

    xyz = raw_xyz[idx]

    electric = semantic == 200700

    other = np.isin(
        semantic, [200601, 200900]
    )

    # 原始Full导线预测
    full = predict_line(full_features)

    # 原始Electric中的导线保持不变
    core = full & electric

    # 仅计算跨类别导线预测
    proposal = candidate_prediction(
        xyz, other
    )

    hybrid = core | proposal

    predictions = {
        "CoreOnly": core,
        "Full": full,
        "SemanticAware": hybrid
    }

    # V4-A连通分量约束
    for radius in RADII:

        filtered = connectivity_filter(
            xyz, proposal, radius, truth, sid
        )

        name = f"V4A_R{radius:.1f}"

        predictions[name] = core | filtered

    scopes = {
        "all_candidates": np.ones(
            len(xyz), dtype=bool
        ),
        "electric_only": electric,
        "other_candidates": other
    }

    for method, pred in predictions.items():

        for scope, mask in scopes.items():

            result = evaluate(
                pred, truth, mask
            )

            metric_rows.append({
                "scene": sid,
                "method": method,
                "scope": scope,
                **result
            })

            if scope == "other_candidates":

                print(
                    f"{method:<16} "
                    f"TP={result['tp']:<5} "
                    f"FP={result['fp']:<6} "
                    f"P={result['precision']:.2%} "
                    f"R={result['recall']:.2%} "
                    f"F1={result['f1']:.2%}"
                )


# ==========================================
# 7. 检查V3-B基线复现
# ==========================================

expected = {
    "0923": (251, 1341),
    "1116": (45880, 836),
    "2428": (2178, 266)
}

for row in metric_rows:

    if (
        row["method"] == "SemanticAware"
        and row["scope"] == "all_candidates"
    ):

        assert (
            row["tp"], row["fp"]
        ) == expected[row["scene"]], row

print("\nV3-B基线复现: PASS")


# ==========================================
# 8. 汇总总体指标
# ==========================================

summary_rows = []

methods = list(dict.fromkeys(
    r["method"] for r in metric_rows
))

for scope in [
    "all_candidates",
    "other_candidates",
    "electric_only"
]:

    print(f"\n========== {scope} ==========")

    for method in methods:

        selected = [
            r for r in metric_rows
            if r["method"] == method
            and r["scope"] == scope
        ]

        tp = sum(r["tp"] for r in selected)
        fp = sum(r["fp"] for r in selected)
        fn = sum(r["fn"] for r in selected)

        p = divide(tp, tp + fp)
        r = divide(tp, tp + fn)

        f1 = divide(
            2 * tp, 2 * tp + fp + fn
        )

        recalls = [
            x["recall"] for x in selected
            if np.isfinite(x["recall"])
        ]

        macro_r = (
            float(np.mean(recalls))
            if recalls else float("nan")
        )

        summary_rows.append({
            "method": method,
            "scope": scope,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": p,
            "recall": r,
            "f1": f1,
            "macro_recall": macro_r
        })

        print(
            f"{method:<16} "
            f"TP={tp:<6} FP={fp:<6} "
            f"P={p:.2%} R={r:.2%} "
            f"F1={f1:.2%} "
            f"Macro_R={macro_r:.2%}"
        )


# ==========================================
# 9. 独立保存实验结果
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)


def save_csv(name, rows):

    if not rows:
        return

    path = OUT / name

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


save_csv("scene_metrics.csv", metric_rows)

save_csv("summary_metrics.csv", summary_rows)

save_csv(
    "component_statistics.csv",
    component_rows
)

config = {
    "run_id": RUN_ID,
    "dataset_version": manifest["version"],
    "validation_scenes": SCENES,
    "radii": RADII,
    "min_points": MIN_POINTS,
    "min_horizontal_span": MIN_SPAN,
    "knn_scale": K,
    "line_rule": {
        "linearity_min": 0.80,
        "planarity_max": 0.15,
        "verticality_max": 0.20
    },
    "filter_scope": [200601, 200900],
    "test_data_used": False
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

print("\n========== V4-A实验完成 ==========")
print("输出目录:", OUT)
