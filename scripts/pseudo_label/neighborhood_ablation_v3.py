
"""
V3-A：不同邻域构建方式对照实验

比较：
1. Full KNN：完整场景近邻
2. Candidate KNN：候选点近邻
3. SameSemantic KNN：同原始语义类别近邻

保持V1导线几何判别规则不变。
人工精细标签仅用于验证评价和邻域诊断。
"""

import csv
import json
import sys
import subprocess
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


# ==========================================
# 1. 路径与实验配置
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

FINE = PROJECT / "data/processed/fine_labeled_v1"
SPLITS = PROJECT / "data/processed/splits_v1"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = (
    PROJECT / "experiments/neighborhood_ablation_v3"
    / RUN_ID
)

# 复用之前的PCA计算函数
sys.path.insert(
    0, str(PROJECT / "scripts/geometry")
)

from extract_features import compute_features


SCALES = [16, 32, 64]
BATCH_SIZE = 4096
WORKERS = 4

CANDIDATE_LABELS = [200700, 200601, 200900]

METHODS = [
    "Full",
    "Candidate",
    "SameSemantic"
]

LINE_RULE = {
    "linearity_min": 0.80,
    "planarity_max": 0.15,
    "verticality_max": 0.20
}

FEATURE_NAMES = [
    "linearity",
    "planarity",
    "scattering",
    "verticality",
    "height_range",
    "neighbor_radius"
]


# ==========================================
# 2. 保持V1的导线判别规则
# ==========================================

def predict_line(features):

    L, P, S, V, H, R = features.T

    valid = np.isfinite(features).all(axis=1)

    return (
        (L >= LINE_RULE["linearity_min"])
        & (P <= LINE_RULE["planarity_max"])
        & (V <= LINE_RULE["verticality_max"])
        & valid
    )


# ==========================================
# 3. 不同邻域构建方式
# ==========================================

def extract_neighborhood_features(
    xyz, semantic, idx, fine, method
):

    n = len(idx)
    source = semantic[idx]

    features = np.full(
        (n, len(SCALES), 6),
        np.nan,
        dtype=np.float32
    )

    # 仅用于评价真实导线的邻域纯度
    # 不参与几何特征计算或分类
    purity = np.full(
        (n, len(SCALES)),
        np.nan,
        dtype=np.float32
    )

    if method == "Full":

        groups = [
            (np.arange(n), None)
        ]

    elif method == "Candidate":

        groups = [
            (np.arange(n), idx)
        ]

    elif method == "SameSemantic":

        groups = []

        for label in CANDIDATE_LABELS:

            positions = np.flatnonzero(
                source == label
            )

            if len(positions) == 0:
                continue

            pool = idx[positions]

            groups.append(
                (positions, pool)
            )

    else:
        raise ValueError(method)

    for positions, pool in groups:

        search_xyz = (
            xyz if pool is None else xyz[pool]
        )

        # 不足指定近邻数量时，不强行补足
        eligible = [
            (j, k)
            for j, k in enumerate(SCALES)
            if k <= len(search_xyz)
        ]

        if not eligible:
            continue

        tree = cKDTree(search_xyz)

        max_k = max(k for j, k in eligible)

        for start in range(
            0, len(positions), BATCH_SIZE
        ):

            batch = positions[
                start:start + BATCH_SIZE
            ]

            distances, neighbors = tree.query(
                xyz[idx[batch]],
                k=max_k,
                workers=WORKERS
            )

            if pool is None:
                original_neighbors = neighbors
            else:
                original_neighbors = pool[neighbors]

            # 精细标签仅用于事后诊断
            true_line = fine[idx[batch]] == 2

            for j, k in eligible:

                ids = original_neighbors[:, :k]

                local_xyz = xyz[ids]

                features[batch, j, :] = (
                    compute_features(
                        local_xyz,
                        distances[:, :k]
                    )
                )

                if true_line.any():

                    neighbor_labels = fine[
                        ids[true_line]
                    ]

                    purity[batch[true_line], j] = (
                        np.mean(
                            neighbor_labels == 2,
                            axis=1
                        )
                    )

        del tree

    return features, purity


# ==========================================
# 4. 评价导线识别结果
# ==========================================

def divide(a, b):

    return float(a / b) if b else np.nan


def evaluate(
    prediction, truth, mask, feature_valid
):

    valid = mask & (truth != 255)

    p = prediction[valid]
    t = truth[valid]

    tp = int(np.sum(p & (t == 2)))
    fp = int(np.sum(p & (t != 2)))
    fn = int(np.sum(~p & (t == 2)))

    return {
        "actual": tp + fn,
        "predicted": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fp_background": int(
            np.sum(p & (t == 0))
        ),
        "fp_tower": int(
            np.sum(p & (t == 1))
        ),
        "invalid_features": int(
            np.sum(valid & ~feature_valid)
        ),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
        "f1": divide(
            2 * tp, 2 * tp + fp + fn
        )
    }


# ==========================================
# 5. 读取数据集划分
# ==========================================

manifest = json.loads(
    (SPLITS / "split_manifest.json").read_text()
)

scenes = manifest["splits"]["val"]

assert not (
    set(scenes) & set(manifest["splits"]["test"])
)

metric_rows = []
diagnostic_rows = []


# ==========================================
# 6. 运行三个验证场景
# ==========================================

for sid in scenes:

    print(f"\n========== {sid} ==========")

    with h5py.File(RAW / f"{sid}.h5", "r") as f:

        xyz = f["coords"][:]
        semantic = f["semantics"][:].reshape(-1)

    with h5py.File(FINE / f"{sid}.h5", "r") as f:

        fine = f["fine_labels"][:].reshape(-1)

    assert len(xyz) == len(semantic) == len(fine)
    assert np.isfinite(xyz).all()

    idx = np.flatnonzero(
        np.isin(semantic, CANDIDATE_LABELS)
    )

    source = semantic[idx]
    truth = fine[idx]

    scopes = {
        "electric_only": source == 200700,

        "other_candidates": np.isin(
            source, [200601, 200900]
        ),

        "all_candidates": np.ones(
            len(idx), dtype=bool
        )
    }

    print("完整场景点数:", len(xyz))
    print("候选点数:", len(idx))

    for method in METHODS:

        print(f"\n正在计算 {method} KNN...")

        features, purity = (
            extract_neighborhood_features(
                xyz, semantic, idx, fine, method
            )
        )

        for j, k in enumerate(SCALES):

            values = features[:, j, :]

            prediction = predict_line(values)

            feature_valid = np.isfinite(
                values
            ).all(axis=1)

            # 分候选范围统计评价结果
            for scope, mask in scopes.items():

                result = evaluate(
                    prediction,
                    truth,
                    mask,
                    feature_valid
                )

                metric_rows.append({
                    "scene": sid,
                    "method": method,
                    "scale": k,
                    "scope": scope,
                    **result
                })

            # 真实导线的邻域诊断
            mask = (truth == 2) & feature_valid

            line_features = values[mask]

            if len(line_features):

                medians = np.median(
                    line_features, axis=0
                )

                diag = {
                    "scene": sid,
                    "method": method,
                    "scale": k,
                    "valid_line_count": int(
                        mask.sum()
                    ),
                    "line_neighbor_purity_median": float(
                        np.nanmedian(purity[mask, j])
                    )
                }

                for name, value in zip(
                    FEATURE_NAMES, medians
                ):

                    diag[name] = float(value)

                diagnostic_rows.append(diag)

                print(
                    f"{method:<14} K={k:<3} "
                    f"L={medians[0]:.4f} "
                    f"P={medians[1]:.4f} "
                    f"Purity="
                    f"{diag['line_neighbor_purity_median']:.2%}"
                )

            result = metric_rows[-1]

            print(
                f"  TP={result['tp']} "
                f"FP={result['fp']} "
                f"P={result['precision']:.2%} "
                f"R={result['recall']:.2%}"
            )

        del features, purity


# ==========================================
# 7. 确认V1-K64基线复现
# ==========================================

expected = {
    "0923": 17,
    "1116": 45880,
    "2428": 2178
}

for row in metric_rows:

    if (
        row["method"] == "Full"
        and row["scale"] == 64
        and row["scope"] == "all_candidates"
    ):

        assert row["tp"] == expected[row["scene"]], (
            f"V1基线复现异常: {row}"
        )

print("\nV1-K64基线复现: PASS")


# ==========================================
# 8. 汇总总体指标和场景平均指标
# ==========================================

summary_rows = []

for method in METHODS:

    for k in SCALES:

        for scope in [
            "electric_only",
            "other_candidates",
            "all_candidates"
        ]:

            selected = [
                r for r in metric_rows
                if r["method"] == method
                and r["scale"] == k
                and r["scope"] == scope
            ]

            tp = sum(r["tp"] for r in selected)
            fp = sum(r["fp"] for r in selected)
            fn = sum(r["fn"] for r in selected)

            recalls = [
                r["recall"] for r in selected
                if np.isfinite(r["recall"])
            ]

            summary_rows.append({
                "method": method,
                "scale": k,
                "scope": scope,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": divide(tp, tp + fp),
                "recall": divide(tp, tp + fn),
                "f1": divide(
                    2 * tp, 2 * tp + fp + fn
                ),
                "macro_recall": (
                    float(np.mean(recalls))
                    if recalls else np.nan
                )
            })


# ==========================================
# 9. 保存实验结果
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)


def save_csv(name, rows):

    path = OUT / name

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("已保存:", path)


save_csv("scene_metrics.csv", metric_rows)

save_csv(
    "line_neighborhood_diagnostics.csv",
    diagnostic_rows
)

save_csv("summary_metrics.csv", summary_rows)


def git_info(args):

    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=PROJECT,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        return None


config = {
    "run_id": RUN_ID,
    "dataset_version": manifest["version"],
    "validation_scenes": scenes,
    "methods": METHODS,
    "scales": SCALES,
    "candidate_labels": CANDIDATE_LABELS,
    "line_rule": LINE_RULE,
    "batch_size": BATCH_SIZE,
    "workers": WORKERS,
    "git_commit": git_info(["rev-parse", "HEAD"]),
    "git_status": git_info(["status", "--short"])
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)


# ==========================================
# 10. 打印关键实验结果
# ==========================================

print("\n========== 0923 导线识别结果 ==========")

for r in metric_rows:

    if (
        r["scene"] == "0923"
        and r["scope"] == "all_candidates"
    ):

        print(
            f"{r['method']:<14} "
            f"K={r['scale']:<3} "
            f"TP={r['tp']:<5} "
            f"FP={r['fp']:<6} "
            f"P={r['precision']:.2%} "
            f"R={r['recall']:.2%} "
            f"F1={r['f1']:.2%}"
        )


print("\n========== 全部验证场景 ==========")

for r in summary_rows:

    if r["scope"] != "all_candidates":
        continue

    print(
        f"{r['method']:<14} "
        f"K={r['scale']:<3} "
        f"P={r['precision']:.2%} "
        f"R={r['recall']:.2%} "
        f"F1={r['f1']:.2%} "
        f"Macro_R={r['macro_recall']:.2%}"
    )


print("\n========== V3邻域对照实验完成 ==========")
print("输出目录:", OUT)
