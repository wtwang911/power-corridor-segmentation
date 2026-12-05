
"""
V2：语义先验约束与杆塔几何补充实验

V1-K64：原始基线
V2-A：Tower原始语义约束
V2-B：Tower几何补充

仅使用验证集进行参数研究。
"""

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np


# ==========================================
# 1. 实验配置
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT / "data/processed/geometry_pilot_v1"
)

SPLITS = PROJECT / "data/processed/splits_v1"

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUT = (
    PROJECT / "experiments/pseudo_label_v2"
    / RUN_ID
)

CLASSES = {
    0: "Background",
    1: "Tower",
    2: "Line"
}

IGNORE = 255

CONFIG = {
    "scale": 64,
    "tower_source": 200700,
    "expand_height": 1.5,
    "expand_verticality": 0.4,
    "expand_scattering": 0.12,
    "expand_ignore_only": True
}


# ==========================================
# 2. V1原始基线
# ==========================================

def classify_v1(features):

    L, P, S, V, H, R = features.T

    valid = np.isfinite(features).all(axis=1)

    pred = np.full(
        len(features), IGNORE, dtype=np.uint8
    )

    background = (
        (P >= 0.65)
        & (V <= 0.20)
        & (H <= 0.45)
        & valid
    )

    tower = (
        (L >= 0.45)
        & (V >= 0.80)
        & (H >= 1.00)
        & valid
    )

    line = (
        (L >= 0.80)
        & (P <= 0.15)
        & (V <= 0.20)
        & valid
    )

    pred[background] = 0
    pred[tower] = 1
    pred[line] = 2

    return pred


# ==========================================
# 3. V2-A：Tower语义先验约束
# ==========================================

def classify_v2a(features, semantic):

    pred = classify_v1(features)

    # 原始Electric之外的Tower预测
    # 暂时归入Ignore，而不是直接判为背景
    rejected = (
        (pred == 1)
        & (semantic != CONFIG["tower_source"])
    )

    pred[rejected] = IGNORE

    return pred


# ==========================================
# 4. V2-B：复杂杆塔几何补充
# ==========================================

def classify_v2b(features, semantic):

    pred = classify_v2a(features, semantic)

    L, P, S, V, H, R = features.T

    valid = np.isfinite(features).all(axis=1)

    # 只补充尚未获得有效伪标签的点
    # 不覆盖已经识别的Line和Background
    recover_tower = (
        (pred == IGNORE)
        & (semantic == CONFIG["tower_source"])
        & (H >= CONFIG["expand_height"])
        & (
            (V >= CONFIG["expand_verticality"])
            | (S >= CONFIG["expand_scattering"])
        )
        & valid
    )

    pred[recover_tower] = 1

    return pred


# ==========================================
# 5. 评价指标
# ==========================================

def divide(a, b):
    return float(a / b) if b else float("nan")


def evaluate(y_true, y_pred):

    valid = y_true != IGNORE

    y_true = y_true[valid]
    y_pred = y_pred[valid]

    coverage = divide(
        np.sum(y_pred != IGNORE), len(y_true)
    )

    rows = []

    for label, name in CLASSES.items():

        tp = int(np.sum(
            (y_true == label)
            & (y_pred == label)
        ))

        fp = int(np.sum(
            (y_true != label)
            & (y_pred == label)
        ))

        fn = int(np.sum(
            (y_true == label)
            & (y_pred != label)
        ))

        rows.append({
            "class": name,
            "actual": tp + fn,
            "predicted": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": divide(tp, tp + fp),
            "recall": divide(tp, tp + fn),
            "f1": divide(2 * tp, 2 * tp + fp + fn),
            "coverage": coverage
        })

    return rows


# ==========================================
# 6. 读取验证集并生成预测
# ==========================================

manifest = json.loads(
    (SPLITS / "split_manifest.json").read_text()
)

scenes = manifest["splits"]["val"]

methods = ["V1-K64", "V2-A", "V2-B"]

records = []

for sid in scenes:

    assert sid not in manifest["splits"]["test"]

    with np.load(
        FEATURE_DIR / f"{sid}_features.npz",
        allow_pickle=False
    ) as data:

        scales = data["scales"]

        k_idx = np.where(
            scales == CONFIG["scale"]
        )[0][0]

        assert data["feature_names"].tolist() == [
            "linearity",
            "planarity",
            "scattering",
            "verticality",
            "height_range",
            "neighbor_radius"
        ]

        features = data["features"][:, k_idx, :]
        semantic = data["semantic"]
        fine = data["fine_labels"]

    records.append({
        "scene": sid,
        "semantic": semantic,
        "fine": fine,
        "V1-K64": classify_v1(features),
        "V2-A": classify_v2a(features, semantic),
        "V2-B": classify_v2b(features, semantic)
    })

    print(f"{sid}: prediction PASS")


# ==========================================
# 7. 汇总评价
# ==========================================

pooled = {"scene": "ALL_VAL"}

for key in ["semantic", "fine"] + methods:

    pooled[key] = np.concatenate([
        r[key] for r in records
    ])

rows = []

for record in records + [pooled]:

    scopes = {
        "electric_only":
            record["semantic"] == 200700,

        "other_candidates":
            np.isin(
                record["semantic"],
                [200601, 200900]
            ),

        "all_candidates":
            np.ones(
                len(record["fine"]),
                dtype=bool
            )
    }

    for scope, mask in scopes.items():

        for method in methods:

            results = evaluate(
                record["fine"][mask],
                record[method][mask]
            )

            for result in results:

                rows.append({
                    "scene": record["scene"],
                    "scope": scope,
                    "method": method,
                    **result
                })


# ==========================================
# 8. 检查V1基线是否正确复现
# ==========================================

baseline_tower = next(
    r for r in rows
    if r["scene"] == "ALL_VAL"
    and r["scope"] == "all_candidates"
    and r["method"] == "V1-K64"
    and r["class"] == "Tower"
)

assert baseline_tower["predicted"] == 12688
assert baseline_tower["tp"] == 8631

print("\nV1基线复现: PASS")


# ==========================================
# 9. 保存实验结果与配置
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)

csv_path = OUT / "metrics.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

config = {
    **CONFIG,
    "methods": methods,
    "validation_scenes": scenes,
    "dataset_version": manifest["version"],
    "run_id": RUN_ID
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)


# ==========================================
# 10. 输出总体和分场景指标
# ==========================================

for scene in ["ALL_VAL"] + scenes:

    print(f"\n========== {scene} ==========")

    print(
        f"{'Method':<12}"
        f"{'Class':<12}"
        f"{'TP':>8}"
        f"{'FP':>8}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'F1':>10}"
    )

    for r in rows:

        if r["scene"] != scene:
            continue

        if r["scope"] != "all_candidates":
            continue

        if r["class"] not in ["Tower", "Line"]:
            continue

        print(
            f"{r['method']:<12}"
            f"{r['class']:<12}"
            f"{r['tp']:>8}"
            f"{r['fp']:>8}"
            f"{r['precision']:>12.2%}"
            f"{r['recall']:>10.2%}"
            f"{r['f1']:>10.2%}"
        )


print("\n========== 场景平均召回率 ==========")

for method in methods:

    for cls in ["Tower", "Line"]:

        values = [
            r["recall"] for r in rows
            if r["scene"] in scenes
            and r["scope"] == "all_candidates"
            and r["method"] == method
            and r["class"] == cls
            and np.isfinite(r["recall"])
        ]

        print(
            f"{method:<12} {cls:<8}"
            f"Macro Recall={np.mean(values):.2%}"
        )

print("\n========== V2实验完成 ==========")
print("实验配置:", OUT / "config.json")
print("实验结果:", csv_path)
print("输出目录:", OUT)
