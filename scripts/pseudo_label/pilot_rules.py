
"""
第一版几何先验伪标签实验
比较单尺度与多尺度投票策略
仅使用验证集进行评价
"""

import csv
import json
from pathlib import Path

import numpy as np


# ==========================================
# 1. 路径配置
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT / "data/processed/geometry_pilot_v1"
)

SPLITS = PROJECT / "data/processed/splits_v1"

OUT = PROJECT / "experiments/pseudo_label_pilot_v1"

OUT.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "Background",
    1: "Tower",
    2: "Line"
}

IGNORE = 255


# ==========================================
# 2. 单尺度几何分类规则
# ==========================================

def classify(features):

    L = features[:, 0]
    P = features[:, 1]
    S = features[:, 2]
    V = features[:, 3]
    H = features[:, 4]
    R = features[:, 5]

    pred = np.full(
        len(features), IGNORE, dtype=np.uint8
    )

    valid = np.isfinite(features).all(axis=1)

    # 高置信度背景点
    background = (
        (P >= 0.65)
        & (V <= 0.20)
        & (H <= 0.45)
        & valid
    )

    # 高置信度导线候选点
    line = (
        (L >= 0.80)
        & (P <= 0.15)
        & (V <= 0.20)
        & valid
    )

    # 高置信度杆塔候选点
    tower = (
        (L >= 0.45)
        & (V >= 0.80)
        & (H >= 1.00)
        & valid
    )

    pred[background] = 0
    pred[tower] = 1
    pred[line] = 2

    return pred


# ==========================================
# 3. 多尺度一致性投票
# ==========================================

def multi_scale_vote(predictions):

    pred = np.full(
        predictions.shape[0],
        IGNORE,
        dtype=np.uint8
    )

    for label in CLASSES:

        votes = np.sum(
            predictions == label,
            axis=1
        )

        # 至少两个尺度判断一致
        pred[votes >= 2] = label

    return pred


# ==========================================
# 4. 评价伪标签质量
# ==========================================

def evaluate(y_true, y_pred):

    # 排除人工标注中的Ignore点
    valid = y_true != IGNORE

    y_true = y_true[valid]
    y_pred = y_pred[valid]

    assigned = y_pred != IGNORE

    coverage = (
        assigned.mean()
        if len(y_true) else np.nan
    )

    accuracy = (
        np.mean(
            y_true[assigned] == y_pred[assigned]
        )
        if assigned.any() else np.nan
    )

    results = []

    for label, name in CLASSES.items():

        tp = int(np.sum(
            (y_true == label)
            & (y_pred == label)
        ))

        predicted = int(np.sum(
            y_pred == label
        ))

        actual = int(np.sum(
            y_true == label
        ))

        precision = (
            tp / predicted
            if predicted else np.nan
        )

        recall = (
            tp / actual
            if actual else np.nan
        )

        f1 = (
            2 * tp / (predicted + actual)
            if predicted + actual else np.nan
        )

        results.append({
            "class": name,
            "actual": actual,
            "predicted": predicted,
            "correct": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "coverage": coverage,
            "assigned_accuracy": accuracy
        })

    return results


# ==========================================
# 5. 读取验证集特征
# ==========================================

manifest = json.loads(
    (SPLITS / "split_manifest.json").read_text()
)

scenes = manifest["splits"]["val"]

records = []

for sid in scenes:

    assert sid not in manifest["splits"]["test"]

    path = FEATURE_DIR / f"{sid}_features.npz"

    with np.load(path, allow_pickle=False) as data:

        features = data["features"]
        semantic = data["semantic"]
        fine = data["fine_labels"]
        scales = data["scales"]

        assert scales.tolist() == [16, 32, 64]

        assert data["feature_names"].tolist() == [
            "linearity",
            "planarity",
            "scattering",
            "verticality",
            "height_range",
            "neighbor_radius"
        ]

    # 分别生成三个尺度的预测
    predictions = np.column_stack([
        classify(features[:, j, :])
        for j in range(len(scales))
    ])

    records.append({
        "scene": sid,
        "semantic": semantic,
        "fine": fine,
        "K16": predictions[:, 0],
        "K32": predictions[:, 1],
        "K64": predictions[:, 2],
        "MultiScale": multi_scale_vote(predictions)
    })

    print(f"{sid}: 伪标签预测完成")


# ==========================================
# 6. 合并验证场景
# ==========================================

methods = [
    "K16", "K32", "K64", "MultiScale"
]

pooled = {"scene": "ALL_VAL"}

for key in ["semantic", "fine"] + methods:

    pooled[key] = np.concatenate([
        r[key] for r in records
    ])


# ==========================================
# 7. 分范围评价
# ==========================================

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
# 8. 保存统计结果
# ==========================================

path = OUT / "pilot_metrics.csv"

with path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)


# ==========================================
# 9. 输出验证集总体结果
# ==========================================

for scope in [
    "electric_only",
    "other_candidates",
    "all_candidates"
]:

    print(f"\n========== {scope} ==========")

    print(
        f"{'Method':<12}"
        f"{'Class':<13}"
        f"{'Predicted':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'Coverage':>11}"
    )

    for row in rows:

        if row["scene"] != "ALL_VAL":
            continue

        if row["scope"] != scope:
            continue

        print(
            f"{row['method']:<12}"
            f"{row['class']:<13}"
            f"{row['predicted']:>10}"
            f"{row['precision']:>12.2%}"
            f"{row['recall']:>10.2%}"
            f"{row['coverage']:>11.2%}"
        )

print("\n========== 实验完成 ==========")
print("结果文件:", path)
