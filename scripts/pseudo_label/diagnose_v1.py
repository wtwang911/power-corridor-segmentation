
"""
V1伪标签错误来源诊断
仅使用验证集，不读取测试集。
不修改原有算法和实验结果。
"""

import csv
import json
from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT / "data/processed/geometry_pilot_v1"
)

OUT = PROJECT / "experiments/pseudo_label_diagnosis_v1"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads(
    (PROJECT / "data/processed/splits_v1/"
     "split_manifest.json").read_text()
)

SCENES = manifest["splits"]["val"]

CLASSES = {
    0: "Background",
    1: "Tower",
    2: "Line",
    255: "Ignore"
}

SOURCES = [200700, 200601, 200900]

confusion_rows = []
feature_rows = []


# 复现V1的K64分类规则
def classify_v1(features):

    L, P, S, V, H, R = features.T

    valid = np.isfinite(features).all(axis=1)

    pred = np.full(
        len(features), 255, dtype=np.uint8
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


for sid in SCENES:

    assert sid not in manifest["splits"]["test"]

    print(f"\n========== 场景 {sid} ==========")

    with np.load(
        FEATURE_DIR / f"{sid}_features.npz"
    ) as data:

        scales = data["scales"]
        k_idx = np.where(scales == 64)[0][0]

        features = data["features"][:, k_idx, :]
        fine = data["fine_labels"]
        sem = data["semantic"]
        names = data["feature_names"]

    pred = classify_v1(features)

    # 排除人工标注中的Ignore
    valid = fine != 255

    # 一、按原始类别检查错误来源
    print("\n--- Tower和Line预测来源 ---")

    for source in SOURCES:

        for target in [1, 2]:

            mask = (
                (sem == source)
                & (pred == target)
                & valid
            )

            if not mask.any():
                continue

            print(
                f"原始类别={source}, "
                f"预测={CLASSES[target]}, "
                f"预测总数={mask.sum()}"
            )

            for truth in [0, 1, 2]:

                count = int(np.sum(
                    mask & (fine == truth)
                ))

                print(
                    f"  实际{CLASSES[truth]}: {count}"
                )

    # 二、保存完整分类混淆统计
    for source in SOURCES:

        for truth in [0, 1, 2]:

            for prediction in [0, 1, 2, 255]:

                count = int(np.sum(
                    (sem == source)
                    & (fine == truth)
                    & (pred == prediction)
                    & valid
                ))

                confusion_rows.append({
                    "scene": sid,
                    "source": source,
                    "actual": CLASSES[truth],
                    "predicted": CLASSES[prediction],
                    "count": count
                })

    # 三、检查真实目标对分类规则的通过率
    for target in [1, 2]:

        mask = fine == target
        values = features[mask]

        if len(values) == 0:
            continue

        L, P, S, V, H, R = values.T

        print(
            f"\n--- 真实{CLASSES[target]}特征诊断 ---"
        )
        print("真实目标点数:", len(values))

        if target == 1:

            conditions = {
                "L >= 0.45": L >= 0.45,
                "V >= 0.80": V >= 0.80,
                "H >= 1.00": H >= 1.00
            }

        else:

            conditions = {
                "L >= 0.80": L >= 0.80,
                "P <= 0.15": P <= 0.15,
                "V <= 0.20": V <= 0.20
            }

        for name, condition in conditions.items():

            print(
                f"{name}: "
                f"通过率={condition.mean():.2%}"
            )

        print("\n几何特征分位数:")

        for i, name in enumerate(names):

            q25, q50, q75 = np.nanpercentile(
                values[:, i], [25, 50, 75]
            )

            print(
                f"{name:<18} "
                f"Q25={q25:.4f} "
                f"Median={q50:.4f} "
                f"Q75={q75:.4f}"
            )

            feature_rows.append({
                "scene": sid,
                "class": CLASSES[target],
                "scale": 64,
                "feature": str(name),
                "q25": float(q25),
                "median": float(q50),
                "q75": float(q75)
            })

        print("\n真实目标最终分类去向:")

        for label, name in CLASSES.items():

            count = int(np.sum(
                mask & (pred == label)
            ))

            print(
                f"{name:<12}: {count:>7} "
                f"({count / mask.sum():.2%})"
            )


# 四、保存诊断结果
def save_csv(filename, rows):

    path = OUT / filename

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print("已保存:", path)


save_csv("confusion_by_source.csv", confusion_rows)
save_csv("target_feature_statistics.csv", feature_rows)

print("\n========== V1错误诊断完成 ==========")
print("输出目录:", OUT)
