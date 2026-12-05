
"""
检查原始无效标签与V5伪标签之间的冲突。
检查训练集和验证集，不读取测试集。
不修改任何已有数据。
"""

import csv
import json
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

PSEUDO = (
    PROJECT / "data/processed/pseudo_labels_v5"
    / "20261205_201658_560350"
)

FINE = PROJECT / "data/processed/fine_labeled_v1"

MANIFEST = (
    PROJECT / "data/processed/splits_v1"
    / "split_manifest.json"
)

manifest = json.loads(MANIFEST.read_text())

rows = []
all_codes = set()

for split in ["train", "val"]:

    scenes = manifest["splits"][split]

    print(f"\n========== {split} ==========")

    assert not (
        set(scenes)
        & set(manifest["splits"]["test"])
    )

    for sid in scenes:

        with h5py.File(
            RAW / f"{sid}.h5", "r"
        ) as f:

            semantic = f[
                "semantics"
            ][:].reshape(-1)

        codes = np.unique(semantic)

        all_codes.update(codes.tolist())

        invalid = semantic < 0

        invalid_count = int(invalid.sum())

        invalid_codes, counts = np.unique(
            semantic[invalid],
            return_counts=True
        )

        if split == "train":

            with np.load(
                PSEUDO / f"{sid}_pseudo.npz",
                allow_pickle=False
            ) as data:

                labels = data["pseudo_labels"]
                weights = data["confidence"]
                provenance = data["provenance"]

            assert len(labels) == len(semantic)
            assert len(weights) == len(semantic)
            assert len(provenance) == len(semantic)

            weighted_count = int(
                np.sum(invalid & (weights > 0))
            )

            conflict = int(np.sum(
                invalid & (
                    (labels != 255)
                    | (weights != 0)
                    | (provenance != 255)
                )
            ))

        else:

            with h5py.File(
                FINE / f"{sid}.h5", "r"
            ) as f:

                labels = f[
                    "fine_labels"
                ][:].reshape(-1)

            assert len(labels) == len(semantic)

            conflict = int(np.sum(
                invalid & (labels != 255)
            ))

            weighted_count = None

        row = {
            "split": split,
            "scene": sid,
            "total_points": len(semantic),
            "invalid_raw": invalid_count,
            "invalid_as_background": int(
                np.sum(invalid & (labels == 0))
            ),
            "invalid_as_tower": int(
                np.sum(invalid & (labels == 1))
            ),
            "invalid_as_line": int(
                np.sum(invalid & (labels == 2))
            ),
            "invalid_as_ignore": int(
                np.sum(invalid & (labels == 255))
            ),
            "positive_weight_count": weighted_count,
            "conflict": conflict
        }

        rows.append(row)

        print(
            f"{sid}: "
            f"无效标签={invalid_count:,}, "
            f"Background={row['invalid_as_background']:,}, "
            f"Ignore={row['invalid_as_ignore']:,}, "
            f"冲突={conflict:,}"
        )

        for code, count in zip(
            invalid_codes, counts
        ):

            print(
                f"  原始编码={code}, "
                f"数量={count:,}"
            )


print("\n========== 原始语义编码 ==========")

print(sorted(all_codes))


print("\n========== 检查汇总 ==========")

for split in ["train", "val"]:

    selected = [
        r for r in rows
        if r["split"] == split
    ]

    print(f"\n{split}:")

    print("检查场景数:", len(selected))

    print(
        "存在无效标签的场景数:",
        sum(r["invalid_raw"] > 0 for r in selected)
    )

    print(
        "无效标签总数:",
        sum(r["invalid_raw"] for r in selected)
    )

    print(
        "冲突总数:",
        sum(r["conflict"] for r in selected)
    )

    print(
        "冲突场景:",
        [r["scene"] for r in selected
         if r["conflict"] > 0]
    )


run_id = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

out = (
    PROJECT / "experiments"
    / "invalid_label_audit" / run_id
)

out.mkdir(parents=True, exist_ok=False)

with (out / "audit.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n========== 检查完成 ==========")
print("结果目录:", out)
print("未修改任何原始数据和已有标签")
