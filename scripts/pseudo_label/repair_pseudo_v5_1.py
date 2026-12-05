
"""
V5.1：修复原始无效标签监督冲突。

保留V5全部数据及代码。
仅修改负数原始语义编码对应的伪标签。
不读取测试集，不修改原始H5。
"""

import csv
import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime

import h5py
import numpy as np


# ==========================================
# 1. 路径配置
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

OLD = (
    PROJECT / "data/processed/pseudo_labels_v5"
    / "20261205_201658_560350"
)

NEW = (
    PROJECT / "data/processed/pseudo_labels_v5_1"
    / "from_v5_20261205_201658_560350"
)

MANIFEST = (
    PROJECT / "data/processed/splits_v1"
    / "split_manifest.json"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = (
    PROJECT / "experiments/pseudo_label_v5_1"
    / RUN_ID
)

EXPECTED_REPAIR = {
    "2408": 69581
}

FIELDS = [
    "pseudo_labels",
    "confidence",
    "provenance"
]


# ==========================================
# 2. 检查训练集划分
# ==========================================

manifest = json.loads(
    MANIFEST.read_text()
)

scenes = manifest["splits"]["train"]

assert len(scenes) == 21
assert len(set(scenes)) == 21

assert not (
    set(scenes)
    & set(manifest["splits"]["val"])
)

assert not (
    set(scenes)
    & set(manifest["splits"]["test"])
)

assert sorted(
    p.name for p in OLD.glob("*_pseudo.npz")
) == sorted(
    f"{sid}_pseudo.npz" for sid in scenes
)

NEW.mkdir(parents=True, exist_ok=False)
OUT.mkdir(parents=True, exist_ok=False)

rows = []


# ==========================================
# 3. 逐场景修复
# ==========================================

for sid in scenes:

    print(f"\n========== {sid} ==========")

    old_path = OLD / f"{sid}_pseudo.npz"
    new_path = NEW / f"{sid}_pseudo.npz"

    with h5py.File(
        RAW / f"{sid}.h5", "r"
    ) as f:

        semantic = f[
            "semantics"
        ][:].reshape(-1)

        n = len(f["coords"])

    assert len(semantic) == n

    with np.load(
        old_path, allow_pickle=False
    ) as data:

        assert set(data.files) == set(FIELDS)

        original = {
            key: data[key]
            for key in FIELDS
        }

    assert all(
        original[key].shape == (n,)
        for key in FIELDS
    )

    invalid = semantic < 0
    count = int(invalid.sum())

    assert count == EXPECTED_REPAIR.get(
        sid, 0
    ), f"{sid}: 无效标签数量与审计不一致"

    # 确认旧版本中的无效点确实被误标为背景
    assert np.all(
        original["pseudo_labels"][invalid] == 0
    )

    assert np.all(
        original["confidence"][invalid] == 1
    )

    assert np.all(
        original["provenance"][invalid] == 0
    )

    if count > 0:

        assert np.all(
            semantic[invalid]
            == np.iinfo(np.int64).min
        )

        repaired = {
            key: value.copy()
            for key, value in original.items()
        }

        repaired["pseudo_labels"][invalid] = 255
        repaired["confidence"][invalid] = 0.0
        repaired["provenance"][invalid] = 255

        np.savez_compressed(
            new_path, **repaired
        )

        print("修复点数:", count)

    else:

        # 其余场景直接复制，保持原样
        shutil.copy2(old_path, new_path)

        print("无须修复，原样复制")

    # ======================================
    # 4. 重新读取并严格验收
    # ======================================

    with np.load(
        new_path, allow_pickle=False
    ) as data:

        labels = data["pseudo_labels"]
        weights = data["confidence"]
        provenance = data["provenance"]

        assert np.isin(
            labels, [0, 1, 2, 255]
        ).all()

        assert np.array_equal(
            labels == 255, weights == 0
        )

        # 所有有效原始点必须完全不变
        for key in FIELDS:

            assert np.array_equal(
                data[key][~invalid],
                original[key][~invalid]
            ), f"{sid}: 非修复点发生变化"

        # 无效点不再参与任何监督
        assert np.all(
            labels[invalid] == 255
        )

        assert np.all(
            weights[invalid] == 0
        )

        assert np.all(
            provenance[invalid] == 255
        )

        expected_weights = np.where(
            provenance == 255,
            0.0,
            np.where(
                provenance == 4, 0.5, 1.0
            )
        )

        assert np.array_equal(
            weights, expected_weights
        )

        # Tower和Line必须完全保持原样
        for cls in [1, 2]:

            assert np.array_equal(
                labels == cls,
                original["pseudo_labels"] == cls
            )

        row = {
            "scene": sid,
            "total": n,
            "background": int(
                np.sum(labels == 0)
            ),
            "tower": int(
                np.sum(labels == 1)
            ),
            "line": int(
                np.sum(labels == 2)
            ),
            "ignore": int(
                np.sum(labels == 255)
            ),
            "tower_seed": int(
                np.sum(provenance == 2)
            ),
            "tower_expansion": int(
                np.sum(provenance == 4)
            ),
            "repaired": count,
            "remaining_conflict": int(
                np.sum(
                    invalid & (labels != 255)
                )
            )
        }

        assert (
            row["background"]
            + row["tower"]
            + row["line"]
            + row["ignore"]
        ) == n

        rows.append(row)

        print("Background:", row["background"])
        print("Tower:", row["tower"])
        print("Line:", row["line"])
        print("Ignore:", row["ignore"])
        print("场景检查: PASS")


# ==========================================
# 5. 总体验收
# ==========================================

expected = {
    "total": 47908813,
    "background": 47172844,
    "tower": 54670,
    "line": 56368,
    "ignore": 624931,
    "tower_seed": 19056,
    "tower_expansion": 35614,
    "repaired": 69581,
    "remaining_conflict": 0
}

totals = {
    key: sum(r[key] for r in rows)
    for key in expected
}

assert totals == expected, totals

assert sorted(
    p.name for p in NEW.glob("*_pseudo.npz")
) == sorted(
    f"{sid}_pseudo.npz" for sid in scenes
)

print("\n========== V5.1修复统计 ==========")

for key, value in totals.items():
    print(f"{key}: {value:,}")


# ==========================================
# 6. 保存实验记录
# ==========================================

with (OUT / "scene_statistics.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

config = {
    "algorithm_version": "V5.1",
    "parent_version": "V5",
    "run_id": RUN_ID,
    "purpose": "Invalid raw label repair",
    "source_directory": str(OLD),
    "output_directory": str(NEW),
    "dataset_version": manifest["version"],
    "split_manifest_sha256": hashlib.sha256(
        MANIFEST.read_bytes()
    ).hexdigest(),
    "script_sha256": hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest(),
    "repaired_scenes": EXPECTED_REPAIR,
    "repair_rule": {
        "condition": "raw_semantic < 0",
        "pseudo_label": 255,
        "confidence": 0.0,
        "provenance": 255
    },
    "statistics": totals,
    "validation_labels_modified": False,
    "test_data_used": False,
    "status": "PASS"
}

(OUT / "config.json").write_text(
    json.dumps(
        config,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n========== V5.1修复完成 ==========")
print("训练场景数量:", len(scenes))
print("原始V5数据保持不变")
print("非修复点一致性检查: PASS")
print("Tower和Line一致性检查: PASS")
print("无效标签冲突检查: PASS")
print("总体检查: PASS")
print("修复数据目录:", NEW)
print("实验记录目录:", OUT)
