
"""
V5：统一伪标签生成与置信度赋值

val：评价伪标签质量，不生成训练数据。
train：生成完整场景伪标签及监督权重。

禁止读取测试集，不修改原始数据。
"""

import argparse
import csv
import json
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime

import h5py
import numpy as np


# ==========================================
# 1. 路径及配置参数
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

FINE = PROJECT / "data/processed/fine_labeled_v1"

FEATURE_DIR = (
    PROJECT / "data/processed/geometry_pilot_v1"
)

SPLITS = PROJECT / "data/processed/splits_v1"

CONFIG = {
    "scale": 64,
    "candidate_labels": [200700, 200601, 200900],
    "electric_label": 200700,

    # 导线种子规则
    "linearity_line_min": 0.80,
    "planarity_line_max": 0.15,
    "verticality_line_max": 0.20,

    # 杆塔种子规则
    "linearity_tower_min": 0.45,
    "verticality_tower_min": 0.80,
    "height_tower_min": 1.00,

    # 杆塔几何补充规则
    "expand_height": 1.50,
    "expand_verticality": 0.40,
    "expand_scattering": 0.12,

    # 背景判别规则
    "background_planarity_min": 0.65,
    "background_verticality_max": 0.20,
    "background_height_max": 0.45,

    # 初始监督权重
    "background_weight": 1.0,
    "line_weight": 1.0,
    "tower_seed_weight": 1.0,
    "tower_expand_weight": 0.5,
    "ignore_weight": 0.0
}

CLASSES = {
    0: "Background",
    1: "Tower",
    2: "Line",
    255: "Ignore"
}

# 记录伪标签生成来源
PROVENANCE = {
    0: "Outside_candidate_background",
    1: "Geometry_background",
    2: "Tower_seed",
    3: "Line_seed",
    4: "Tower_expansion",
    255: "Uncertain"
}


# ==========================================
# 2. 候选点伪标签生成
# ==========================================

def generate_candidates(features, semantic):

    L, P, S, V, H, R = features.T

    valid = np.isfinite(features).all(axis=1)

    electric = semantic == CONFIG["electric_label"]

    labels = np.full(
        len(features), 255, dtype=np.uint8
    )

    weights = np.zeros(
        len(features), dtype=np.float32
    )

    provenance = np.full(
        len(features), 255, dtype=np.uint8
    )

    # ------------------------------
    # A. 几何背景点
    # ------------------------------

    background = (
        (P >= CONFIG["background_planarity_min"])
        & (V <= CONFIG["background_verticality_max"])
        & (H <= CONFIG["background_height_max"])
        & valid
    )

    labels[background] = 0
    weights[background] = CONFIG["background_weight"]
    provenance[background] = 1

    # ------------------------------
    # B. 高置信度导线种子
    # 只允许原始200700
    # ------------------------------

    line = (
        electric
        & (L >= CONFIG["linearity_line_min"])
        & (P <= CONFIG["planarity_line_max"])
        & (V <= CONFIG["verticality_line_max"])
        & valid
    )

    labels[line] = 2
    weights[line] = CONFIG["line_weight"]
    provenance[line] = 3

    # ------------------------------
    # C. V2-A杆塔种子
    # ------------------------------

    tower_seed = (
        electric
        & (L >= CONFIG["linearity_tower_min"])
        & (V >= CONFIG["verticality_tower_min"])
        & (H >= CONFIG["height_tower_min"])
        & valid
    )

    labels[tower_seed] = 1
    weights[tower_seed] = CONFIG["tower_seed_weight"]
    provenance[tower_seed] = 2

    # ------------------------------
    # D. V2-B复杂杆塔补充
    # 只处理尚未赋值的Electric点
    # ------------------------------

    tower_expand = (
        (labels == 255)
        & electric
        & (H >= CONFIG["expand_height"])
        & (
            (V >= CONFIG["expand_verticality"])
            | (S >= CONFIG["expand_scattering"])
        )
        & valid
    )

    labels[tower_expand] = 1

    weights[tower_expand] = (
        CONFIG["tower_expand_weight"]
    )

    provenance[tower_expand] = 4

    # 不允许跨类别目标预测
    assert not np.any(
        np.isin(labels, [1, 2]) & ~electric
    )

    assert np.array_equal(
        labels == 255, weights == 0
    )

    return labels, weights, provenance


# ==========================================
# 3. 完整场景标签回写
# ==========================================

def write_full_scene(
    n, idx, candidate_labels,
    candidate_weights, candidate_provenance
):

    # 候选范围以外暂时作为弱标注背景
    labels = np.zeros(n, dtype=np.uint8)

    weights = np.full(
        n,
        CONFIG["background_weight"],
        dtype=np.float32
    )

    provenance = np.zeros(
        n, dtype=np.uint8
    )

    labels[idx] = candidate_labels
    weights[idx] = candidate_weights
    provenance[idx] = candidate_provenance

    assert np.isin(
        labels, [0, 1, 2, 255]
    ).all()

    assert np.isfinite(weights).all()

    assert np.all(
        (weights >= 0) & (weights <= 1)
    )

    assert np.array_equal(
        labels == 255, weights == 0
    )

    return labels, weights, provenance


# ==========================================
# 4. 评价指标
# ==========================================

def divide(a, b):

    return float(a / b) if b else float("nan")


def evaluate(scene, scope, truth, pred):

    valid = truth != 255

    truth = truth[valid]
    pred = pred[valid]

    rows = []

    coverage = divide(
        np.sum(pred != 255),
        len(truth)
    )

    for label in [0, 1, 2]:

        tp = int(np.sum(
            (truth == label) & (pred == label)
        ))

        fp = int(np.sum(
            (truth != label) & (pred == label)
        ))

        fn = int(np.sum(
            (truth == label) & (pred != label)
        ))

        rows.append({
            "scene": scene,
            "scope": scope,
            "class": CLASSES[label],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": divide(tp, tp + fp),
            "recall": divide(tp, tp + fn),
            "f1": divide(
                2 * tp, 2 * tp + fp + fn
            ),
            "valid_points": len(truth),
            "assigned_points": int(
                np.sum(pred != 255)
            ),
            "coverage": coverage
        })

    return rows


# ==========================================
# 5. 保存实验记录
# ==========================================

def save_csv(path, rows):

    if not rows:
        return

    with path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def git_commit():

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        return None


# ==========================================
# 6. 主程序
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["val", "train"],
        required=True
    )

    args = parser.parse_args()

    manifest_path = SPLITS / "split_manifest.json"

    manifest = json.loads(
        manifest_path.read_text()
    )

    scenes = manifest["splits"][args.split]

    expected_count = (
        21 if args.split == "train" else 3
    )

    assert len(scenes) == expected_count
    assert len(set(scenes)) == len(scenes)

    assert not (
        set(scenes)
        & set(manifest["splits"]["test"])
    )

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        PROJECT / "experiments/pseudo_label_v5"
        / args.split / run_id
    )

    data_out = (
        PROJECT / "data/processed/pseudo_labels_v5"
        / run_id
    )

    out.mkdir(parents=True, exist_ok=False)

    if args.split == "train":
        data_out.mkdir(
            parents=True, exist_ok=False
        )

    stats_rows = []
    metric_rows = []
    source_rows = []

    for sid in scenes:

        print(f"\n========== {sid} ==========")

        # 读取完整场景粗粒度标签
        with h5py.File(
            RAW / f"{sid}.h5", "r"
        ) as f:

            raw_sem = f[
                "semantics"
            ][:].reshape(-1)

            n = len(f["coords"])

        assert len(raw_sem) == n

        # 读取已生成的几何特征
        with np.load(
            FEATURE_DIR / f"{sid}_features.npz",
            allow_pickle=False
        ) as data:

            idx = data["orig_idx"]
            semantic = data["semantic"]
            scales = data["scales"]

            assert scales.tolist() == [
                16, 32, 64
            ]

            assert data["feature_names"].tolist() == [
                "linearity",
                "planarity",
                "scattering",
                "verticality",
                "height_range",
                "neighbor_radius"
            ]

            assert data["features"].shape == (
                len(idx), 3, 6
            )

            features = data["features"][:, 2, :]

            # 训练特征文件不得包含人工精细标签
            if args.split == "train":
                assert "fine_labels" not in data.files

        # 原始索引及候选点范围验收
        expected_idx = np.flatnonzero(
            np.isin(
                raw_sem,
                CONFIG["candidate_labels"]
            )
        )

        assert np.issubdtype(
            idx.dtype, np.integer
        )

        assert np.array_equal(
            idx, expected_idx
        ), f"{sid}: 候选索引不一致"

        assert np.array_equal(
            semantic, raw_sem[idx]
        ), f"{sid}: 原始语义不一致"

        # 生成候选点伪标签
        c_labels, c_weights, c_sources = (
            generate_candidates(
                features, semantic
            )
        )

        # 回写至完整场景
        labels, weights, sources = (
            write_full_scene(
                n, idx,
                c_labels,
                c_weights,
                c_sources
            )
        )

        row = {
            "scene": sid,
            "total_points": n,
            "candidate_points": len(idx),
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
                np.sum(sources == 2)
            ),
            "tower_expansion": int(
                np.sum(sources == 4)
            ),
            "line_seed": int(
                np.sum(sources == 3)
            ),
            "geometry_background": int(
                np.sum(sources == 1)
            ),
            "outside_candidate_background": int(
                np.sum(sources == 0)
            )
        }

        assert (
            row["background"]
            + row["tower"]
            + row["line"]
            + row["ignore"]
        ) == n

        assert (
            row["tower_seed"]
            + row["tower_expansion"]
        ) == row["tower"]

        stats_rows.append(row)

        print("完整场景点数:", n)
        print("Background:", row["background"])
        print("Tower:", row["tower"])
        print("  Tower seed:", row["tower_seed"])
        print("  Tower expansion:", row["tower_expansion"])
        print("Line:", row["line"])
        print("Ignore:", row["ignore"])

        # ------------------------------
        # 验证集：仅用于评价
        # ------------------------------

        if args.split == "val":

            with h5py.File(
                FINE / f"{sid}.h5", "r"
            ) as f:

                truth = f[
                    "fine_labels"
                ][:].reshape(-1)

            assert len(truth) == n

            assert np.isin(
                truth, [0, 1, 2, 255]
            ).all()

            metric_rows.extend(
                evaluate(
                    sid,
                    "full_scene",
                    truth,
                    labels
                )
            )

            metric_rows.extend(
                evaluate(
                    sid,
                    "all_candidates",
                    truth[idx],
                    labels[idx]
                )
            )

            electric = raw_sem == 200700

            metric_rows.extend(
                evaluate(
                    sid,
                    "electric_only",
                    truth[electric],
                    labels[electric]
                )
            )

            # 单独评价各种伪标签来源的正确率
            for source, name in PROVENANCE.items():

                if source == 255:
                    continue

                mask = (
                    (sources == source)
                    & (truth != 255)
                )

                count = int(mask.sum())

                correct = int(np.sum(
                    mask & (truth == labels)
                ))

                source_rows.append({
                    "scene": sid,
                    "source": name,
                    "count": count,
                    "correct": correct,
                    "incorrect": count - correct,
                    "precision": divide(correct, count)
                })

        # ------------------------------
        # 训练集：保存完整场景伪标签
        # ------------------------------

        else:

            path = data_out / f"{sid}_pseudo.npz"

            np.savez_compressed(
                path,
                pseudo_labels=labels,
                confidence=weights,
                provenance=sources
            )

            # 重新读取，确认数据正确写入
            with np.load(
                path, allow_pickle=False
            ) as check:

                assert np.array_equal(
                    check["pseudo_labels"], labels
                )

                assert np.array_equal(
                    check["confidence"], weights
                )

                assert np.array_equal(
                    check["provenance"], sources
                )

            print("伪标签文件:", path)

        print("场景检查: PASS")

    # ======================================
    # 7. 保存统计结果
    # ======================================

    save_csv(
        out / "scene_statistics.csv",
        stats_rows
    )

    totals = {
        key: sum(r[key] for r in stats_rows)
        for key in stats_rows[0]
        if key != "scene"
    }

    print("\n========== 伪标签总体统计 ==========")

    for key, value in totals.items():
        print(f"{key}: {value:,}")

    if args.split == "val":

        save_csv(
            out / "validation_metrics.csv",
            metric_rows
        )

        save_csv(
            out / "provenance_metrics.csv",
            source_rows
        )

        summary_rows = []

        for scope in [
            "full_scene",
            "all_candidates",
            "electric_only"
        ]:

            print(f"\n========== {scope} ==========")

            for cls in [
                "Background", "Tower", "Line"
            ]:

                selected = [
                    r for r in metric_rows
                    if r["scope"] == scope
                    and r["class"] == cls
                ]

                tp = sum(r["tp"] for r in selected)
                fp = sum(r["fp"] for r in selected)
                fn = sum(r["fn"] for r in selected)

                p = divide(tp, tp + fp)
                r = divide(tp, tp + fn)

                f1 = divide(
                    2 * tp, 2 * tp + fp + fn
                )

                summary_rows.append({
                    "scope": scope,
                    "class": cls,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": p,
                    "recall": r,
                    "f1": f1
                })

                print(
                    f"{cls:<12} "
                    f"TP={tp:<8} "
                    f"FP={fp:<8} "
                    f"P={p:.2%} "
                    f"R={r:.2%} "
                    f"F1={f1:.2%}"
                )

        save_csv(
            out / "summary_metrics.csv",
            summary_rows
        )

        print("\n========== 伪标签来源精确率 ==========")

        for source in PROVENANCE.values():

            selected = [
                r for r in source_rows
                if r["source"] == source
            ]

            if not selected:
                continue

            count = sum(r["count"] for r in selected)

            correct = sum(
                r["correct"] for r in selected
            )

            print(
                f"{source:<32} "
                f"N={count:<10} "
                f"P={divide(correct, count):.2%}"
            )

    else:

        actual_files = sorted(
            p.stem.replace("_pseudo", "")
            for p in data_out.glob("*_pseudo.npz")
        )

        assert actual_files == sorted(scenes)

        print("训练伪标签文件数:", len(actual_files))

    # ======================================
    # 8. 实验配置及版本记录
    # ======================================

    config = {
        **CONFIG,
        "algorithm_version": "V5",
        "run_id": run_id,
        "split": args.split,
        "scenes": scenes,
        "dataset_version": manifest["version"],
        "split_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "git_commit": git_commit(),
        "class_map": CLASSES,
        "provenance_map": PROVENANCE,
        "statistics": totals,
        "test_data_used": False,
        "data_output": (
            str(data_out)
            if args.split == "train"
            else None
        )
    }

    (out / "config.json").write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("\n========== V5处理完成 ==========")
    print("处理场景数量:", len(scenes))
    print("实验记录:", out)

    if args.split == "train":
        print("训练伪标签目录:", data_out)

    print("总体检查: PASS")


if __name__ == "__main__":
    main()
