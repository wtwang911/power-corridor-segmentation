
"""
V6：训练集完整审计与目标感知采样实验。

仅使用训练集，不运行网络，不读取测试集。
E1、E2、E3共用相同的局部块。
"""

import csv
import json
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dataset import (
    PROJECT,
    PSEUDO,
    SPLITS,
    N_POINTS,
    load_train_scene,
    sample_block
)


# ==========================================
# 1. 实验参数
# ==========================================

SEED = 42

UNIFORM_BLOCKS = 4
TOWER_BLOCKS = 4
LINE_BLOCKS = 4

CLASSES = {
    0: "Background",
    1: "Tower",
    2: "Line",
    255: "Ignore"
}

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

OUT = (
    PROJECT / "experiments/randla_v6"
    / "sampling_pilot" / RUN_ID
)

DATA_OUT = (
    PROJECT / "data/processed/sampling_v6"
    / RUN_ID
)


# ==========================================
# 2. 生成场景采样计划
# ==========================================

def make_schedule(scene, rng):

    labels = scene["labels"]

    n = len(labels)

    schedule = []

    # 优先生成目标中心
    # 同类别中心不重复抽取
    for label, mode, requested in [
        (1, "Tower", TOWER_BLOCKS),
        (2, "Line", LINE_BLOCKS)
    ]:

        pool = np.flatnonzero(labels == label)

        count = min(requested, len(pool))

        if count:

            centers = rng.choice(
                pool,
                size=count,
                replace=False
            )

            for center in centers:

                schedule.append(
                    (mode, mode, int(center))
                )

        # 类别缺失或样本不足时
        # 使用随机中心补足
        for _ in range(requested - count):

            schedule.append(
                (
                    mode,
                    "UniformFallback",
                    int(rng.integers(n))
                )
            )

    # 普通随机中心
    for _ in range(UNIFORM_BLOCKS):

        schedule.append(
            (
                "Uniform",
                "Uniform",
                int(rng.integers(n))
            )
        )

    rng.shuffle(schedule)

    assert len(schedule) == (
        UNIFORM_BLOCKS
        + TOWER_BLOCKS
        + LINE_BLOCKS
    )

    return schedule


# ==========================================
# 3. 统计局部块类别分布
# ==========================================

def block_statistics(block):

    labels = block["labels"]
    confidence = block["confidence"]
    provenance = block["provenance"]

    result = {}

    for label, name in CLASSES.items():

        result[name.lower()] = int(
            np.sum(labels == label)
        )

    result["tower_seed"] = int(
        np.sum(provenance == 2)
    )

    result["tower_expansion"] = int(
        np.sum(provenance == 4)
    )

    # 三种监督模式
    e1_valid = (
        (labels != 255)
        & (provenance != 4)
    )

    e2_valid = labels != 255

    result["E1_valid"] = int(
        e1_valid.sum()
    )

    result["E2_valid"] = int(
        e2_valid.sum()
    )

    result["E3_weight_sum"] = float(
        confidence.sum()
    )

    result["E1_tower"] = int(
        np.sum(e1_valid & (labels == 1))
    )

    result["has_tower"] = int(
        np.any(labels == 1)
    )

    result["has_line"] = int(
        np.any(labels == 2)
    )

    result["has_target"] = int(
        np.isin(labels, [1, 2]).any()
    )

    assert sum(
        result[k] for k in [
            "background",
            "tower",
            "line",
            "ignore"
        ]
    ) == N_POINTS

    return result


# ==========================================
# 4. 保存CSV
# ==========================================

def save_csv(path, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 5. 主程序
# ==========================================

def main():

    manifest_path = (
        SPLITS / "split_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text()
    )

    scenes = manifest["splits"]["train"]

    assert len(scenes) == 21

    assert len(set(scenes)) == len(scenes)

    assert not (
        set(scenes)
        & set(manifest["splits"]["val"])
    )

    assert not (
        set(scenes)
        & set(manifest["splits"]["test"])
    )

    OUT.mkdir(parents=True, exist_ok=False)

    DATA_OUT.mkdir(
        parents=True, exist_ok=False
    )

    scene_rows = []
    block_rows = []

    for sid in scenes:

        print(f"\n========== {sid} ==========")

        # 完整数据加载及质量检查
        scene = load_train_scene(sid)

        labels = scene["labels"]

        scene_rows.append({
            "scene": sid,
            "total": len(labels),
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
            )
        })

        print("Data audit: PASS")

        # 每次只加载一个场景的KD-Tree
        tree = cKDTree(scene["xyz"])

        # 独立且可复现的场景随机种子
        rng = np.random.default_rng(
            np.random.SeedSequence([
                SEED, int(sid)
            ])
        )

        schedule = make_schedule(
            scene, rng
        )

        all_indices = []
        center_indices = []
        actual_modes = []

        for block_id, (
            requested, actual, center
        ) in enumerate(schedule):

            block = sample_block(
                scene, tree, center, rng
            )

            rows = block["orig_idx"]

            # 再次确认原始索引对应关系
            assert np.array_equal(
                block["labels"],
                labels[rows]
            )

            assert np.array_equal(
                block["confidence"],
                scene["confidence"][rows]
            )

            assert np.array_equal(
                block["provenance"],
                scene["provenance"][rows]
            )

            stats = block_statistics(block)

            block_rows.append({
                "scene": sid,
                "block": block_id,
                "requested_mode": requested,
                "actual_mode": actual,
                "center_idx": center,
                **stats
            })

            all_indices.append(rows)
            center_indices.append(center)
            actual_modes.append(actual)

            print(
                f"Block {block_id:02d} "
                f"{actual:<16} "
                f"B={stats['background']:>4} "
                f"T={stats['tower']:>4} "
                f"L={stats['line']:>4} "
                f"I={stats['ignore']:>4}"
            )

        # 保存采样索引，不重复保存坐标
        np.savez_compressed(
            DATA_OUT / f"{sid}_samples.npz",
            orig_idx=np.asarray(all_indices),
            center_idx=np.asarray(
                center_indices
            ),
            actual_mode=np.asarray(
                actual_modes
            )
        )

        print("Sampling: PASS")

        del scene, tree, labels

    # ======================================
    # 6. 完整训练数据验收
    # ======================================

    expected_totals = {
        "total": 47908813,
        "background": 47172844,
        "tower": 54670,
        "line": 56368,
        "ignore": 624931
    }

    actual_totals = {
        key: sum(
            row[key] for row in scene_rows
        )
        for key in expected_totals
    }

    assert actual_totals == expected_totals, (
        "训练集统计与V5.1归档结果不一致"
    )

    assert len(block_rows) == 252

    print("\nV5.1数据一致性检查: PASS")

    # ======================================
    # 7. 按采样方式统计结果
    # ======================================

    summary = []

    print("\n========== 采样方式统计 ==========")

    for mode in [
        "Uniform",
        "Tower",
        "Line",
        "UniformFallback",
        "ALL"
    ]:

        selected = [
            r for r in block_rows
            if mode == "ALL"
            or r["actual_mode"] == mode
        ]

        if not selected:
            continue

        count = len(selected)

        total = count * N_POINTS

        result = {
            "mode": mode,
            "blocks": count,
            "sampled_points": total
        }

        for cls in [
            "background",
            "tower",
            "line",
            "ignore"
        ]:

            result[cls] = sum(
                r[cls] for r in selected
            )

            result[f"{cls}_ratio"] = (
                result[cls] / total
            )

        result["target_block_ratio"] = (
            sum(r["has_target"]
                for r in selected) / count
        )

        result["tower_block_ratio"] = (
            sum(r["has_tower"]
                for r in selected) / count
        )

        result["line_block_ratio"] = (
            sum(r["has_line"]
                for r in selected) / count
        )

        summary.append(result)

        print(f"\n{mode}: {count} blocks")

        for cls in [
            "background",
            "tower",
            "line",
            "ignore"
        ]:

            print(
                f"  {cls:<12} "
                f"{result[cls]:>9,} "
                f"({result[f'{cls}_ratio']:.2%})"
            )

        print(
            "  Target block ratio:",
            f"{result['target_block_ratio']:.2%}"
        )

    # ======================================
    # 8. 检查无有效监督的训练块
    # ======================================

    empty_e1 = sum(
        r["E1_valid"] == 0
        for r in block_rows
    )

    empty_e2 = sum(
        r["E2_valid"] == 0
        for r in block_rows
    )

    empty_e3 = sum(
        r["E3_weight_sum"] == 0
        for r in block_rows
    )

    print("\n========== 监督有效性检查 ==========")

    print("E1无监督块:", empty_e1)
    print("E2无监督块:", empty_e2)
    print("E3无监督块:", empty_e3)

    # ======================================
    # 9. 保存实验记录
    # ======================================

    save_csv(
        OUT / "scene_audit.csv",
        scene_rows
    )

    save_csv(
        OUT / "block_statistics.csv",
        block_rows
    )

    save_csv(
        OUT / "sampling_summary.csv",
        summary
    )

    config = {
        "run_id": RUN_ID,
        "seed": SEED,
        "points_per_block": N_POINTS,
        "uniform_blocks": UNIFORM_BLOCKS,
        "tower_blocks": TOWER_BLOCKS,
        "line_blocks": LINE_BLOCKS,
        "dataset_version": manifest["version"],
        "train_scenes": scenes,
        "pseudo_label_directory": str(PSEUDO),
        "sample_directory": str(DATA_OUT),
        "split_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "dataset_script_sha256": hashlib.sha256(
            Path(__file__).with_name(
                "dataset.py"
            ).read_bytes()
        ).hexdigest(),
        "empty_E1_blocks": empty_e1,
        "empty_E2_blocks": empty_e2,
        "empty_E3_blocks": empty_e3,
        "test_data_used": False
    }

    (OUT / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )

    print("\n========== 采样实验完成 ==========")

    print("训练场景数量:", len(scenes))
    print("采样块数量:", len(block_rows))
    print("采样点次:", len(block_rows) * N_POINTS)

    if empty_e1 or empty_e2 or empty_e3:

        print(
            "WARNING: 存在无有效监督块，"
            "正式训练前需要统一处理"
        )

    else:

        print("监督有效性检查: PASS")

    print("实验结果:", OUT)
    print("采样索引:", DATA_OUT)


if __name__ == "__main__":
    main()
