
"""
V6：WHU-ALS弱监督数据加载与RandLA-Net输入构建。
保留原始点索引，不修改原始数据。
"""

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree


PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

PSEUDO = (
    PROJECT / "data/processed/pseudo_labels_v5_1"
    / "from_v5_20261205_201658_560350"
)

SPLITS = PROJECT / "data/processed/splits_v1"

N_POINTS = 4096
K = 16
NUM_LAYERS = 4
RATIOS = [4, 4, 4, 4]

IGNORE = 255


# ==========================================
# 1. 读取训练场景
# ==========================================

def load_train_scene(sid):

    manifest = json.loads(
        (SPLITS / "split_manifest.json").read_text()
    )

    assert sid in manifest["splits"]["train"]
    assert sid not in manifest["splits"]["val"]
    assert sid not in manifest["splits"]["test"]

    with h5py.File(
        RAW / f"{sid}.h5", "r"
    ) as f:

        xyz = f["coords"][:]
        raw_sem = f["semantics"][:].reshape(-1)

    with np.load(
        PSEUDO / f"{sid}_pseudo.npz",
        allow_pickle=False
    ) as data:

        labels = data["pseudo_labels"]
        confidence = data["confidence"]
        provenance = data["provenance"]

    n = len(xyz)

    assert xyz.shape == (n, 3)
    assert labels.shape == (n,)
    assert confidence.shape == (n,)
    assert provenance.shape == (n,)
    assert raw_sem.shape == (n,)

    assert np.isfinite(xyz).all()
    assert np.isfinite(confidence).all()

    assert np.isin(
        labels, [0, 1, 2, 255]
    ).all()

    assert np.isin(
        provenance, [0, 1, 2, 3, 4, 255]
    ).all()

    assert np.all(
        (confidence >= 0) & (confidence <= 1)
    )

    assert np.array_equal(
        labels == IGNORE,
        confidence == 0
    )

    # 检查原始未标注点是否被误赋背景
    invalid_raw = raw_sem < 0

    assert not np.any(
        invalid_raw & (labels != IGNORE)
    ), f"{sid}: 原始无效标签获得了监督标签"

    # 目标伪标签必须来自原始Electric
    assert not np.any(
        np.isin(labels, [1, 2])
        & (raw_sem != 200700)
    )

    expected_labels = {
        0: 0,
        1: 0,
        2: 1,
        3: 2,
        4: 1,
        255: 255
    }

    for source, label in expected_labels.items():

        mask = provenance == source

        assert np.all(labels[mask] == label)

    # 验证V5的监督权重
    expected_weights = np.where(
        provenance == 255,
        0.0,
        np.where(provenance == 4, 0.5, 1.0)
    )

    assert np.array_equal(
        confidence, expected_weights
    )

    return {
        "scene": sid,
        "xyz": xyz,
        "labels": labels,
        "confidence": confidence,
        "provenance": provenance
    }


# ==========================================
# 2. 抽取局部点云块
# ==========================================

def sample_block(scene, tree, center, rng):

    xyz = scene["xyz"]

    assert len(xyz) >= N_POINTS

    rows = tree.query(
        xyz[center],
        k=N_POINTS
    )[1]

    rows = rows[rng.permutation(N_POINTS)]

    assert len(np.unique(rows)) == N_POINTS

    coordinates = xyz[rows]

    # 坐标局部中心化
    offset = coordinates.mean(axis=0)

    centered = np.ascontiguousarray(
        (coordinates - offset).astype(np.float32)
    )

    block = {
        "xyz": centered,
        "labels": scene["labels"][rows],
        "confidence": scene["confidence"][rows],
        "provenance": scene["provenance"][rows],
        "orig_idx": rows,
        "offset": offset
    }

    # 检查索引同步关系
    assert np.array_equal(
        block["labels"],
        scene["labels"][rows]
    )

    assert np.array_equal(
        block["confidence"],
        scene["confidence"][rows]
    )

    return block


# ==========================================
# 3. 构建RandLA-Net网络输入
# ==========================================

def make_inputs(xyz, device):

    assert xyz.shape == (N_POINTS, 3)

    xyz = np.ascontiguousarray(
        xyz, dtype=np.float32
    )

    inputs = {
        "xyz": [],
        "neigh_idx": [],
        "sub_idx": [],
        "interp_idx": [],
        "features": torch.from_numpy(
            xyz.T.copy()[None]
        ).to(device)
    }

    current = xyz

    for ratio in RATIOS:

        tree = cKDTree(current)

        neighbors = tree.query(
            current, k=K
        )[1]

        next_n = len(current) // ratio

        sub_points = current[:next_n]

        pool = neighbors[:next_n]

        sub_tree = cKDTree(sub_points)

        interp = sub_tree.query(
            current, k=1
        )[1][:, None]

        inputs["xyz"].append(
            torch.from_numpy(
                current[None]
            ).float().to(device)
        )

        inputs["neigh_idx"].append(
            torch.from_numpy(
                neighbors[None]
            ).long().to(device)
        )

        inputs["sub_idx"].append(
            torch.from_numpy(
                pool[None]
            ).long().to(device)
        )

        inputs["interp_idx"].append(
            torch.from_numpy(
                interp[None]
            ).long().to(device)
        )

        current = sub_points

    return inputs


# ==========================================
# 4. 构建E1、E2、E3监督标签
# ==========================================

def make_supervision(block, mode, device):

    labels = block["labels"].astype(
        np.int64, copy=True
    )

    confidence = block[
        "confidence"
    ].astype(np.float32, copy=True)

    provenance = block["provenance"]

    if mode == "E1":

        # 只保留基础种子
        labels[provenance == 4] = IGNORE

        weights = (
            labels != IGNORE
        ).astype(np.float32)

    elif mode == "E2":

        # 完整伪标签，等权重
        weights = (
            labels != IGNORE
        ).astype(np.float32)

    elif mode == "E3":

        # 完整伪标签，置信度加权
        weights = confidence

    else:
        raise ValueError(mode)

    assert np.array_equal(
        labels == IGNORE,
        weights == 0
    )

    target = torch.from_numpy(
        labels[None]
    ).long().to(device)

    weights = torch.from_numpy(
        weights[None]
    ).float().to(device)

    return target, weights
