
"""
多尺度点云局部几何特征提取
用途：电力设施粗粒度标签的精细分类
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


# ==========================================
# 1. 路径与实验参数
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

RAW = PROJECT / (
    "data/raw/whu_als/"
    "whu3d-dataset-wo-test-label/als/h5"
)

FINE = PROJECT / "data/processed/fine_labeled_v1"
SPLITS = PROJECT / "data/processed/splits_v1"
OUT = PROJECT / "data/processed/geometry_pilot_v1"

# 多尺度近邻数量
SCALES = [16, 32, 64]

# 每批处理点数
BATCH_SIZE = 4096

# CPU并行线程数
WORKERS = 4

# 初步候选语义类别
CANDIDATE_LABELS = [200700, 200601, 200900]

FEATURE_NAMES = [
    "linearity",
    "planarity",
    "scattering",
    "verticality",
    "height_range",
    "neighbor_radius"
]


# ==========================================
# 2. PCA几何特征计算
# ==========================================

def compute_features(neighbors, distances):

    # 邻域点云去中心化
    centered = neighbors - neighbors.mean(
        axis=1, keepdims=True
    )

    # 计算邻域协方差矩阵
    cov = np.einsum(
        "bki,bkj->bij", centered, centered
    ) / (neighbors.shape[1] - 1)

    # 计算特征值与特征向量
    eigvals, eigvecs = np.linalg.eigh(cov)

    eigvals = np.maximum(eigvals, 0)

    # 特征值按照从大到小排列
    l1 = eigvals[:, 2]
    l2 = eigvals[:, 1]
    l3 = eigvals[:, 0]

    valid = l1 > 1e-12

    # 防止除以0
    denominator = np.maximum(l1, 1e-12)

    # 线性度
    linearity = (l1 - l2) / denominator

    # 平面度
    planarity = (l2 - l3) / denominator

    # 散乱度
    scattering = l3 / denominator

    # 主方向竖直程度
    verticality = np.abs(eigvecs[:, 2, 2])

    # 邻域最大高差
    height_range = (
        neighbors[:, :, 2].max(axis=1)
        - neighbors[:, :, 2].min(axis=1)
    )

    # 最远近邻距离
    radius = distances[:, -1]

    features = np.column_stack([
        linearity,
        planarity,
        scattering,
        verticality,
        height_range,
        radius
    ])

    # 标记退化邻域
    features[~valid, :4] = np.nan

    return features.astype(np.float32)


# ==========================================
# 3. 验证集特征统计
# ==========================================

def print_statistics(features, fine, sem):

    print("\nK=32 几何特征中位数")

    classes = [
        (0, "Background"),
        (1, "Tower"),
        (2, "Line")
    ]

    for label, name in classes:

        # 先分析原始Electric内部的类别差异
        mask = (
            (fine == label)
            & (sem == 200700)
        )

        if not mask.any():
            continue

        values = features[mask, 1, :]
        medians = np.nanmedian(values, axis=0)

        print(f"\n{name}: {mask.sum()} points")

        for key, value in zip(
            FEATURE_NAMES, medians
        ):
            print(f"  {key}: {value:.4f}")


# ==========================================
# 4. 单个场景特征提取
# ==========================================

def process_scene(sid, group):

    print(f"\n========== {sid} ({group}) ==========")

    # 读取完整原始点云
    with h5py.File(RAW / f"{sid}.h5", "r") as f:
        xyz = f["coords"][:]
        sem = f["semantics"][:].reshape(-1)

    assert len(xyz) == len(sem)
    assert np.isfinite(xyz).all()
    assert len(xyz) >= max(SCALES)

    # 筛选候选点
    idx = np.flatnonzero(
        np.isin(sem, CANDIDATE_LABELS)
    )

    print("完整场景点数:", len(xyz))
    print("候选点数:", len(idx))

    for label in CANDIDATE_LABELS:
        print(
            f"原始类别 {label}:",
            np.sum(sem[idx] == label)
        )

    assert len(idx) > 0

    # 使用完整点云构建KD-Tree
    print("正在构建KD-Tree...")

    tree = cKDTree(xyz)

    # 保存三个尺度的六种几何特征
    features = np.empty(
        (
            len(idx),
            len(SCALES),
            len(FEATURE_NAMES)
        ),
        dtype=np.float32
    )

    # 分批进行近邻搜索
    for start in range(0, len(idx), BATCH_SIZE):

        end = min(
            start + BATCH_SIZE, len(idx)
        )

        batch_idx = idx[start:end]

        distances, neighbors = tree.query(
            xyz[batch_idx],
            k=max(SCALES),
            workers=WORKERS
        )

        # 分别计算三个尺度
        for j, k in enumerate(SCALES):

            local_xyz = xyz[neighbors[:, :k]]

            features[start:end, j, :] = (
                compute_features(
                    local_xyz,
                    distances[:, :k]
                )
            )

        if (
            end == len(idx)
            or start % (BATCH_SIZE * 10) == 0
        ):
            print(
                f"提取进度: {end}/{len(idx)} "
                f"({end / len(idx):.1%})"
            )

    # 构造输出数据
    payload = {
        "orig_idx": idx,
        "semantic": sem[idx],
        "features": features,
        "scales": np.array(SCALES),
        "feature_names": np.array(FEATURE_NAMES)
    }

    # 验证集允许读取精细标签
    if group == "val":

        with h5py.File(
            FINE / f"{sid}.h5", "r"
        ) as f:
            fine = f["fine_labels"][:]

        assert len(fine) == len(xyz)

        payload["fine_labels"] = fine[idx]

        print("\n候选范围目标覆盖率:")

        for label, name in [(1, "Tower"), (2, "Line")]:

            total = int(np.sum(fine == label))
            covered = int(np.sum(fine[idx] == label))

            if total:
                print(
                    f"{name}: {covered}/{total}, "
                    f"{covered / total:.2%}"
                )

        print_statistics(
            features, fine[idx], sem[idx]
        )

    # 保存结果
    path = OUT / f"{sid}_features.npz"

    np.savez_compressed(path, **payload)

    print("\n特征矩阵形状:", features.shape)

    print(
        "包含无效特征的点数:",
        np.sum(
            ~np.isfinite(features).all(axis=(1, 2))
        )
    )

    print("输出文件:", path)
    print("提取结果: PASS")


# ==========================================
# 5. 主程序入口
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["0040"],
        help="需要处理的场景编号"
    )

    args = parser.parse_args()

    manifest = json.loads(
        (SPLITS / "split_manifest.json").read_text()
    )

    splits = manifest["splits"]

    OUT.mkdir(parents=True, exist_ok=True)

    for sid in args.scenes:

        if sid in splits["test"]:
            raise ValueError(
                f"禁止使用测试场景: {sid}"
            )

        if sid in splits["train"]:
            group = "train"

        elif sid in splits["val"]:
            group = "val"

        else:
            raise ValueError(
                f"场景不在数据集划分中: {sid}"
            )

        process_scene(sid, group)

    print("\n========== 全部处理完成 ==========")
    print("输出目录:", OUT)


if __name__ == "__main__":
    main()
