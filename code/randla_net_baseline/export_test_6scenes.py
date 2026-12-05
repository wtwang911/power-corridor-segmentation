import os
import h5py
import numpy as np
from scipy.spatial import cKDTree

H5_DIR = '/home/wwt/projects/power-corridor/data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5'
OUT_DIR = '/home/wwt/projects/power-corridor/data/processed/test_manual_annotate'
os.makedirs(OUT_DIR, exist_ok=True)

SCENES = ['1116.h5', '5828.h5', '4317.h5', '2428.h5', '2421.h5', '4725.h5']
ELEC_CODE = 200700

def compute_pre_labels(coords, k=25, radius=2.5):
    """利用局部PCA线性度与主方向，预先将Electric点粗分为：1-杆塔(Tower/Pole), 2-导线(Power Line)"""
    tree = cKDTree(coords)
    N = len(coords)
    pre_labels = np.ones(N, dtype=np.int32)  # 默认设为 1 (杆塔)
    linearity = np.zeros(N, dtype=np.float32)

    for i in range(N):
        idx = tree.query_ball_point(coords[i], r=radius)
        if len(idx) < 5:
            _, idx = tree.query(coords[i], k=min(k, N))
        pts = coords[idx]
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # 排序特征值: l1 >= l2 >= l3
        order = np.argsort(eigvals)[::-1]
        l1, l2, l3 = eigvals[order]
        v1 = eigvecs[:, order[0]]  # 主方向向量

        lin = (l1 - l2) / (l1 + 1e-6)
        linearity[i] = lin
        cos_z = abs(v1[2])  # 与垂直方向Z轴的夹角余弦

        # 导线判据：高线性度(细长) 且 主方向接近水平(不垂直于地面)
        if lin > 0.80 and cos_z < 0.65:
            pre_labels[i] = 2  # 2 代表 Power Line (导线)

    return pre_labels, linearity

for fname in SCENES:
    fpath = os.path.join(H5_DIR, fname)
    with h5py.File(fpath, 'r') as f:
        coords = f['coords'][:]
        sem = f['semantics'][:]

    orig_idx = np.where(sem == ELEC_CODE)[0]
    e_coords = coords[orig_idx]

    # 坐标中心化方便CloudCompare显示不抖动（同时保存原始索引orig_idx以便100%还原）
    mean_xyz = e_coords.mean(axis=0)
    shifted_coords = e_coords - mean_xyz

    pre_labels, lin = compute_pre_labels(shifted_coords)
    n_tower = np.sum(pre_labels == 1)
    n_line = np.sum(pre_labels == 2)

    out_path = os.path.join(OUT_DIR, fname.replace('.h5', '_electric.txt'))
    # 列格式: X_shift, Y_shift, Z_shift, pre_label(1塔/2线), linearity, orig_idx
    data_out = np.column_stack([shifted_coords, pre_labels, lin, orig_idx])
    header = "X Y Z label linearity orig_idx"
    np.savetxt(out_path, data_out, fmt="%.4f %.4f %.4f %d %.4f %d", header=header, comments='')
    print(f"[{fname}] Total Electric: {len(orig_idx):6d} | Auto Pre-Tower(1): {n_tower:6d} | Auto Pre-Line(2): {n_line:6d} -> {out_path}")

