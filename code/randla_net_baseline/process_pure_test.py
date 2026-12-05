import os
import h5py
import numpy as np

H5_DIR = '/home/wwt/projects/power-corridor/data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5'
OUT_DIR = '/home/wwt/projects/power-corridor/data/processed/test_manual_annotate'

# 纯净场景及其统一的目标类别编号 (1: 杆塔/电杆, 2: 导线, 3: 其他干扰设施)
PURE_SCENES = {
    '1225.h5': 2,  # 纯导线
    '3729.h5': 1,  # 纯电杆
    '0814.h5': 3,  # 纯变电站
    '0923.h5': 3   # 纯路灯
}
ELEC_CODE = 200700

for fname, target_cls in PURE_SCENES.items():
    fpath = os.path.join(H5_DIR, fname)
    with h5py.File(fpath, 'r') as f:
        sem = f['semantics'][:]
    
    orig_idx = np.where(sem == ELEC_CODE)[0]
    out_name = fname.replace('.h5', '_pure_gt.txt')
    out_path = os.path.join(OUT_DIR, out_name)
    
    # 直接保存：最后一列带 orig_idx
    data_out = np.column_stack([np.zeros((len(orig_idx), 3)), np.full(len(orig_idx), target_cls), orig_idx])
    np.savetxt(out_path, data_out, fmt="%.4f %.4f %.4f %d %d", header="X Y Z label orig_idx", comments='')
    print(f"[Auto Processed] {fname} -> Assigned class {target_cls}, Total points: {len(orig_idx)}")

