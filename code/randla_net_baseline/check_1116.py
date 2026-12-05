import os, h5py, numpy as np

base = '/home/wwt/projects/power-corridor/data/processed/test_manual_annotate'
h5_p = '/home/wwt/projects/power-corridor/data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5/1116.h5'

print("Directory files:", os.listdir(base))

def load_idx(fp):
    with open(fp, 'r') as f:
        first = f.readline().strip()
    skip = 1 if any(c.isalpha() for c in first) else 0
    delim = ',' if ',' in first else None
    data = np.loadtxt(fp, skiprows=skip, delimiter=delim)
    return np.round(data[:, -1]).astype(np.int64)

t_idx = load_idx(os.path.join(base, '1116_tower.txt'))
l_idx = load_idx(os.path.join(base, '1116_line.txt'))

with h5py.File(h5_p, 'r') as f:
    sem = f['semantics'][:]
orig_e = np.where(sem == 200700)[0]

overlap = np.intersect1d(t_idx, l_idx)
valid_t = np.isin(t_idx, orig_e).all()
valid_l = np.isin(l_idx, orig_e).all()
removed_noise = len(orig_e) - (len(np.unique(t_idx)) + len(np.unique(l_idx)))

print(f'Original Electric: {len(orig_e)}')
print(f'Pure Tower (1)   : {len(t_idx)} (Unique: {len(np.unique(t_idx))}, All valid idx: {valid_t})')
print(f'Pure Line  (2)   : {len(l_idx)} (Unique: {len(np.unique(l_idx))}, All valid idx: {valid_l})')
print(f'Overlap count    : {len(overlap)} (Must be 0)')
print(f'Removed noise    : {removed_noise}')
