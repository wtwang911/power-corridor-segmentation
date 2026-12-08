"""固定范围内按原始 Tower 种子的距离给出单轮传播建议。"""
import numpy as np

BG, TOWER, LINE, IGNORE = 0, 1, 2, 255


def candidates(coarse, v5, relation, raw_code):
    """只在 V5 忽略的有效 200700 内启用关联，返回关系数组的行号。"""
    idx = relation["orig_idx"]
    assert idx.ndim == 1 and np.all(np.diff(idx) > 0)
    assert not len(idx) or (idx[0] >= 0 and idx[-1] < len(v5))
    seed_known = np.isfinite(relation["tt_nearest_3d_m"])
    assert np.array_equal(seed_known, relation["tower_component"] >= 0)
    select = (coarse[idx] == raw_code) & (coarse[idx] >= 0) & (v5[idx] == IGNORE) & seed_known
    return np.flatnonzero(select)


def distance_score(distance, radius):
    assert radius > 0 and np.all(np.isfinite(distance) & (distance >= 0))
    return np.asarray(distance, dtype=np.float64) / radius


def apply_tower(v5, orig_idx):
    """对基线拷贝只改 Ignore，保持冻结的 V5 版本与原始点顺序。"""
    assert len(orig_idx) == len(np.unique(orig_idx))
    assert np.all((orig_idx >= 0) & (orig_idx < len(v5)))
    assert np.all(v5[orig_idx] == IGNORE)
    pred = v5.copy()
    pred[orig_idx] = TOWER
    return pred
