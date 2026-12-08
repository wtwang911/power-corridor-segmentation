"""用固定 V5 种子和已保存的局部拟合计算导线竞争证据。"""
import numpy as np
from scipy.spatial import cKDTree


def line_features(xyz, orig_idx, line_orig_idx, sigma_l, cached, cfg):
    assert sigma_l > 0
    known_seed = np.full(len(orig_idx), -1, dtype=np.int64)
    global_d = np.full(len(orig_idx), np.inf)
    if len(line_orig_idx):
        tree = cKDTree(xyz[line_orig_idx])
        global_d, local_id = tree.query(xyz[orig_idx], k=1)
        known_seed = line_orig_idx[local_id]
    nearest_known = np.isfinite(global_d)
    line_d = np.where(nearest_known, global_d, np.nan)
    previous = cached["ll_nearest_3d_m"]
    observed = np.isfinite(previous)
    assert np.allclose(line_d[observed], previous[observed], rtol=2e-6, atol=2e-6)
    orth = cached["ll_orthogonal_m"]
    zone = cached["ll_fit_zone"]
    fit = np.isfinite(orth) & np.isfinite(zone)
    cont = observed & fit & (zone <= cfg["line_zone_limit"])
    near = observed & (line_d <= cfg["line_distance_limit_sigma"] * sigma_l)
    evidence = near & cont & (orth <= cfg["line_orthogonal_limit_sigma"] * sigma_l)
    normalized = line_d / sigma_l
    rl_raw = np.exp(-.5 * normalized ** 2)
    # 即使全域最近距离可计算，也只有通过局部连续性检查才施加惩罚。
    return dict(line_orig_idx=known_seed, line_distance_m=line_d, line_distance_observed=observed,
                line_distance_normalized=normalized, line_proximity=near, line_fit_available=fit,
                line_continuity=cont, line_evidence=evidence, line_unknown=~evidence,
                line_orthogonal_m=orth, line_fit_zone=zone, line_angle_deg=cached["ll_angle_deg"],
                line_local_rms_m=cached["ll_local_rms_m"], line_score_raw=rl_raw,
                line_score_effective=np.where(evidence, rl_raw, 0.))
