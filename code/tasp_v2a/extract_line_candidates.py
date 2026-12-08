"""复用 V5 和三尺度几何缓存构建候选，精标字段始终不解压。"""
import numpy as np

from inspect_data import FEATURE_NAMES, SOURCE, load_points, v5


def passes(features, rule):
    return ((features[..., 0] >= rule["linearity_min"]) &
            (features[..., 1] <= rule["planarity_max"]) &
            (features[..., 3] <= rule["verticality_max"]) & np.isfinite(features).all(axis=-1))


def extract(sid, cfg):
    xyz, coarse, cache_idx, pred, provenance = load_points(sid)
    with np.load(v5.FEATURE_DIR/f"{sid}_features.npz",allow_pickle=False) as f:
        assert tuple(f["feature_names"])==FEATURE_NAMES and f["scales"].tolist()==cfg["scales"]
        assert np.array_equal(f["orig_idx"],cache_idx)
        assert not any("direction" in p or "eigenvector" in p for p in f.files)
        geometry=f["features"]
    electric=coarse[cache_idx] == cfg["source_codes"]["A1"]
    old=provenance == SOURCE["Line_seed"]
    strict=passes(geometry,cfg["v5_strict"])
    assert np.array_equal(cache_idx[electric & strict[:,-1]],np.flatnonzero(old))
    loose=passes(geometry,cfg["loose"])
    enough=loose.sum(axis=1) >= cfg["loose"]["min_passed_scales"]
    mask=enough | old[cache_idx]
    idx=cache_idx[mask]
    assert np.all(np.diff(idx)>0)
    return xyz,coarse,dict(orig_idx=idx,old_seed=old[idx],previous_label=pred[idx],
                           original_semantic=coarse[idx],loose=loose[mask],strict=strict[mask],
                           geometry=geometry[mask],v5_prediction=pred,v5_provenance=provenance,
                           cache_idx=cache_idx,cache_loose=loose,cache_strict=strict)
