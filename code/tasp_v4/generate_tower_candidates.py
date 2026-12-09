"""复用 TASP-0 种子尺度与 TASP-1 D 两倍距离。"""
import numpy as np
from inspect_data import SOURCE
from build_seed_components import build_kind
from extract_relation_features import nearest
from tower_distance_propagation import distance_score


def tower(sid,xyz,q,provenance,cfg,mult):
    seeds=np.flatnonzero(provenance==SOURCE["Tower_seed"])
    # 原规则在没有正最近邻距离时仍使用下界。没有种子则无任何有效邻居。
    if not len(seeds):
        return (np.zeros(len(q),bool),np.full(len(q),np.nan,np.float32),
                np.full(len(q),np.nan),dict(tower_seed_points=0,tower_radius_m=None,tower_threshold_m=None,
                                            tower_scale_status="no_seed"))
    part=build_kind(sid,"tower",seeds,xyz,cfg)
    radius=part["summary"]["radius_m"]
    assert radius>0 and np.isfinite(radius)
    d,which=nearest(part["tree"],xyz[q].astype(float),q,seeds,cfg["search_m"]["tower"],cfg["neighbors_workers"])
    # 与历史关系文件对齐，先以 float32 保存最近距离，再归一化。
    d=np.where(np.isfinite(d),d,np.nan).astype(np.float32)
    relative=np.full(len(q),np.nan)
    ok=np.isfinite(d)
    relative[ok]=distance_score(d[ok],radius)
    cut=relative<=mult
    nn=part["tree"].query(part["xyz"],k=[2],workers=cfg["neighbors_workers"])[0]
    assert not np.isin(q,seeds).any()
    return cut,d,relative,dict(tower_seed_points=len(seeds),tower_radius_m=radius,tower_threshold_m=mult*radius,
                tower_scale_status="estimated" if np.any(np.isfinite(nn)&(nn>0)) else "historical_lower_bound_no_positive_neighbor")
