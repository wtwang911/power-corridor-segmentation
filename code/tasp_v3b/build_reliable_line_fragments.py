"""复用 F0 局部拟合并逐点确认它仅含原 V5 Line seed。"""
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
from inspect_data import SOURCE,read_json


def build(path,source,cfg):
    obj=read_json(path)["full"]["F0"]
    parts={}
    for n in obj:
        ids=np.asarray(n["members"],dtype=np.int64)
        assert np.all(source[ids]==SOURCE["Line_seed"])
        f=n["fit"]
        if (f["status"]!="valid" or f["width_m"]>cfg["max_fragment_width_m"]
                or f["rms_m"]>cfg["max_fragment_rms_m"] or f["length_m"]<cfg["min_fragment_length_m"]):
            continue
        ends=np.asarray(f["endpoint_orig_idx"],dtype=np.int64)
        assert np.isin(ends,ids).all()
        parts[n["node"]]=dict(id=n["node"],ids=ids,end_idx=ends,tangents=np.asarray(f["tangents"],float),
                              axis=np.asarray(f["axis"],float),center=np.asarray(f["center"],float),
                              width=f["width_m"],rms=f["rms_m"],length=f["length_m"])
    return parts


def candidate_parts(xyz,q,parts,raw_direction,direction_ok,cfg):
    n=len(q)
    out=dict(component=np.full(n,-1,int),distance=np.full(n,np.inf),orth=np.full(n,np.nan),angle=np.full(n,np.nan),
             span_ok=np.zeros(n,bool),valid=np.zeros(n,bool))
    if not parts:
        return out
    ids=np.concatenate([v["ids"] for v in parts.values()])
    labels=np.repeat(list(parts),[len(v["ids"]) for v in parts.values()])
    assert len(np.unique(ids))==len(ids) and not np.isin(q,ids).any()
    dist,pos=cKDTree(xyz[ids]).query(xyz[q],distance_upper_bound=cfg["max_anchor_m"])
    good=np.isfinite(dist)
    out["distance"]=dist
    out["component"][good]=labels[pos[good]]
    buckets=defaultdict(list)
    for i in np.flatnonzero(good):
        buckets[out["component"][i]].append(i)
    for cid,sel in buckets.items():
        p=parts[cid]
        center,axis=p["center"],p["axis"]
        delta=xyz[q[sel]].astype(float)-center
        pro=delta@axis
        orth=np.linalg.norm(delta-pro[:,None]*axis,axis=1)
        edge=(xyz[p["end_idx"]]-center)@axis
        within=(pro>=edge.min()-cfg["extension_m"])&(pro<=edge.max()+cfg["extension_m"])
        cos=np.clip(np.abs(raw_direction[sel]@axis),0,1)
        angle=np.degrees(np.arccos(cos))
        out["orth"][sel]=orth
        out["angle"][sel]=angle
        out["span_ok"][sel]=within
        out["valid"][sel]=within & (orth<=cfg["orthogonal_m"]) & (angle<=cfg["max_axis_angle_deg"]) & direction_ok[sel]
    return out
