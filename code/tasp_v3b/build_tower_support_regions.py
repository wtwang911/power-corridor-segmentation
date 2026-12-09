"""用原 V5 Tower 种子及原分层范围建立局部区域。"""
import json
import numpy as np
from scipy.spatial import cKDTree
from inspect_data import SOURCE,read_json
from run_diagnosis import read_npz


def build(xyz,source,geo,indices,cfg):
    old=read_json(geo)
    assert not old["fine_labels_used"]
    keep={}
    for row in old["components"]:
        if row["kind"]!="tower":
            continue
        if (row["points"]>=cfg["min_seed_points"] and row["occupied_layers"]>=cfg["min_occupied_layers"]
                and row["height_span_m"]>=cfg["min_height_m"]):
            cid=row["component"]
            sections=np.asarray(json.loads(row["section_ranges_xyz"]),dtype=float)
            keep[cid]=dict(id=cid,sections=sections,lo=row["z_min"],hi=row["z_max"],n=row["points"])
    stored=read_npz(indices,("orig_idx","provenance","component"))
    assert np.array_equal(source[stored["orig_idx"]],stored["provenance"])
    mask=(stored["provenance"]==SOURCE["Tower_seed"])&np.isin(stored["component"],list(keep))
    ids=stored["orig_idx"][mask]
    own=stored["component"][mask]
    for cid,v in keep.items():
        v["indices"]=ids[own==cid]
        assert len(v["indices"])==v["n"]
        v["z"]=np.sort(xyz[v["indices"],2].astype(float))
    return keep,ids,own


def section_features(points,region):
    s=region["sections"]
    z=points[:,2]
    a=np.searchsorted(s[:,0],z,side="right")-1
    lo=np.clip(a,0,len(s)-1); hi=np.clip(a+1,0,len(s)-1)
    def zg(i):
        return np.maximum(np.maximum(s[i,0]-z,z-s[i,1]),0)
    k=np.where(zg(lo)<=zg(hi),lo,hi)
    xy=points[:,:2]
    gap=np.linalg.norm(np.maximum(np.maximum(s[k,2:4]-xy,xy-s[k,4:6]),0),axis=1)
    level=np.searchsorted(region["z"],z)
    zz=region["z"]
    dz=np.minimum(np.abs(z-zz[np.clip(level-1,0,len(zz)-1)]),np.abs(z-zz[np.minimum(level,len(zz)-1)]))
    return gap,dz


def candidate_regions(xyz,q,regions,ids,labels,cfg):
    out=dict(component=np.full(len(q),-1,int),distance=np.full(len(q),np.inf),gap=np.full(len(q),np.inf),
             vert_gap=np.full(len(q),np.inf),local=np.zeros(len(q),bool),core=np.zeros(len(q),bool))
    if not len(ids):
        return out
    dist,pos=cKDTree(xyz[ids]).query(xyz[q],distance_upper_bound=cfg["max_anchor_m"])
    out["distance"]=dist
    near=np.isfinite(dist)
    out["component"][near]=labels[pos[near]]
    for cid in np.unique(out["component"][near]):
        m=out["component"]==cid
        gap,z=section_features(xyz[q[m]],regions[cid])
        out["gap"][m]=gap
        out["vert_gap"][m]=z
    out["local"]=(out["gap"]<=cfg["max_section_gap_m"])&(out["vert_gap"]<=cfg["max_vertical_gap_m"])
    out["core"]=out["local"]&(out["gap"]<=cfg["core_section_gap_m"])
    return out
