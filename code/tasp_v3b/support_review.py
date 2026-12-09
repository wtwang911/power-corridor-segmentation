"""用冻结几何选择少量人工对照，保留旧样本类别。"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from inspect_data import read_csv,sha
from run_diagnosis import cloud


def review(joint,records,geometry,folder,radius):
    old=[]
    for name,kind in (("connection_review_manifest.csv","prior_line_fragment_connection"),
                      ("conflict_region_review_manifest.csv","prior_tower_line_label_conflict")):
        for row in read_csv(joint/name):
            assert row["review_status"]=="PENDING_HUMAN_REVIEW" and not row["review_outcome"]
            p=Path(row["ply_path"])
            assert sha(p)==row["ply_sha256"]
            old.append(dict(row,record_type=kind))
    assert len(old)==13
    pool=[r for s,v in records.items() if s in ("1116","2428") for r in v]
    supported=[r for r in pool if r["geometric_support"]]
    chosen=[]
    if supported:
        w=np.median([r["geometry_score"] for r in supported])
        d=np.median([r["outward_cos"] for r in supported])
        s=np.median([r["line_span_m"] for r in supported])
        for hi,long in ((False,False),(False,True),(True,False),(True,True)):
            group=[r for r in supported if (r["geometry_score"]>=w)==hi and (r["line_span_m"]>=s)==long]
            if group:
                chosen.append((min(group,key=lambda r:(abs(r["outward_cos"]-d),r["scene"],r["relation_id"])),
                               f"geometry_score_{'high' if hi else 'low'}_span_{'long' if long else 'short'}"))
    for state in ("boundary_unknown","geometry_unresolved"):
        rows=[r for r in pool if r["geometry_status"]==state]
        if rows:
            chosen.append((max(rows,key=lambda r:r["geometry_score"]),state))
    out=folder/"support_review"
    out.mkdir(exist_ok=False)
    trees={}
    fresh=[]
    for r,category in chosen:
        s=r["scene"]
        xyz=geometry[s]
        if s not in trees:
            trees[s]=cKDTree(xyz)
        end=np.array([r["tower_support_orig_idx"],r["line_endpoint_orig_idx"]],dtype=np.int64)
        center=xyz[end].astype(float).mean(axis=0,keepdims=True)
        parts=trees[s].query_ball_point(np.r_[xyz[end],center],radius)
        idx=np.unique(np.concatenate([np.asarray(q,dtype=np.int64) for q in parts]+[end]))
        code=np.zeros(len(idx),dtype=np.int32)
        code[np.searchsorted(idx,end)]=[1,2]
        color=np.array([[150,150,150],[43,105,234],[38,216,172]],dtype=np.uint8)[code]
        path=out/f"{s}_support_{r['relation_id']:05d}.ply"
        rec=cloud(path,xyz,idx,color,code,code>0)
        fresh.append(dict(r,record_type="new_potential_tower_line_relation",sampling_stratum=category,
                          ply_path=str(path),ply_sha256=sha(path),review_status="PENDING_HUMAN_REVIEW",review_outcome="",**rec))
    return old+fresh,fresh
