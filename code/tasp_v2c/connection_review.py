"""按几何信息抽取连接核查样本，不打开精标。"""
import numpy as np
from scipy.spatial import cKDTree

from run_diagnosis import cloud


def review_connections(sid, xyz, source_model, edge_data, local, cfg, threshold):
    folders=local/"connection_review"
    folders.mkdir(exist_ok=True)
    nodes=source_model["full"]["F1"]
    merged={tuple(sorted(x["parents"])):x for x in source_model["full"]["F4"] if len(x["parents"])==2}
    all_edges=list(enumerate(edge_data["full"]))
    accepted=[(i,e,merged[tuple(sorted((e["left"],e["right"])))]) for i,e in all_edges if e.get("F4",False)]
    samples=[]
    if accepted:
        wm=np.median([e["weight"] for _,e,_ in accepted])
        spans=[n["fit"]["horizontal_span_m"] for _,_,n in accepted]
        sm=np.median(spans)
        for high_weight in (False,True):
            for long in (False,True):
                possible=[(i,e,n) for i,e,n in accepted if (e["weight"]>=wm)==high_weight and
                          (n["fit"]["horizontal_span_m"]>=sm)==long]
                if possible:
                    # 每个非空分层取离该层几何中位数最近的一对。
                    w=np.median([e["weight"] for _,e,_ in possible])
                    s=np.median([n["fit"]["horizontal_span_m"] for _,_,n in possible])
                    i,e,_=min(possible,key=lambda v:(abs(v[1]["weight"]-w)+
                              abs(v[2]["fit"]["horizontal_span_m"]-s)/max(s,1),v[0]))
                    samples.append((i,e,f"F4_weight_{'high' if high_weight else 'low'}_span_{'long' if long else 'short'}"))
    used={i for i,_,_ in samples}
    near=[(i,e) for i,e in all_edges if i not in used and e["direction_cos"]>=threshold["min_direction"] and e["lateral_m"]>=.20]
    near.sort(key=lambda q:(abs(q[1]["alignment_cos"]-threshold["min_alignment"]),q[0]))
    samples.extend((i,e,"near_parallel_boundary") for i,e in near[:cfg["near_parallel_examples"]])
    rows=[]
    if not samples:
        return rows
    tree=cKDTree(xyz)
    for i,e,reason in samples:
        a,b=(np.asarray(nodes[e[key]]["members"],dtype=np.int64) for key in ("left","right"))
        tips=np.asarray([e["left_orig_idx"],e["right_orig_idx"]],dtype=np.int64)
        points=xyz[tips].astype(float)
        ctr=np.r_[points,points.mean(axis=0,keepdims=True)]
        near=tree.query_ball_point(ctr,cfg["context_radius_m"])
        context=np.concatenate([np.asarray(x,dtype=np.int64) for x in near])
        view=np.union1d(np.union1d(a,b),context)
        roles=np.zeros(len(view),dtype=np.int32)
        roles[np.searchsorted(view,a)]=1
        roles[np.searchsorted(view,b)]=2
        roles[np.searchsorted(view,tips)]=[3,4]
        rgb=np.array([[150,150,150],[38,107,240],[242,141,24],[25,219,216],[239,67,143]],dtype=np.uint8)[roles]
        p=folders/f"{sid}_edge_{i:04d}.ply"
        export=cloud(p,xyz,view,rgb,roles,roles>=3)
        rows.append(dict(scene=sid,edge_id=i,selection=reason,source=e["source"],path=e["path"],F4_accepted=bool(e.get("F4")),
                 relative_ply=f"connection_review/{p.name}",left_node=e["left"],right_node=e["right"],left_orig_idx=int(tips[0]),
                 right_orig_idx=int(tips[1]),endpoints_xyz=points.tolist(),offset_xyz=export["offset_xyz"],vertices=export["vertices"],
                 pair_horizontal_span_m=float(np.linalg.norm(np.ptp(xyz[np.r_[a,b],:2],axis=0))),
                 **{k:e[k] for k in ("distance_m","direction_cos","alignment_cos","lateral_m","elevation_residual_m",
                                      "weight","merged_width_m","merged_rms_m","parallel_risk")},
                 alignment_threshold=threshold["min_alignment"],review_status="PENDING_HUMAN_REVIEW",review_outcome=""))
    return rows
