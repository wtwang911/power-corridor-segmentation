"""端点 KDTree 搜索与物理连接证据，保留全部候选供审计。"""
import numpy as np
from scipy.spatial import cKDTree
from build_seed_components import pca


def proposals(xyz,nodes,radius,cfg):
    valid=[n for n in nodes if n["fit"]["status"]=="valid"]
    pts=np.asarray([x for n in valid for x in n["fit"]["endpoints"]],dtype=float).reshape(-1,3)
    tang=np.asarray([x for n in valid for x in n["fit"]["tangents"]],dtype=float).reshape(-1,3)
    pairs=cKDTree(pts).query_pairs(radius,output_type="ndarray")
    rows=[]
    for a,b in pairs:
        lo,hi=valid[a//2],valid[b//2]
        if a//2==b//2 or (lo["path"],lo["source"])!=(hi["path"],hi["source"]):
            continue
        delta=pts[b]-pts[a]
        dist=float(np.linalg.norm(delta))
        if dist<=1e-8:
            continue
        unit=delta/dist
        ta,tb=tang[a],tang[b]
        dot=float(abs(ta@tb))
        align=float(min(ta@unit,tb@(-unit)))
        lateral=float(max(np.linalg.norm(np.cross(ta,delta)),np.linalg.norm(np.cross(tb,delta))))
        elevation=float(max(abs(delta[2]-(delta@ta)*ta[2]),abs(delta[2]-(delta@tb)*tb[2])))
        p=xyz[np.r_[lo["members"],hi["members"]]].astype(float)
        center,e,axis=pca(p)
        pos=p-center
        width=float(2*np.quantile(np.linalg.norm(np.cross(pos,axis),axis=1),.9))
        rms=float(np.sqrt(e[0]+e[1]))
        coherence=float(min(abs(axis@ta),abs(axis@tb)))
        dist_score=float(np.exp(-.5*(dist/radius)**2))
        dir_score=dist_score*dot*max(align,0.)
        weight=dir_score*float(np.exp(-.5*(rms/cfg["max_rms_m"])**2))
        direction=dot>=cfg["min_direction"] and align>=cfg["min_alignment"] and lateral<=cfg["max_lateral_m"] and elevation<=cfg["max_elevation_residual_m"]
        rows.append(dict(left=lo["node"],right=hi["node"],left_side=int(a%2),right_side=int(b%2),source=lo["source"],path=lo["path"],
                         left_orig_idx=lo["fit"]["endpoint_orig_idx"][a%2],right_orig_idx=hi["fit"]["endpoint_orig_idx"][b%2],
                         distance_m=dist,direction_cos=dot,alignment_cos=align,lateral_m=lateral,elevation_residual_m=elevation,
                         merged_width_m=width,merged_rms_m=rms,merged_direction_coherence=coherence,
                         distance_weight=dist_score,direction_weight=dir_score,weight=weight,allow_direction=bool(direction),
                         parallel_risk=bool(dot>=cfg["min_direction"] and align<cfg["min_alignment"] and lateral>.20),
                         allow_fit=bool(width<=cfg["max_width_m"] and rms<=cfg["max_rms_m"] and coherence>=cfg["min_merged_direction"]),
                         direction_from_left=unit.tolist(),branch_warning=False))
    bytip={}
    for i,r in enumerate(rows):
        if r["allow_direction"] and r["allow_fit"]:
            for side,sign in (("left",1),("right",-1)):
                tip=(r[side],r[side+"_side"])
                bytip.setdefault(tip,[]).append((i,sign))
    for offers in bytip.values():
        top=max(rows[i]["weight"] for i,_ in offers)
        competitive=[(i,s) for i,s in offers if rows[i]["weight"]>=top*cfg["branch_relative_weight"]]
        for i,si in competitive:
            u=np.asarray(rows[i]["direction_from_left"])*si
            if any(v!=i and u@(np.asarray(rows[v]["direction_from_left"])*sv)<cfg["branch_min_separation_cos"]
                   for v,sv in competitive):
                rows[i]["branch_warning"]=True
    return rows
