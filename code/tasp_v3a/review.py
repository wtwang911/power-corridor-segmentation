"""复用旧核查 PLY，并以无精标几何抽取少量冲突邻域。"""
import numpy as np
from scipy.spatial import cKDTree

from inspect_data import read_csv,read_json,sha
from run_diagnosis import cloud


def connection_index(pools):
    rows=read_csv(pools["line"]/"connection_review_manifest.csv")
    assert len(rows)==10
    edges={}
    nodes={}
    for s in ("1116","2428"):
        edges[s]=read_json(pools["fragments"]/f"{s}_edges.json")["full"]
        nodes[s]=read_json(pools["fragments"]/f"{s}_fragments.json")["full"]["F1"]
    result=[]
    for row in rows:
        sid=row["scene"]
        e=edges[sid][int(row["edge_id"])]
        assert row["review_status"]=="PENDING_HUMAN_REVIEW" and not row["review_outcome"]
        tips=[]
        for side in ("left","right"):
            node=nodes[sid][e[side]]
            assert node["node"]==int(row[f"{side}_node"])
            assert node["fit"]["endpoint_orig_idx"][e[side+"_side"]]==int(row[f"{side}_orig_idx"])
            tips.append(node["fit"]["tangents"][e[side+"_side"]])
        assert np.isclose(float(row["distance_m"]),e["distance_m"],rtol=0,atol=1e-12)
        p=pools["line_data"]/row["relative_ply"]
        result.append(dict(row,ply_path=str(p),ply_sha256=sha(p),left_tangent_xyz=tips[0],right_tangent_xyz=tips[1]))
    return result


def conflict_regions(scenes,pools,folder,cfg):
    plans={}
    for s,(xyz,p) in scenes.items():
        if s not in ("1116","2428"):
            continue
        q=p["orig_idx"]
        use=np.flatnonzero(p["D"]&p["L0"])
        if not len(use):
            continue
        # 新冲突区可查询全部冻结 F4 几何端点，旧 10 份人工核查文件原样复用。
        edges=read_json(pools["fragments"]/f"{s}_edges.json")["full"]
        tips=[(e[k],i) for i,e in enumerate(edges) if e.get("F4",False) for k in ("left_orig_idx","right_orig_idx")]
        if tips:
            dd,k=cKDTree(xyz[[a for a,_ in tips]]).query(xyz[q[use]])
            near=dd<=cfg["endpoint_near_m"]
            if near.any():
                j=np.flatnonzero(near)[np.argmin(dd[near])]
                plans.setdefault("near_line_endpoint",[]).append((float(dd[j]),s,int(use[j]),tips[k[j]]))
        rel=p["tower_relative_z"][use]
        height=p["tower_component_height_m"][use]
        horizontal=p["tower_center_xy_distance_m"][use]
        large=height>=cfg["min_tower_height_m"]
        edge1,edge2=cfg["body_fraction"]
        mid=large&(rel>=edge1)&(rel<=edge2)
        if mid.any():
            score=abs(rel-.50)*.45+horizontal
            j=np.flatnonzero(mid)[np.argmin(score[mid])]
            plans.setdefault("tower_body_linear_proxy",[]).append((float(score[j]),s,int(use[j]),None))
        upper=large&(rel>=cfg["upper_fraction_min"])&(rel<=1.20)&(horizontal>=cfg["upper_min_horizontal_m"])
        if upper.any():
            score=abs(rel-1.)+.35/(.25+horizontal)
            j=np.flatnonzero(upper)[np.argmin(score[upper])]
            plans.setdefault("upper_transverse_crossarm_proxy",[]).append((float(score[j]),s,int(use[j]),None))
    target=folder/"conflict_review"
    target.mkdir(exist_ok=False)
    result=[]
    trees={}
    for kind,opts in plans.items():
        score,s,i,tip=min(opts)
        xyz,p=scenes[s]
        q=p["orig_idx"]
        center=int(q[i])
        if s not in trees:
            trees[s]=cKDTree(xyz)
        indices=np.sort(np.asarray(trees[s].query_ball_point(xyz[center],cfg["radius_m"]),dtype=np.int64))
        sel=(q>=indices[0])&(q<=indices[-1])&np.isin(q,indices,assume_unique=True)
        pos=np.searchsorted(indices,q[sel])
        labels=np.zeros(len(indices),np.int32)
        labels[pos]=p["D"][sel].astype(int)+2*p["L0"][sel].astype(int)
        labels[np.searchsorted(indices,center)]=4
        colors=np.array([[159,159,159],[37,105,230],[242,149,36],[218,60,165],[35,225,216]],dtype=np.uint8)[labels]
        out=target/f"{s}_{kind}.ply"
        saved=cloud(out,xyz,indices,colors,labels,labels==4)
        dz=p["tower_relative_z"][i]
        horizontal=p["tower_center_xy_distance_m"][i]
        result.append(dict(scene=s,selection=kind,center_orig_idx=center,center_xyz=xyz[center].astype(float).tolist(),
                           nearest_f4_endpoint_orig_idx=tip[0] if tip is not None else None,
                           f4_edge_id=tip[1] if tip is not None else None,tower_component=int(p["tower_component"][i]),
                           relative_tower_height=float(dz) if np.isfinite(dz) else None,
                           component_center_xy_offset_m=float(horizontal) if np.isfinite(horizontal) else None,
                           selection_score=score,distance_to_endpoint_m=score if tip is not None else None,
                           neighbor_conflict_candidates=int((labels==3).sum())+1,
                           review_status="PENDING_HUMAN_REVIEW",review_outcome="",ply_path=str(out),ply_sha256=sha(out),**saved))
    return result
