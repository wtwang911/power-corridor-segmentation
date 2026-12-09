"""端点对局部塔参考的稀疏候选关系，仅记录几何兼容性。"""
import numpy as np
from scipy.spatial import cKDTree
from build_tower_support_regions import section_features


def build(xyz,towers,ids,owners,lines,cfg,tower_cfg):
    if not len(ids):
        return []
    tree=cKDTree(xyz[ids])
    lo,hi=xyz[:,:2].min(axis=0),xyz[:,:2].max(axis=0)
    rows=[]
    for lid,line in lines.items():
        for side,idx in enumerate(line["end_idx"]):
            point=xyz[idx].astype(float)
            far=xyz[line["end_idx"][1-side]].astype(float)
            boundary=bool(np.min(np.r_[point[:2]-lo,hi-point[:2]])<=cfg["edge_margin_m"])
            at=np.asarray(tree.query_ball_point(point,cfg["search_m"]),dtype=np.int64)
            for cid in np.unique(owners[at]):
                seed=ids[at[owners[at]==cid]]
                d=np.linalg.norm(xyz[seed]-point,axis=1)
                best=np.lexsort((seed,d))[0]
                anchor=int(seed[best]); distance=float(d[best])
                vec=xyz[anchor]-point
                align=float(line["tangents"][side]@(vec/distance)) if distance>1e-9 else None
                region=towers[cid]
                gaps,z_near=section_features(np.array([point,far]),region)
                # 将实际局部塔段、方向和离开塔区域的趋势分开。
                departure=float(gaps[1]-gaps[0])
                z_delta=float(point[2]-xyz[anchor,2])
                relative=float((xyz[anchor,2]-region["lo"])/(region["hi"]-region["lo"]))
                vertical=abs(z_delta)<=cfg["max_relative_z_m"] and relative>=cfg["min_region_interior_z_fraction"]
                continuous=z_near[0]<=tower_cfg["max_vertical_gap_m"]
                direction=align is not None and align>=cfg["min_outward_cos"]
                leave=departure>=cfg["min_departure_m"]
                supported=not boundary and distance<=cfg["max_supported_distance_m"] and vertical and continuous and direction and leave
                score=(np.exp(-.5*(distance/cfg["search_m"])**2)*max(0.,align or 0.)*
                       max(0.,1.-abs(z_delta)/(2*cfg["max_relative_z_m"])))
                reason="geometry_supported" if supported else ("boundary_unknown" if boundary else "geometry_unresolved")
                rows.append(dict(relation_id=len(rows),tower_component=int(cid),fragment=int(lid),side=side,
                                 line_endpoint_orig_idx=int(idx),tower_support_orig_idx=anchor,distance_m=distance,
                                 outward_cos=align,relative_z_m=z_delta,tower_anchor_height_fraction=relative,
                                 section_gap_m=float(gaps[0]),vertical_gap_m=float(z_near[0]),departure_m=departure,
                                 line_span_m=line["length"],line_width_m=line["width"],line_rms_m=line["rms"],
                                 tower_seed_count=region["n"],tower_occupied_layers=len(region["sections"]),
                                 boundary_unknown=boundary,geometric_support=bool(supported),geometry_score=float(score),
                                 geometry_status=reason,manual_status="PENDING_HUMAN_REVIEW"))
    return rows
