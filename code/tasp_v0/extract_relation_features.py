"""仅用原始坐标与种子几何计算 TT、LL、TL 关联特征。"""
import numpy as np
from scipy.spatial import cKDTree

from build_seed_components import pca

# 分数方向只描述关联强弱。带符号尺度用于诊断，不作阈值选择。
DIRECTION = {
    "tt_nearest_3d_m":"lower", "tt_nearest_xy_m":"lower", "tt_height_delta_m":"abs_lower",
    "tt_axis_distance_m":"lower", "tt_height_continuity_gap_m":"lower", "tt_local_seed_count":"higher",
    "tt_section_gap_m":"lower", "tt_section_match":"higher",
    "ll_nearest_3d_m":"lower", "ll_orthogonal_m":"lower", "ll_projection_m":"abs_lower",
    "ll_angle_deg":"lower", "ll_local_rms_m":"lower", "ll_span_gap_m":"lower",
    "ll_fit_zone":"lower", "ll_longitudinal_support":"higher",
    "tl_tower_min_3d_m":"lower", "tl_tower_line_neighbors":"higher", "tl_tower_directional_support":"higher",
    "tl_line_min_3d_m":"lower", "tl_line_tower_neighbors":"higher", "tl_line_directional_support":"higher",
}
TARGET = {name: (1 if name.startswith(("tt_", "tl_tower_")) else 2) for name in DIRECTION}


def nearest(tree, points, origin_idx, seed_idx, limit, workers):
    if tree is None:
        return np.full(len(points), np.inf), np.full(len(points), -1, dtype=np.int64)
    dist, rows = tree.query(points, k=[1,2], distance_upper_bound=limit, workers=workers)
    # 对种子点自身也提取诊断，避免用到其零距离自邻居。
    first = rows[:, 0]
    clipped = np.minimum(first, tree.n-1)
    own = (first < tree.n) & (seed_idx[clipped] == origin_idx)
    pick = own.astype(int)
    ar = np.arange(len(points))
    chosen = rows[ar, pick]
    return dist[ar, pick], np.where(chosen == tree.n, -1, chosen)


def candidate_indices(xyz, a_idx, tower, line, cfg):
    chosen = np.zeros(len(xyz), bool)
    chosen[a_idx] = True
    for start in range(0, len(xyz), 65536):
        sl = slice(start, min(start+65536,len(xyz)))
        for group in (tower,line):
            if group["tree"] is None:
                continue
            near = group["tree"].query(xyz[sl], distance_upper_bound=cfg["search_m"][group["kind"]],
                                       workers=cfg["neighbors_workers"])[0]
            chosen[sl] |= np.isfinite(near)
    idx = np.flatnonzero(chosen)
    scope = np.where(np.isin(idx,a_idx,assume_unique=True), 0, 1).astype(np.uint8)
    return idx,scope


def by_component(known, labels):
    order = np.argsort(labels, kind="stable")
    groups = np.split(order,np.flatnonzero(np.diff(labels[order]))+1) if len(order) else []
    for group in groups:
        yield labels[group[0]], known[group]


def tt_features(points, idx, tower, found, feat, cfg):
    ok = found >= 0
    if not ok.any():
        return
    q = points[ok]
    support = tower["tree"].query_ball_point(q, cfg["search_m"]["tower_support"], return_length=True,
                                             workers=cfg["neighbors_workers"])
    support -= np.isin(idx[ok], tower["orig_idx"], assume_unique=True)
    feat["tt_local_seed_count"][ok] = support
    labels = tower["labels"][found[ok]]
    for cid, select in by_component(np.flatnonzero(ok), labels):
        part = tower["components"][cid]
        p = points[select]
        horizontal,_ = nearest(part["xy_tree"], p[:, :2], idx[select],
                               tower["orig_idx"][part["members"]], np.inf, 1)
        feat["tt_nearest_xy_m"][select] = np.where(np.isfinite(horizontal),horizontal,np.nan)
        feat["tt_height_delta_m"][select] = p[:, 2] - part["center"][2]
        axis = part["fitted_axis"]
        if axis is not None:
            feat["tt_axis_distance_m"][select] = np.linalg.norm(np.cross(p-part["axis_origin"],axis), axis=1)
        z = np.sort(part["xyz"][:, 2])
        search = np.searchsorted(z,p[:, 2])
        feat["tt_height_continuity_gap_m"][select] = np.minimum(
            np.abs(p[:,2]-z[np.clip(search-1,0,len(z)-1)]),np.abs(p[:,2]-z[np.minimum(search,len(z)-1)]))
        layer = np.floor((p[:,2]-part["layer_base"])/part["layer_height"]).astype(int)
        for level, (lower, upper, _) in part["sections"].items():
            mask = layer == level
            if not np.any(mask):
                continue
            xy = p[mask, :2]
            gap = np.linalg.norm(np.maximum(np.maximum(lower - xy, xy - upper), 0), axis=1)
            feat["tt_section_gap_m"][select[mask]] = gap
            feat["tt_section_match"][select[mask]] = gap <= cfg["tower_fit"]["section_margin_m"]


def ll_features(xyz, points, line, found, feat, cfg):
    if not np.any(found >= 0):
        return
    anchor_direction = np.full((len(points),3), np.nan)
    params = cfg["line_fit"]
    ok = np.flatnonzero(found >= 0)
    labels = line["labels"][found[ok]]
    for cid, select in by_component(ok, labels):
        part = line["components"][cid]
        fit = part["fit"]
        if fit is None:
            continue
        anchors = np.searchsorted(part["members"], found[select])
        assert np.array_equal(part["members"][anchors], found[select])
        valid = fit["valid"][anchors]
        select, anchors = select[valid], anchors[valid]
        if not len(select):
            continue
        direction = fit["axis"][anchors]
        delta = points[select] - fit["center"][anchors]
        projection = np.einsum("ij,ij->i", delta, direction)
        feat["ll_projection_m"][select] = projection
        feat["ll_orthogonal_m"][select] = np.linalg.norm(delta-direction*projection[:,None],axis=1)
        feat["ll_local_rms_m"][select] = fit["rms"][anchors]
        gap = np.maximum(np.maximum(fit["low"][anchors] - projection, projection - fit["high"][anchors]),0)
        feat["ll_span_gap_m"][select] = gap
        feat["ll_fit_zone"][select] = np.where(gap == 0,0,np.where(gap<=params["extension_m"],1,2))
        feat["ll_longitudinal_support"][select] = (
            np.abs(fit["projections"][anchors] - projection[:,None]) <= params["longitudinal_support_m"]).sum(axis=1)
        anchor_direction[select] = direction
    # 缓存的 K32 统计未保存方向；在原始全场分批重算，只用于有效导线拟合点。
    select = np.flatnonzero(np.isfinite(anchor_direction[:,0]))
    if not len(select):
        return
    raw_tree = cKDTree(xyz)
    for start in range(0,len(select),cfg["chunk_size"]):
        sub = select[start:start+cfg["chunk_size"]]
        indices = raw_tree.query(points[sub],k=min(len(xyz),params["candidate_pca_k"]),
                                 workers=cfg["neighbors_workers"])[1]
        _, eig, vectors = pca(xyz[indices].astype(np.float64))
        dot = np.abs(np.einsum("ij,ij->i",vectors,anchor_direction[sub]))
        linearity = (eig[:,2]-eig[:,1])/np.maximum(eig[:,2],1e-12)
        valid = (eig[:,2]>1e-12) & (linearity>=params["candidate_pca_min_linearity"])
        feat["ll_angle_deg"][sub] = np.where(valid,np.degrees(np.arccos(np.clip(dot,0,1))),np.nan)


def tl_pairs(sid, tower, line, cfg):
    rows = []
    if tower["tree"] is None:
        return rows
    rules = cfg["tl"]
    for ln in line["components"]:
        endpoints = ln["endpoints"]
        if endpoints is None:
            continue
        for side, endpoint in enumerate(endpoints):
            direction = ln["fit"]["axis"][ln["end_ids"][side]].copy()
            vector = (endpoint-ln["center"]) @ direction
            if vector < 0:
                direction *= -1
            neighbors = tower["tree"].query_ball_point(endpoint, cfg["search_m"]["tower_line"])
            for cid in np.unique(tower["labels"][neighbors]):
                tr = tower["components"][cid]
                upper_delta = tr["upper"] - endpoint
                dist = np.linalg.norm(upper_delta)
                cosine = float(upper_delta @ direction / dist) if dist>0 else None
                radial = float(np.linalg.norm(np.cross(upper_delta,direction)))
                seed_distance, seed_in_component = tr["tree"].query(endpoint)
                rows.append(dict(scene=sid, tower_component=int(cid), line_component=ln["index"], endpoint=side,
                                 line_endpoint_orig_idx=int(line["orig_idx"][ln["members"][ln["end_ids"][side]]]),
                                 nearest_tower_orig_idx=int(tower["orig_idx"][tr["members"][seed_in_component]]),
                                 x=endpoint[0],y=endpoint[1],z=endpoint[2],
                                 dist_3d_m=float(seed_distance),
                                 dist_xy_m=float(tr["xy_tree"].query(endpoint[:2])[0]),
                                 endpoint_minus_tower_upper_z_m=float(-upper_delta[2]),
                                 direction_cosine=cosine, extension_radial_m=radial,
                                 directional_support=bool(cosine is not None and cosine>=rules["support_min_direction_cosine"]
                                                          and radial<=rules["fit_radial_limit_m"])))
    return rows


def tl_context(rows, group, found, feat):
    own, other = group["kind"], "line" if group["kind"] == "tower" else "tower"
    cid, counterpart = own+"_component", other+"_component"
    collected = {}
    for r in rows:
        collected.setdefault(r[cid], []).append(r)
    known = np.flatnonzero(found>=0)
    comp = group["labels"][found[known]]
    for k, values in collected.items():
        indices = known[comp == k]
        feat[f"tl_{own}_min_3d_m"][indices] = min(r["dist_3d_m"] for r in values)
        feat[f"tl_{own}_{other}_neighbors"][indices] = len({r[counterpart] for r in values})
        feat[f"tl_{own}_directional_support"][indices] = len({r[counterpart] for r in values if r["directional_support"]})


def extract(sid, xyz, a_idx, tower, line, cfg):
    idx, scope = candidate_indices(xyz,a_idx,tower,line,cfg)
    p = xyz[idx].astype(np.float64)
    features = {name:np.full(len(idx),np.nan,np.float32) for name in DIRECTION}
    found = {}
    for group in (tower,line):
        kind = group["kind"]
        dist, found[kind] = nearest(group["tree"], p, idx, group["orig_idx"],
                                     cfg["search_m"][kind], cfg["neighbors_workers"])
        features[("tt" if kind=="tower" else "ll")+"_nearest_3d_m"][:] = np.where(np.isfinite(dist),dist,np.nan)
    tt_features(p,idx,tower,found["tower"],features,cfg)
    ll_features(xyz,p,line,found["line"],features,cfg)
    relations = tl_pairs(sid,tower,line,cfg)
    for group in (tower,line):
        tl_context(relations,group,found[group["kind"]],features)
    # 每组 TL 计数使用分量编号去重；不存在观测时特征保持未知。
    towers, lines = {}, {}
    for r in relations:
        towers.setdefault(r["tower_component"],set()).add(r["line_component"])
        lines.setdefault(r["line_component"],set()).add(r["tower_component"])
    for r in relations:
        r["tower_nearby_line_components"] = len(towers[r["tower_component"]])
        r["line_nearby_tower_components"] = len(lines[r["line_component"]])
    ids = {}
    for kind,group in (("tower",tower),("line",line)):
        ids[kind+"_component"] = np.full(len(idx),-1,dtype=np.int32)
        ok = found[kind]>=0
        ids[kind+"_component"][ok] = group["labels"][found[kind][ok]]
    assert np.array_equal(idx[scope == 0], a_idx)
    assert np.all(np.diff(idx)>0)
    return dict(orig_idx=idx,scope=scope,**ids,**features), relations
