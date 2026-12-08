"""基于未标注种子生成稀疏分量及空间诊断量。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from inspect_data import SOURCE


def quantiles(values, levels=(.1, .25, .5, .75, .9)):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, levels).tolist() if len(finite) else [None] * len(levels)


def pca(points):
    center = points.mean(axis=-2, keepdims=True)
    delta = points - center
    cov = np.swapaxes(delta, -2, -1) @ delta / points.shape[-2]
    values, vectors = np.linalg.eigh(cov)
    return center[..., 0, :], np.maximum(values, 0), vectors[..., :, -1]


def graph_labels(tree, radius):
    # 稀疏成对边，不生成全场距离矩阵。
    pairs = tree.query_pairs(radius, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
                       shape=(tree.n, tree.n)).tocsr()
    count, labels = connected_components(graph, directed=False)
    return count, labels, len(pairs)


def line_fits(points, params, workers):
    """为同一分量的各种子局部拟合方向；跨度或拟合质量不足时置为未知。"""
    if len(points) < params["min_points"]:
        return None
    k = min(params["neighbors"], len(points))
    dist, idx = cKDTree(points).query(points, k=k, workers=workers)
    local = points[idx]
    keep = dist <= params["radius_m"]
    n = keep.sum(axis=1)
    center = (local * keep[..., None]).sum(axis=1) / n[:, None]
    shifted = (local - center[:, None, :]) * keep[..., None]
    eig, vectors = np.linalg.eigh(np.swapaxes(shifted, 1, 2) @ shifted / n[:, None, None])
    eig = np.maximum(eig, 0)
    axis = vectors[:, :, -1]
    proj = np.einsum("bki,bi->bk", shifted, axis)
    low = np.min(np.where(keep, proj, np.inf), axis=1)
    high = np.max(np.where(keep, proj, -np.inf), axis=1)
    rms = np.sqrt(eig[:, 0] + eig[:, 1])
    linearity = (eig[:, 2] - eig[:, 1]) / np.maximum(eig[:, 2], 1e-12)
    valid = ((n >= params["min_points"]) &
             ((high - low) * np.linalg.norm(axis[:, :2], axis=1) >= params["min_extent_m"]) &
             (linearity >= params["min_linearity"]) & (rms <= params["max_rms_m"]))
    return dict(center=center, axis=axis, low=low, high=high, rms=rms,
                linearity=linearity, projections=np.where(keep, proj, np.nan), valid=valid)


def tower_sections(points, params):
    z0, height = float(points[:, 2].min()), params["layer_height_m"]
    layer = np.floor((points[:, 2] - z0) / height).astype(int)
    keys = np.unique(layer)
    sections = {}
    for key in keys:
        part = points[layer == key]
        sections[int(key)] = (part[:, :2].min(0), part[:, :2].max(0), np.median(part, axis=0))
    centers = np.asarray([item[2] for item in sections.values()])
    valid = (len(points) >= params["min_points"] and len(centers) >= params["min_occupied_layers"]
             and np.ptp(centers[:, 2]) >= params["min_height_span_m"])
    axis = None
    origin = centers.mean(axis=0)
    if valid:
        delta = centers - origin
        slope = delta[:, 2] @ delta[:, :2] / np.sum(delta[:, 2] ** 2)
        axis = np.r_[slope, 1.]
        axis /= np.linalg.norm(axis)
    return z0, height, sections, origin, axis


def build_kind(sid, kind, idx, xyz, cfg):
    x = xyz[idx].astype(np.float64)
    workers = cfg["neighbors_workers"]
    tree = cKDTree(x) if len(x) else None
    nn = tree.query(x, k=2, workers=workers)[0][:, 1] if len(x) > 1 else np.empty(0)
    pos = nn[np.isfinite(nn) & (nn > 0)]
    rule = cfg["component_radius"]
    a, b = rule[kind + "_bounds_m"]
    radius = float(np.clip(np.median(pos) * rule["nn_multiplier"], a, b)) if len(pos) else a
    sensitivity = radius * rule["sensitivity_multiplier"]
    if tree:
        count, labels, edges = graph_labels(tree, radius)
        coarse_count, _, coarse_edges = graph_labels(tree, sensitivity)
        density = (tree.query_ball_point(x, radius, return_length=True, workers=workers) - 1) / (4 * np.pi * radius**3 / 3)
    else:
        count = edges = coarse_count = coarse_edges = 0
        labels, density = np.empty(0, dtype=int), np.empty(0)

    bins = np.argsort(labels, kind="stable")
    parts = np.split(bins, np.flatnonzero(np.diff(labels[bins])) + 1) if len(bins) else []
    assert len(parts) == count and sum(map(len, parts)) == len(idx)
    stats, parts_meta = [], []
    for cid, members in enumerate(parts):
        p = x[members]
        low, high = p.min(0), p.max(0)
        center, eig, axis = pca(p)
        proportion = (eig[-1] - eig[-2]) / max(eig[-1], 1e-12)
        projection = (p - center) @ axis
        rms = float(np.sqrt(eig[0] + eig[1]))
        world_span = high - low
        part = dict(members=members, xyz=p, lo=low, hi=high, center=center, axis=axis)
        row = dict(scene=sid, kind=kind, component=cid, points=len(p), radius_m=radius,
                   x_min=low[0], y_min=low[1], z_min=low[2], x_max=high[0], y_max=high[1], z_max=high[2],
                   center_x=center[0], center_y=center[1], center_z=center[2],
                   height_span_m=world_span[2], horizontal_span_m=float(np.linalg.norm(world_span[:2])),
                   pca_x=axis[0] if eig[-1] > 1e-12 else None, pca_y=axis[1] if eig[-1] > 1e-12 else None,
                   pca_z=axis[2] if eig[-1] > 1e-12 else None, linearity=float(proportion), rms_transverse_m=rms)
        if kind == "tower":
            z0, dz, sections, origin, fit = tower_sections(p, cfg["tower_fit"])
            keys = list(sections)
            part.update(sections=sections, layer_base=z0, layer_height=dz, axis_origin=origin, fitted_axis=fit)
            upper = p[p[:, 2] >= np.quantile(p[:, 2], cfg["tl"]["upper_height_quantile"])]
            part["upper"] = np.median(upper, axis=0)
            row.update(axis_valid=fit is not None, occupied_layers=len(keys),
                       occupied_fraction=len(keys) / (keys[-1] + 1),
                       max_empty_layer_gap_m=max((v-u-1 for u,v in zip(keys, keys[1:])), default=0) * dz,
                       section_width_median_m=float(np.median([np.linalg.norm(v-u) for u,v,_ in sections.values()])),
                       section_ranges_xyz=json_sections(sections, z0, dz))
        else:
            params = cfg["line_fit"]
            fit = line_fits(p, params, workers)
            extent = float(np.ptp(projection) * np.linalg.norm(axis[:2]))
            end_ids = np.array([int(projection.argmin()), int(projection.argmax())])
            endpoints = p[end_ids] if extent > 0 else None
            endpoint_ok = (fit is not None and fit["valid"][end_ids].all() and
                           extent >= params["endpoint_min_length_m"] and rms <= params["endpoint_max_width_m"]
                           and proportion >= params["min_linearity"])
            part.update(fit=fit, endpoints=endpoints if endpoint_ok else None, end_ids=end_ids)
            good = fit["valid"] if fit is not None else np.empty(0, bool)
            row.update(horizontal_length_m=extent, endpoint_valid=bool(endpoint_ok),
                       boundary_xyz=None if endpoints is None else endpoints.tolist(),
                       local_fit_valid_fraction=float(good.sum()/len(p)),
                       local_linearity_median=None if not good.any() else float(np.median(fit["linearity"][good])),
                       direction_consistency_median=None if not good.any() else float(np.median(np.abs(fit["axis"][good] @ axis))))
        part["index"] = cid
        part["tree"] = cKDTree(p)
        part["xy_tree"] = cKDTree(p[:, :2])
        stats.append(row)
        parts_meta.append(part)
    widths = [r["horizontal_span_m"] for r in stats]
    sizes = [r["points"] for r in stats]
    extent = x.max(0) - x.min(0) if len(x) else [None] * 3
    summary = dict(scene=sid, kind=kind, source=kind.title()+"_seed", points=len(idx), components=count,
                   radius_m=radius, sensitivity_radius_m=sensitivity, sensitivity_components=coarse_count,
                   edges=edges, sensitivity_edges=coarse_edges, isolated_components=sum(n == 1 for n in sizes),
                   xmax_min_m=extent[0], ymax_min_m=extent[1], zmax_min_m=extent[2],
                   largest_component_points=max(sizes, default=0), largest_component_share=max(sizes)/len(x) if len(x) else None,
                   largest_horizontal_span_m=max(widths, default=None),
                   **{f"{name}_{q}": v for name, values in (("nn_m", nn), ("neighbors_per_m3", density))
                      for q, v in zip(("q10", "q25", "median", "q75", "q90"), quantiles(values))})
    return dict(kind=kind, orig_idx=idx, xyz=x, tree=tree, labels=labels, components=parts_meta,
                summary=summary, stats=stats)


def json_sections(sections, z0, dz):
    import json
    return json.dumps([[z0+k*dz, z0+(k+1)*dz, *lo.tolist(), *hi.tolist()] for k,(lo,hi,_) in sections.items()],
                      separators=(",", ":"))


def build(sid, xyz, source, cfg):
    tower = build_kind(sid, "tower", np.flatnonzero(source == SOURCE["Tower_seed"]), xyz, cfg)
    line = build_kind(sid, "line", np.flatnonzero(source == SOURCE["Line_seed"]), xyz, cfg)
    expansion = np.flatnonzero(source == SOURCE["Tower_expansion"])
    return tower, line, expansion


def export_seeds(folder, sid, xyz, tower, line, expansion):
    # 分量编号只在场景与类别内部有效；杆塔补充点用 -1 单独标记。
    idx = np.r_[tower["orig_idx"], line["orig_idx"], expansion].astype(np.uint32)
    component = np.r_[tower["labels"], line["labels"], np.full(len(expansion), -1)].astype(np.int32)
    kind = np.r_[np.full(len(tower["orig_idx"]), 2), np.full(len(line["orig_idx"]), 3),
                 np.full(len(expansion), 4)].astype(np.uint8)
    assert len(np.unique(idx)) == len(idx)
    np.savez_compressed(folder / f"{sid}_seed_components.npz", orig_idx=idx, provenance=kind, component=component)
    offset = xyz[0].astype(np.float64)
    points = np.empty(len(idx), dtype=[("xyz","<f4",3),("rgb","u1",3),("orig_idx","<u4"),
                                       ("kind","u1"),("component","<i4")])
    points["xyz"] = xyz[idx].astype(np.float64) - offset
    points["orig_idx"], points["kind"], points["component"] = idx, kind, component
    rng = np.random.default_rng(0)
    colors = rng.integers(45, 235, size=(max(len(tower["components"]),len(line["components"]),1),3), dtype=np.uint8)
    points["rgb"] = colors[np.maximum(component,0)]
    points["rgb"][kind == 4] = [248, 156, 42]
    header = ["ply","format binary_little_endian 1.0",
              "comment original_xyz = stored_xyz + offset", "comment offset " + " ".join(map(str,offset)),
              f"element vertex {len(points)}", "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue",
              "property uint orig_idx", "property uchar provenance", "property int component", "end_header"]
    with (folder / f"{sid}_seed_components.ply").open("xb") as f:
        f.write(("\n".join(header)+"\n").encode())
        points.tofile(f)
    return offset.tolist()
