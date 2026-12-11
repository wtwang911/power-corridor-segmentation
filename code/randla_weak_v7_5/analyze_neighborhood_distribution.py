"""用实际网络索引统计 S0 与 G0 的邻域和四层覆盖。"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from common import (CFG, CLASSES, K, PROJECT, RATIOS, SCENES, SPLITS, csv_out, make_inputs,
                    read_coords, read_csv, read_json, read_truth, same_hash, sha)
from evaluate_context_ablation import host_memory

POINT_KEYS = ("local_k16_m", "full_k16_m", "knn_overlap", "full_k16_missing_count",
              "local_density_m3", "full_density_m3", "centered_x_m", "centered_y_m", "centered_z_m",
              "centered_norm_m", "bbox_face_distance_m", "touches_bbox_own_full_k16", "morton_rank_edge")
HIER_KEYS = ("neighbor_radius_m", "interpolation_distance_m", "kept_prefix")
BLOCK_KEYS = ("bbox_x_m", "bbox_y_m", "bbox_z_m", "bbox_diagonal_m", "bbox_density_m3")
NAMES = dict(zip((0, 1, 2, 255), (*CLASSES, "Ignore")))


def describe(v):
    finite = v[np.isfinite(v)]
    if not len(finite):
        return dict(n=len(v), finite=0, mean=None, q05=None, q50=None, q95=None)
    a, b, c = np.quantile(finite, [.05, .5, .95])
    return dict(n=len(v), finite=len(finite), mean=float(np.mean(finite, dtype=np.float64)),
                q05=float(a), q50=float(b), q95=float(c))


def groups(datasets):
    yield "ALL", datasets
    for data in datasets:
        yield data["sid"], [data]


def distribution_rows(train, validate):
    for split, data in (("S0_TRAIN", train), ("G0_VAL", validate)):
        label_source = "TASP-4A noisy pseudo-label" if split == "S0_TRAIN" else "fine labels read after prediction freeze"
        for scope, group in groups(data):
            for klass, name in {None:"ALL", **NAMES}.items():
                for edge in ("ALL", "MORTON_EDGE", "MORTON_INTERIOR") if split == "G0_VAL" else ("ALL",):
                    selected = [np.ones(len(d["labels"]), dtype=bool) if klass is None else d["labels"] == klass
                                for d in group]
                    if edge != "ALL":
                        selected = [m & (d["points"][:, -1] == (edge == "MORTON_EDGE"))
                                    for m, d in zip(selected, group)]
                    for i, name_metric in enumerate(POINT_KEYS):
                        values = np.concatenate([d["points"][m,i] for m,d in zip(selected,group)])
                        yield dict(split=split, scope=scope, label_source=label_source, class_name=name,
                                   subset=edge, unit="valid block point-event", metric=name_metric, **describe(values))
            for i, name_metric in enumerate(BLOCK_KEYS):
                for klass in ("ALL", *CLASSES, "Ignore"):
                    pieces = [d["blocks"][d["block_classes"][:, list(NAMES.values()).index(klass)], i]
                              if klass != "ALL" else d["blocks"][:,i] for d in group]
                    yield dict(split=split, scope=scope, label_source=label_source, class_name=klass, subset="ALL",
                               unit="block containing class" if klass != "ALL" else "input block",
                               metric=name_metric, **describe(np.concatenate(pieces)))


def hierarchy_rows(train, validate):
    for split, data in (("S0_TRAIN", train), ("G0_VAL", validate)):
        for scope, group in groups(data):
            for layer, _ in enumerate(RATIOS):
                for klass, classname in {None:"ALL", **NAMES}.items():
                    for i, metric in enumerate(HIER_KEYS):
                        pieces = [d["hier"][layer][0][:,i] if klass is None
                                  else d["hier"][layer][0][d["hier"][layer][1] == klass,i] for d in group]
                        yield dict(split=split, scope=scope, layer=layer, class_name=classname, unit="eligible layer point-event",
                                   metric=metric, **describe(np.concatenate(pieces)))
                    for axis, metric in enumerate(("bbox_x_retained", "bbox_y_retained", "bbox_z_retained")):
                        pieces = [d["hier"][layer][2][:,axis] if klass is None
                                  else d["hier"][layer][3][:,list(NAMES).index(klass),axis] for d in group]
                        yield dict(split=split, scope=scope, layer=layer, class_name=classname, unit="input block",
                                   metric=metric, **describe(np.concatenate(pieces)))


def ratio_bbox(points, length):
    if len(points) < 2:
        return np.full(3, np.nan)
    before = np.ptp(points, axis=0).astype(float)
    after = np.ptp(points[:length], axis=0) if length else np.zeros(3)
    return np.divide(after, before, out=np.full(3,np.nan), where=before>0)


def density(radius, count):
    return np.divide(count, (4/3)*np.pi*radius**3,
                     out=np.full(radius.shape, np.nan), where=radius>0)


def geometry(xyz, rows, masks, rank):
    tree = cKDTree(xyz)
    results, bboxes = [], []
    hierarchy = [([], [], [], []) for _ in RATIOS]
    for ids, use in zip(rows, masks):
        absolute = xyz[ids]
        centered = (absolute - absolute.mean(0)).astype(np.float32)
        x = centered[use]
        dist, full = tree.query(absolute[use], k=K, workers=CFG["knn_workers"])
        inputs = make_inputs(centered, "cpu")
        neighbors = inputs["neigh_idx"][0].numpy()[0][use]
        local_dist = np.linalg.norm(x[:, None] - centered[neighbors], axis=2).max(1)
        overlap = (ids[neighbors][:,:,None] == full[:,None,:]).any(axis=2).sum(axis=1)
        face = np.minimum(x-centered.min(0), centered.max(0)-x).min(1)
        # 用原始 Morton 排名定义前后各 256 行的边界，和邻域重合率分开。
        edge = np.full(len(x), np.nan)
        if rank is not None:
            r = rank[ids[use]]
            depth = r - r.min()
            width = CFG["morton_boundary_rows_per_side"]
            edge = (np.minimum(depth, len(r)-1-depth) < width)
        results.append(np.column_stack((local_dist, dist[:,-1], overlap/K, K-overlap,
                                        density(local_dist,K-1), density(dist[:,-1],K-1),
                                        x, np.linalg.norm(x,axis=1), face, face<=dist[:,-1], edge)).astype(np.float32))
        extents = np.ptp(absolute, axis=0)
        volume = extents.prod()
        bboxes.append([*extents, np.linalg.norm(extents), len(ids)/volume if volume>0 else np.nan])
        for i, (features, nei, interp), ratio in zip(range(len(RATIOS)),
                zip(inputs["xyz"], inputs["neigh_idx"], inputs["interp_idx"]), RATIOS):
            points = features.numpy()[0]
            n = len(points) // ratio
            nb = nei.numpy()[0]
            interp = interp.numpy()[0,:,0]
            # 邻域及插值距离由网络实际收到的点和索引重新计算。
            near = np.linalg.norm(points[:,None] - points[nb],axis=-1).max(axis=1)
            interp_distance = np.linalg.norm(points-points[:n][interp],axis=-1)
            eligible = use[:len(points)]
            hierarchy[i][0].append(np.column_stack((near,interp_distance,np.arange(len(points))<n))[eligible].astype(np.float32))
            hierarchy[i][1].append(ids[:len(points)][eligible])
            hierarchy[i][2].append(ratio_bbox(points,n))
            hierarchy[i][3].append((points.copy(), ids[:len(points)].copy(), n))
    return dict(points=np.concatenate(results), blocks=np.asarray(bboxes), raw_hierarchy=hierarchy)


def stratify(data, y, rows, masks):
    point_labels = y[rows[masks]]
    block_classes = np.stack([((y[rows]==k) & masks).any(axis=1) for k in NAMES], axis=1)
    hier = []
    for feat, ids, uniform, by_block in data.pop("raw_hierarchy"):
        by_class = []
        for points, block_ids, n in by_block:
            labels = y[block_ids]
            by_class.append([ratio_bbox(points[labels==k], np.count_nonzero(labels[:n]==k)) for k in NAMES])
        hier.append((np.concatenate(feat), y[np.concatenate(ids)], np.asarray(uniform), np.asarray(by_class)))
    return dict(**data, labels=point_labels, hier=hier, block_classes=block_classes)


def analyze(out, local, ref, plans):
    manifest = read_json(SPLITS / "split_manifest.json")["splits"]
    archive = Path(ref["archive"])
    expected = {r["scene"]:r for r in read_csv(archive / "label_integrity_audit.csv") if r["version"] == "V7-B"}
    train, validate, details = [], [], []
    assert set(expected) == set(manifest["train"])
    for sid in manifest["train"]:
        want = expected[sid]
        xyz = read_coords(sid, manifest["train"], want["raw_sha256"])
        p = ref["protocol"]
        label = PROJECT / p["label_versions"]["V7-B"] / f"{sid}_pseudo.npz"
        sample = PROJECT / p["sampling_dir"] / f"{sid}_samples.npz"
        same_hash(sample, want["sample_sha256"])
        same_hash(label, want["labels_sha256"])
        with np.load(sample, allow_pickle=False) as f:
            rows = f["orig_idx"]
        assert rows.shape == (12,4096) and 0<=rows.min() and rows.max()<len(xyz)
        use = np.ones_like(rows,dtype=bool)
        d = geometry(xyz,rows,use,None)
        with np.load(label,allow_pickle=False) as f:
            y = f["pseudo_labels"]
            assert len(y)==len(xyz) and np.array_equal(f["orig_idx"],np.arange(len(xyz)))
            train.append(dict(sid=sid, **stratify(d,y,rows,use)))
        details.append(dict(scene=sid, split="S0_TRAIN", raw_points=len(xyz), blocks=len(rows), dtype=str(xyz.dtype),
                            raw_sha256=want["raw_sha256"], label_sha256=want["labels_sha256"], plan_sha256=want["sample_sha256"]))
        print(f"GEOMETRY S0 {sid} done",flush=True)
    for sid in SCENES:
        want = ref["validation_inputs"][sid]
        xyz = read_coords(sid, SCENES, want["raw"])
        plan = plans[sid]["files"]["G0_G1"]
        same_hash(Path(plan["path"]), plan["sha256"])
        with np.load(plan["path"],allow_pickle=False) as f:
            rows, use, rank = f["rows"], f["mask"], f["rank"]
        d = geometry(xyz,rows,use,rank)
        indices = rows[use]
        keys = {name: d["points"][:,POINT_KEYS.index(name)] for name in ("full_k16_m","knn_overlap","morton_rank_edge")}
        regions = local / f"region_features_{sid}.npz"
        assert not regions.exists()
        np.savez(regions,orig_idx=indices,**keys)
        y = read_truth(sid,xyz,want["fine"])
        validate.append(dict(sid=sid,**stratify(d,y,rows,use)))
        details.append(dict(scene=sid, split="G0_VAL", raw_points=len(xyz), blocks=len(rows), dtype=str(xyz.dtype),
                            raw_sha256=want["raw"], label_sha256=want["fine"], plan_sha256=plan["sha256"]))
        print(f"GEOMETRY G0 {sid} done",flush=True)
    csv_out(out / "neighborhood_distribution.csv", list(distribution_rows(train,validate)))
    csv_out(out / "hierarchy_sampling_statistics.csv", list(hierarchy_rows(train,validate)))
    csv_out(out / "neighborhood_input_audit.csv", details)
    print(f"GEOMETRY_STATS done {host_memory()}",flush=True)

