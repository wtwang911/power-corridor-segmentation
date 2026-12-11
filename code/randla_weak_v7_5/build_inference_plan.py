"""按原始索引冻结点序、上下文与唯一归属。"""
import numpy as np
from scipy.spatial import cKDTree

from common import CFG, N_POINTS, array_hash, spatial_blocks


def original_plan(xyz, sid):
    seed = 42 + int(sid)
    rows, mask = spatial_blocks(xyz, seed=seed)
    rng = np.random.default_rng(seed)
    order = np.concatenate([row[np.argsort(rng.permutation(N_POINTS))][:valid.sum()]
                            for row, valid in zip(rows, mask)])
    rank = np.empty(len(xyz), dtype=np.int32)
    rank[order] = np.arange(len(xyz), dtype=np.int32)
    assert np.array_equal(order[rank], np.arange(len(xyz)))
    # 保持 G0 的均值归约顺序，G1 只置换已中心化的逐点数值。
    anchor = xyz[order[np.arange(len(rows)) * N_POINTS]]
    d = ((xyz[rows] - anchor[:, None]) ** 2).sum(axis=-1)
    perm = np.lexsort((rows, d), axis=-1)
    g1 = np.take_along_axis(rows, perm, axis=1)
    g1_mask = np.take_along_axis(mask, perm, axis=1)
    assert np.array_equal(np.sort(g1[g1_mask]), np.arange(len(xyz)))
    return dict(rows=rows.astype(np.int32), mask=mask, order=order.astype(np.int32), rank=rank,
                g1=g1.astype(np.int32), g1_mask=g1_mask, g1_perm=perm.astype(np.uint16))


def knn_plan(xyz, sid, base, full=False):
    tree = cKDTree(xyz)
    rank, order = base["rank"], base["order"]
    count = min(CFG["local_anchors_per_scene"], len(order))
    local = order[(2*np.arange(count) + 1) * len(order) // (2*count)]
    budget = (min(CFG["full_scene_block_cap"],
                  len(base["rows"]) * CFG["full_scene_max_multiplier"]) if full else len(local))
    assert budget >= len(local)
    rng = np.random.default_rng(42 + int(sid))
    nearest_dist = np.full(len(xyz), np.inf)
    owner = np.full(len(xyz), -1, dtype=np.int32)
    anchors, neighbors, g2, g3 = [], [], [], []

    def add(anchor):
        distance, ids = tree.query(xyz[anchor], k=N_POINTS)
        assert np.unique(ids).size == N_POINTS
        accepted = distance < nearest_dist[ids]
        nearest_dist[ids[accepted]] = distance[accepted]
        owner[ids[accepted]] = len(anchors)
        perm = rng.permutation(N_POINTS)
        # 两组共享随机打乱。G2 从 Morton 排序起步，G3 从训练采样器的距离次序起步。
        g2.append(ids[np.argsort(rank[ids], kind="stable")][perm])
        g3.append(ids[perm])
        neighbors.append(ids)
        anchors.append(anchor)

    for anchor in local:
        add(anchor)
    if full:
        for chunk in np.array_split(order, len(base["rows"])):
            remaining = chunk[owner[chunk] < 0]
            while len(remaining) and len(anchors) < budget:
                add(remaining[len(remaining) // 2])
                updated = remaining[owner[remaining] < 0]
                assert len(updated) < len(remaining)
                remaining = updated
            if len(anchors) == budget:
                break
    result = dict(anchors=np.asarray(anchors, dtype=np.int32), owner=owner)
    for key, rows in (("neighbors", neighbors), ("G2", g2), ("G3", g3)):
        rows = np.asarray(rows, dtype=np.int32)
        mask = owner[rows] == np.arange(len(rows))[:, None]
        assert np.array_equal(np.sort(rows[mask]), np.flatnonzero(owner >= 0))
        result[key] = rows
        if key != "neighbors":
            result[f"{key}_mask"] = mask
    assert np.array_equal(np.sort(result["G2"], axis=1), np.sort(result["G3"], axis=1))
    return result


def freeze_plan(file, plan):
    np.savez(file, **plan)
    return array_hash(*plan.values())

