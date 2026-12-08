"""在 D 与 DH 的固定支持范围内对 Tower 建议排序或拒绝。"""
import numpy as np

SETTINGS = ("D", "DH", "DC", "DHC")


def compete(d, dh, rl, cfg):
    assert d.shape == dh.shape == rl.shape and np.all(dh >= d)
    assert np.isfinite(d).all() and np.isfinite(dh).all() and np.isfinite(rl).all()
    rt = np.exp(-.5 * d**2)
    rdh = np.exp(-.5 * dh**2)
    lambdas = np.asarray(cfg["lambdas"], dtype=float)
    scales = np.asarray(cfg["distance_multipliers"], dtype=float)
    base = np.stack([d[None,:] <= scales[:,None], dh[None,:] <= scales[:,None]])
    competition = rt[None,:] - lambdas[:,None] * rl[None,:]
    masks = base[:,None,:,:] & (competition[None,:,None,:] >= cfg["survival_min_competition"])
    ranks = np.stack([competition, rdh[None,:] - lambdas[:,None] * rl[None,:]])
    # 零竞争时沿用原始分数次序，避免指数舍入制造额外同分。
    ranks[0,0] = -d
    ranks[1,0] = -dh
    assert lambdas[0] == 0 and np.array_equal(masks[:,0], base)
    assert np.all(~masks[:,1:] | masks[:,:-1])
    assert np.array_equal(masks[:,:,:,rl==0], np.repeat(base[:,None,:,rl==0], len(lambdas), axis=1))
    return dict(base_masks=base, selection_masks=masks, ranking_scores=ranks, competition=competition, tower_score=rt)


def variants(lambdas):
    return [(g, 0., i, 0) for i,g in enumerate(SETTINGS[:2])] + [
        (g,float(w),i,j) for i,g in enumerate(SETTINGS[2:]) for j,w in enumerate(lambdas)
    ]
