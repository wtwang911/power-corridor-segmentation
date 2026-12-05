"""V6 三分类验证：按空间块覆盖完整验证集，不使用真值选择输入点。"""
import sys
sys.dont_write_bytecode = True
import json
import h5py
import numpy as np
import torch
from dataset import PROJECT, RAW, SPLITS, N_POINTS, make_inputs

FINE = PROJECT / 'data/processed/fine_labeled_v1'
CLASSES = ('Background', 'Tower', 'Line')


def spatial_blocks(xyz, seed=42):
    """XY Morton 排序；每个原始点恰好评分一次，尾块补点仅提供上下文。"""
    n = len(xyz)
    assert n >= N_POINTS
    xy = xyz[:, :2]
    lo = xy.min(0)
    span = np.maximum(np.ptp(xy, axis=0), 1e-12)
    q = np.clip((xy - lo) / span * 65535, 0, 65535).astype(np.uint64)
    keys = np.zeros(n, dtype=np.uint64)
    for bit in range(16):
        keys |= ((q[:, 0] >> bit) & 1) << (2 * bit)
        keys |= ((q[:, 1] >> bit) & 1) << (2 * bit + 1)
    order = np.argsort(keys, kind='stable')
    rng = np.random.default_rng(seed)
    blocks, masks = [], []
    for start in range(0, n, N_POINTS):
        target = order[start:start + N_POINTS]
        count = len(target)
        rows = target if count == N_POINTS else np.concatenate(
            [target, order[start - (N_POINTS - count):start]])
        mask = np.arange(N_POINTS) < count
        perm = rng.permutation(N_POINTS)
        assert len(rows) == N_POINTS and len(np.unique(rows)) == N_POINTS
        blocks.append(rows[perm])
        masks.append(mask[perm])
    blocks, masks = np.asarray(blocks), np.asarray(masks)
    assert np.all(np.bincount(blocks[masks], minlength=n) == 1)
    return blocks, masks


def prepare_validation():
    manifest = json.loads((SPLITS / 'split_manifest.json').read_text())
    scenes = manifest['splits']['val']
    assert len(scenes) == 3 and len(set(scenes)) == 3
    assert not (set(scenes) & (set(manifest['splits']['train']) | set(manifest['splits']['test'])))
    result = []
    for sid in scenes:
        with h5py.File(RAW / f'{sid}.h5', 'r') as raw, h5py.File(FINE / f'{sid}.h5', 'r') as fine:
            xyz = raw['coords'][:]
            truth = fine['fine_labels'][:].reshape(-1)
            assert np.array_equal(xyz, fine['coords'][:]), f'{sid}: 坐标/顺序不一致'
        assert xyz.shape == (len(truth), 3) and np.isfinite(xyz).all()
        assert np.isin(truth, [0, 1, 2, 255]).all()
        blocks, masks = spatial_blocks(xyz, seed=42 + int(sid))
        result.append((sid, xyz, truth, blocks, masks))
        print(f'VAL {sid}: points={len(xyz):,}, blocks={len(blocks)}, score coverage=PASS', flush=True)
    return result


def confusion(truth, pred):
    valid = truth != 255
    y, p = truth[valid].astype(np.int64), pred[valid].astype(np.int64)
    assert np.isin(y, [0, 1, 2]).all() and np.isin(p, [0, 1, 2]).all()
    return np.bincount(3*y+p, minlength=9).reshape(3, 3)


def metrics(cm):
    def div(a, b):
        return float(a/b) if b else None
    gt, pred, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    classes = {}
    for i, name in enumerate(CLASSES):
        classes[name] = dict(precision=div(tp[i], pred[i]), recall=div(tp[i], gt[i]),
                             f1=div(2*tp[i], gt[i]+pred[i]), iou=div(tp[i], gt[i]+pred[i]-tp[i]))
    ious = [v['iou'] for v in classes.values() if v['iou'] is not None]
    fg = [classes[c]['iou'] for c in CLASSES[1:] if classes[c]['iou'] is not None]
    return dict(confusion_matrix=cm.tolist(), gt_counts=gt.tolist(), pred_counts=pred.tolist(),
                valid_points=int(cm.sum()), oa=div(tp.sum(), cm.sum()),
                miou=float(np.mean(ious)) if ious else None,
                foreground_miou=float(np.mean(fg)) if fg else None, classes=classes)


def evaluate(model, scenes, device='cuda'):
    model.eval()
    total = np.zeros((3, 3), dtype=np.int64)
    by_scene = {}
    with torch.inference_mode():
        for sid, xyz, truth, blocks, masks in scenes:
            cm = np.zeros((3, 3), dtype=np.int64)
            seen = np.zeros(len(xyz), dtype=bool)
            for i, (rows, mask) in enumerate(zip(blocks, masks), 1):
                points = xyz[rows]
                centered = np.ascontiguousarray((points - points.mean(0)).astype(np.float32))
                logits = model(make_inputs(centered, device))['logits']
                assert logits.shape == (1, 3, N_POINTS) and torch.isfinite(logits).all()
                pred = logits.argmax(1).cpu().numpy()[0]
                idx = rows[mask]
                assert not seen[idx].any()
                seen[idx] = True
                cm += confusion(truth[idx], pred[mask])
                if i % 100 == 0 or i == len(blocks):
                    print(f'  VAL {sid}: {i}/{len(blocks)}', flush=True)
            assert seen.all() and cm.sum() == np.count_nonzero(truth != 255)
            total += cm
            by_scene[sid] = metrics(cm)
    result = metrics(total)
    assert result['gt_counts'] == [int(sum(np.count_nonzero(s[2] == c) for s in scenes)) for c in range(3)]
    result['by_scene'] = by_scene
    return result


def self_check():
    cm = confusion(np.array([0,1,2,255]), np.array([0,2,2,1]))
    assert cm.tolist() == [[1,0,0],[0,0,1],[0,0,1]]
    assert metrics(cm)['foreground_miou'] == .25
    xyz = np.random.default_rng(42).normal(size=(N_POINTS+17, 3))
    blocks, masks = spatial_blocks(xyz)
    assert blocks.shape == (2, N_POINTS) and masks.sum() == len(xyz)
    print('Validation metric/coverage self-check: PASS', flush=True)


if __name__ == '__main__':
    self_check()
    prepare_validation()
    print('Validation preparation: PASS')
