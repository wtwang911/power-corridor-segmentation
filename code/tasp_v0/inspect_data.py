"""读取冻结验证输入；人工精标只在基线或最终诊断评价中读取。"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/pseudo_label"))
import generate_pseudo_v5 as v5

SCENES = ("0923", "1116", "2428")
SOURCE = {name: key for key, name in v5.PROVENANCE.items()}
FEATURE_NAMES = (
    "linearity", "planarity", "scattering", "verticality", "height_range", "neighbor_radius",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fallback=("scene",)):
    fields = list(dict.fromkeys(k for row in rows for k in row)) if rows else list(fallback)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_dataset(cfg):
    manifest = v5.SPLITS / "split_manifest.json"
    split = read_json(manifest)
    assert tuple(cfg["scenes"]) == tuple(split["splits"]["val"]) == SCENES
    assert split["version"] == cfg["dataset_version"]
    assert not set(SCENES) & (set(split["splits"]["test"]) | set(split["splits"]["train"]))
    reference = ROOT / cfg["reference"]
    archived = read_json(reference / "config.json")
    assert all(archived[k] == v for k, v in v5.CONFIG.items())
    assert cfg["candidate_codes"] == v5.CONFIG["candidate_labels"]
    assert archived["split_manifest_sha256"] == sha(manifest)
    assert archived["script_sha256"] == sha(Path(v5.__file__))
    assert {int(k): v for k, v in archived["provenance_map"].items()} == v5.PROVENANCE
    frozen = dict(row.split(maxsplit=1)[::-1] for row in
                  (ROOT / "data/manifests/frozen_inputs_v1.sha256").read_text().splitlines())
    inputs = [manifest, Path(v5.__file__), *(reference / f for f in
              ("config.json", "scene_statistics.csv", "validation_metrics.csv", "summary_metrics.csv", "provenance_metrics.csv"))]
    for sid in SCENES:
        for p in (v5.RAW / f"{sid}.h5", v5.FINE / f"{sid}.h5"):
            assert sha(p) == frozen[str(p.relative_to(ROOT))], p
            inputs.append(p)
        inputs.append(v5.FEATURE_DIR / f"{sid}_features.npz")
    return {str(p.relative_to(ROOT)): sha(p) for p in inputs}


def load_points(sid):
    assert sid in SCENES
    with h5py.File(v5.RAW / f"{sid}.h5", "r") as f:
        xyz, coarse = f["coords"][:], f["semantics"][:].reshape(-1)
    assert xyz.shape == (len(coarse), 3) and np.isfinite(xyz).all()
    # 缓存包含精标字段，但这里只访问四个几何及索引字段，未解压精标。
    with np.load(v5.FEATURE_DIR / f"{sid}_features.npz", allow_pickle=False) as f:
        idx = f["orig_idx"]
        assert np.array_equal(idx, np.flatnonzero(np.isin(coarse, v5.CONFIG["candidate_labels"])))
        assert np.array_equal(f["semantic"], coarse[idx])
        assert f["scales"].tolist() == [16, 32, 64] and tuple(f["feature_names"]) == FEATURE_NAMES
        features = f["features"]
    assert features.shape == (len(idx), 3, 6)
    labs, weights, sources = v5.generate_candidates(features[:, 2], coarse[idx])
    pred, _, provenance = v5.write_full_scene(len(coarse), idx, labs, weights, sources)
    return xyz, coarse, idx, pred, provenance


def read_truth(sid, xyz, coarse):
    assert sid in SCENES
    with h5py.File(v5.FINE / f"{sid}.h5", "r") as f, h5py.File(v5.RAW / f"{sid}.h5", "r") as raw:
        truth = f["fine_labels"][:].reshape(-1)
        assert truth.shape == coarse.shape and np.isin(truth, (0, 1, 2, 255)).all()
        assert np.array_equal(f["coords"][:], xyz) and np.array_equal(f["semantics"][:].reshape(-1), coarse)
        assert np.array_equal(f["instances"][:], raw["instances"][:]), sid
    return truth


def equal_rows(actual, archived):
    assert len(actual) == len(archived)
    for i, (row, original) in enumerate(zip(actual, archived)):
        for key, value in row.items():
            before = original[key]
            if isinstance(value, (float, np.floating)):
                old = float(before)
                assert old == value or (np.isnan(old) and np.isnan(value)), (i, key, old, value)
            else:
                assert str(value) == before, (i, key, before, value)


def reproduce_baseline(cfg, path):
    """基线审计在种子拟合前独立结束，仅返回通过状态和汇总指标。"""
    reference = ROOT / cfg["reference"]
    metrics, provenance_rows, scene_rows = [], [], []
    for sid in SCENES:
        xyz, coarse, idx, pred, source = load_points(sid)
        truth = read_truth(sid, xyz, coarse)
        masks = {"full_scene": slice(None), "all_candidates": idx, "electric_only": coarse == 200700}
        for scope, mask in masks.items():
            metrics.extend(v5.evaluate(sid, scope, truth[mask], pred[mask]))
        # 逐点种子来源一致性通过已归档场景和来源计数核对。
        for code, name in v5.PROVENANCE.items():
            if code == 255:
                continue
            mask = (truth != 255) & (source == code)
            count, correct = int(mask.sum()), int(np.sum(mask & (truth == pred)))
            provenance_rows.append(dict(scene=sid, source=name, count=count, correct=correct,
                                        incorrect=count-correct, precision=v5.divide(correct, count)))
        scene_rows.append(dict(scene=sid, total_points=len(pred), candidate_points=len(idx),
                               background=int((pred == 0).sum()), tower=int((pred == 1).sum()),
                               line=int((pred == 2).sum()), ignore=int((pred == 255).sum()),
                               tower_seed=int((source == SOURCE["Tower_seed"]).sum()),
                               tower_expansion=int((source == SOURCE["Tower_expansion"]).sum()),
                               line_seed=int((source == SOURCE["Line_seed"]).sum()),
                               geometry_background=int((source == SOURCE["Geometry_background"]).sum()),
                               outside_candidate_background=int((source == SOURCE["Outside_candidate_background"]).sum())))
    pooled = []
    for scope in ("full_scene", "all_candidates", "electric_only"):
        for cls in ("Background", "Tower", "Line"):
            selected = [r for r in metrics if r["scope"] == scope and r["class"] == cls]
            tp, fp, fn = (sum(r[key] for r in selected) for key in ("tp", "fp", "fn"))
            pooled.append(dict(scope=scope, **{"class": cls}, tp=tp, fp=fp, fn=fn,
                               precision=v5.divide(tp, tp+fp), recall=v5.divide(tp, tp+fn),
                               f1=v5.divide(2*tp, 2*tp+fp+fn)))
    try:
        for name, data in (("validation_metrics.csv", metrics), ("summary_metrics.csv", pooled),
                           ("provenance_metrics.csv", provenance_rows), ("scene_statistics.csv", scene_rows)):
            equal_rows(data, read_csv(reference / name))
    except AssertionError as exc:
        write_json(path, dict(status="FAIL", reference=str(reference), mismatch=str(exc)))
        raise
    write_json(path, dict(status="PASS", exact=True, checked_scenes=SCENES,
                          checked_rows=[len(metrics), len(pooled), len(provenance_rows), len(scene_rows)],
                          source_rule_map=v5.PROVENANCE, metrics=pooled, scene_statistics=scene_rows,
                          precision_recall_scope="full_scene / all_candidates / electric_only"))
    print("V5 基线精确复现：3 场景、3 评价范围及全部来源计数", flush=True)
