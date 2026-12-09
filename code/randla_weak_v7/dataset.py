"""按归档摘要读取三种标签，复用 V6 输入构建和监督接口。"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np

# V6 的整景评价按旧名称导入本模块所重用的数据接口。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from randla_weak_v6.dataset import K, N_POINTS, PROJECT, RAW, SPLITS, make_inputs, make_supervision

VERSIONS = ("V7-A", "V7-B", "V7-C")
CLASSES = (0, 1, 2, 255)
FIELDS = ("pseudo_labels", "confidence", "provenance")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_sources(rules):
    # 基础来源沿用 V6。新增编号与权重直接读取 TASP-4 的冻结规则。
    mapping = {0: (0, 1.), 1: (0, 1.), 2: (1, 1.), 3: (2, 1.), 4: (1, .5), 255: (255, 0.)}
    new_source = {}
    for key, name in rules["new_provenance"].items():
        kind = {"TASP_Tower_propagation": "tower", "TASP_Line_propagation": "line"}[name]
        index = int(key)
        assert 0 <= index <= 254 and index not in mapping
        mapping[index] = (1 if kind == "tower" else 2, rules["new_confidence"])
        new_source[kind] = index
    assert set(new_source) == {"tower", "line"}
    return mapping, new_source


def read_raw(sid, train_scenes, sha256):
    assert sid in train_scenes
    path = RAW / f"{sid}.h5"
    assert sha(path) == sha256, (sid, "原始 H5 与冻结记录不同")
    with h5py.File(path, "r") as f:
        xyz = f["coords"][:]
        sem = f["semantics"][:].reshape(-1)
    assert xyz.shape == (len(sem), 3) and np.isfinite(xyz).all()
    return xyz, sem


def load_labels(path, sem, version, mapping, new_sources, expected_sha):
    digest = sha(path)
    assert digest == expected_sha, (path, "标签 SHA256 与归档记录不同")
    has_index = version != "V7-A"
    with np.load(path, allow_pickle=False) as f:
        assert set(f.files) == (set(FIELDS) | ({"orig_idx"} if has_index else set()))
        labels, weights, source = (f[name] for name in FIELDS)
        if has_index:
            idx = f["orig_idx"]
            assert idx.dtype == np.uint32 and np.array_equal(idx, np.arange(len(sem), dtype=np.uint32))
    for value, dtype in ((labels, np.uint8), (weights, np.float32), (source, np.uint8)):
        assert value.shape == sem.shape and value.dtype == dtype, (path, value.dtype, value.shape)
    expected_label = np.full(256, 254, dtype=np.uint8)
    expected_weight = np.full(256, np.nan, dtype=np.float32)
    for key, (label, weight) in mapping.items():
        if has_index or key not in new_sources.values():
            expected_label[key] = label
            expected_weight[key] = weight
    assert np.array_equal(labels, expected_label[source])
    assert np.array_equal(weights, expected_weight[source])
    assert np.isin(labels, CLASSES).all()
    invalid = sem < 0
    assert ((labels[invalid] == 255) & (source[invalid] == 255) & (weights[invalid] == 0)).all()
    assert not (np.isin(labels, (1, 2)) & (sem != 200700)).any()
    return {"labels": labels, "confidence": weights, "provenance": source}, digest
