"""复用历史推理、模型状态指纹与数据冻结记录。"""
import csv
import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
for name in ("randla_weak_v7_1", "randla_weak_v7_2", "randla_weak_v7_3",
             "randla_weak_v7_multiseed", "randla_weak_v7"):
    sys.path.insert(0, str(HERE.parent / name))

import h5py
import numpy as np
import torch
from configure_bn_momentum import configure, original
from calibrate_batchnorm import bn_hash
from dataset import PROJECT, RAW, SPLITS, read_json, sha
from randla_weak_v6.dataset import K, N_POINTS, RATIOS, make_inputs
from randla_weak_v6.evaluate import FINE, confusion, metrics, spatial_blocks
from reproducibility_check import tensor_sha256

CFG = read_json(HERE / "config.json")
SCENES = CFG["scenes"]
SEEDS = CFG["seeds"]
SCOPES = {**{s: (s,) for s in SCENES}, "TOPOLOGY_DEV": ("1116", "2428"), "ALL_VAL": tuple(SCENES)}
CLASSES = ("Background", "Tower", "Line")
write_json = original.write_json


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def csv_out(path, rows):
    assert rows, path
    with path.open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def same_hash(path, expected):
    actual = sha(path)
    assert actual == expected, (str(path), actual, expected)
    return actual


def array_hash(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(f"{a.dtype}/{a.shape};".encode())
        digest.update(np.ascontiguousarray(a))
    return digest.hexdigest()


def read_coords(sid, eligible, expected):
    assert sid in eligible
    path = RAW / f"{sid}.h5"
    same_hash(path, expected)
    with h5py.File(path, "r") as f:
        xyz = f["coords"][:]
    assert xyz.dtype == np.float64 and xyz.ndim == 2 and xyz.shape[1] == 3 and np.isfinite(xyz).all()
    return xyz


def read_truth(sid, xyz, expected):
    assert sid in SCENES
    path = FINE / f"{sid}.h5"
    same_hash(path, expected)
    with h5py.File(path, "r") as f:
        assert np.array_equal(xyz, f["coords"][:]), sid
        y = f["fine_labels"][:].reshape(-1)
    assert len(y) == len(xyz) and np.isin(y, [0, 1, 2, 255]).all()
    return y.astype(np.uint8)


def prepare_models(protocol, entries):
    from run import gpu_settings
    gpu_settings(protocol)
    sys.path.insert(0, str(original.UPSTREAM))
    from types import SimpleNamespace
    from network.RandLANet import Network

    models, audit = {}, {}
    for seed in SEEDS:
        item = entries[seed]
        weight = Path(item["path"])
        same_hash(weight, item["sha256"])
        raw = torch.load(weight, map_location="cpu", weights_only=True)
        assert raw["epoch"] == CFG["epoch"] and raw["optimizer_steps"] == 1260
        model = Network(SimpleNamespace(**protocol["model"])).cuda()
        configure(model, CFG["momentum"])
        model.load_state_dict(raw["model"], strict=True)
        model.eval()
        assert not any(m.training for m in model.modules())
        audit[seed] = state_hashes(model)
        assert audit[seed]["state_sha256"] == tensor_sha256(raw["model"].items())
        models[seed] = model
    return models, audit


def state_hashes(model):
    return dict(state_sha256=tensor_sha256(model.state_dict().items()),
                params_sha256=tensor_sha256(model.named_parameters()), bn_sha256=bn_hash(model))

