"""TASP-4 独立加载器，输出结构兼容旧版 V6 的采样入口。"""
from pathlib import Path
import sys

import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/tasp_v0"))
from inspect_data import read_json, v5
from audit_training_labels import read_arrays, validate


def load_train_scene(sid,pseudo_dir):
    splits=read_json(v5.SPLITS/"split_manifest.json")["splits"]
    assert sid in splits["train"] and sid not in splits["val"] and sid not in splits["test"]
    with h5py.File(v5.RAW/f"{sid}.h5","r") as f:
        xyz,sem=f["coords"][:],f["semantics"][:].reshape(-1)
    assert xyz.shape==(len(sem),3) and np.isfinite(xyz).all()
    data=read_arrays(Path(pseudo_dir)/f"{sid}_pseudo.npz",True)
    validate(data,sem,True)
    return dict(scene=sid,xyz=xyz,labels=data["pseudo_labels"],confidence=data["confidence"],
                provenance=data["provenance"],orig_idx=data["orig_idx"])


def make_supervision(block,mode,device):
    import torch
    labels=block["labels"].astype(np.int64,copy=True)
    if mode=="E2":
        weights=(labels!=255).astype(np.float32)
    elif mode=="E3":
        weights=block["confidence"].astype(np.float32,copy=True)
    else:
        raise ValueError("TASP-4 对照支持 E2 和 E3")
    assert np.array_equal(labels==255,weights==0)
    return torch.from_numpy(labels[None]).long().to(device),torch.from_numpy(weights[None]).float().to(device)
