"""只接入历史已验收的训练器、特征缓存和评价协议。"""
from pathlib import Path
from types import SimpleNamespace
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/k) for k in ("randla_geo_v9_3","randla_weak_v9_2")]
from runtime93 import (PROJECT, SEEDS, E, SCOPES, SCENES, network_for, original, archived,
                       read_csv, csv_out, read_json, write_json, same_hash, sha, tensor_sha256,
                       base, old, SAVED, DATA, CLASSES, reference, network_factory, geometry, FrozenBlocks)
import torch

CFG = read_json(HERE/"config.json")
GROUPS = tuple(CFG["groups"])
ROOT = PROJECT/"experiments/randla_final_v10_0/final_ablation"
C1 = PROJECT/CFG["prior92"]
F2 = PROJECT/CFG["prior93"]
HIST = {"A1":(SAVED,"L0","randla-v9.0-long-training"),
        "A2":(C1,"C1","randla-v9.2-confidence-loss"),
        "A3":(F2,"M1","randla-v9.3-long-geometry")}
TAG74 = "randla-v7.4-stable-bn-label-ablation"


def sources():
    return {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".json")}


def run_dir(run):
    out = ROOT/run
    assert out.resolve().parent==ROOT and out.name==run and out.is_dir()
    return out


def past(g,name):
    folder,role,tag = HIST[g]
    return archived(folder/name,tag)


def prior_rows(name):
    return [dict(r,group=g) for g,(_,role,_) in HIST.items()
            for r in read_csv(past(g,name+".csv")) if r["group"]==role]


def verify_weight(row,protocol,order):
    # 以原始设备恢复 Adam，检查每个状态的历史摘要及步数。
    g,s,e = row["group"],int(row["seed"]),int(row["epoch"])
    p = Path(row["checkpoint"])
    same_hash(p,row["sha256"])
    ck = torch.load(p,weights_only=True)
    c = ck["config"]
    assert ck["seed"]==s and ck["epoch"]==e and ck["group"]==(HIST[g][1] if g in HIST else g)
    assert ck["momentum"]==.01 and ck["optimizer_steps"]==int(row["optimizer_steps"])==252*e
    assert ck["label_variant"]==("V7-A" if g=="A0" else "V7-B")
    assert not c["dynamic_sampling"] and c["epochs"]==E and c["sampling_order_sha256"]==order
    for k in ("model","lr","ignore","batch_size","points_per_block","knn","optimizer","precision",
              "determinism","cudnn_deterministic","cudnn_benchmark","tf32","scheduler","augmentation","class_weights"):
        assert c[k]==protocol[k],(k,g)
    assert ck["model"]["fc0.conv.weight"].shape==(8,21 if g in ("A3","A4") else 3,1)
    assert tensor_sha256(ck["model"].items())==row["state_sha256"]
    if g in ("A2","A4"):
        assert c["weight_policy"]=="C1"
    else:
        assert c["mode"]=="E2"
    opt = ck["optimizer"]
    assert len(opt["state"])==len(opt["param_groups"][0]["params"])>0
    assert all(int(x["step"])==e*252 for x in opt["state"].values())
    assert old.optimizer_hash(SimpleNamespace(state_dict=lambda:opt))==row["adam_sha256"]
