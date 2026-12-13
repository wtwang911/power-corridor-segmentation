"""V9.1 固定路径及历史版本校验。"""
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"randla_weak_v9_0"))
import runtime90 as base
from runtime90 import (PROJECT, SEEDS, E, SCOPES, SCENES, network_for, original, archived,
                       read_csv, csv_out, read_json, write_json, same_hash, sha, tensor_sha256)
import train_long as old

CFG=read_json(HERE/"config.json")
SAVED,DATA=base.resolve(CFG["baseline_run"])
ROOT=PROJECT/"experiments/randla_weak_v9_1/class_balanced_loss"
CLASSES=("Background","Tower","Line")


def source_hashes():
    return {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".json")}


def frozen(name):
    return archived(SAVED/name,CFG["tag"])


def reference():
    result=read_json(frozen("result.json"))
    assert result["status"]==read_json(frozen("verification_audit.json"))["status"]=="PASS"
    cfg=read_json(frozen("config.json"))
    plan=read_json(frozen("sampling_plan_audit.json"))
    same_hash(SAVED/"config.json",result["config_sha256"])
    same_hash(SAVED/"sampling_plan_audit.json",result["sampling_sha256"])
    same_hash(frozen("sampling_order.json"),plan["orders_sha256"])
    same_hash(frozen("baseline_run_reference.json"),plan["reference_sha256"])
    assert cfg["experiment"]==base.CFG and all(CFG[k]==base.CFG[k] for k in (
        "epochs","epochs_g0","epochs_g2","seeds","primary","supervision"))
    for name,h in read_json(frozen("training_config.json"))["reused_sources"].items():
        same_hash(PROJECT/name,h)
    for name in ("train_long.py","runtime90.py","evaluate_checkpoints.py","compare_long.py"):
        same_hash(base.HERE/name,result["code_sha256"][name])
    ref=read_json(SAVED/"baseline_run_reference.json")["reference"]
    assert ref["protocol"]["determinism"]=={"deterministic_algorithms":True,"warn_only":False}
    return ref,plan,cfg
