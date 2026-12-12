"""锁定归档输入，并共享 V8.0 评价与度量函数。"""
from pathlib import Path
import sys

HERE81 = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE81.parent/"randla_geo_v8_0"))
from runtime import (PROJECT, SCENES, SCOPES, SPLITS, archived, csv_out, original,
                     read_coords, read_csv, read_json, read_truth, same_hash, sha, write_json)
from common import make_inputs, state_hashes, tensor_sha256, confusion
from run import gpu_settings

CFG81=read_json(HERE81/"config.json")
V80=PROJECT/CFG81["v80_experiment"]
V80_TAG=CFG81["v80_tag"]
SEEDS=CFG81["seeds"]
R_OUT=PROJECT/"experiments/randla_geo_v8_0/geometry_epoch_reassessment"
OUT=PROJECT/"experiments/randla_relation_v8_1/context_interaction_ablation"
LARGE=PROJECT/"data/processed/randla_relation_v8_1"


def v80_file(name):
    return archived(V80/name,V80_TAG)


def reference():
    result=read_json(v80_file("result.json"))
    assert result["status"]=="PASS" and result["weight_records"]==45 and not result["test_data_used"]
    r=read_json(v80_file("baseline_run_reference.json"))
    assert len(r["plans"])==3 and r["protocol"]["split_version"]=="v1.0"
    same_hash(SPLITS/"split_manifest.json",r["protocol"]["split_manifest_sha256"])
    weights=read_csv(v80_file("checkpoint_manifest_all.csv"))
    assert len(weights)==45 and len({(a["seed"],a["group"],a["epoch"]) for a in weights})==45
    return r,weights


def network_for(r):
    gpu_settings(r["protocol"])
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    return Network


def sources():
    return {p.name:sha(p) for p in sorted(HERE81.iterdir()) if p.suffix in (".py",".json",".md")}
