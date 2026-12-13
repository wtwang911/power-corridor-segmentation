"""共享已归档的确定性环境、数据来源与检查点。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"randla_relation_v8_1"))
from runtime81 import (PROJECT, reference, network_for, SCOPES, SCENES, read_csv, csv_out,
                       read_json, write_json, same_hash, sha, archived, original, tensor_sha256)
import dynamic_sampling as ds

CFG = read_json(HERE/"config.json")
SEEDS = CFG["seeds"]
E = CFG["epochs"]
GROUPS = tuple(CFG["groups"])
ROOT = PROJECT/"experiments/randla_weak_v9_0/long_training_sampling"
DATA = PROJECT/"data/processed/sampling_v9_0"
OLD = PROJECT/CFG["v81"]
TAG = "randla-v8.1-semantic-context"


def source_hashes():
    return {p.name:sha(p) for p in HERE.iterdir() if p.suffix in (".py",".json")}


def resolve(run):
    path=ROOT/run
    assert path.resolve().parent==ROOT and path.name==run
    return path,DATA/run

