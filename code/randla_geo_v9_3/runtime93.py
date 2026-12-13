"""固定代码、缓存和历史对照的版本及路径。"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"randla_weak_v9_1"))
from runtime91 import (PROJECT, SEEDS, E, SCOPES, SCENES, network_for, original, archived,
                       read_csv, csv_out, read_json, write_json, same_hash, sha, tensor_sha256,
                       base, old, SAVED, DATA, CLASSES, frozen, reference)
from runtime81 import V80, V80_TAG, v80_file, R_OUT, read_coords
from feature_cache import Geometry
from model_adapter import network_factory, random_state
from run_v8 import feature_inputs
from epoch_evaluation import FrozenBlocks

CFG = read_json(HERE/"config.json")
ROOT = PROJECT/"experiments/randla_geo_v9_3/long_geometry_ablation"
RECHECK = R_OUT/CFG["v80r_run"]
GROUPS = ("M0","M1")
CHANNELS = {"XYZ":(0,3),"K16":(3,9),"K32":(9,15),"K64":(15,21)}


def sources():
    return {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".json")}


def geometry():
    c = read_json(v80_file("config.json"))
    return Geometry(V80,c["training_scenes"]+SCENES)


def past_scores(protocol):
    if protocol=="G2":
        return archived(RECHECK/"epoch_metrics_g2.csv",CFG["v80r_tag"])
    return v80_file("epoch_metrics_g0.csv")


def run_dir(run):
    p = ROOT/run
    assert p.resolve().parent==ROOT and p.name==run
    return p
