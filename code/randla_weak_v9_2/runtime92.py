"""V9.2 沿用归档的 V9.0 与 V9.1 训练及评价环境。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "randla_weak_v9_1"))
from runtime91 import (PROJECT, SEEDS, E, SCOPES, SCENES, network_for, original, archived,
                       read_csv, csv_out, read_json, write_json, same_hash, sha, tensor_sha256,
                       base, old, SAVED, DATA, CLASSES, frozen, reference)

CFG = read_json(HERE/"config.json")
ROOT = PROJECT/"experiments/randla_weak_v9_2/confidence_loss_ablation"
GROUPS = ("C0", "C1", "C2")


def source_hashes():
    return {p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".json")}
