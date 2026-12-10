"""仅修改已构造模型中真实 BN 的 momentum。"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
for directory in ("randla_weak_v7_2", "randla_weak_v7_multiseed", "randla_weak_v7"):
    sys.path.insert(0, str(HERE.parent/directory))
import train as original
from calibrate_batchnorm import bn_modules
from dataset import PROJECT, read_json, sha

CFG = read_json(HERE/"config.json")
OUTPUT = PROJECT/"experiments/randla_v7_3/bn_momentum_ablation"


def metadata(model):
    return {name: (type(m).__name__, m.eps, m.affine, m.track_running_stats, m.momentum)
            for name,m in bn_modules(model).items()}


def configure(model, value):
    before = metadata(model)
    assert len(before) == 36 and all(row[4] == .99 for row in before.values())
    for layer in bn_modules(model).values():
        layer.momentum = value
    assert metadata(model) == {name:(*row[:4], value) for name,row in before.items()}
