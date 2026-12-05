"""Check the pinned, unchanged tsunghan model on read-only WHU input; no training."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
REPO = BASE / "upstream"
COMMIT = "75adeacdb796db07e69ba990c36409c5d3ee886b"
CODES = [100500, 100600, 200000, 200101, 200200, 200301,
         200400, 200500, 200601, 200700, 200800, 200900]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_inputs(xyz, device):
    inputs = {"features": torch.from_numpy(xyz.T[None].copy()).to(device),
              "xyz": [], "neigh_idx": [], "sub_idx": [], "interp_idx": []}
    sizes = []
    for ratio in [4, 4, 4, 4]:
        sizes.append(len(xyz))
        neighbors = cKDTree(xyz).query(xyz, k=16)[1]
        subset = xyz[:len(xyz) // ratio]
        interpolation = cKDTree(subset).query(xyz, k=1)[1][:, None]
        values = [xyz, neighbors, neighbors[:len(subset)], interpolation]
        for key, value in zip(["xyz", "neigh_idx", "sub_idx", "interp_idx"], values):
            inputs[key].append(torch.from_numpy(value[None].copy()).to(device))
        xyz = subset
    return inputs, sizes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, default=ROOT / "data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5/0814.h5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    raw = (ROOT / "data/raw").resolve()
    if output.suffix != ".json" or output.is_relative_to(raw) or output.is_relative_to(REPO.resolve()) or output == args.h5.resolve():
        raise ValueError("Write JSON outside raw data and the upstream checkout.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    git = ["git", "-C", str(REPO)]
    if subprocess.check_output(git + ["rev-parse", "HEAD"], env=env, text=True).strip() != COMMIT:
        raise RuntimeError("Unexpected upstream commit")
    if subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all"], env=env).strip():
        raise RuntimeError("Upstream must remain unmodified")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    sys.path.insert(0, str(REPO))
    from network.RandLANet import Network

    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    before = sha(args.h5)
    with h5py.File(args.h5, "r") as data:
        n = data["coords"].shape[0]
        if data["coords"].shape != (n, 3) or data["semantics"].shape != (n,) or n < 4096:
            raise ValueError("Unexpected WHU fields or insufficient points")
        rows = np.sort(rng.choice(n, 4096, replace=False))
        xyz = data["coords"][rows]
        labels_raw = data["semantics"][rows]
    unknown = set(np.unique(labels_raw).tolist()) - set(CODES) - {np.iinfo(np.int64).min}
    if unknown or not np.isfinite(xyz).all():
        raise ValueError(f"Unknown labels or invalid XYZ: {unknown}")
    labels = np.full(labels_raw.shape, -100, dtype=np.int64)
    for model_id, code in enumerate(CODES):
        labels[labels_raw == code] = model_id
    if not (labels != -100).any():
        raise ValueError("No valid labels in sample")
    order = rng.permutation(len(xyz))
    xyz = np.ascontiguousarray((xyz - xyz.mean(axis=0)).astype(np.float32)[order])
    labels = labels[order]
    inputs, sizes = make_inputs(xyz, "cuda")
    cfg = SimpleNamespace(num_layers=4, d_out=[16, 64, 128, 256], num_classes=12)
    model = Network(cfg).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        end_points = model(inputs)
        logits = end_points["logits"]
        loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(labels[None]).cuda(), ignore_index=-100)
    torch.cuda.synchronize()
    assert logits.shape == (1, 12, 4096) and torch.isfinite(logits).all() and torch.isfinite(loss)
    assert sha(args.h5) == before
    assert not subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=all"], env=env).strip()
    report = {"status": "passed", "purpose": "Read-only WHU forward compatibility; random weights, no accuracy evidence",
              "python": sys.version.split()[0], "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "upstream_commit": COMMIT, "upstream_clean": True,
              "network_class": "network.RandLANet.Network", "network_source_sha256": sha(REPO / "network/RandLANet.py"),
              "architecture_modified": False, "config": vars(cfg), "features_shape": [1, 3, 4096],
              "logits_shape": list(logits.shape), "layer_point_counts": sizes, "last_subsample_points": 16,
              "neighbors": 16, "input_h5": str(args.h5.resolve()), "input_sha256": before, "raw_input_unchanged": True,
              "raw_to_model_label": dict(zip(CODES, range(12))), "ignore_index": -100,
              "sample_ignored_count": int((labels == -100).sum()), "untrained_cross_entropy": loss.item(),
              "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
              "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
              "parameter_count": sum(p.numel() for p in model.parameters()), "training_performed": False, "optimizer_steps": 0,
              "neighbor_backend": "SciPy cKDTree CPU, no C++ extension; validation only, not upstream data-loader reproduction"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
