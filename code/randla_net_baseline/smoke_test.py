"""Read WHU H5 and run one untrained CUDA forward pass; never updates weights."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy
import torch
from scipy.spatial import cKDTree

BASE = Path(__file__).resolve().parent
WORKSPACE = BASE.parents[1]
sys.path.insert(0, str(BASE / "upstream"))
from model.model import RandlaNet

RAW_CODES = [100500, 100600, 200000, 200101, 200200, 200301,
             200400, 200500, 200601, 200700, 200800, 200900]
EXPECTED_COMMIT = "322e0f8f9d2c1443ae180bb4c48f3b54446546e6"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, default=WORKSPACE / "data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5/0814.h5")
    parser.add_argument("--output", type=Path, default=WORKSPACE / "experiments/env_smoke_2026-10-17/smoke_result.json")
    args = parser.parse_args()
    if args.output.suffix != ".json" or args.h5.resolve().parent in args.output.resolve().parents:
        raise ValueError("Write the JSON result outside the raw H5 directory.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA must be available for this environment acceptance check.")
    git = ["git", "-C", str(BASE / "upstream")]
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if commit != EXPECTED_COMMIT or subprocess.check_output(git + ["status", "--porcelain"], text=True).strip():
        raise RuntimeError("The upstream checkout must match the pinned, unmodified commit.")

    torch.manual_seed(0)
    torch.set_num_threads(4)
    rng = np.random.default_rng(0)
    before = sha256(args.h5)
    with h5py.File(args.h5, "r") as source:
        n = source["coords"].shape[0]
        if source["coords"].shape != (n, 3) or source["semantics"].shape != (n,) or source["instances"].shape != (n,):
            raise ValueError("Unexpected WHU dataset shapes.")
        # Uniform sample is only an I/O and forward smoke check, not a training sampler.
        rows = np.sort(rng.choice(n, size=4096, replace=False))
        xyz = source["coords"][rows]
        raw = source["semantics"][rows]
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite coordinates in sampled input.")
    unknown = set(np.unique(raw).tolist()) - set(RAW_CODES) - {np.iinfo(np.int64).min}
    if unknown:
        raise ValueError(f"Unrecognized labels: {unknown}")
    labels = np.full(raw.shape, -100, dtype=np.int64)
    for model_id, code in enumerate(RAW_CODES):
        labels[raw == code] = model_id
    order = rng.permutation(len(xyz))
    xyz = (xyz - xyz.mean(axis=0)).astype(np.float32)[order]
    labels = labels[order]
    inputs = {"features": torch.from_numpy(xyz[None]).cuda(),
              "xyz": [], "neigh_idx": [], "sub_idx": [], "interp_idx": []}
    layer_sizes = []
    current = xyz
    for ratio in [4, 4, 4, 4, 2]:
        layer_sizes.append(len(current))
        # The pinned implementation hardcodes 16 neighbors in its position encoder.
        neighbors = cKDTree(current).query(current, k=16)[1]
        subsampled = current[:len(current) // ratio]
        interpolation = cKDTree(subsampled).query(current, k=1)[1]
        values = (current, neighbors, neighbors[:len(subsampled)], interpolation)
        for key, value in zip(["xyz", "neigh_idx", "sub_idx", "interp_idx"], values):
            inputs[key].append(torch.from_numpy(value[None]).cuda())
        current = subsampled

    model = RandlaNet([16, 64, 128, 256, 512], 5, len(RAW_CODES))
    # WHU has no RGB: record the sole architecture adaptation outside upstream source.
    model.fc1 = torch.nn.Linear(3, 8)
    model = model.cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        matrix = torch.randn(256, 256, device="cuda")
        assert torch.isfinite(matrix @ matrix.T).all(), "CUDA matrix operation failed."
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(labels).cuda(), ignore_index=-100)
    torch.cuda.synchronize()
    assert logits.shape == (4096, 12) and torch.isfinite(logits).all() and torch.isfinite(loss), "Forward/loss check failed."
    assert sha256(args.h5) == before, "Raw input checksum changed."
    report = {
        "status": "passed", "training_performed": False, "optimizer_steps": 0,
        "python": sys.version.split()[0], "torch": torch.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "h5py": h5py.__version__,
        "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "cuda_arch_list": torch.cuda.get_arch_list(),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "input_h5": str(args.h5.resolve()), "input_sha256": before, "raw_input_unchanged": True,
        "upstream_commit": commit, "upstream_clean": True,
        "adapter": "Only fc1 changed at construction: Linear(6,8) -> Linear(3,8), XYZ only.",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "points": 4096, "batch_size": 1, "layer_point_counts": layer_sizes,
        "logits_shape": list(logits.shape), "untrained_cross_entropy": loss.item(),
        "sample_raw_label_counts": dict(zip(*[a.tolist() for a in np.unique(raw, return_counts=True)])),
        "sample_ignored_count": int(np.sum(labels == -100)),
        "ignore_index": -100, "raw_to_model_label": dict(zip(RAW_CODES, range(12))),
        "purpose": "Environment acceptance only. Random weights and tiny sample give no accuracy evidence."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
