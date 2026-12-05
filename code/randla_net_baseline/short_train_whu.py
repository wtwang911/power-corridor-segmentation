"""User-operated WHU prepare/train entry; never modifies raw data or upstream."""
import argparse
import csv
import importlib.metadata
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from smoke_test_tsunghan import COMMIT, REPO, ROOT, make_inputs, sha
from single_batch_check import map_labels, metrics, self_check

BASE = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5"
SOURCES = ["short_train_whu.py", "short_train_config.json", "smoke_test_tsunghan.py",
           "single_batch_check.py", "upstream_version_tsunghan.json"]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def save_npz(path, **arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True,
                                   env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).strip()


def check_upstream(cfg):
    assert cfg["upstream_commit"] == COMMIT == git("rev-parse", "HEAD"), "Commit changed"
    assert cfg["upstream_remote"] == git("remote", "get-url", "origin"), "Remote changed"
    assert not git("status", "--porcelain", "--untracked-files=all"), "Upstream is not clean"
    hashes = json.loads((BASE / "upstream_version_tsunghan.json").read_text())["tracked_files_sha256"]
    assert len(hashes) == 43 and all(sha(REPO / n) == v for n, v in hashes.items()), "Upstream hash mismatch"


def snapshot_sources(output):
    for name in SOURCES:
        shutil.copyfile(BASE / name, output / name)


def new_directory(path, allowed):
    path = path.resolve()
    assert path != allowed.resolve() and path.is_relative_to(allowed.resolve()), "Output outside allowed directory"
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_data(cfg, say):
    check_upstream(cfg)
    data, manifest = {}, []
    for spec in cfg["train"] + [cfg["validation"]]:
        path = RAW / spec["file"]
        assert path.resolve().is_relative_to(RAW.resolve())
        say(f"Read-only check: {spec['file']}")
        assert sha(path) == spec["sha256"], f"Raw SHA mismatch: {path}"
        with h5py.File(path, "r") as f:
            xyz, raw_labels = f["coords"][:], f["semantics"][:]
        assert xyz.shape == (spec["points"], 3) and raw_labels.shape == (spec["points"],)
        assert np.isfinite(xyz).all()
        labels = map_labels(raw_labels)
        assert int((labels == 1).sum()) == spec["electric"] and not (labels == -100).any()
        data[spec["file"]] = {"xyz": xyz, "labels": labels}
        manifest.append(dict(spec, path=str(path), min_xyz=xyz.min(0).tolist(), max_xyz=xyz.max(0).tolist()))
    assert len(data) == 3 and len({s["group"] for s in manifest}) == 3
    for a, b in itertools.combinations(manifest, 2):
        gap = np.maximum(a["min_xyz"], b["min_xyz"]) - np.minimum(a["max_xyz"], b["max_xyz"])
        assert (gap[:2] > 0).any(), "Unexpected XY overlap; stop to review split"
    return data, manifest


def from_cm(cm):
    ratio = lambda a, b: float(a / b) if b else None
    gt, pred, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    iou = [ratio(tp[i], gt[i] + pred[i] - tp[i]) for i in range(2)]
    valid_iou = [v for v in iou if v is not None]
    return {"confusion_matrix": cm.tolist(), "gt_counts": gt.tolist(), "pred_counts": pred.tolist(),
            "valid_points": int(cm.sum()), "pred_electric_fraction": ratio(pred[1], cm.sum()),
            "OA": ratio(tp.sum(), cm.sum()), "other_IoU": iou[0], "electric_IoU": iou[1],
            "mIoU": sum(valid_iou) / len(valid_iou) if valid_iou else None,
            "precision": ratio(tp[1], pred[1]), "recall": ratio(tp[1], gt[1]),
            "F1": ratio(2 * tp[1], gt[1] + pred[1])}


class Scores:
    def __init__(self):
        self.cm = np.zeros((2, 2), dtype=np.int64)
        self.loss_sums = np.zeros(2, dtype=np.float64)

    def add(self, target, prediction, losses):
        valid = target != -100
        y, p, ce = target[valid], prediction[valid], losses[valid]
        assert np.isin(y, [0, 1]).all() and np.isin(p, [0, 1]).all() and np.isfinite(ce).all()
        self.cm += np.bincount(2 * y + p, minlength=4).reshape(2, 2)
        self.loss_sums += np.bincount(y, weights=ce, minlength=2)

    def finish(self):
        result = from_cm(self.cm)
        counts = self.cm.sum(1)
        result["loss"] = float(self.loss_sums.sum() / counts.sum()) if counts.sum() else None
        result["class_losses"] = [float(self.loss_sums[i] / counts[i]) if counts[i] else None for i in range(2)]
        return result


def check_math():
    self_check()
    known = from_cm(np.array([[1, 0], [1, 1]], dtype=np.int64))
    assert known["precision"] == 1 and known["recall"] == .5
    assert np.isclose(known["F1"], 2 / 3) and known["electric_IoU"] == .5
    background = from_cm(np.array([[1, 0], [1, 0]], dtype=np.int64))
    assert background["precision"] is None and background["recall"] == 0 and background["F1"] == 0
    for y, p in [(np.array([0, 1, -100, 1]), np.array([0, 1, 1, 0])),
                 (np.array([0, 1]), np.array([0, 0])), (np.array([0]), np.array([1]))]:
        valid = y != -100
        cm = np.bincount(2 * y[valid] + p[valid], minlength=4).reshape(2, 2)
        a, b = from_cm(cm), metrics(y, p)
        for key, old in [("precision", "electric_precision"), ("recall", "electric_recall"),
                         ("F1", "electric_F1"), ("electric_IoU", None)]:
            assert a[key] == (b[old] if old else b["class_IoU_other_electric"][1])
    scores = Scores()
    scores.add(np.array([0, -100]), np.array([0, 1]), np.array([1., 999.]))
    scores.add(np.array([1, 1]), np.array([1, 0]), np.array([3., 5.]))
    assert scores.finish()["loss"] == 3.0
    assert Scores().finish()["loss"] is None and from_cm(np.zeros((2, 2), dtype=np.int64))["F1"] is None


def validation_blocks(xyz, cfg):
    xy = xyz[:, :2]
    extent = np.ptp(xy, axis=0)
    assert (extent > 0).all()
    q = np.clip((xy - xy.min(0)) / extent * 65535, 0, 65535).astype(np.uint64)
    keys = np.zeros(len(xy), dtype=np.uint64)
    for bit in range(16):
        keys |= ((q[:, 0] >> bit) & 1) << (2 * bit)
        keys |= ((q[:, 1] >> bit) & 1) << (2 * bit + 1)
    order = np.argsort(keys, kind="stable")
    size = cfg["points_per_block"]
    indices = np.empty(((len(order) + size - 1) // size, size), dtype=np.int64)
    masks = np.zeros(indices.shape, dtype=bool)
    for block_id, start in enumerate(range(0, len(order), size)):
        targets = order[start:start + size]
        block = targets
        mask = np.arange(size) < len(targets)
        if len(targets) < size:
            near = cKDTree(xyz).query(xyz[targets].mean(0), k=size)[1]
            extra = near[~np.isin(near, targets)][:size - len(targets)]
            block = np.concatenate([targets, extra])
        assert len(block) == size and len(np.unique(block)) == size
        perm = np.random.default_rng(np.random.SeedSequence([cfg["validation_seed"], block_id])).permutation(size)
        indices[block_id], masks[block_id] = block[perm], mask[perm]
    assert np.array_equal(np.bincount(indices[masks], minlength=len(xyz)), np.ones(len(xyz), dtype=np.int64))
    return indices, masks


def prepare(args):
    cfg = json.loads((BASE / "short_train_config.json").read_text())
    output = new_directory(args.output, ROOT / "data/manifests")
    print(f"PREPARED_DIR={output}", flush=True)
    try:
        check_math()
        data, manifest = load_data(cfg, lambda msg: print(msg, flush=True))
        val = data[cfg["validation"]["file"]]
        indices, masks = validation_blocks(val["xyz"], cfg)
        assert indices.shape == (565, 4096) and masks.sum() == 2312865
        save_npz(output / "validation_manifest.npz", source_indices=indices, score_mask=masks)
        snapshot_sources(output)
        write_json(output / "config.json", cfg)
        write_json(output / "data_manifest.json", manifest)
        write_json(output / "source_hashes.json", {name: sha(BASE / name) for name in SOURCES})
        with np.load(cfg["probe"], allow_pickle=False) as probe:
            rows = probe["source_indices"]
            scene = data[cfg["train"][0]["file"]]
            assert np.array_equal(scene["labels"][rows], probe["target"])
            assert np.array_equal((scene["xyz"][rows] - probe["coordinate_offset"]).astype(np.float32), probe["xyz_centered"])
        shutil.copyfile(cfg["probe"], output / "train_probe.npz")
        write_json(output / "ready.json", {"status": "ready", "optimizer_steps": 0, "gpu_model_executed": False,
                   "validation_blocks": len(indices), "validation_scored_points": int(masks.sum()),
                   "validation_electric_points": int((val["labels"] == 1).sum()),
                   "target_coverage_exactly_once": True, "source_files": [s["file"] for s in manifest]})
        write_json(output / "checksums.json", {p.name: sha(p) for p in output.iterdir() if p.is_file()})
        print("PREPARE PASSED: 3 disjoint files; 565 validation blocks; 2,312,865 unique scoring targets; 78,340 Electric.", flush=True)
        print("No GPU model or optimizer step executed. Ready for the separate train command.", flush=True)
    except Exception:
        write_json(output / "failure.json", {"stage": "prepare", "traceback": traceback.format_exc()})
        raise


def centered(xyz):
    offset = xyz.mean(0)
    return np.ascontiguousarray((xyz - offset).astype(np.float32))


def memory():
    torch.cuda.synchronize()
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def evaluate(model, scene, indices, masks, say):
    model.eval()
    buffers = {n: b.clone() for n, b in model.named_buffers()}
    scores, seen = Scores(), np.zeros(len(scene["labels"]), dtype=np.uint8)
    predictions = np.empty(len(seen), dtype=np.uint8)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with torch.inference_mode():
        for b, (rows, mask) in enumerate(zip(indices, masks), 1):
            inputs, _ = make_inputs(centered(scene["xyz"][rows]), "cuda")
            target_np = np.where(mask, scene["labels"][rows], -100)
            target = torch.from_numpy(target_np[None]).cuda()
            logits = model(inputs)["logits"]
            assert logits.shape == (1, 2, 4096) and torch.isfinite(logits).all()
            ce = torch.nn.functional.cross_entropy(logits, target, ignore_index=-100, reduction="none")
            p = logits.argmax(1).cpu().numpy()[0]
            scores.add(target_np, p, ce.cpu().numpy()[0])
            assert not seen[rows[mask]].any(), "Duplicate scoring targets"
            seen[rows[mask]] = 1
            predictions[rows[mask]] = p[mask]
            del logits, ce, inputs, target
            if b % 100 == 0 or b == len(indices):
                say(f"  validation blocks {b}/{len(indices)}")
    used = memory()
    result = scores.finish()
    result.update(used, seconds=time.perf_counter() - started)
    assert seen.all() and result["gt_counts"] == [2234525, 78340] and result["valid_points"] == len(seen)
    assert all(torch.equal(value, dict(model.named_buffers())[name]) for name, value in buffers.items()), "Eval changed BN buffers"
    return result, predictions


def probe_loss(model, path):
    with np.load(path, allow_pickle=False) as batch:
        xyz, target_np = batch["xyz_centered"], batch["target"]
    model.eval()
    with torch.inference_mode():
        inputs, _ = make_inputs(xyz, "cuda")
        loss = torch.nn.functional.cross_entropy(model(inputs)["logits"], torch.from_numpy(target_np[None]).cuda(), ignore_index=-100)
    assert torch.isfinite(loss)
    return loss.item()


def training_epoch(model, optimizer, data, trees, cfg, epoch, output, say):
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], epoch]))
    schedule = [(i, mode) for i in range(len(cfg["train"])) for mode, count in
                [(1, cfg["electric_centers_per_scene"]), (0, cfg["uniform_centers_per_scene"])] for _ in range(count)]
    rng.shuffle(schedule)
    all_indices, centers = [], []
    for scene_id, mode in schedule:
        name = cfg["train"][scene_id]["file"]
        pool = np.flatnonzero(data[name]["labels"] == 1) if mode else len(data[name]["labels"])
        center = int(rng.choice(pool))
        rows = trees[name].query(data[name]["xyz"][center], k=4096)[1]
        assert len(np.unique(rows)) == 4096
        all_indices.append(rows[rng.permutation(4096)])
        centers.append(center)
    save_npz(output / f"train_samples_epoch{epoch:03}.npz", source_indices=np.asarray(all_indices),
             scene_ids=np.array([v[0] for v in schedule]), electric_center=np.array([v[1] for v in schedule]),
             center_source_indices=np.array(centers))
    model.train()
    scores, grad_norms = Scores(), []
    for step, ((scene_id, _), rows) in enumerate(zip(schedule, all_indices), 1):
        scene = data[cfg["train"][scene_id]["file"]]
        target_np = scene["labels"][rows]
        inputs, _ = make_inputs(centered(scene["xyz"][rows]), "cuda")
        target = torch.from_numpy(target_np[None]).cuda()
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)["logits"]
        assert logits.shape == (1, 2, 4096) and torch.isfinite(logits).all()
        ce = torch.nn.functional.cross_entropy(logits, target, ignore_index=-100, reduction="none")
        valid = target != -100
        assert valid.any(), "Unexpected all-ignore training block"
        loss = ce[valid].mean()
        assert torch.isfinite(loss)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.linalg.vector_norm(torch.stack([g.detach().norm() for g in grads]))
        assert torch.isfinite(norm), "Nonfinite gradient"
        grad_norms.append(norm.item())
        optimizer.step()
        assert torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all(), "Nonfinite parameter"
        scores.add(target_np, logits.detach().argmax(1).cpu().numpy()[0], ce.detach().cpu().numpy()[0])
        if step % 20 == 0:
            say(f"  epoch {epoch}: update {step}/{len(schedule)}, loss={loss.item():.6f}")
        del inputs, logits, ce, loss, grads, norm, target
    result = scores.finish()
    result.update(gradient_norm_min=min(grad_norms), gradient_norm_max=max(grad_norms))
    return result, rng.bit_generator.state


def checkpoint(path, model, optimizer, cfg, epoch, prepared, rng_state):
    np_state = np.random.get_state()
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg,
             "epoch": epoch, "global_step": epoch * 100, "upstream_commit": COMMIT,
             "config_sha256": sha(path.parent / "config.json"),
             "data_manifest_sha256": sha(path.parent / "data_manifest.json"),
             "validation_manifest_sha256": sha(prepared / "validation_manifest.npz"),
             "prepared_checksums_sha256": sha(prepared / "checksums.json"),
             "rng": {"python": random.getstate(), "numpy_legacy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
                     "training_generator": rng_state, "torch_cpu": torch.get_rng_state(),
                     "torch_cuda": torch.cuda.get_rng_state_all()}}
    with path.open("xb") as f:
        torch.save(state, f)


def record(output, history, epoch, train, probe, val, cfg, say):
    fraction = val["pred_electric_fraction"]
    row = {"epoch": epoch, "global_step": epoch * 100, "lr": cfg["optimizer"]["lr"],
           "train": train, "train_probe_eval_loss": probe, "validation": val,
           "strict_single_class": fraction in (0., 1.),
           "near_single_class": fraction < cfg["near_collapse_thresholds"][0] or fraction > cfg["near_collapse_thresholds"][1]}
    history.append(row)
    with (output / "history.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    flat = {"epoch": epoch, "global_step": epoch * 100, "lr": row["lr"],
            "train_loss": train["loss"] if train else None, "train_probe_eval_loss": probe,
            "train_seconds": train["seconds"] if train else None,
            "train_peak_allocated_mib": train["peak_allocated_mib"] if train else None,
            "train_peak_reserved_mib": train["peak_reserved_mib"] if train else None,
            **{f"val_{k}": val[k] for k in ["loss", "precision", "recall", "F1", "electric_IoU", "other_IoU", "mIoU", "OA", "pred_electric_fraction", "seconds", "peak_allocated_mib", "peak_reserved_mib"]},
            "val_loss_other": val["class_losses"][0], "val_loss_electric": val["class_losses"][1],
            "TN": val["confusion_matrix"][0][0], "FP": val["confusion_matrix"][0][1],
            "FN": val["confusion_matrix"][1][0], "TP": val["confusion_matrix"][1][1],
            "gt_other": val["gt_counts"][0], "gt_electric": val["gt_counts"][1],
            "pred_other": val["pred_counts"][0], "pred_electric": val["pred_counts"][1],
            "strict_single_class": row["strict_single_class"], "near_single_class": row["near_single_class"]}
    with (output / "metrics.csv").open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat))
        if epoch == 0:
            writer.writeheader()
        writer.writerow({k: "NA" if v is None else v for k, v in flat.items()})
    show = lambda v: "NA" if v is None else f"{v:.4f}"
    say(f"EPOCH {epoch}: train_loss={show(flat['train_loss'])}, val_loss={show(val['loss'])}, "
        f"P={show(val['precision'])} R={show(val['recall'])} F1={show(val['F1'])} IoU={show(val['electric_IoU'])}, "
        f"pred_E={fraction:.4%}, CM={val['confusion_matrix']}")


def train(args):
    prepared = args.prepared.resolve()
    assert prepared.is_relative_to((ROOT / "data/manifests").resolve())
    checksums = json.loads((prepared / "checksums.json").read_text())
    assert all(sha(prepared / n) == v for n, v in checksums.items()), "Prepared files changed"
    sources = json.loads((prepared / "source_hashes.json").read_text())
    assert all(sha(BASE / n) == v for n, v in sources.items()), "Code/config changed; use a new prepare directory"
    assert json.loads((prepared / "ready.json").read_text())["status"] == "ready"
    cfg = json.loads((prepared / "config.json").read_text())
    cfg["max_epochs"] = args.epochs
    output = new_directory(ROOT / "experiments" / ("whu_short_run_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")), ROOT / "experiments")
    def say(message):
        print(message, flush=True)
        with (output / "console.log").open("a", encoding="utf-8") as f:
            f.write(message + "\n")
    say(f"RUN_DIR={output}")
    started, history, best = time.perf_counter(), [], None
    try:
        check_math()
        assert cfg["model"] == {"num_layers": 4, "d_out": [16, 64, 128, 256], "num_classes": 2}
        assert cfg["batch_size"] == 1 and cfg["points_per_block"] == 4096 and cfg["neighbors"] == 16
        assert cfg["sub_sampling_ratio"] == [4, 4, 4, 4]
        assert len(cfg["train"]) * (cfg["electric_centers_per_scene"] + cfg["uniform_centers_per_scene"]) == 100
        data, manifest = load_data(cfg, say)
        parent_before = {p.name: sha(p) for p in BASE.iterdir() if p.is_file()}
        write_json(output / "parent_hashes_before.json", parent_before)
        snapshot_sources(output)
        write_json(output / "config.json", cfg)
        write_json(output / "data_manifest.json", manifest)
        for name in ["checksums.json", "validation_manifest.npz", "train_probe.npz"]:
            shutil.copyfile(prepared / name, output / ("prepared_checksums.json" if name == "checksums.json" else name))
        with np.load(output / "validation_manifest.npz", allow_pickle=False) as f:
            indices, masks = f["source_indices"], f["score_mask"]
        val_scene = data[cfg["validation"]["file"]]
        assert np.array_equal(np.bincount(indices[masks], minlength=len(val_scene["labels"])), np.ones(len(val_scene["labels"]), dtype=np.int64))
        assert torch.cuda.is_available(), "CUDA unavailable"
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.set_num_threads(cfg["cpu_threads"])
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        sys.path.insert(0, str(REPO))
        from network.RandLANet import Network
        model = Network(SimpleNamespace(**cfg["model"])).cuda()
        assert all(m.momentum == cfg["bn_momentum"] for m in model.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)))
        opt_cfg = dict(cfg["optimizer"], betas=tuple(cfg["optimizer"]["betas"]))
        optimizer = torch.optim.Adam(model.parameters(), **opt_cfg)
        write_json(output / "environment.json", {"python": sys.version, "executable": sys.executable,
                   "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
                   "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())),
                   "cudnn_benchmark": False, "cudnn_deterministic": True,
                   "training_bitwise_reproducibility_guaranteed": False})
        trees = {s["file"]: cKDTree(data[s["file"]]["xyz"]) for s in cfg["train"]}
        say("EPOCH 0: untrained whole-scene validation (565 blocks; no optimizer update)")
        val, prediction = evaluate(model, val_scene, indices, masks, say)
        save_npz(output / "val_prediction_epoch000.npz", prediction=prediction)
        record(output, history, 0, None, probe_loss(model, output / "train_probe.npz"), val, cfg, say)
        for epoch in range(1, args.epochs + 1):
            say(f"EPOCH {epoch}/{args.epochs}: 100 training updates")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            train_started = time.perf_counter()
            scores, rng_state = training_epoch(model, optimizer, data, trees, cfg, epoch, output, say)
            scores.update(memory(), seconds=time.perf_counter() - train_started)
            checkpoint(output / f"epoch_{epoch:03}.pt", model, optimizer, cfg, epoch, prepared, rng_state)
            val, prediction = evaluate(model, val_scene, indices, masks, say)
            save_npz(output / f"val_prediction_epoch{epoch:03}.npz", prediction=prediction)
            record(output, history, epoch, scores, probe_loss(model, output / "train_probe.npz"), val, cfg, say)
            if best is None or (val["electric_IoU"], -val["loss"]) > (best["electric_IoU"], -best["loss"]):
                best = dict(epoch=epoch, electric_IoU=val["electric_IoU"], loss=val["loss"])
            if epoch == 3 and all(row["strict_single_class"] for row in history[1:4]):
                say("STOP: epochs 1-3 all predict a single class. Preserve records for diagnosis; no automatic retuning.")
                break
        selected = output / f"epoch_{best['epoch']:03}.pt"
        saved = torch.load(selected, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        assert all(torch.equal(value, model.state_dict()[n].cpu()) for n, value in saved["model"].items())
        restored_opt = optimizer.state_dict()
        assert restored_opt["param_groups"] == saved["optimizer"]["param_groups"]
        assert len(restored_opt["state"]) == 118
        assert all(float(s["step"]) == saved["global_step"] for s in restored_opt["state"].values())
        for key, values in saved["optimizer"]["state"].items():
            for name, value in values.items():
                assert torch.equal(value, restored_opt["state"][key][name].cpu())
        say(f"Reload verification: epoch {best['epoch']}, repeat fixed 565-block validation")
        repeated, prediction = evaluate(model, val_scene, indices, masks, say)
        with np.load(output / f"val_prediction_epoch{best['epoch']:03}.npz", allow_pickle=False) as f:
            assert np.array_equal(prediction, f["prediction"]), "Repeated prediction mismatch"
        reference = history[best["epoch"]]["validation"]
        assert repeated["confusion_matrix"] == reference["confusion_matrix"]
        assert np.isclose(repeated["loss"], reference["loss"], rtol=1e-6, atol=1e-7)
        check_upstream(cfg)
        assert all(sha(BASE / n) == v for n, v in parent_before.items()), "Existing baseline files changed"
        assert all(sha(Path(s["path"])) == s["sha256"] for s in manifest), "Raw H5 changed"
        write_json(output / "best_selection.json", dict(best, checkpoint=selected.name,
                   criterion="max full-validation Electric IoU; tie lower CE; epoch0 excluded", repeat_validation="passed"))
        write_json(output / "repeat_validation.json", repeated)
        summary = {"status": "completed_with_single_class_warning" if history[-1]["strict_single_class"] else "completed",
                   "epochs_completed": len(history) - 1, "optimizer_steps": 100 * (len(history) - 1),
                   "best": best, "elapsed_seconds": time.perf_counter() - started,
                   "raw_and_upstream_unchanged": True, "best_checkpoint_repeat_validation": "passed",
                   "warning": "Single held-out scene, mixed Electric label; not SCI benchmark evidence"}
        write_json(output / "result.json", summary)
        (output / "summary.md").write_text("# WHU 短程训练诊断\n\n```json\n" + json.dumps(summary, ensure_ascii=False, indent=2) + "\n```\n\n每轮结果见metrics.csv和history.jsonl。训练采用混合中心采样，验证保留1116全文件的真实类别分布，两者loss绝对值不能直接解释为泛化差距。此结果不是SCI论文对比成绩。\n", encoding="utf-8")
        write_json(output / "output_checksums.json", {p.name: sha(p) for p in output.iterdir() if p.is_file() and p.name != "console.log"})
        say(f"DONE: {output}; epochs={len(history)-1}; best_epoch={best['epoch']}. No test scenes used.")
    except Exception:
        write_json(output / "failure.json", {"traceback": traceback.format_exc(), "completed_metric_rows": len(history)})
        say(f"FAILED: records retained in {output}. Do not delete or overwrite them.")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="CPU-only data/metric checks and fixed validation manifest; no GPU model")
    prep.add_argument("--output", type=Path, required=True)
    fit = sub.add_parser("train", help="User-initiated 3-5 epoch diagnostic; new output directory")
    fit.add_argument("--prepared", type=Path, required=True)
    fit.add_argument("--epochs", type=int, choices=[3, 4, 5], default=5)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else train(args)


if __name__ == "__main__":
    main()
