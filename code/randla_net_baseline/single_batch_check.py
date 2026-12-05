"""One WHU GPU optimizer step; pipeline evidence, never an accuracy experiment."""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
import h5py
import numpy as np
import torch
from scipy.spatial import cKDTree

from smoke_test_tsunghan import CODES, COMMIT, REPO, ROOT, make_inputs, sha

IGNORE = np.iinfo(np.int64).min
REPORTS = ROOT / "data/reports/whu_als_recheck_2026-10-17"
REVIEW = Path("/mnt/e/codex/Projects/Research/论文/data/reports/whu_als_recheck_2026-10-17/manual_review.csv")
GIT_ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args], env=GIT_ENV, text=True).strip()


def map_labels(raw):
    unknown = set(np.unique(raw).tolist()) - set(CODES) - {IGNORE}
    if unknown:
        raise ValueError(f"Unregistered semantic codes: {unknown}")
    return np.where(raw == IGNORE, -100, (raw == 200700).astype(np.int64))


def metrics(target, prediction):
    valid = target != -100
    y, p = target[valid], prediction[valid]
    assert np.isin(y, [0, 1]).all() and np.isin(p, [0, 1]).all()
    cm = np.bincount(y * 2 + p, minlength=4).reshape(2, 2)
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    ratio = lambda a, b: float(a / b) if b else None
    iou = [ratio(tp[i], union[i]) for i in range(2)]
    present = [v for v in iou if v is not None]
    return {"confusion_matrix_gt_rows_pred_columns": cm.tolist(),
            "valid_points": int(valid.sum()), "ignored_points": int((~valid).sum()),
            "OA": ratio(tp.sum(), cm.sum()), "class_IoU_other_electric": iou,
            "mIoU": sum(present) / len(present) if present else None,
            "electric_precision": ratio(tp[1], cm[:, 1].sum()),
            "electric_recall": ratio(tp[1], cm[1, :].sum()),
            "electric_F1": ratio(2 * tp[1], cm[:, 1].sum() + cm[1, :].sum())}


def self_check():
    assert map_labels(np.array([100500, 200700, IGNORE])).tolist() == [0, 1, -100]
    try:
        map_labels(np.array([123]))
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown code was accepted")
    logits = torch.tensor([[[2., 0., 9.], [0., 2., -9.]]], requires_grad=True)
    target = torch.tensor([[0, 1, -100]])
    loss = torch.nn.functional.cross_entropy(logits, target, ignore_index=-100)
    torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(logits[:, :, :2], target[:, :2]))
    loss.backward()
    assert logits.grad[:, :, 2].eq(0).all() and logits.grad[:, :, 0].ne(0).any()
    result = metrics(np.array([0, 1, -100, 1]), np.array([0, 1, 1, 0]))
    assert result["confusion_matrix_gt_rows_pred_columns"] == [[1, 0], [1, 1]]
    assert np.isclose(result["OA"], 2 / 3) and np.isclose(result["mIoU"], .5)
    absent = metrics(np.array([0]), np.array([0]))
    assert absent["class_IoU_other_electric"][1] is None and absent["electric_recall"] is None
    assert metrics(np.array([0]), np.array([1]))["class_IoU_other_electric"][1] == 0


def run(output, report):
    started = time.perf_counter()
    assert git("rev-parse", "HEAD") == COMMIT and not git("status", "--porcelain", "--untracked-files=all")
    assert git("remote", "get-url", "origin") == "https://github.com/tsunghan-wu/RandLA-Net-pytorch.git"
    tracked = json.loads((Path(__file__).parent / "upstream_version_tsunghan.json").read_text())["tracked_files_sha256"]
    assert all(sha(REPO / name) == value for name, value in tracked.items())
    parent_hashes = {p.name: sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()}
    split = next(r for r in read_csv(REPORTS / "candidate_splits.csv") if r["file_name"] == "1318.h5")
    assert split["proposed_split"] == "train"
    raw_path = Path(split["source_h5"])
    assert raw_path.resolve().is_relative_to((ROOT / "data/raw").resolve())
    assert sha(raw_path) == split["sha256"]
    review_row = next(r for r in read_csv(REVIEW) if r["原始文件名称"] == "1318.h5")
    assert review_row["原始文件SHA256"] == split["sha256"] and review_row["是否包含大型铁塔"].strip() == "是"
    for source in [REVIEW, REPORTS / "candidate_splits.csv", Path(__file__),
                   Path(__file__).parent / "smoke_test_tsunghan.py", Path(__file__).parent / "upstream_version_tsunghan.json"]:
        shutil.copyfile(source, output / source.name)
    write_json(output / "baseline_parent_hashes_before.json", parent_hashes)
    self_check()
    print("PASS: upstream, source hashes, train membership, label/ignore and metric self-checks", flush=True)

    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(0)
    with h5py.File(raw_path, "r") as data:
        xyz_all, raw_labels = data["coords"][:], data["semantics"][:]
    assert xyz_all.shape == (len(raw_labels), 3) and len(raw_labels) >= 4096 and np.isfinite(xyz_all).all()
    all_labels = map_labels(raw_labels)
    centers = np.flatnonzero(all_labels == 1)
    assert len(centers)
    tree = cKDTree(xyz_all)
    for attempt, center in enumerate(rng.choice(centers, min(32, len(centers)), replace=False), 1):
        indices = tree.query(xyz_all[center], k=4096)[1]
        if set(all_labels[indices].tolist()) >= {0, 1}:
            break
    else:
        raise ValueError("No 4096-point local block with both classes in 32 attempts")
    indices = indices[rng.permutation(len(indices))]
    offset = xyz_all[indices].mean(axis=0)
    xyz = np.ascontiguousarray((xyz_all[indices] - offset).astype(np.float32))
    target_np = all_labels[indices]
    assert len(np.unique(indices)) == 4096 and np.isfinite(xyz).all()
    np.savez_compressed(output / "batch.npz", source_indices=indices, raw_semantics=raw_labels[indices],
                        target=target_np, xyz_centered=xyz, coordinate_offset=offset, center_source_index=center)
    report.update({"input_h5": str(raw_path), "input_sha256": split["sha256"], "source_split": split,
                   "manual_review_sha256": sha(output / REVIEW.name), "source_center_index": int(center),
                   "sampling_attempts": attempt, "source_index_convention": "zero-based original H5 row",
                   "batch_other_points": int((target_np == 0).sum()), "batch_electric_points": int((target_np == 1).sum()),
                   "batch_ignored_points": int((target_np == -100).sum()), "coordinate_offset": offset.tolist(),
                   "sampling": "Electric-centered CPU cKDTree KNN, then seeded permutation; debug batch only"})
    del xyz_all, raw_labels, all_labels, tree
    print(f"PASS: sampled 4096 points; Other={report['batch_other_points']}, Electric={report['batch_electric_points']}", flush=True)

    sys.path.insert(0, str(REPO))
    from network.RandLANet import Network
    cfg = SimpleNamespace(num_layers=4, d_out=[16, 64, 128, 256], num_classes=2)
    inputs, sizes = make_inputs(xyz, "cuda")
    target = torch.from_numpy(target_np[None]).cuda()
    model = Network(cfg).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.01)
    original_parameters = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)["logits"]
    assert logits.shape == (1, 2, 4096) and torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, target, ignore_index=-100)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients) and any(g.ne(0).any() for g in gradients)
    optimizer.step()
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated() / 2**20
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20
    changed = sum(not torch.equal(original_parameters[n], p.detach().cpu()) for n, p in model.named_parameters())
    assert changed > 0 and all(torch.isfinite(p).all() for p in model.parameters())
    report.update({"config": vars(cfg), "seed": 0, "neighbors": 16, "sub_sampling_ratio": [4, 4, 4, 4],
                   "layer_point_counts": sizes, "batch_size": 1, "points": 4096, "features": "XYZ only, centered float32",
                   "optimizer": "Adam", "learning_rate": .01, "optimizer_steps": 1, "pretrained_weights_loaded": False,
                   "loss": "unweighted CrossEntropyLoss(ignore_index=-100)", "training_loss_before_update": loss.item(),
                   "logits_shape": list(logits.shape), "finite_gradients": True, "parameter_tensors_with_grad": len(gradients),
                   "parameter_tensors_changed": changed, "parameter_count": sum(p.numel() for p in model.parameters()),
                   "training_peak_allocated_mib": peak_allocated, "training_peak_reserved_mib": peak_reserved})
    del original_parameters, logits, loss, gradients
    inputs.pop("logits", None)
    print(f"PASS: exactly one Adam step; {changed} parameter tensors changed; peak={peak_allocated:.2f} MiB", flush=True)

    model.eval()
    with torch.inference_mode():
        expected = model(inputs)["logits"].cpu()
        assert torch.isfinite(expected).all()
        eval_loss = torch.nn.functional.cross_entropy(expected, target.cpu(), ignore_index=-100).item()
    np.save(output / "debug_prediction.npy", expected.argmax(1).numpy()[0])
    debug_metrics = metrics(target_np, expected.argmax(1).numpy()[0])
    debug_metrics["warning"] = "Same training batch after one update; not validation/test accuracy or paper evidence"
    write_json(output / "debug_metrics.json", debug_metrics)
    checkpoint_path = output / "checkpoint_one_step.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": vars(cfg),
                "optimizer_steps": 1, "upstream_commit": COMMIT, "source_h5_sha256": split["sha256"]}, checkpoint_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    restored = Network(SimpleNamespace(**saved["config"])).cuda()
    restored.load_state_dict(saved["model"], strict=True)
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=.01)
    restored_optimizer.load_state_dict(saved["optimizer"])
    before_opt, after_opt = optimizer.state_dict(), restored_optimizer.state_dict()
    assert before_opt["param_groups"] == after_opt["param_groups"]
    assert before_opt["state"].keys() == after_opt["state"].keys()
    for key, values in before_opt["state"].items():
        for name, value in values.items():
            assert torch.equal(value.cpu(), after_opt["state"][key][name].cpu())
    assert all(torch.equal(value.cpu(), restored.state_dict()[name].cpu()) for name, value in model.state_dict().items())
    restored.eval()
    with torch.inference_mode():
        actual = restored(inputs)["logits"].cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert sha(raw_path) == split["sha256"]
    assert not git("status", "--porcelain", "--untracked-files=all")
    assert all(sha(REPO / name) == value for name, value in tracked.items())
    assert all(sha(Path(__file__).parent / name) == value for name, value in parent_hashes.items())
    report.update({"status": "passed", "python": sys.version, "executable": sys.executable,
                   "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                   "upstream_remote": git("remote", "get-url", "origin"), "upstream_commit": COMMIT,
                   "upstream_clean": True, "all_43_upstream_hashes_unchanged": True, "baseline_parent_files_unchanged": True,
                   "raw_h5_unchanged": True, "label_ignore_metric_self_checks": "passed",
                   "eval_loss_after_update": eval_loss, "model_and_optimizer_reload": "passed",
                   "reload_max_abs_logit_difference": (actual - expected).abs().max().item(),
                   "script_sha256": sha(Path(__file__)), "checkpoint_sha256": sha(checkpoint_path),
                   "elapsed_seconds": time.perf_counter() - started,
                   "raw_to_model": {str(code): int(code == 200700) for code in CODES} | {str(IGNORE): -100},
                   "limits": ["One debug block, no independent validation or full training",
                              "Mixed Electric class; no tower/pole/wire ground truth separation",
                              "CPU SciPy neighbor adapter, not upstream SemanticKITTI loader reproduction",
                              "Third-party BN momentum retained; no claim of official numerical equivalence",
                              "Train loss and eval loss use different dropout/BN modes; not evidence of improvement"]})
    print("PASS: model + optimizer reload, eval output match, raw/upstream/parent file hashes unchanged", flush=True)


def main():
    output = ROOT / "experiments" / ("whu_binary_one_batch_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "experiment_dir": str(output),
              "purpose": "User-approved one-batch pipeline acceptance, not scientific accuracy evidence"}
    print(f"EXPERIMENT_DIR={output}", flush=True)
    try:
        run(output, report)
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        write_json(output / "result.json", report)
        raise
    write_json(output / "result.json", report)
    text = f"""# WHU 单批次训练链路验收

状态：**通过**。仅一次优化器更新，不是独立验证精度或论文结果。

- 输入：`1318.h5`，候选训练集，空间组 `{report['source_split']['spatial_group_id']}`。
- 数据：4096 点；Other {report['batch_other_points']}，Electric {report['batch_electric_points']}，ignore {report['batch_ignored_points']}。
- 模型：tsunghan-wu 第三方 RandLA-Net，commit `{COMMIT}`，四层、XYZ 输入、2 类；未加载预训练权重。
- 标签：200700→1，其余11个已知类别→0；int64最小值→-100；未知编码报错。
- 优化：Adam，lr=0.01，恰好1次更新，{report['parameter_tensors_changed']} 个参数张量发生变化，梯度有限。
- 输出形状：`{report['logits_shape']}`；训练损失 {report['training_loss_before_update']:.6f}，仅用于数值检查。
- 本进程训练峰值显存：allocated {report['training_peak_allocated_mib']:.2f} MiB，reserved {report['training_peak_reserved_mib']:.2f} MiB；不是整张显卡总占用。
- 模型与优化器保存/重载通过，eval logits最大绝对差 {report['reload_max_abs_logit_difference']}。
- 原始H5、43个上游文件、已有适配文件哈希均未改变；未安装依赖，未启动完整训练。

## 文件

`result.json` 为完整验收证据；`batch.npz` 保存原始行索引、原标签、二分类标签、平移坐标与偏移；`checkpoint_one_step.pt` 保存模型和优化器；`debug_metrics.json`/`debug_prediction.npy` 仅是同批数据诊断，不能当测试成绩。目录内保留脚本、适配器、候选划分和人工核查表快照。

## 解释与下一步

本次证明该局部块可以完成读取、映射、前向、反向、参数更新及保存恢复。不能证明泛化效果、正式采样策略或整景训练显存。Electric混合标签没有被拆成铁塔/导线/杆。CPU邻域适配和上游BN动量沿用现状。

下一步另行制定少量训练场景与独立验证场景的短程实验，沿空间组划分，记录Electric IoU/Recall等指标；当前脚本不自动继续训练。未执行数据精细标注。
"""
    (output / "README.md").write_text(text, encoding="utf-8")
    files = {p.name: sha(p) for p in output.iterdir() if p.is_file()}
    write_json(output / "output_checksums.json", files)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
