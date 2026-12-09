"""V7 固定训练块的 E2 标签版本对照。"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

CONFIG_PATH = Path(__file__).with_name("config.json")
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
# cuBLAS 在任何 CUDA 初始化之前读取这个设置。
os.environ["CUBLAS_WORKSPACE_CONFIG"] = CONFIG["cublas_workspace_config"]
sys.dont_write_bytecode = True

import numpy as np
import torch
from dataset import K, N_POINTS, PROJECT, SPLITS, VERSIONS, make_inputs, make_supervision, read_json, sha
from randla_weak_v6.losses import self_check as loss_check, weighted_cross_entropy
from compare_results import save_comparison, score_columns
from evaluate import evaluate, prepare_validation, self_check as eval_check
from reproducibility_check import check_repeatability, inputs_sha256, supervision_sha256, tensor_sha256
from sampling import epoch_orders, load_blocks, write_csv

UPSTREAM = PROJECT / "code/randla_net_baseline/upstream"


def git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True).strip()


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def initialize(cfg, network, device="cuda"):
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 与 V6 相同，在 CPU 随机初始化后搬到 CUDA。
    model = network(SimpleNamespace(**cfg["model"])).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    return model, optimizer, tensor_sha256(model.state_dict().items())


def training_step(model, optimizer, block, version, record_hashes=False):
    data = block["labels_by_version"][version]
    inputs = make_inputs(block["xyz"], "cuda")
    target, weights = make_supervision(data, "E2", "cuda")
    record = dict(scene=block["scene"], block=block["block"])
    if record_hashes:
        record.update(input_sha256=inputs_sha256(inputs, block["orig_idx"]), supervision_sha256=supervision_sha256(target, weights))
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)["logits"]
    assert logits.shape == (1, 3, N_POINTS)
    loss = weighted_cross_entropy(logits, target, weights)
    loss.backward()
    gradients = [(k, p.grad) for k, p in model.named_parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for _, g in gradients)
    if record_hashes:
        record["gradient_sha256"] = tensor_sha256(gradients)
    optimizer.step()
    assert all(torch.isfinite(v).all() for v in model.parameters())
    if record_hashes:
        record["post_update_state_sha256"] = tensor_sha256(model.state_dict().items())
    record["loss"] = float(loss.item())
    return record


def reproducibility(out, cfg, network, blocks, orders):
    def start():
        return initialize(cfg, network)

    def step(model, optimizer, j, version, record):
        return training_step(model, optimizer, blocks[j], version, record)

    sequence = orders[0][:cfg["repeatability_steps"]]
    strict = check_repeatability(start, step, sequence, True)
    report = dict(strict_probe=strict, selected_settings=dict(deterministic_algorithms=True, warn_only=False),
                  status=strict["status"], number_of_steps=len(sequence))
    if strict["status"] == "ERROR":
        write_json(out / "reproducibility_check.json", report)
        error = strict["runs"][-1]["error"]["message"].lower()
        if "determin" not in error:
            raise RuntimeError(strict["runs"][-1]["error"]["message"])
        # 只对确定性算子异常补一次前向调用栈，并记录统一的 warn-only 设置。
        with torch.autograd.set_detect_anomaly(True):
            report["strict_operator_trace"] = check_repeatability(start, step, sequence, True)
        fallback = check_repeatability(start, step, sequence, False)
        report.update(status="STRICT_ERROR", selected_settings=dict(deterministic_algorithms=True, warn_only=True),
                      common_setting_probe=fallback)
        if fallback["status"] == "ERROR":
            write_json(out / "reproducibility_check.json", report)
            raise RuntimeError(fallback["runs"][-1]["error"]["message"])
    torch.use_deterministic_algorithms(True, warn_only=report["selected_settings"]["warn_only"])
    write_json(out / "reproducibility_check.json", report)
    return report


def train_one(out, version, cfg, model, optimizer, blocks, orders, validation, exposure):
    folder = out / version
    folder.mkdir()
    best = -1.
    records, history = [], []
    for epoch, order in enumerate(orders, 1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        losses = []
        for i, j in enumerate(order, 1):
            losses.append(training_step(model, optimizer, blocks[j], version)["loss"])
            if i % 63 == 0:
                print(f"{version} epoch {epoch}: {i}/{len(order)} loss={losses[-1]:.6f}", flush=True)
        torch.cuda.synchronize()
        train_seconds = time.perf_counter() - start
        train_peak = torch.cuda.max_memory_allocated() / 2**20
        train_reserved = torch.cuda.max_memory_reserved() / 2**20
        step_count = epoch * len(order)
        print(f"{version} epoch {epoch} 整景验证", flush=True)
        torch.cuda.reset_peak_memory_stats()
        val_start = time.perf_counter()
        scores = evaluate(model, validation)
        torch.cuda.synchronize()
        val_peak = torch.cuda.max_memory_allocated() / 2**20
        validation_seconds = time.perf_counter() - val_start
        write_json(folder / f"validation_epoch_{epoch:03}.json", scores)
        row = dict(epoch=epoch, optimizer_steps=step_count, cumulative_train_points=step_count * N_POINTS,
                   train_loss=float(np.mean(losses)), train_seconds=train_seconds, validation_seconds=validation_seconds,
                   peak_allocated_mib=train_peak, peak_reserved_mib=train_reserved, validation_peak_allocated_mib=val_peak)
        for key in ("new_tower", "new_line", "extra_b_line"):
            row[f"cumulative_{key}_point_events"] = exposure[f"{key}_point_events"] * epoch
            row[f"{key}_unique_points"] = exposure[f"{key}_unique_points"]
        history.append(dict(**row, **score_columns(scores), **scores["errors"],
                            topology_dev_foreground_miou=scores["topology_dev"]["foreground_miou"]))
        write_csv(folder / "history.csv", history)
        records.append(dict(**row, scores=scores))
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, config=cfg, label_variant=version)
        torch.save(state, folder / "last.pt")
        if scores["foreground_miou"] > best:
            best = scores["foreground_miou"]
            torch.save(state, folder / "best.pt")
            write_json(folder / "best.json", records[-1])
        print(f"{version} epoch {epoch} 验证完成，前景 mIoU={scores['foreground_miou']:.4%}", flush=True)
    assert step_count == 1260
    write_json(folder / "result.json", dict(status="PASS", steps=step_count, epochs=len(orders), final=records[-1], best=read_json(folder / "best.json")))
    return records


def orchestrate(out, audit_only, progress):
    cfg = CONFIG.copy()
    timestamp = time.perf_counter()
    assert (cfg["points_per_block"], cfg["knn"], cfg["batch_size"], cfg["epochs"], cfg["mode"]) == (N_POINTS, K, 1, 5, "E2")
    frozen = read_json(PROJECT / cfg["v6_reference"])
    upstream_commit = git(UPSTREAM, "rev-parse", "HEAD")
    assert upstream_commit == frozen["upstream_commit"] and not git(UPSTREAM, "status", "--porcelain")
    v6_code = PROJECT / "code/randla_weak_v6"
    for name, digest in frozen["code_sha256"].items():
        assert sha(v6_code / name) == digest, (name, "V6 与既有基线不一致")
    cfg.update(git_head=git(PROJECT, "rev-parse", "HEAD"), command=[sys.executable, "-B", *sys.argv],
               source_config_sha256=sha(CONFIG_PATH), torch=str(torch.__version__), cuda=torch.version.cuda,
               upstream_commit=upstream_commit, upstream_remote=git(UPSTREAM, "remote", "get-url", "origin"),
               source_sha256={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")},
               reused_v6_sha256=frozen["code_sha256"], torch_num_threads=4, validation_scenes=["0923","1116","2428"],
               cudnn_deterministic=True, cudnn_benchmark=False, tf32=False,
               pythonhashseed=os.environ.get("PYTHONHASHSEED"), test_data_used=False)
    write_json(out / "config.json", cfg)
    progress["stage"] = "sampling_audit"
    torch.set_num_threads(cfg["torch_num_threads"])
    blocks, totals, gates, sources, _ = load_blocks(cfg, out)
    orders = epoch_orders(len(blocks), cfg["epochs"], cfg["seed"])
    order_meta = dict(
        sample_index_sha256=tensor_sha256((f'{b["scene"]}/{b["block"]}', torch.from_numpy(b["orig_idx"])) for b in blocks),
        shuffled_block_ids=[[[blocks[j]["scene"], blocks[j]["block"]] for j in order] for order in orders],
        shuffled_order_sha256=[tensor_sha256([("order", torch.from_numpy(order))]) for order in orders],
    )
    write_json(out / "sampling_order.json", order_meta)
    cfg.update(new_provenance=sources, split_manifest_sha256=sha(SPLITS/"split_manifest.json"),
               sampling_order_sha256=sha(out / "sampling_order.json"))
    write_json(out / "config.json", cfg)
    passed = all(g["passed"] for g in gates) and not any(row["empty_supervision_blocks"] for row in totals.values())
    write_json(out / "sampling_exposure_gate.json", dict(status="PASS" if passed else "STOP", groups=gates, totals=totals))
    print(f"采样暴露 {'PASS' if passed else 'STOP'} {gates}", flush=True)
    if not passed or audit_only:
        why = "仅运行输入审计" if audit_only else "训练暴露未达到最低检查条件"
        (out / "summary.md").write_text(f"# V7 训练输入审计\n\n{why}。见 [采样暴露记录](sampling_exposure_audit.csv)。\n", encoding="utf-8")
        return dict(status="AUDIT_ONLY" if passed else "STOP_LOW_EXPOSURE", reason=why, optimizer_steps=0, test_data_used=False)

    assert torch.cuda.is_available()
    cfg.update(gpu=torch.cuda.get_device_name(0), cudnn_version=torch.backends.cudnn.version())
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    sys.path.insert(0, str(UPSTREAM))
    from network.RandLANet import Network
    loss_check()
    eval_check()
    progress["stage"] = "reproducibility"
    probe = reproducibility(out, cfg, Network, blocks, orders)
    cfg["determinism"] = probe["selected_settings"]
    write_json(out / "config.json", cfg)
    print(f"20 步重复性探针 {probe['status']}；设置 {cfg['determinism']}", flush=True)

    # 三组正式模型各自重新初始化，所有哈希匹配后才允许进行首个优化器更新。
    entries = {v: initialize(cfg, Network, "cpu") for v in VERSIONS}
    signatures = {v: value[2] for v, value in entries.items()}
    repeat_runs = probe.get("common_setting_probe", probe["strict_probe"])["runs"]
    hashes = list(signatures.values())
    same = len(set(hashes + [r["initial_state_sha256"] for r in repeat_runs])) == 1
    write_json(out / "initial_state_audit.json", dict(status="PASS" if same else "FAIL",
               training_initial_states=signatures, repeatability_initial_states=[r["initial_state_sha256"] for r in repeat_runs],
               sampling_order_sha256=sha(out / "sampling_order.json"), seed=cfg["seed"]))
    assert same
    progress["stage"] = "validation_preparation"
    validation = prepare_validation()
    results = {}
    for version in VERSIONS:
        progress["stage"] = version
        model, _, expected = entries.pop(version)
        model = model.cuda()
        assert tensor_sha256(model.state_dict().items()) == expected
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        # 独立重放初始种子以控制 Dropout 等训练期随机序列，不带入其他组的状态。
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.cuda.manual_seed_all(cfg["seed"])
        results[version] = train_one(out, version, cfg, model, optimizer, blocks, orders, validation, totals[version])
        del model, optimizer
        torch.cuda.empty_cache()
        progress["completed_versions"].append(version)
        write_json(out / "result.json", dict(status="RUNNING", **progress, test_data_used=False))
    progress["stage"] = "compare"
    best_epochs = save_comparison(out, results, totals, probe)
    return dict(status="PASS", best_epochs=best_epochs, **progress, optimizer_steps_per_version=1260,
                train_points_per_version=1260 * N_POINTS, repeatability_status=probe["status"],
                sampled_point_events_per_epoch=252*N_POINTS, test_data_used=False,
                elapsed_seconds=time.perf_counter()-timestamp, paired_seeds=[cfg["seed"]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit-only", action="store_true", help="仅检查冻结输入、标签和采样暴露")
    args = p.parse_args()
    base = PROJECT / "experiments/randla_v7/label_version_ablation"
    out = base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("RUN_DIR:", out, flush=True)
    progress = dict(stage="setup", completed_versions=[])
    try:
        result = orchestrate(out, args.audit_only, progress)
    except BaseException as error:
        write_json(out / "result.json", dict(status="FAIL", **progress, error=str(error), traceback=traceback.format_exc()))
        raise
    write_json(out / "result.json", result)
    print(f'{result["status"]} RUN_DIR: {out}', flush=True)


if __name__ == "__main__":
    main()
