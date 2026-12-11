"""独立推理与原始索引回写，原始 G0 仍走 V7 验证入口。"""
import time
from unittest.mock import patch

import numpy as np
import torch

from common import N_POINTS, SEEDS, make_inputs, sha, state_hashes
import evaluate_calibration
from evaluate_calibration import Evaluation
from randla_weak_v6.evaluate import evaluate as legacy_evaluate


def host_memory():
    # Linux 进程驻留内存为阶段结束时的值，高水位为该进程累计值。
    text = {}
    with open("/proc/self/status") as source:
        for line in source:
            if line.startswith(("VmRSS:", "VmHWM:")):
                text[line.split(":")[0]] = int(line.split()[1]) / 1024
    return dict(host_rss_mib=text["VmRSS"], process_peak_rss_mib=text["VmHWM"])


def save_predictions(root, scope, method, sid, seed, labels, probabilities):
    folder = root / scope / method
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sid}_seed_{seed}.npz"
    assert not path.exists()
    idx = np.flatnonzero(labels != 255).astype(np.int32)
    assert np.isin(labels[idx], [0, 1, 2]).all()
    assert np.isfinite(probabilities[idx]).all()
    assert np.allclose(probabilities[idx].sum(axis=1), 1, atol=2e-6, rtol=0)
    np.savez(path, orig_idx=idx, predicted=labels[idx], probabilities=probabilities[idx])
    return dict(scope=scope, method=method, scene=sid, seed=seed, points=len(idx), path=str(path), sha256=sha(path))


def fresh(xyz):
    return np.full(len(xyz), 255, dtype=np.uint8), np.empty((len(xyz), 3), dtype=np.float32)


def read_outputs(output):
    logits = output["logits"]
    assert logits.shape == (1, 3, N_POINTS)
    # 保留原 argmax 的定义。Softmax 只用于置信度诊断。
    pred = logits.argmax(dim=1)[0]
    prob = logits.softmax(dim=1)[0].T
    return pred.cpu().numpy(), prob.cpu().numpy()


def g0(root, models, frozen, sid, xyz, base, output_rows, resources):
    rows, masks = base["rows"], base["mask"]
    # 只借用原接口的前向及回写路径。人工精标在全部 G0 预测冻结后单独读入。
    ignored = np.full(len(xyz), 255, dtype=np.uint8)
    evaluator = Evaluation([(sid, xyz, ignored, rows, masks)])
    for seed, model in models.items():
        labels, probabilities = fresh(xyz)
        seen = 0

        def capture(module, args, output):
            nonlocal seen
            assert not module.training and torch.is_inference_mode_enabled()
            mask = masks[seen]
            ids = rows[seen][mask]
            pred, prob = read_outputs(output)
            assert (labels[ids] == 255).all()
            labels[ids], probabilities[ids] = pred[mask], prob[mask]
            seen += 1

        hook = model.register_forward_hook(capture)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            # V7 的整景包装器要求三个场景同时在内存；逐场景调用其原始 V6 内核。
            with patch.object(evaluate_calibration, "evaluate", legacy_evaluate):
                scores, guard = evaluator.run(model)
        finally:
            hook.remove()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert scores["valid_points"] == 0 and guard["status"] == "PASS"
        assert seen == len(rows) and (labels != 255).all() and state_hashes(model) == frozen[seed]
        output_rows.append(save_predictions(root, "full_scene", "G0", sid, seed, labels, probabilities))
        resources.append(resource_row("full_scene", "G0", sid, seed, len(rows), elapsed, elapsed,
                                      "legacy full pipeline; CPU graph cache shared by seeds"))
    evaluator.cache.clear()


def resource_row(scope, method, sid, seed, blocks, seconds, forward_seconds, note):
    return dict(scope=scope, method=method, scene=sid, seed=seed, blocks=blocks, seconds=seconds,
                forward_seconds=forward_seconds, cuda_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                cuda_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                **host_memory(), timing_note=note)


def variants(root, models, frozen, sid, xyz, plan, methods, scope, output_rows, resources):
    for method in methods:
        labels = {seed: fresh(xyz) for seed in SEEDS}
        forward_times = dict.fromkeys(SEEDS, 0.0)
        if method == "G1":
            rows, masks = plan["g1"], plan["g1_mask"]
            reference = plan["rows"]
        else:
            rows, masks = plan[method], plan[f"{method}_mask"]
            reference = plan["neighbors"]
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with torch.inference_mode():
            for i, (ids, keep, ref) in enumerate(zip(rows, masks, reference), 1):
                points = xyz[ref]
                center = points.mean(axis=0)
                if method == "G1":
                    # 中心化在原顺序执行，直接重排实际 float32 输入。
                    centered = (points - center).astype(np.float32)[plan["g1_perm"][i-1]]
                else:
                    centered = (xyz[ids] - center).astype(np.float32)
                inputs = make_inputs(centered, "cuda")
                for seed, model in models.items():
                    assert not model.training
                    begin = time.perf_counter()
                    pred, prob = read_outputs(model(dict(inputs)))
                    forward_times[seed] += time.perf_counter() - begin
                    y, p = labels[seed]
                    owned = ids[keep]
                    assert (y[owned] == 255).all()
                    y[owned], p[owned] = pred[keep], prob[keep]
                if i % 300 == 0 or i == len(rows):
                    print(f"  {scope} {method} {sid} {i}/{len(rows)}", flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        for seed, (y, p) in labels.items():
            assert (y != 255).sum() == masks.sum() and state_hashes(models[seed]) == frozen[seed]
            output_rows.append(save_predictions(root, scope, method, sid, seed, y, p))
            resources.append(resource_row(scope, method, sid, seed, len(rows), elapsed, forward_times[seed],
                                          "seconds is shared across three seeds; forward_seconds is per seed"))

