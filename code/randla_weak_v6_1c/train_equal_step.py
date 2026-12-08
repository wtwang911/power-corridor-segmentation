"""V6.1-C：沿用 V6.1-B 的批训练，运行 20 轮等更新次数对照。"""

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import math
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "randla_weak_v6_1b"))
import train_batch_ablation as b

REFERENCE = b.ROOT / "experiments/randla_v6_1/batch_size_ablation/20261207_165545_862279"
EPOCHS = 20
BATCH = 4
MATCH_EPOCHS = (4, 8, 12, 16, 20)
DRIFT_PROBE = (b.ROOT / "experiments/randla_v6_1/equal_step_ablation/20261208_134852_053296"
               / "numerical_repeatability_probe.json")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_reproduction(out, rows, reference, initial_equal, order_equal, environment, drift_record):
    # 除训练浮点损失允许 1e-6 绝对误差外，完整及逐场景混淆矩阵必须相等。
    original = read_csv(reference / "history.csv")
    checks = []
    for row, ref in zip(rows, original):
        epoch = row["epoch"]
        name = f"validation_epoch_{epoch:03}.json"
        current, archived = b.read_json(out / name), b.read_json(reference / name)
        matrices = {"all": current["confusion_matrix"], **{s: x["confusion_matrix"] for s, x in current["by_scene"].items()}}
        expected = {"all": archived["confusion_matrix"], **{s: x["confusion_matrix"] for s, x in archived["by_scene"].items()}}
        assert matrices.keys() == expected.keys()
        deltas = {s: (np.asarray(matrix) - expected[s]).tolist() for s, matrix in matrices.items()}
        loss_delta = row["train_loss"] - float(ref["train_loss"])
        miou_delta = row["val_foreground_miou"] - float(ref["val_foreground_miou"])
        checks.append(dict(
            epoch=epoch, optimizer_steps=row["optimizer_steps"], reference_loss=float(ref["train_loss"]),
            run_loss=row["train_loss"], loss_delta=loss_delta,
            reference_foreground_miou=float(ref["val_foreground_miou"]),
            run_foreground_miou=row["val_foreground_miou"], foreground_miou_delta=miou_delta,
            reference_confusion=expected, run_confusion=matrices, confusion_delta=deltas,
            passed=matrices == expected and abs(loss_delta) <= 1e-6 and abs(miou_delta) <= 1e-12,
        ))
    passed = initial_equal and order_equal and len(checks) == 5 and all(row["passed"] for row in checks)
    status = "PASS" if passed else "FAIL"
    continued = bool(not passed and initial_equal and order_equal and len(checks) == 5 and drift_record)
    b.write_json(out / "reproduction_epoch5.json", dict(
        status=status, training_continued_after_recorded_drift=continued,
        numerical_repeatability_probe=drift_record, reference=str(reference),
        initial_state_matches=initial_equal, first_five_orders_match=order_equal,
        train_loss_absolute_tolerance=1e-6, foreground_miou_absolute_tolerance=1e-12,
        confusion_must_match_exactly=True, environment_comparison=environment, epochs=checks,
    ))
    assert passed or continued, "前五轮与 V6.1-B 不一致；停止，差异和环境见 reproduction_epoch5.json"
    return status


def baseline_history():
    rows = read_csv(b.BASELINE / "history.csv")
    assert [int(row["optimizer_steps"]) for row in rows] == [252, 504, 756, 1008, 1260]
    for row in rows:
        epoch = int(row["epoch"])
        val = b.read_json(b.BASELINE / f"validation_epoch_{epoch:03}.json")
        row.update({f"val_{name}": value for name, value in b.validation_columns(val).items()})
        row.update(epoch=epoch, optimizer_steps=epoch * 252, train_points_seen=epoch * 252 * b.N_POINTS,
                   train_loss=float(row["train_loss"]), peak_allocated_mib=float(row["peak_allocated_mib"]),
                   train_seconds=None)
        row["val_background_to_target"] = row["val_background_to_tower"] + row["val_background_to_line"]
    return rows


def report(out, history, base, training_seconds, reproduction_status):
    keys = ("train_points_seen", "train_loss", "train_seconds", "peak_allocated_mib",
            "val_foreground_miou", "val_miou", "val_background_to_tower", "val_background_to_line",
            "val_background_to_target", *(f"val_{c}_{m}" for c in ("tower", "line")
                                           for m in ("precision", "recall", "f1", "iou")))
    matched = [history[e - 1] for e in MATCH_EPOCHS]
    paired = []
    for reference, current in zip(base, matched):
        assert reference["optimizer_steps"] == current["optimizer_steps"]
        row = dict(optimizer_steps=current["optimizer_steps"], bs1_epoch=reference["epoch"], bs4_epoch=current["epoch"])
        for key in keys:
            row[f"bs1_{key}"], row[f"bs4_{key}"] = reference[key], current[key]
        row["foreground_miou_delta"] = current["val_foreground_miou"] - reference["val_foreground_miou"]
        row["background_false_positive_delta"] = current["val_background_to_target"] - reference["val_background_to_target"]
        paired.append(row)
    write_csv(out / "equal_step_comparison.csv", paired)

    # 给两种时间轴使用同一份逐轮指标，避免只展示最优轮。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, panels = plt.subplots(2, 3, figsize=(13.5, 7.2), layout="constrained")
    for axes, x, x_title in zip(panels, ("epoch", "optimizer_steps"), ("Epoch", "Optimizer steps")):
        for ax, y, title in zip(axes, ("train_loss", "val_foreground_miou", "val_background_to_target"),
                                ("Training loss", "Validation foreground mIoU", "Background false positives")):
            for data, label, color, style in [(base, "V6 · BS1", "#656a72", "--"),
                                              (history, "V6.1-C · BS4", "#176b75", "-")]:
                ax.plot([r[x] for r in data], [r[y] for r in data], style, marker="o", markersize=3, color=color, label=label)
            ax.set(title=title, xlabel=x_title)
            ax.grid(axis="y", alpha=.25)
            if y == "val_foreground_miou":
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            if x == "optimizer_steps":
                ax.set_xticks([0, 252, 504, 756, 1008, 1260])
    panels[0, 0].legend(frameon=False)
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)

    overall = max(history, key=lambda row: row["val_foreground_miou"])
    selected = max(matched, key=lambda row: row["val_foreground_miou"])
    baseline_best = max(base, key=lambda row: row["val_foreground_miou"])
    lines = [
        "# V6.1-C · E2 等优化器更新次数对照", "",
        ("第 5 轮复现检查通过。" if reproduction_status == "PASS" else
         "第 5 轮的数值复现检查未通过。此前的同种子 GPU 探针已测到权重漂移，本批保留差值后按原配置独立完成。")
        + "初始化哈希与前五轮顺序均与 V6.1-B 相同，逐轮差值见 [复现记录](reproduction_epoch5.json)。",
        f"Batch Size 4 完成 20 轮、1,260 次更新、{history[-1]['train_points_seen']:,} 个训练点次。"
        f"基线 Batch Size 1 完成 5 轮、1,260 次更新、{base[-1]['train_points_seen']:,} 个训练点次。",
        "两组更新数匹配。Batch Size 4 在每个匹配点累计看到四倍点次，其中包含固定块的重复遍历。",
        "本实验只能比较两种训练设置的实测结果。批大小、数据暴露量和 BatchNorm 的影响无法单独识别。", "",
        "| 更新次数 | BS1 Epoch | BS4 Epoch | BS1 Foreground mIoU | BS4 Foreground mIoU | BS1 背景误检 | BS4 背景误检 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in paired:
        lines.append(f"| {r['optimizer_steps']:,} | {r['bs1_epoch']} | {r['bs4_epoch']} | "
                     f"{r['bs1_val_foreground_miou']:.4%} | {r['bs4_val_foreground_miou']:.4%} | "
                     f"{r['bs1_val_background_to_target']:,} | {r['bs4_val_background_to_target']:,} |")
    lines.extend(["", "## 最佳轮比较", "",
                  "| 选模范围 | Epoch | 更新数 | Foreground mIoU | 三分类 mIoU | Tower IoU | Line IoU | 背景→Tower | 背景→Line |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label, r in [("BS1 五个匹配点", baseline_best), ("BS4 五个匹配点", selected), ("BS4 全 20 轮", overall)]:
        lines.append(f"| {label} | {r['epoch']} | {r['optimizer_steps']} | {r['val_foreground_miou']:.4%} | "
                     f"{r['val_miou']:.4%} | {r['val_tower_iou']:.4%} | {r['val_line_iou']:.4%} | "
                     f"{r['val_background_to_tower']:,} | {r['val_background_to_line']:,} |")
    lines.extend([
        "", f"BS4 训练 Loss 为 {history[0]['train_loss']:.6f} → {history[-1]['train_loss']:.6f}，"
        f"峰值已分配显存 {max(r['peak_allocated_mib'] for r in history):.2f} MiB，训练计时合计 {training_seconds:.2f} 秒，验证另计。",
        "V6 基线未记录分轮训练耗时，CSV 对应列留空。验证仅使用冻结的三个验证场景，沿用原 V6 完整场景评价。", "",
        "![按 Epoch 和 Optimizer Steps 展示的损失、前景 mIoU 与背景误检](training_curves.png)", "",
        "[等更新次数对照 CSV](equal_step_comparison.csv) · [完整逐轮历史](history.csv) · [运行配置与输入哈希](config.json)",
    ])
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return overall, selected, baseline_best


def run(allow_checked_drift=False):
    run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out = b.ROOT / "experiments/randla_v6_1/equal_step_ablation" / run_id
    out.mkdir(parents=True, exist_ok=False)
    print(f"输出目录：{out}", flush=True)
    steps = points_seen = done = 0
    stage = "输入、配置和初始化"
    try:
        drift_record = None
        if allow_checked_drift:
            probe = b.read_json(DRIFT_PROBE)
            assert probe["same_initial_hash"] and probe["state_hashes_differ"]
            drift_record = str(DRIFT_PROBE.relative_to(b.ROOT))
        cfg = b.read_json(REFERENCE / "config.json")
        result = b.read_json(REFERENCE / "result.json")
        assert (cfg["mode"], cfg["batch_size"], cfg["epochs"], result["status"], result["optimizer_steps"]) == ("E2", 4, 5, "PASS", 315)
        assert cfg["model"] == b.MODEL and (cfg["optimizer"], cfg["lr"], cfg["class_weights"], cfg["precision"]) == ("Adam", b.LR, None, "FP32")
        assert cfg["seed"] == b.SEED == 42 and cfg["points_per_block"] == b.N_POINTS == 4096
        assert not cfg["augmentation"] and not cfg["dynamic_sampling"] and not cfg["test_data_used"]
        assert cfg["validation_batch_size"] == 1 and cfg["input_features"] == "centered XYZ"
        assert cfg["pseudo_label_version"] == "V5.1" and Path(cfg["pseudo_label_directory"]) == b.PSEUDO
        assert Path(cfg["sample_directory"]) == b.PILOT and b.sha(b.PILOT_CONFIG) == cfg["pilot_config_sha256"]
        assert b.sha(b.SPLITS / "split_manifest.json") == cfg["split_manifest_sha256"]
        manifest = b.read_json(b.SPLITS / "split_manifest.json")
        assert manifest["splits"]["train"] == cfg["train_scenes"] and len(cfg["train_scenes"]) == 21
        assert manifest["splits"]["val"] == cfg["validation_scenes"] == ["0923", "1116", "2428"]
        assert not set(cfg["train_scenes"] + cfg["validation_scenes"]) & set(manifest["splits"]["test"])
        for name, sha in cfg["code_sha256"].items():
            folder = Path(b.__file__).parent if name == Path(b.__file__).name else b.V6
            assert b.sha(folder / name) == sha, f"共用脚本与 V6.1-B 记录不一致：{name}"
        assert b.git(b.UPSTREAM, "rev-parse", "HEAD") == b.UPSTREAM_COMMIT == cfg["upstream_commit"]
        assert not b.git(b.UPSTREAM, "status", "--porcelain")
        assert torch.cuda.is_available()

        # 使用相同环境参数和相同的块列表；重置种子后创建全新模型。
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        blocks, hashes = b.load_blocks()
        assert len(blocks) == 252 and hashes == cfg["sample_sha256"]
        orders = {str(epoch): np.random.default_rng(np.random.SeedSequence([b.SEED, epoch])).permutation(len(blocks)).tolist()
                  for epoch in range(1, EPOCHS + 1)}
        catalog = [dict(scene=x["scene"], block=x["block"]) for x in blocks]
        archived_order = b.read_json(REFERENCE / "sampling_order.json")
        order_equal = (catalog == archived_order["block_catalog"] and
                       all(orders[str(i)] == archived_order["epoch_block_indices"][str(i)] for i in range(1, 6)))
        b.write_json(out / "sampling_order.json", dict(seed=b.SEED, block_catalog=catalog, epoch_block_indices=orders))
        sys.path.insert(0, str(b.UPSTREAM))
        from network.RandLANet import Network

        # 补齐 V6.1-B 的启动顺序；临时模型更新与正式 1,260 步分开。
        warmup_hash = b.smoke(Network, blocks, out)
        warmup = b.read_json(out / "smoke_check.json")
        reference_warmup = b.read_json(REFERENCE / "smoke_check.json")
        assert warmup_hash == cfg["initial_model_state_sha256"]
        assert abs(warmup["loss"] - reference_warmup["loss"]) <= 1e-6
        torch.cuda.empty_cache()
        val = b.prepare_validation()
        model, optimizer = b.create_model(Network)
        assert not optimizer.state
        initial = b.state_sha256(model)
        initial_equal = initial == cfg["initial_model_state_sha256"]
        environment = {key: {"reference": cfg[key], "run": new} for key, new in
                       dict(python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__),
                            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                            cudnn_deterministic=torch.backends.cudnn.deterministic,
                            cudnn_benchmark=torch.backends.cudnn.benchmark).items()}
        config = {**cfg, "run_id": run_id, "epochs": EPOCHS, "optimizer_steps_per_epoch": len(blocks) // BATCH,
                  "total_optimizer_steps": 1260, "learning_rate_scheduler": None, "resume": False,
                  "startup_smoke_detached": True, "startup_smoke_optimizer_steps": 1,
                  "prior_reproduction_attempts": ["20261208_134353_166569", "20261208_134852_053296"],
                  "numerical_repeatability_probe": drift_record,
                  "reference_v6_1b": str(REFERENCE), "reference_v6_1b_config_sha256": b.sha(REFERENCE / "config.json"),
                  "initial_model_state_sha256": initial, "initial_matches_v6_1b": initial_equal,
                  "first_five_orders_match_v6_1b": order_equal, "validation_epochs": list(range(1, EPOCHS + 1)),
                  "matched_epochs": MATCH_EPOCHS, "git_commit": b.git(b.ROOT, "rev-parse", "HEAD"),
                  "code_sha256": {**cfg["code_sha256"], Path(__file__).name: b.sha(Path(__file__))}}
        config.update({name: item["run"] for name, item in environment.items()})
        b.write_json(out / "config.json", config)
        if not (initial_equal and order_equal):
            b.write_json(out / "reproduction_epoch5.json", dict(
                status="FAIL", reason="训练前初始化或采样顺序不一致", initial_state_matches=initial_equal,
                first_five_orders_match=order_equal, expected_sha256=cfg["initial_model_state_sha256"], actual_sha256=initial))
            raise AssertionError("训练前初始化或前五轮采样顺序不同，已停止")
        print(f"初始化哈希与 V6.1-B 一致：{initial}；前五轮采样顺序一致", flush=True)

        base = baseline_history()
        rows, best_fg = [], -1.0
        for epoch in range(1, EPOCHS + 1):
            stage = f"Epoch {epoch} 训练"
            order = orders[str(epoch)]
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            losses, counts = [], np.zeros(3, dtype=np.int64)
            for offset in range(0, len(order), BATCH):
                loss, pred_counts, _ = b.update(model, optimizer, [blocks[i] for i in order[offset:offset+BATCH]])
                losses.append(loss)
                counts += pred_counts
                steps += 1
                points_seen += BATCH * b.N_POINTS
            torch.cuda.synchronize()
            train_seconds, memory = time.perf_counter() - start, b.peak_memory()
            print(f"Epoch {epoch:02}/{EPOCHS} 完成训练；累计更新 {steps}；Loss {np.mean(losses):.6f}", flush=True)
            stage = f"Epoch {epoch} 验证"
            start = time.perf_counter()
            scores = b.evaluate(model, val)
            val_seconds = time.perf_counter() - start
            for item in (scores, *scores["by_scene"].values()):
                item["background_to_tower"], item["background_to_line"] = item["confusion_matrix"][0][1:]
            b.write_json(out / f"validation_epoch_{epoch:03}.json", scores)
            row = dict(epoch=epoch, optimizer_steps=steps, train_points_seen=points_seen,
                       train_loss=float(np.mean(losses)), train_seconds=train_seconds, validation_seconds=val_seconds, **memory)
            row.update({f"train_pred_{c}": int(n) for c, n in zip(("background", "tower", "line"), counts)})
            row.update({f"val_{name}": value for name, value in b.validation_columns(scores).items()})
            row["val_background_to_target"] = row["val_background_to_tower"] + row["val_background_to_line"]
            assert math.isfinite(row["val_foreground_miou"])
            with (out / "history.csv").open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
            rows.append(row)
            stage = f"Epoch {epoch} 保存"
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, config=config)
            torch.save(state, out / "last.pt")
            if row["val_foreground_miou"] > best_fg:
                best_fg = row["val_foreground_miou"]
                torch.save(state, out / "best.pt")
                b.write_json(out / "best.json", dict(epoch=epoch, foreground_miou=best_fg))
            done = epoch
            print(f"Epoch {epoch:02}/{EPOCHS} 验证完成：Foreground mIoU {row['val_foreground_miou']:.4%}，"
                  f"背景误检 {row['val_background_to_target']:,}", flush=True)
            if epoch == 5:
                stage = "第 5 轮复现检查"
                reproduction_status = check_reproduction(out, rows, REFERENCE, initial_equal, order_equal, environment, drift_record)
                print(f"V6.1-B 前五轮数值复现状态：{reproduction_status}；差值已保存，继续同配置实验", flush=True)

        stage = "等更新次数结果汇总"
        assert steps == 1260 and points_seen == 20643840
        train_total = sum(r["train_seconds"] for r in rows)
        overall, matched, base_best = report(out, rows, base, train_total, reproduction_status)
        b.write_json(out / "best.json", dict(
            epoch=overall["epoch"], foreground_miou=overall["val_foreground_miou"],
            matched_best_epoch=matched["epoch"], matched_best_foreground_miou=matched["val_foreground_miou"],
        ))
        b.write_json(out / "result.json", dict(
            status="PASS", mode="E2", batch_size=BATCH, epochs=done, optimizer_steps=steps, train_points_seen=points_seen,
            best_overall=overall, best_matched=matched, baseline_best=base_best,
            reproduction_epoch5_status=reproduction_status,
            train_seconds=train_total, validation_seconds=sum(r["validation_seconds"] for r in rows), test_data_used=False,
        ))
        print(f"二十轮等更新次数实验完成：{out}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        error = dict(status="FAIL", stage=stage, exception=type(exc).__name__, message=str(exc),
                     completed_epochs=done, optimizer_steps=steps, train_points_seen=points_seen)
        b.write_json(out / "error.json", {**error, "traceback": traceback.format_exc()})
        b.write_json(out / "result.json", error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", help="仅运行 V6.1-B 的共用逻辑模拟验收")
    parser.add_argument("--allow-checked-drift", action="store_true",
                        help="仅在存在同初值数值漂移证据时允许保留复现失败并继续同配置训练")
    args = parser.parse_args()
    b.self_check()
    if not args.self_check:
        run(args.allow_checked_drift)
