"""V6.1-B：固定块和验证方式，比较 E2 的 Batch Size 1 与 4。"""

import sys
sys.dont_write_bytecode = True

import argparse
import csv
import hashlib
import json
import random
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
V6 = ROOT / "code/randla_weak_v6"
sys.path.insert(0, str(V6))
from dataset import K, N_POINTS, PSEUDO, RATIOS, SPLITS, make_inputs, make_supervision
from evaluate import evaluate, prepare_validation, self_check as check_validation
from losses import IGNORE, self_check as check_legacy_loss, weighted_cross_entropy
from train import PILOT, PILOT_CONFIG, SEED, UPSTREAM, load_blocks, sha

BASELINE = ROOT / "experiments/randla_v6/short_train/E2_20261205_205617_903306"
UPSTREAM_COMMIT = "75adeacdb796db07e69ba990c36409c5d3ee886b"
MODEL = dict(num_layers=4, d_out=[16, 64, 128, 256], num_classes=3)
EPOCHS = 5
LR = .001
MODE = "E2"
DEVICE = "cuda"
REDUCTION = "先按每块有效监督权重归一化交叉熵，再对块损失等权平均"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def create_model(network):
    # 每次独立构造前恢复 V6 的初始化种子，验收模型不传入正式训练。
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = network(SimpleNamespace(**MODEL)).to(DEVICE)
    return model, torch.optim.Adam(model.parameters(), lr=LR)


def state_sha256(model):
    # 对有序参数和缓冲区的名称、类型、形状、原始字节计算稳定摘要。
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        data = value.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(data.dtype), data.shape]).encode() + b"\0")
        digest.update(data.tobytes())
    return digest.hexdigest()


def collate(blocks, device, verify=False):
    # V6 加载器已按块中心化。近邻与插值仍逐块构建，之后只拼 batch 轴。
    individual = [make_inputs(block["xyz"], device) for block in blocks]
    inputs = {"features": torch.cat([item["features"] for item in individual], dim=0)}
    for key in ("xyz", "neigh_idx", "sub_idx", "interp_idx"):
        inputs[key] = [torch.cat(layer, dim=0) for layer in zip(*(item[key] for item in individual))]
    labels, weights = zip(*(make_supervision(block, MODE, device) for block in blocks))
    labels, weights = torch.cat(labels, dim=0), torch.cat(weights, dim=0)
    if verify:
        n, batch = N_POINTS, len(blocks)
        assert inputs["features"].shape == (batch, 3, n)
        assert labels.shape == weights.shape == (batch, n)
        for layer, ratio in enumerate(RATIOS):
            down = n // ratio
            assert inputs["xyz"][layer].shape == (batch, n, 3)
            for key, shape, upper in (
                ("neigh_idx", (batch, n, K), n),
                ("sub_idx", (batch, down, K), n),
                ("interp_idx", (batch, n, 1), down),
            ):
                idx = inputs[key][layer]
                assert idx.shape == shape and idx.dtype == torch.int64
                assert torch.all((idx >= 0) & (idx < upper)), (layer, key)
                for j, item in enumerate(individual):
                    assert torch.equal(idx[j:j + 1], item[key][layer]), (layer, key, j)
            n = down
    return inputs, labels, weights


def batch_loss(logits, labels, weights):
    if len(labels) == 1:
        return weighted_cross_entropy(logits, labels, weights)
    return torch.stack([
        weighted_cross_entropy(x[None], y[None], w[None])
        for x, y, w in zip(logits, labels, weights)
    ]).mean()


def self_check():
    check_legacy_loss()
    check_validation()
    # 有效点数故意设为不同，检查实现确实按块平均。
    logits = torch.arange(48, dtype=torch.float32).reshape(4, 3, 4).div(8).requires_grad_()
    labels = torch.tensor([[0, 255, 255, 255], [2, 2, 0, 255], [1, 0, 255, 255], [2, 2, 2, 2]])
    weights = (labels != IGNORE).float()
    old = weighted_cross_entropy(logits[:1], labels[:1], weights[:1])
    new = batch_loss(logits[:1], labels[:1], weights[:1])
    torch.testing.assert_close(new, old, rtol=0, atol=0)
    old_grad = torch.autograd.grad(old, logits)[0]
    new_grad = torch.autograd.grad(new, logits)[0]
    torch.testing.assert_close(new_grad, old_grad, rtol=0, atol=0)
    loss = batch_loss(logits, labels, weights)
    ce = torch.nn.functional.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="none")
    torch.testing.assert_close(loss, ((ce * weights).sum(1) / weights.sum(1)).mean())
    assert not torch.isclose(loss, (ce * weights).sum() / weights.sum())
    loss.backward()
    assert not logits.grad.masked_select((labels == IGNORE)[:, None, :]).count_nonzero()
    print("模拟验收通过：Batch Size 1 损失和梯度等价，四块等权归约，Ignore 梯度为零", flush=True)


def update(model, optimizer, blocks, verify=False):
    inputs, labels, weights = collate(blocks, DEVICE, verify)
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)["logits"]
    assert logits.shape == (len(blocks), 3, N_POINTS)
    loss = batch_loss(logits, labels, weights)
    assert torch.isfinite(loss), "损失出现非有限值"
    if verify:
        logits.retain_grad()
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients), "模型梯度出现非有限值"
    if verify:
        ignored = (labels == IGNORE)[:, None, :].expand_as(logits)
        assert ignored.any() and torch.all(logits.grad[ignored] == 0)
        assert any(g.ne(0).any() for g in gradients)
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters()), "更新后模型参数出现非有限值"
    counts = np.bincount(logits.detach().argmax(1).cpu().numpy().ravel(), minlength=3)
    shapes = dict(features=list(inputs["features"].shape), logits=list(logits.shape),
                  labels=list(labels.shape), confidence=list(weights.shape))
    for key in ("xyz", "neigh_idx", "sub_idx", "interp_idx"):
        shapes[key] = [list(layer.shape) for layer in inputs[key]]
    return float(loss.item()), counts, shapes


def peak_memory():
    return dict(peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


def smoke(network, blocks, out):
    model, optimizer = create_model(network)
    model.train()
    initial = state_sha256(model)
    before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
    torch.cuda.reset_peak_memory_stats()
    loss, _, shapes = update(model, optimizer, blocks[:4], verify=True)
    torch.cuda.synchronize()
    changed = sum(not torch.equal(p.detach().cpu(), before[name]) for name, p in model.named_parameters())
    assert changed > 0
    write_json(out / "smoke_check.json", dict(
        status="PASS", optimizer_steps=1, temporary_model=True, initial_model_state_sha256=initial,
        updated_parameter_tensors=changed, loss=loss, shapes=shapes, block_local_indices=True,
        ignore_logit_gradient_zero=True, gradients_finite=True, **peak_memory(),
        blocks=[dict(scene=b["scene"], block=b["block"]) for b in blocks[:4]],
    ))
    print(f"GPU 四块单步验收通过，参数张量更新 {changed} 个，Loss {loss:.6f}", flush=True)
    return initial


def validation_columns(scores):
    result = dict(foreground_miou=scores["foreground_miou"], miou=scores["miou"], oa=scores["oa"],
                  background_to_tower=scores["confusion_matrix"][0][1],
                  background_to_line=scores["confusion_matrix"][0][2])
    for index, (name, values) in enumerate(scores["classes"].items()):
        result.update({f"{name.lower()}_{key}": value for key, value in values.items()})
        result[f"pred_{name.lower()}"] = scores["pred_counts"][index]
    return result


def comparison_report(out, history, base_history, best_epoch, base_best, batch_size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    current, reference = history[best_epoch - 1], base_history[base_best - 1]
    metrics = ("foreground_miou", "tower_iou", "line_iou", "miou",
               "background_to_tower", "background_to_line")
    rows = []
    for key in metrics:
        integer = key.startswith("background_to_")
        a = int(reference["val_" + key]) if integer else float(reference["val_" + key])
        b = current["val_" + key]
        rows.append(dict(metric=key, unit="points" if integer else "fraction",
                         baseline_epoch=base_best, run_epoch=best_epoch,
                         baseline_batch_size=1, run_batch_size=batch_size,
                         baseline_value=a, run_value=b, delta=b - a))
    with (out / "baseline_comparison.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for ax, field, title in zip(axes,
            ("train_loss", "val_foreground_miou", "val_background_to_target"),
            ("Training loss", "Foreground mIoU", "Background false positives")):
        for batch, hist, color, style in [(1, base_history, "#666666", "--"),
                                          (batch_size, history, "#156b77", "-")]:
            label = "V6 baseline · BS1" if hist is base_history else f"V6.1-B · BS{batch}"
            values = [float(r[field]) for r in hist]
            ax.plot(range(1, EPOCHS + 1), values, style, marker="o", color=color, label=label)
        ax.set(title=title, xlabel="Epoch", xticks=range(1, EPOCHS + 1))
        ax.grid(axis="y", alpha=.25)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(frameon=False)
    axes[2].set_ylabel("Points")
    fig.savefig(out / "training_curves.png", dpi=165)
    plt.close(fig)

    base_fg = np.array([float(row["val_foreground_miou"]) for row in base_history])
    run_fg = np.array([row["val_foreground_miou"] for row in history])
    lines = [
        "# V6.1-B · E2 批大小扩容诊断", "",
        f"本批 Batch Size={batch_size}，最佳 Epoch {best_epoch}。V6 Batch Size=1 基线最佳 Epoch {base_best}。",
        f"两轮实验均训练 5 个 Epoch、每轮 252 块，每批输入为各块独立构建的中心化 XYZ 和邻域。",
        f"两组累计训练点次均为 {history[-1]['train_points_seen']:,}；优化器更新分别为 "
        f"{int(base_history[-1]['optimizer_steps']):,}（V6）和 {history[-1]['optimizer_steps']:,}（本批）。",
        "由此无法将观测差异单独归因于批大小或 BatchNorm；单种子短训也不足以建立稳定性结论。", "",
        "| 最佳轮指标 | V6 | V6.1-B | 差值（本批减 V6） |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        a, b, change = r["baseline_value"], r["run_value"], r["delta"]
        values = (f"{a:,}", f"{b:,}", f"{change:+,d}") if r["unit"] == "points" else (f"{a:.4%}", f"{b:.4%}", f"{100*change:+.4f} 个百分点")
        lines.append(f"| {r['metric']} | " + " | ".join(values) + " |")
    lines.extend([
        "", f"五轮验证前景 mIoU 的描述性总体标准差为 {100*base_fg.std():.2f} 与 {100*run_fg.std():.2f} 个百分点（V6 / 本批）。",
        f"本批训练损失为 {history[0]['train_loss']:.6f} → {history[-1]['train_loss']:.6f}。",
        f"最高训练已分配显存 {max(r['peak_allocated_mib'] for r in history):.2f} MiB。"
        f"五轮训练耗时合计 {sum(r['train_seconds'] for r in history):.2f} 秒，验证另计。",
        "", "验证沿用 V6 的三个完整场景、Batch Size=1、Morton 分块和 Ignore 规则。测试集未参与。",
        "![五轮损失、前景 mIoU 和背景误检曲线](training_curves.png)", "",
        "完整记录见 [逐轮历史](history.csv)、[对照 CSV](baseline_comparison.csv) 和 [参数配置](config.json)。",
    ])
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def run(batch_size):
    tag = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out = ROOT / "experiments/randla_v6_1/batch_size_ablation" / tag
    out.mkdir(parents=True, exist_ok=False)
    print(f"输出目录：{out}", flush=True)
    steps, points_seen, completed_epochs = 0, 0, 0
    stage = "输入与环境核验"
    try:
        cfg = read_json(BASELINE / "config.json")
        result = read_json(BASELINE / "result.json")
        baseline_best = read_json(BASELINE / "best.json")
        with (BASELINE / "history.csv").open(newline="", encoding="utf-8-sig") as stream:
            base_history = list(csv.DictReader(stream))
        assert (result["status"], cfg["mode"], cfg["batch_size"], cfg["epochs"], result["optimizer_steps"]) == ("PASS", MODE, 1, EPOCHS, 1260)
        assert [int(r["epoch"]) for r in base_history] == list(range(1, EPOCHS + 1))
        reference = max(base_history, key=lambda r: float(r["val_foreground_miou"]))
        assert int(reference["epoch"]) == baseline_best["epoch"] == 3
        assert float(reference["val_foreground_miou"]) == baseline_best["foreground_miou"]
        vec = read_json(BASELINE / "validation_epoch_003.json")["confusion_matrix"]
        assert vec[0][1:] == [40918, 99291]
        for row in base_history:
            epoch = int(row["epoch"])
            scores = read_json(BASELINE / f"validation_epoch_{epoch:03}.json")
            row.update({f"val_{k}": v for k, v in validation_columns(scores).items()})
            row["val_background_to_target"] = row["val_background_to_tower"] + row["val_background_to_line"]
        assert (cfg["input_features"], cfg["precision"], cfg["seed"], cfg["optimizer"], cfg["lr"], cfg["class_weights"]) == ("centered XYZ", "FP32", SEED, "Adam", LR, None)
        assert cfg["model"] == MODEL and cfg["points_per_block"] == N_POINTS
        for name, digest in cfg["code_sha256"].items():
            assert sha(V6 / name) == digest, f"V6 基线接口文件发生变化：{name}"
        manifest_path = SPLITS / "split_manifest.json"
        manifest = read_json(manifest_path)
        assert manifest["splits"]["val"] == ["0923", "1116", "2428"]
        assert sha(manifest_path) == cfg["split_manifest_sha256"] and sha(PILOT_CONFIG) == cfg["pilot_config_sha256"]
        assert cfg["pseudo_label_version"] == "V5.1" and Path(cfg["pseudo_directory"]) == PSEUDO
        assert Path(cfg["sample_directory"]) == PILOT
        assert git(UPSTREAM, "rev-parse", "HEAD") == cfg["upstream_commit"] == UPSTREAM_COMMIT
        assert not git(UPSTREAM, "status", "--porcelain")
        assert torch.cuda.is_available()
        torch.set_num_threads(4)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        blocks, sample_hashes = load_blocks()
        assert sample_hashes == cfg["sample_sha256"]
        assert len(blocks) == 252 and len(blocks) % batch_size == 0
        steps_per_epoch = len(blocks) // batch_size
        block_orders = {epoch: np.random.default_rng(np.random.SeedSequence([SEED, epoch])).permutation(len(blocks)).tolist()
                        for epoch in range(1, EPOCHS + 1)}
        write_json(out / "sampling_order.json", dict(seed=SEED, block_catalog=[
            dict(scene=b["scene"], block=b["block"]) for b in blocks], epoch_block_indices=block_orders))

        sys.path.insert(0, str(UPSTREAM))
        from network.RandLANet import Network

        stage = "GPU 单批次验收"
        smoke_initial = smoke(Network, blocks, out)
        torch.cuda.empty_cache()

        stage = "正式训练初始化"
        val = prepare_validation()
        model, optimizer = create_model(Network)
        initial = state_sha256(model)
        assert initial == smoke_initial, "正式模型未恢复到原始初始化"
        assert not optimizer.state
        config = dict(
            mode=MODE, batch_size=batch_size, epochs=EPOCHS, points_per_block=N_POINTS,
            seed=SEED, optimizer="Adam", lr=LR, class_weights=None, precision="FP32", model=MODEL,
            input_features="centered XYZ", supervision="E2 完整 V5.1 伪标签，有效点等权，Ignore=255",
            loss_reduction=REDUCTION, new_random_initialization=True, initial_model_state_sha256=initial,
            dataset_version=manifest["version"], pseudo_label_version="V5.1", pseudo_label_directory=str(PSEUDO),
            train_scenes=manifest["splits"]["train"], validation_scenes=manifest["splits"]["val"],
            sample_directory=str(PILOT), sample_sha256=sample_hashes, pilot_config_sha256=sha(PILOT_CONFIG),
            split_manifest_sha256=sha(manifest_path), block_order_file="sampling_order.json",
            train_blocks_per_epoch=len(blocks), optimizer_steps_per_epoch=steps_per_epoch,
            train_points_per_epoch=len(blocks) * N_POINTS, augmentation=False, dynamic_sampling=False,
            validation_batch_size=1, validation=cfg["validation"], model_selection=cfg["model_selection"],
            baseline_run=str(BASELINE), baseline_config_sha256=sha(BASELINE / "config.json"),
            baseline_history_sha256=sha(BASELINE / "history.csv"), baseline_best_sha256=sha(BASELINE / "best.json"),
            upstream_commit=UPSTREAM_COMMIT, upstream_remote=git(UPSTREAM, "remote", "get-url", "origin"),
            git_commit=git(ROOT, "rev-parse", "HEAD"),
            code_sha256={**cfg["code_sha256"], Path(__file__).name: sha(Path(__file__))},
            python=sys.version.split()[0], numpy=np.__version__,
            torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
            cudnn_deterministic=True, cudnn_benchmark=False, test_data_used=False,
        )
        write_json(out / "config.json", config)
        order_history, best_value, best_epoch = [], -1., 0
        for epoch, order in block_orders.items():
            stage = f"Epoch {epoch} 训练"
            model.train()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            losses, pred_counts = [], np.zeros(3, dtype=np.int64)
            for offset in range(0, len(order), batch_size):
                batch = [blocks[i] for i in order[offset:offset + batch_size]]
                loss, counts, _ = update(model, optimizer, batch)
                steps += 1
                points_seen += len(batch) * N_POINTS
                losses.append(loss)
                pred_counts += counts
                epoch_step = offset // batch_size + 1
                if epoch_step % 21 == 0 or epoch_step == steps_per_epoch:
                    print(f"Epoch {epoch}/{EPOCHS} step {epoch_step}/{steps_per_epoch} loss={loss:.6f}", flush=True)
            torch.cuda.synchronize()
            train_seconds, mem = time.perf_counter() - start, peak_memory()
            stage = f"Epoch {epoch} 完整验证"
            print(f"Epoch {epoch} 训练 Loss={np.mean(losses):.6f}；开始验证", flush=True)
            start = time.perf_counter()
            scores = evaluate(model, val)
            validation_seconds = time.perf_counter() - start
            scores["background_to_tower"], scores["background_to_line"] = scores["confusion_matrix"][0][1:]
            for item in scores["by_scene"].values():
                item["background_to_tower"], item["background_to_line"] = item["confusion_matrix"][0][1:]
            row = dict(epoch=epoch, optimizer_steps=steps, train_points_seen=points_seen,
                       train_loss=float(np.mean(losses)), train_seconds=train_seconds,
                       validation_seconds=validation_seconds, **mem)
            for name, count in zip(("background", "tower", "line"), pred_counts):
                row[f"train_pred_{name}"] = int(count)
            row.update({f"val_{k}": v for k, v in validation_columns(scores).items()})
            row["val_background_to_target"] = row["val_background_to_tower"] + row["val_background_to_line"]
            assert row["val_foreground_miou"] is not None and np.isfinite(row["val_foreground_miou"])
            stage = f"Epoch {epoch} 保存"
            write_json(out / f"validation_epoch_{epoch:03}.json", scores)
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, config=config)
            torch.save(state, out / "last.pt")
            if row["val_foreground_miou"] > best_value:
                best_value, best_epoch = row["val_foreground_miou"], epoch
                torch.save(state, out / "best.pt")
                write_json(out / "best.json", dict(epoch=epoch, foreground_miou=best_value))
            with (out / "history.csv").open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
            order_history.append(row)
            completed_epochs = epoch
            print(f"Epoch {epoch} 完成：前景 mIoU {best_value:.4%}（截至本轮最佳），"
                  f"本轮 {row['val_foreground_miou']:.4%}，背景误检 {row['val_background_to_target']:,}", flush=True)

        stage = "对照与结果汇总"
        assert steps == EPOCHS * steps_per_epoch and points_seen == EPOCHS * len(blocks) * N_POINTS
        comparison = comparison_report(out, order_history, base_history, best_epoch, baseline_best["epoch"], batch_size)
        write_json(out / "result.json", dict(
            status="PASS", mode=MODE, batch_size=batch_size, epochs=completed_epochs,
            optimizer_steps=steps, train_points_seen=points_seen, best_epoch=best_epoch,
            best_foreground_miou=best_value, best_metrics=order_history[best_epoch - 1],
            comparison=comparison, test_data_used=False,
        ))
        print(f"五轮训练与验证通过：{out}", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        error = dict(status="FAIL", stage=stage, exception=type(exc).__name__, message=str(exc),
                     optimizer_steps=steps, train_points_seen=points_seen, completed_epochs=completed_epochs)
        write_json(out / "error.json", {**error, "traceback": traceback.format_exc()})
        write_json(out / "result.json", error)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", choices=[1, 4], default=4, type=int, help="E2 训练批大小")
    parser.add_argument("--self-check", action="store_true", help="只运行模拟验收")
    args = parser.parse_args()
    self_check()
    if not args.self_check:
        run(args.batch_size)
