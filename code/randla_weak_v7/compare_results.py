"""对相同轮次、各组最佳轮次及最终轮次生成配对表和统计图。"""
from dataset import VERSIONS
from sampling import write_csv


def score_columns(scores):
    result = {k: scores[k] for k in ("foreground_miou", "miou", "oa", "valid_points")}
    for name, values in scores["classes"].items():
        result.update({f"{name.lower()}_{k}": v for k, v in values.items()})
    return result


def save_comparison(out, runs, totals, probe):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    overall, per_scene, errors = [], [], []
    best_epochs = {}
    for version, histories in runs.items():
        best = max(histories, key=lambda r: r["scores"]["foreground_miou"])
        best_epochs[version] = best["epoch"]
        for kind, records in (("same_epoch", histories), ("best", [best]), ("final", histories[-1:])):
            for row in records:
                meta = dict(version=version, comparison=kind, epoch=row["epoch"], optimizer_steps=row["optimizer_steps"])
                overall.append(dict(**meta, train_loss=row["train_loss"], train_seconds=row["train_seconds"],
                                    peak_allocated_mib=row["peak_allocated_mib"], **score_columns(row["scores"])))
                scopes = dict(ALL_VAL=row["scores"], TOPOLOGY_DEV=row["scores"]["topology_dev"], **row["scores"]["by_scene"])
                for scope, score in scopes.items():
                    per_scene.append(dict(**meta, scope=scope, **score_columns(score)))
                    error = score["errors"]
                    errors.append(dict(**meta, scope=scope, **error,
                                       background_false_positive_total=error["background_to_tower"]+error["background_to_line"]))
    write_csv(out / "label_version_comparison.csv", overall)
    write_csv(out / "per_scene_comparison.csv", per_scene)
    write_csv(out / "background_error_comparison.csv", errors)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for version, records in runs.items():
        epochs = [r["epoch"] for r in records]
        for ax, label, values in (
            (axes[0, 0], "Train loss", [r["train_loss"] for r in records]),
            (axes[0, 1], "ALL_VAL foreground mIoU (%)", [100*r["scores"]["foreground_miou"] for r in records]),
            (axes[1, 0], "TOPOLOGY_DEV foreground mIoU (%)", [100*r["scores"]["topology_dev"]["foreground_miou"] for r in records]),
            (axes[1, 1], "Background false positives", [sum(r["scores"]["errors"][k] for k in ("background_to_tower","background_to_line")) for r in records])):
            ax.plot(epochs, values, marker="o", label=version)
            ax.set(xlabel="Epoch", ylabel=label, xticks=epochs)
            ax.grid(alpha=.2)
    axes[0, 0].legend()
    (out / "figures").mkdir()
    fig.savefig(out / "figures/label_version_comparison.png", dpi=160)
    plt.close(fig)

    text = ["# V7.0 · 新旧伪标签 RandLA-Net 对照", "",
            "三组共享同一初始化、252 个固定训练块、每轮顺序与 E2 等权监督。固定随机种子 42，"
            "每组 5 轮、1260 次优化器更新。以下指标来自三个冻结验证场景。", "",
            f'20 步重复性探针状态为 {probe["status"]}。具体设置见 [诊断记录](reproducibility_check.json)。', "",
            "| 组 | Tower 新增点次/去重 | Line 新增点次/去重 | 最佳轮 | ALL_VAL 前景 mIoU | 第5轮前景 mIoU | Tower IoU | Line IoU | 背景→塔 | 背景→线 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in VERSIONS:
        best = runs[v][best_epochs[v]-1]["scores"]
        sampled = totals[v]
        err = best["errors"]
        text.append(f'| {v} | {sampled["new_tower_point_events"]:,}/{sampled["new_tower_unique_points"]:,} | '
                    f'{sampled["new_line_point_events"]:,}/{sampled["new_line_unique_points"]:,} | {best_epochs[v]} | '
                    f'{best["foreground_miou"]:.4%} | {runs[v][-1]["scores"]["foreground_miou"]:.4%} | '
                    f'{best["classes"]["Tower"]["iou"]:.4%} | {best["classes"]["Line"]["iou"]:.4%} | '
                    f'{err["background_to_tower"]:,} | {err["background_to_line"]:,} |')
    extra = totals["V7-C"]
    text.extend(["", f'4B 比 4A 额外的 Line 实际暴露为 {extra["extra_b_line_point_events"]:,} 点次、'
                 f'{extra["extra_b_line_unique_points"]:,} 个唯一点，分布在 {extra["extra_b_line_blocks"]} 个训练块。', "",
                 "本轮为单随机种子初筛。后续正式消融至少使用三个配对随机种子，并逐次报告结果。未使用测试集。", "",
                 "[逐轮及最佳结果](label_version_comparison.csv) · [各场景与拓扑子范围](per_scene_comparison.csv) · "
                 "[背景及塔线错误](background_error_comparison.csv) · [采样暴露](sampling_exposure_audit.csv)"])
    (out / "summary.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    return best_epochs
