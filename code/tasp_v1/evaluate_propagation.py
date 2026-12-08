"""传播决定落盘后，独立执行开发集评价及等量对照。"""
import resource
from time import perf_counter

import numpy as np

from tower_distance_propagation import BG, IGNORE, LINE, TOWER, apply_tower

GROUPS = ("D", "DH", "DHS")
CLASSES = (BG, TOWER, LINE, IGNORE)
NAMES = ("background", "tower", "line", "ignore")


def memory_mib():
    # Linux 返回进程自启动以来的最大驻留内存，单位为 KiB。
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def ratio(num, den):
    return num / den if den else None


def counts(labels):
    # 均为 NumPy 向量，人工 Ignore 保留独立计数。
    h = np.bincount(labels.astype(np.int64, copy=False), minlength=256)
    return np.array([h[k] for k in CLASSES])


def confusion(truth, pred):
    valid = truth != IGNORE
    # 真实类别只有三类，预测第四列表示监督 Ignore。
    col = np.minimum(pred[valid], 3).astype(np.int32)
    row = truth[valid].astype(np.int32)
    return np.bincount(row * 4 + col, minlength=12).reshape(3, 4)


def scores(cm, label, name):
    tp = int(cm[label, label])
    fp = int(cm[:, label].sum() - tp)
    fn = int(cm[label].sum() - tp)
    return {f"{name}_{k}": v for k, v in dict(tp=tp, fp=fp, fn=fn,
            precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
            f1=ratio(2 * tp, 2 * tp + fp + fn), iou=ratio(tp, tp + fp + fn)).items()}


def reconstruct(cm, new_labels):
    revised = cm.copy()
    revised[:, TOWER] += new_labels[:3]
    revised[:, 3] -= new_labels[:3]
    assert (revised >= 0).all() and np.array_equal(revised.sum(axis=1), cm.sum(axis=1))
    return revised


def added_fields(added, eligible_count, missed_count):
    background, tower, line, ignored = map(int, added)
    return dict(new_total=int(added.sum()), new_tower=tower, new_background=background, new_line=line,
                new_human_ignore=ignored, new_errors=background + line,
                new_valid_precision=ratio(tower, tower + background + line),
                eligible_true_towers=eligible_count, eligible_tower_recall=ratio(tower, eligible_count),
                recovered_fraction_of_all_v5_misses=ratio(tower, missed_count))


def metric_fields(cm, before, raw, added, eligible):
    value = added_fields(added, eligible, int(before[TOWER].sum() - before[TOWER, TOWER]))
    for k, name in enumerate(NAMES[:3]):
        value.update(scores(cm, k, name))
    value.update({f"v5_tower_{k}": v for k, v in
                  zip(("tp", "fp", "fn"), (int(before[1, 1]), int(before[:, 1].sum() - before[1, 1]),
                                            int(before[1].sum() - before[1, 1])))})
    value.update(line_metrics_unchanged=bool(np.array_equal(before[:, LINE], cm[:, LINE]) and
                                            before[LINE].sum() == cm[LINE].sum()),
                 predicted_background=int(raw[0]), predicted_ignore=int(raw[3] - added.sum()),
                 predicted_tower=int(raw[1] + added.sum()), predicted_line=int(raw[2]),
                 change_background=0, change_ignore=-int(added.sum()),
                 pseudo_supervision_coverage=ratio(int(raw[:3].sum() + added.sum()), int(raw.sum())),
                 evaluated_supervision_coverage=ratio(int(cm[:, :3].sum()), int(cm.sum())))
    return value


def coverage(scene, pred, truth, coarse, idx, raw_code):
    missed = (truth == TOWER) & (pred != TOWER)
    raw = coarse == raw_code
    eligible = truth[idx] == TOWER
    selected = int(eligible.sum())
    count = dict(scene=scene, total_points=len(pred), all_v5_missed_tower=int(missed.sum()),
                 missed_outside_raw_200700=int((missed & ~raw).sum()),
                 missed_raw_200700_without_seed=int((missed & raw & (pred == IGNORE)).sum()) - selected,
                 eligible_candidates=len(idx), eligible_true_tower=selected,
                 eligible_precision=ratio(selected, int((truth[idx] != IGNORE).sum())),
                 eligible_fraction_of_all_v5_misses=ratio(selected, int(missed.sum())))
    for v, name in zip((BG, LINE, IGNORE), ("background", "line", "ignore")):
        count[f"missed_v5_{name}"] = int((missed & (pred == v)).sum())
        count[f"missed_raw_200700_v5_{name}"] = int((missed & raw & (pred == v)).sum())
    assert count["all_v5_missed_tower"] == (count["missed_outside_raw_200700"] + selected +
            sum(count[f"missed_raw_200700_v5_{name}"] for name in ("background", "line")) +
            count["missed_raw_200700_without_seed"])
    return count


def evaluate_scene(scene, pred, truth, coarse, package, cfg):
    baseline = confusion(truth, pred)
    raw_counts = counts(pred)
    idx = package["orig_idx"]
    eligible = truth[idx]
    audit = coverage(scene, pred, truth, coarse, idx, cfg["candidate_raw_semantic"])
    rows, bins, errors = [], [], []
    for g, multiplier in [("V5", 0.0)] + [(g, m) for g in GROUPS for m in cfg["distance_multipliers"]]:
        started = perf_counter()
        selected = np.zeros(len(idx), dtype=bool) if g == "V5" else package[g.lower()] <= multiplier
        new = counts(eligible[selected])
        current = reconstruct(baseline, new)
        # 比较每组真实预测和增量混淆矩阵，并逐点确认背景、杆塔和导线受保护。
        trial = apply_tower(pred, idx[selected])
        protected = pred != IGNORE
        assert np.array_equal(pred[protected], trial[protected]) and np.array_equal(confusion(truth, trial), current)
        row = dict(scene=scene, group=g, multiplier=multiplier,
                   distance_threshold_m=multiplier * float(package["radius_m"]),
                   **metric_fields(current, baseline, raw_counts, new, audit["eligible_true_tower"]))
        assert row["line_metrics_unchanged"]
        for val, name in ((-1, "below"), (0, "within"), (1, "above")):
            for evidence, status in (
                ("applied", package["section_applied"]),
                ("missing_section", ~package["section_known"]),
                ("present_but_unsuitable", package["section_known"] & ~package["section_applied"]),
            ):
                zone = (package["vertical"] == val) & status
                added = counts(eligible[selected & zone])
                bins.append(dict(scene=scene, group=g, multiplier=multiplier, location=name, section_evidence=evidence,
                                 axis_valid_candidates=int(np.sum(zone & package["axis_valid"])), candidate_count=int(zone.sum()),
                                 **added_fields(added, int((eligible[zone] == TOWER).sum()), audit["all_v5_missed_tower"])))
        for cid in package["all_components"]:
            mask = package["tower_component"] == cid
            # 0923 应报告所有原始分量，即使某分量未造成任何新增。
            if not np.any(mask) and scene != "0923":
                continue
            added = counts(eligible[selected & mask])
            errors.append(dict(scene=scene, group=g, multiplier=multiplier, tower_component=int(cid),
                               candidates=int(mask.sum()),
                               **added_fields(added, int((eligible[mask] == TOWER).sum()), audit["all_v5_missed_tower"])))
        row.update(scoring_seconds=perf_counter() - started, process_peak_rss_mib=memory_mib())
        rows.append(row)
    return dict(scene=scene, audit=audit, baseline=baseline, raw=raw_counts, rows=rows, bins=bins,
                errors=errors, truth=eligible, orig_idx=idx, **{g.lower(): package[g.lower()] for g in GROUPS})


def pooled_summary(items):
    before = sum(x["baseline"] for x in items)
    raw = sum(x["raw"] for x in items)
    eligible = sum(x["audit"]["eligible_true_tower"] for x in items)
    out = []
    for rows in zip(*(x["rows"] for x in items)):
        added = np.array([sum(r[f"new_{n}"] for r in rows) for n in ("background", "tower", "line", "human_ignore")])
        out.append(dict(scene="ALL_DEV", group=rows[0]["group"], multiplier=rows[0]["multiplier"],
                        distance_threshold_m=None, **metric_fields(reconstruct(before, added), before, raw, added, eligible),
                        scoring_seconds=sum(r["scoring_seconds"] for r in rows),
                        process_peak_rss_mib=max(r["process_peak_rss_mib"] for r in rows)))
    return out


def pooled_vertical(items):
    missed = sum(x["audit"]["all_v5_missed_tower"] for x in items)
    records = []
    for rows in zip(*(x["bins"] for x in items)):
        key = {k: rows[0][k] for k in ("group", "multiplier", "location", "section_evidence")}
        added = np.array([sum(r[f"new_{c}"] for r in rows) for c in ("background", "tower", "line", "human_ignore")])
        records.append(dict(scene="ALL_DEV", **key, candidate_count=sum(r["candidate_count"] for r in rows),
                            axis_valid_candidates=sum(r["axis_valid_candidates"] for r in rows),
                            **added_fields(added, sum(r["eligible_true_towers"] for r in rows), missed)))
    return records


def ranked(items, group, max_multiplier):
    values = np.concatenate([x[group.lower()] for x in items])
    truth = np.concatenate([x["truth"] for x in items])
    indices = np.flatnonzero(values <= max_multiplier)
    # items 按验证场景顺序、各场景按 orig_idx 排列。同分保持此顺序。
    order = indices[np.argsort(values[indices], kind="stable")]
    labs = truth[order]
    running = np.cumsum(np.column_stack([labs == k for k in CLASSES]), axis=0, dtype=np.int64)
    return np.vstack((np.zeros((1, 4), dtype=np.int64), running))


def matched_comparisons(items, scope, cfg):
    baseline = sum(item["baseline"] for item in items)
    raw = sum(item["raw"] for item in items)
    eligible = sum(item["audit"]["eligible_true_tower"] for item in items)
    ranked_counts = {g: ranked(items, g, cfg["distance_multipliers"][-1]) for g in GROUPS}
    count_cap = min(len(r) - 1 for r in ranked_counts.values())
    tp_cap = min(int(r[-1, TOWER]) for r in ranked_counts.values())
    recall_rows, count_rows = [], []
    for fraction in cfg["match_fractions"]:
        target_count, target_tp = int(np.ceil(count_cap * fraction)), int(np.ceil(tp_cap * fraction))
        for g, curve in ranked_counts.items():
            settings = [(target_count, "added_count", target_count, count_rows)]
            # 只在事后找第一次达到共同新增 TP 的排名截点。该结果不用于传播。
            if target_tp > 0:
                settings.append((int(np.searchsorted(curve[:, TOWER], target_tp)), "new_tp", target_tp, recall_rows))
            for n, criterion, target, rows in settings:
                added = curve[n]
                result = metric_fields(reconstruct(baseline, added), baseline, raw, added, eligible)
                rows.append(dict(scene=scope, group=g, match=criterion, fraction=fraction, target=target,
                                 comparison_defined=bool(target), **result))
    return recall_rows, count_rows


def plot_curves(out, items, cfg):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    out.mkdir(exist_ok=False)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained", sharex=True, sharey=True)
    scopes = [(x["scene"], [x]) for x in items] + [("All development", items)]
    for ax, (name, subset) in zip(axes.flat, scopes):
        total = sum(x["audit"]["eligible_true_tower"] for x in subset)
        if total:
            for g, color in zip(GROUPS, ("#586b8a", "#cf6228", "#158379")):
                curve = ranked(subset, g, cfg["distance_multipliers"][-1])
                valid = curve[:, :3].sum(axis=1)
                mask = valid > 0
                if mask.any():
                    ax.plot(curve[mask, TOWER] / total, curve[mask, TOWER] / valid[mask], color=color, label=g)
            if ax.lines:
                ax.legend(frameon=False)
        else:
            ax.text(.5, .5, "No eligible annotated tower points", ha="center")
        ax.set(title=name, xlabel="Recall of eligible missed Tower", ylabel="Precision of valid additions",
               xlim=(0, 1), ylim=(0, 1.02))
        ax.grid(alpha=.2)
    fig.savefig(out / "added_label_precision_recall.png", dpi=150)
    plt.close(fig)
