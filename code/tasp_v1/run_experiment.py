"""按预设参数逐场景运行 TASP-1，先冻结预测，再读取精标评价。"""
import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tasp_v0"))
from inspect_data import ROOT, SCENES, SOURCE, equal_rows, load_points, read_csv, read_json, read_truth, sha, v5, write_csv, write_json

from evaluate_propagation import GROUPS, evaluate_scene, matched_comparisons, memory_mib, plot_curves, pooled_summary, pooled_vertical, ratio
from tower_distance_propagation import BG, IGNORE, LINE, TOWER, apply_tower, candidates, distance_score
from tower_structure_propagation import structure_scores

EXP = ROOT / "experiments/tasp_v1/tower_propagation"
DATA = ROOT / "data/processed/tasp_v1"
V5_COUNTS = {"Tower": [17775, 4362, 6512], "Line": [48058, 847, 10578]}


def source_hashes():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(HERE.glob("*.py"))}


def reference(cfg):
    # 对精标文件只保存归档哈希；冻结全部传播决定前不打开其内容。
    rid = cfg["tasp0_run"]
    folder = ROOT / "data/processed/tasp_v0" / rid
    run = ROOT / "experiments/tasp_v0/diagnosis" / rid
    record = read_json(run / "config.json")
    gate = read_json(run / "baseline_reproduction.json")
    assert cfg["dataset_version"] == record["dataset_version"] and tuple(cfg["scenes"]) == SCENES
    assert record["scenes"] == cfg["scenes"] and record["test_data_used"] is False
    assert gate["status"] == read_json(run / "result.json")["status"] == "PASS" and gate["exact"]
    baseline = {r["class"]: [r["tp"], r["fp"], r["fn"]] for r in gate["metrics"] if r["scope"] == "full_scene"}
    assert all(baseline[k] == v for k, v in V5_COUNTS.items())
    frozen = record["inputs_sha256"]
    paths = [ROOT / p for p in frozen if not p.startswith("data/processed/fine_labeled_v1/")]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    assert all(hashes[p] == frozen[p] for p in hashes)
    for name, digest in record["scripts_sha256"].items():
        p = HERE.parent / "tasp_v0" / name
        assert sha(p) == digest
        hashes[str(p.relative_to(ROOT))] = digest
    split = read_json(v5.SPLITS / "split_manifest.json")
    assert tuple(split["splits"]["val"]) == SCENES
    assert not set(SCENES) & (set(split["splits"]["train"]) | set(split["splits"]["test"]))
    refs = [run / name for name in ("baseline_reproduction.json", "config.json", "result.json")]
    for sid in SCENES:
        refs.extend(folder / f"{sid}_{name}" for name in ("relations.npz", "seed_components.npz", "geometry.json"))
    hashes.update({str(p.relative_to(ROOT)): sha(p) for p in refs})
    return folder, record, baseline, hashes


def propose(xyz, coarse, pred, relation, components, radius, cfg):
    index = candidates(coarse, pred, relation, cfg["candidate_raw_semantic"])
    idx = relation["orig_idx"][index]
    values = {k: relation[k][index] for k in ("tower_component", "tt_nearest_3d_m", "tt_height_continuity_gap_m",
                                               "tt_nearest_xy_m", "tt_section_gap_m")}
    d = distance_score(values["tt_nearest_3d_m"], radius)
    other = structure_scores(xyz[idx, 2], values["tower_component"], components, d,
                             values["tt_height_continuity_gap_m"], values["tt_nearest_xy_m"],
                             values["tt_section_gap_m"], radius, cfg)
    assert np.all(d <= other["dh"]) and np.all(other["dh"] <= other["dhs"])
    return dict(orig_idx=idx, all_components=np.arange(len(components)), radius_m=np.array(radius), d=d, **values, **other)


def simulation(cfg):
    from build_seed_components import build
    from extract_relation_features import extract
    geometry = read_json(HERE.parent / "tasp_v0/config.json")

    def fixture(seed, novel, coarse_new=None, pred_new=None):
        xyz = np.r_[seed, np.asarray(novel, dtype=float)]
        source = np.r_[np.full(len(seed), SOURCE["Tower_seed"]), np.full(len(novel), 255)]
        coarse = np.r_[np.full(len(seed), 200700), coarse_new if coarse_new is not None else np.full(len(novel), 200700)]
        pred = np.r_[np.full(len(seed), TOWER), pred_new if pred_new is not None else np.full(len(novel), IGNORE)]
        source[pred == LINE] = SOURCE["Line_seed"]
        tower, line, _ = build("synthetic", xyz, source, geometry)
        region = np.flatnonzero(np.isin(coarse, geometry["candidate_codes"]))
        relations, _ = extract("synthetic", xyz, region, tower, line, geometry)
        radius = tower["summary"]["radius_m"]
        p = propose(xyz, coarse, pred, relations, tower["stats"], radius, cfg)
        send = p["orig_idx"][p["dhs"] <= 2]
        assert np.all(send >= len(seed))
        trial = apply_tower(pred, send)
        assert np.array_equal(trial[pred != IGNORE], pred[pred != IGNORE])
        return p, trial[len(seed):]

    z = np.arange(11) * .2 + 1
    rod = np.c_[np.zeros((len(z), 2)), z]
    p, post = fixture(rod, [[.04, 0, 1.4], [.72, 0, 2.05], [0, 0, .9]])
    assert np.all(p["d"] <= 2) and post.tolist() == [TOWER, IGNORE, TOWER]
    assert p["vertical"][-1] == -1 and not p["section_known"][-1] and p["dh"][-1] == p["dhs"][-1]
    # 同一分量的下部比上部更宽，截面随层变化而非固定圆柱。
    heights = np.arange(16) * .2 + 1
    widths = .70 - (heights - 1) * .19
    tower_seed = np.array([[sign * w, 0, level] for level, w in zip(heights, widths) for sign in (-1, 0, 1)])
    p, post = fixture(tower_seed, [[.68, 0, 1.1], [.75, 0, 3.9]])
    assert p["section_applied"].all() and np.all(p["dh"] <= 2) and post.tolist() == [TOWER, IGNORE]
    # 合法但错误的种子没有真值可供筛除，邻近背景可被全部方法接收。
    _, post = fixture(rod + [100, 0, 0], [[100, .10, 1.55]])
    assert post.tolist() == [TOWER]
    # 临近导线的 Tower 建议不能覆盖旧导线、背景、旧塔，也不能修改其他编码。
    line = [[.13 + i * .2, 0, 1.55] for i in range(6)]
    p, post = fixture(rod, [[.1, 0, 1.5], [.11, 0, 1.1], [.1, 0, 2.1],
                            [.08, 0, 2.05], [.08, 0, 2.15], *line],
                      [200700, 200700, 200700, 200900, -1] + [200700] * len(line),
                      [IGNORE, BG, TOWER, IGNORE, IGNORE] + [LINE] * len(line))
    assert post.tolist() == [TOWER, BG, TOWER, IGNORE, IGNORE] + [LINE] * len(line)
    assert p["orig_idx"].tolist() == [len(rod)]
    print("模拟验收通过：杆体、下宽塔、错误种子、导线保护与截面缺失", flush=True)


def predict_scene(sid, folder, data, cfg):
    began = perf_counter()
    xyz, coarse, candidates_v5, pred, source = load_points(sid)
    geometry = read_json(folder / f"{sid}_geometry.json")
    assert geometry["outputs_use_raw_indices"] and not geometry["fine_labels_used"]
    tower, line = (row for row in geometry["seed_stats"] if row["kind"] in ("tower", "line"))
    components = [r for r in geometry["components"] if r["kind"] == "tower"]
    with np.load(folder / f"{sid}_relations.npz", allow_pickle=False) as f:
        relation = {k: f[k] for k in ("orig_idx", "scope", "tower_component", "tt_nearest_3d_m",
                                       "tt_height_continuity_gap_m", "tt_nearest_xy_m", "tt_section_gap_m")}
    with np.load(folder / f"{sid}_seed_components.npz", allow_pickle=False) as f:
        seed, provenance, cid = (f[k] for k in ("orig_idx", "provenance", "component"))
    assert len(np.unique(seed)) == len(seed) and np.array_equal(source[seed], provenance)
    assert np.array_equal(np.flatnonzero(np.isin(source, [SOURCE[k] for k in ("Tower_seed", "Line_seed", "Tower_expansion")])),
                          np.sort(seed))
    assert np.array_equal(relation["orig_idx"][relation["scope"] == 0], candidates_v5)
    assert tower["points"] == int((provenance == SOURCE["Tower_seed"]).sum())
    assert line["points"] == int((provenance == SOURCE["Line_seed"]).sum())
    membership = np.bincount(cid[provenance == SOURCE["Tower_seed"]], minlength=len(components))
    assert membership.tolist() == [r["points"] for r in components]
    package = propose(xyz, coarse, pred, relation, components, tower["radius_m"], cfg)
    idx = package["orig_idx"]
    points = np.zeros(len(xyz), dtype=bool)
    ids = relation["orig_idx"]
    points[ids[relation["tt_nearest_3d_m"] <= cfg["visualization_radius_m"]]] = True
    points[seed[provenance != SOURCE["Line_seed"]]] = True
    points[idx] = True
    visualize = np.flatnonzero(points)
    # 保存基线全场数组，以及各固定档的稀疏修改掩码。全场预测由两者唯一确定。
    settings = np.asarray(cfg["distance_multipliers"])
    suggestions = np.stack([package[g.lower()][None, :] <= settings[:, None] for g in GROUPS])
    assert np.all((~suggestions[2]) | suggestions[1]) and np.all((~suggestions[1]) | suggestions[0])
    output = data / f"{sid}_predictions.npz"
    with output.open("xb") as f:
        np.savez_compressed(f, **package, v5_prediction=pred, v5_provenance=source, visualize_orig_idx=visualize,
                            groups=np.array(GROUPS), multipliers=settings, added_masks=suggestions)
    fixed_m = {str(m): m * tower["radius_m"] for m in cfg["distance_multipliers"]}
    report = dict(scene=sid, prediction_file=str(output), sha256=sha(output), raw_points=len(xyz),
                  eligible=len(idx), tower_seed=tower["points"], tower_components=len(components),
                  section_applied=int(package["section_applied"].sum()), radius_m=tower["radius_m"],
                  distance_thresholds_m=fixed_m, height_thresholds_m={k: v * cfg["height_gap_fraction_of_distance"]
                                                                     for k,v in fixed_m.items()},
                  horizontal_threshold_m=tower["radius_m"] * cfg["horizontal_multiplier_of_component_radius"],
                  counts={g: suggestions[i].sum(axis=1).tolist() for i,g in enumerate(GROUPS)},
                  seconds=perf_counter()-began, process_peak_rss_mib=memory_mib())
    print(f"{sid} 固定传播决定已落盘，候选 {len(idx):,}。{report['counts']}", flush=True)
    return report


def ply(path, xyz, truth, labels, provenance, view, added):
    # 人工标签只影响输出副本的颜色。原点偏移也单独保存。
    origin = xyz[view[0]].astype(float) if len(view) else np.zeros(3)
    base, gt, src = labels[view], truth[view], provenance[view]
    changed = np.isin(view, added, assume_unique=True)
    vertices = np.empty(len(view), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3), ("orig_idx", "<u4"),
                                       ("v5", "u1"), ("after", "u1"), ("truth", "u1"), ("provenance", "u1")])
    vertices["xyz"] = xyz[view].astype(float) - origin
    vertices["orig_idx"], vertices["v5"], vertices["truth"], vertices["provenance"] = view, base, gt, src
    vertices["after"] = np.where(changed, TOWER, base)
    colors = vertices["rgb"]
    colors[:] = (148, 148, 148)
    colors[base == LINE] = (156, 77, 213)
    colors[(gt == TOWER) & (base != TOWER) & ~changed] = (248, 215, 37)
    colors[src == SOURCE["Tower_seed"]] = (40, 100, 245)
    colors[src == SOURCE["Tower_expansion"]] = (36, 205, 214)
    colors[changed & (gt == TOWER)] = (44, 202, 85)
    colors[changed & np.isin(gt, (BG, LINE))] = (236, 55, 50)
    colors[gt == IGNORE] = (68, 68, 68)
    fields = [("float", k) for k in ("x","y","z")] + [("uchar", k) for k in ("red","green","blue")]
    fields += [("uint","orig_idx")] + [("uchar", k) for k in ("v5_label","after_label","fine_label","v5_provenance")]
    header = ["ply", "format binary_little_endian 1.0", "comment original_xyz = stored_xyz + offset",
              "comment offset " + " ".join(map(str, origin)), f"element vertex {len(view)}",
              *(f"property {typ} {key}" for typ,key in fields), "end_header"]
    with path.open("xb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(f)
    return dict(file=path.name, origin_xyz=origin.tolist(), vertices=len(view))


def evaluate_all(out, data, cfg, reference_cfg, prediction_log):
    # 各场景预测已生成，核对全部文件摘要后才读取第一份精标。
    for row in prediction_log:
        assert sha(Path(row["prediction_file"])) == row["sha256"]
    truth_check, items, plots = [], [], []
    v5_ref = ROOT / reference_cfg["reference"]
    archived = [r for r in read_csv(v5_ref / "validation_metrics.csv") if r["scope"] == "full_scene"]
    for sid in SCENES:
        xyz, coarse, _, base, source = load_points(sid)
        label_file = v5.FINE / f"{sid}.h5"
        assert sha(label_file) == reference_cfg["inputs_sha256"][str(label_file.relative_to(ROOT))]
        truth = read_truth(sid, xyz, coarse)
        truth_check.extend(v5.evaluate(sid, "full_scene", truth, base))
        with np.load(data / f"{sid}_predictions.npz", allow_pickle=False) as f:
            assert np.array_equal(f["v5_prediction"], base) and np.array_equal(f["v5_provenance"], source)
            view, idx = f["visualize_orig_idx"], f["orig_idx"]
            assert np.array_equal(np.sort(np.unique(idx)), idx)
            assert np.all((coarse[idx] == cfg["candidate_raw_semantic"]) & (base[idx] == IGNORE))
            payload = {k: f[k] for k in ("orig_idx", "radius_m", "all_components", "tower_component",
                                          "vertical", "section_applied", "section_known", "axis_valid", "d", "dh", "dhs")}
            items.append(evaluate_scene(sid, base, truth, coarse, payload, cfg))
            for g in GROUPS:
                chosen = idx[f[g.lower()] <= cfg["visualization_multiplier"]]
                path = data / f"{sid}_{g.lower()}.ply"
                plots.append(dict(scene=sid, group=g, **ply(path, xyz, truth, base, source, view, chosen)))
    equal_rows(truth_check, archived)
    cm = sum(x["baseline"] for x in items)
    pooled_baseline = {k: [int(cm[c,c]), int(cm[:,c].sum() - cm[c,c]), int(cm[c].sum()-cm[c,c])]
                       for k,c in (("Tower", TOWER),("Line", LINE))}
    assert pooled_baseline == V5_COUNTS
    # 无真实塔时的未定义 Recall 以 JSON null 保存，保留原 CSV 核对口径。
    baseline_rows = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                      for k,v in row.items()} for row in truth_check]
    write_json(out / "baseline_reproduction.json", dict(status="PASS", reference=str(v5_ref),
               aggregate_tower_line_tp_fp_fn=pooled_baseline, per_scene=baseline_rows,
               precise_labels_sha256={sid: reference_cfg["inputs_sha256"][str((v5.FINE / f"{sid}.h5").relative_to(ROOT))]
                                      for sid in SCENES},
               prediction_source="TASP-0 V5 rules and original cache replay; no validation prediction NPZ in TASP-0",
               per_scene_metrics_exact=True, predictions_frozen_before_precise_labels=True))
    write_json(data / "ply_offsets.json", plots)
    write_csv(out / "scene_execution.csv", prediction_log)
    return items


def write_results(out, cfg, items):
    pooled = pooled_summary(items)
    scene = [r for item in items for r in item["rows"]]
    cov = [item["audit"] for item in items]
    total = {k: sum(r[k] for r in cov) for k in cov[0] if k not in ("scene", "eligible_precision", "eligible_fraction_of_all_v5_misses")}
    total.update(scene="ALL_DEV", eligible_fraction_of_all_v5_misses=ratio(total["eligible_true_tower"], total["all_v5_missed_tower"]))
    valid = sum(int((item["truth"] != IGNORE).sum()) for item in items)
    total["eligible_precision"] = ratio(total["eligible_true_tower"], valid)
    cov.append(total)
    writes = {
        "eligible_candidate_coverage.csv": cov,
        "propagation_metrics.csv": pooled,
        "per_scene_metrics.csv": scene,
        "added_label_statistics.csv": [{k: v for k,v in r.items() if k.startswith(("new_", "eligible_", "recovered_"))
                                        or k in ("scene","group","multiplier")} for r in scene+pooled],
        "seed_component_error.csv": [r for item in items for r in item["errors"]],
        "vertical_direction_statistics.csv": [r for item in items for r in item["bins"]] + pooled_vertical(items),
    }
    match_r, match_n = [], []
    for tag,subset in [(x["scene"], [x]) for x in items] + [("ALL_DEV", items)]:
        a,b = matched_comparisons(subset, tag, cfg)
        match_r.extend(a)
        match_n.extend(b)
    writes.update({"matched_recall_comparison.csv": match_r, "matched_added_count_comparison.csv": match_n})
    for name, rows in writes.items():
        write_csv(out / name, rows)
    plot_curves(out / "figures", items, cfg)
    return total, pooled, match_r, match_n


def summary(out, data, cfg, total, pooled, matched_r, matched_n):
    def pct(x):
        return "—" if x is None else f"{x:.2%}"
    lines = ["# TASP-1 · 杆塔结构关联传播", "",
             "三个冻结验证场景用于开发集探索。传播只改原始 200700 的 V5 Ignore，使用固定 V5 种子执行一轮。精标在全部传播决定落盘后用于评价和显示。", "",
             f"V5 漏杆塔 {total['all_v5_missed_tower']:,} 个，当前可恢复 {total['eligible_true_tower']:,} 个，"
             f"占 {pct(total['eligible_fraction_of_all_v5_misses'])}。V5 把其中 {total['missed_v5_line']:,} 个预测为 Line、"
             f"{total['missed_v5_background']:,} 个预测为 Background，受原标签保护。其余排除原因见候选清单。", "",
             "| 组 | 倍率 | 新增 | 正确塔 | 误报 | 精标 Ignore | 新增 Precision | 最终 Tower P / R / F1 / IoU |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in pooled:
        tower = " / ".join(pct(r[f"tower_{k}"]) for k in ("precision","recall","f1","iou"))
        lines.append(f"| {r['group']} | {r['multiplier']:g} | {r['new_total']:,} | {r['new_tower']:,} | {r['new_errors']:,} | "
                     f"{r['new_human_ignore']:,} | {pct(r['new_valid_precision'])} | {tower} |")
    lines.extend(["", "## 等量与同召回", "",
                  "按各组固定上限内的分数排序，同比例抽取共同允许的新增数量。同召回按共同可达新增 TP 数四等分，"
                  "在各组达到该新增 TP 的首个排名位置计算最终精确率。此匹配仅使用事后评价，不做阈值选择。", ""])
    for rows, title in ((matched_n, "共同新增数量上限"), (matched_r, "共同新增 TP 上限")):
        vals = [r for r in rows if r["scene"]=="ALL_DEV" and r["fraction"] == 1]
        if vals:
            entries = "，".join(f"{r['group']} 新增 {r['new_total']}、误报 {r['new_errors']}、最终 P {pct(r['tower_precision'])}"
                               f"、新增 P {pct(r['new_valid_precision'])}" for r in vals)
            lines.append(f"- {title} {vals[0]['target']:,}。{entries}。")
    lines.extend(["", "## 0923 与保护项", "", "0923 没有精标 Tower，所有非 Ignore 的新增 Tower 都计为误报。"
                  "四个种子分量逐档分解见分量 CSV。所有方法逐点保护原 Tower、Line 和 Background，Line 指标保持一致。", "",
                  "[传播结果](propagation_metrics.csv) · [逐场景](per_scene_metrics.csv) · [候选覆盖](eligible_candidate_coverage.csv)",
                  "[分量误报](seed_component_error.csv) · [相对高度和截面缺失](vertical_direction_statistics.csv)",
                  "[同量](matched_added_count_comparison.csv) · [同召回](matched_recall_comparison.csv) · "
                  "[新增 PR 图](figures/added_label_precision_recall.png)", "",
                  f"局部 PLY 与稀疏传播建议见 {data}。PLY 固定使用 {cfg['visualization_multiplier']:g} 倍尺度。"])
    with (out / "summary.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("self-check","pilot","finish"), required=True)
    p.add_argument("--run-id")
    args = p.parse_args()
    cfg = read_json(HERE / "config.json")
    if args.stage == "self-check":
        simulation(cfg)
        return
    base_dir, base_cfg, baseline, hashes = reference(cfg)
    staged = dict(preset_sha256=sha(HERE/"config.json"), code_sha256=source_hashes(), inputs_sha256=hashes)
    started = perf_counter()
    if args.stage == "pilot":
        assert args.run_id is None
        rid = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        out, data = EXP / rid, DATA / rid
        out.mkdir(parents=True, exist_ok=False)
        data.mkdir(parents=True, exist_ok=False)
        print(f"TASP-1 运行编号 {rid}", flush=True)
        try:
            write_json(out / "config.json", dict(**cfg, **staged, run_id=rid, git_base=subprocess.check_output(
                       ["git", "-C", str(ROOT), "rev-parse","HEAD"], text=True).strip(), python=sys.executable,
                       python_version=platform.python_version(), numpy_version=np.__version__, data_output=str(data),
                       split_use="development_only", propagation_iterations=1, test_data_used=False))
            simulation(cfg)
            report = predict_scene(cfg["pilot_scene"], base_dir, data, cfg)
            write_json(out / "pilot_check.json", dict(status="PASS", simulation_pass=True,
                       archived_v5_metrics_exact=baseline, labels_opened=False, **report))
            print(f"1116 通过预测验收，继续命令 --stage finish --run-id {rid}", flush=True)
        except Exception as exc:
            write_json(out / "result.json", dict(status="FAIL", stage="pilot", error=str(exc)))
            raise
    else:
        assert args.run_id and args.run_id == Path(args.run_id).name
        out, data = EXP / args.run_id, DATA / args.run_id
        old_cfg = read_json(out / "config.json")
        assert all(old_cfg[k] == v for k,v in staged.items()) and not (out/"result.json").exists()
        pilot = read_json(out / "pilot_check.json")
        assert pilot["status"] == "PASS" and not pilot["labels_opened"]
        try:
            records = [dict((k,v) for k,v in pilot.items()
                            if k not in ("status","simulation_pass","archived_v5_metrics_exact","labels_opened"))]
            for sid in SCENES:
                if sid != cfg["pilot_scene"]:
                    records.append(predict_scene(sid, base_dir, data, cfg))
            items = evaluate_all(out, data, cfg, base_cfg, records)
            total, pooled, match_r, match_n = write_results(out, cfg, items)
            summary(out, data, cfg, total, pooled, match_r, match_n)
            write_json(out / "result.json", dict(status="PASS", v5_metrics_exact=True, development_only=True,
                           trained=False, test_data_used=False, training_pseudo_labels_created=False,
                           protection_checks_passed=True, eligible_coverage=total, total_results=pooled,
                           peak_rss_mib=max(memory_mib(), *(r["process_peak_rss_mib"] for r in records)),
                           finish_wall_seconds=perf_counter()-started, pilot_prediction_seconds=pilot["seconds"],
                           path_experiment=str(out), path_data=str(data)))
            print(f"TASP-1 完成 {out}", flush=True)
        except Exception as exc:
            write_json(out / "result.json", dict(status="FAIL", stage="finish", error=str(exc)))
            raise


if __name__ == "__main__":
    main()
