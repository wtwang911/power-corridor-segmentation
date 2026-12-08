"""运行 TASP-0 基线门控、1116 原始几何试跑及冻结验证集诊断。"""
import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
import numpy as np

from build_seed_components import build, export_seeds
from evaluate_relation_features import evaluate_run, rank_row
from extract_relation_features import DIRECTION, extract
from inspect_data import ROOT, SCENES, SOURCE, check_dataset, load_points, read_json, reproduce_baseline, sha, write_csv, write_json

HERE = Path(__file__).resolve().parent
EXP = ROOT / "experiments/tasp_v0/diagnosis"
DATA = ROOT / "data/processed/tasp_v0"


def source_hashes():
    return {p.name:sha(p) for p in sorted(HERE.glob("*.py"))}


def self_check(cfg):
    tower = np.c_[np.zeros((17,2)),np.linspace(0,4,17)]
    line = np.c_[np.arange(1,14)/4,np.zeros(13),np.full(13,4.)]
    xyz = np.concatenate((tower,line,[[1.5,.25,4],[2,2,1],[50,50,50]]))
    src = np.r_[np.repeat(SOURCE["Tower_seed"],17),np.repeat(SOURCE["Line_seed"],13),[255,255,255]]
    tr, ln, _ = build("synthetic",xyz,src,cfg)
    assert len(tr["components"])==len(ln["components"])==1
    assert tr["components"][0]["fitted_axis"] is not None and ln["components"][0]["endpoints"] is not None
    a = np.r_[np.arange(30),32]
    f, pairs = extract("synthetic",xyz,a,tr,ln,cfg)
    assert np.array_equal(f["orig_idx"][f["scope"]==0],a)
    row = np.flatnonzero(f["orig_idx"]==30)[0]
    far = np.flatnonzero(f["orig_idx"]==32)[0]
    assert np.isclose(f["ll_orthogonal_m"][row],.25)
    assert np.isnan(f["tt_nearest_3d_m"][far]) and np.isnan(f["ll_nearest_3d_m"][far])
    assert any(p["directional_support"] for p in pairs)
    for pair in pairs:
        line_idx, tower_idx = pair["line_endpoint_orig_idx"], pair["nearest_tower_orig_idx"]
        assert src[line_idx] == SOURCE["Line_seed"] and src[tower_idx] == SOURCE["Tower_seed"]
        assert np.isclose(np.linalg.norm(xyz[line_idx]-xyz[tower_idx]), pair["dist_3d_m"])
    assert np.nanmin(f["tt_nearest_3d_m"][:17])>0 and np.nanmin(f["ll_nearest_3d_m"][17:30])>0
    tr,ln,_ = build("empty",xyz,np.full(len(xyz),255),cfg)
    f,pairs = extract("empty",xyz,a,tr,ln,cfg)
    assert np.array_equal(f["orig_idx"],a) and not pairs
    assert all(np.isnan(f[k]).all() for k in DIRECTION)
    assert rank_row("test","A","distance",2,2,np.array([.1,.2]),np.array([1.,2.]),
                    "lower","test")["roc_auc"]==1
    assert rank_row("test","A","distance",0,2,np.array([]),np.ones(2),
                    "lower","test")["average_precision"] is None
    print("模拟验收通过：分量、轴距、线距、TL 方向、原始索引、无种子与未定义指标",flush=True)


def pilot_plot(path, tower, line):
    from matplotlib import pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,5),layout="constrained")
    for ax,group in zip(axes,(tower,line)):
        x = group["xyz"]
        if len(x):
            shifted = x-x.min(axis=0)
            ax.scatter(shifted[:,0],shifted[:,1],c=group["labels"]%19,cmap="tab20",s=1,rasterized=True)
        ax.set(title=f'1116 · {group["kind"].title()} seeds',xlabel="Local X (m)",ylabel="Local Y (m)",aspect="equal")
    fig.savefig(path,dpi=130)
    plt.close(fig)


def diagnose_scene(sid, folder, cfg, plot=None):
    xyz, coarse, a_idx, _, source = load_points(sid)
    tr, ln, expansion = build(sid,xyz,source,cfg)
    data, relations = extract(sid,xyz,a_idx,tr,ln,cfg)
    assert np.array_equal(data["orig_idx"][data["scope"]==0],a_idx)
    assert not np.isin(coarse[data["orig_idx"][data["scope"]==1]],cfg["candidate_codes"]).any()
    assert all(k in data and len(data[k])==len(data["orig_idx"]) for k in DIRECTION)
    # 特征生成阶段不创建精标数组，落盘只包含原始索引和关联量。
    with (folder / f"{sid}_relations.npz").open("xb") as f:
        np.savez_compressed(f,**data)
    offset = export_seeds(folder,sid,xyz,tr,ln,expansion)
    if plot:
        pilot_plot(plot,tr,ln)
    expansion_points = xyz[expansion]
    exp_row = dict(scene=sid,kind="expansion",source="Tower_expansion",points=len(expansion),
                   min_xyz=expansion_points.min(0).tolist() if len(expansion) else None,
                   max_xyz=expansion_points.max(0).tolist() if len(expansion) else None)
    pkg = dict(scene=sid,seed_stats=[tr["summary"],ln["summary"],exp_row],
               components=tr["stats"]+ln["stats"],expansion=len(expansion),relations=relations,
               counts=dict(A=int((data["scope"]==0).sum()),B=int((data["scope"]==1).sum()),raw=len(xyz)),
               finite={name:int(np.isfinite(data[name]).sum()) for name in DIRECTION},ply_offset=offset,
               outputs_use_raw_indices=True,fine_labels_used=False)
    write_json(folder / f"{sid}_geometry.json",pkg)
    print(f"{sid} 几何完成：Tower {len(tr['orig_idx']):,} 点/{len(tr['components']):,} 分量，"
          f"Line {len(ln['orig_idx']):,} 点/{len(ln['components']):,} 分量，"
          f"A={pkg['counts']['A']:,} / B={pkg['counts']['B']:,}，TL 端点对 {len(relations):,}",flush=True)
    return pkg


def summary(out, folder, coverage, ranks, scenes, pairs):
    lines = [
        "# TASP-0 · 拓扑关联特征诊断", "",
        "V5 三个验证场景及所有评价范围精确复现。种子、分量、候选范围和特征均在不使用精标的路径中生成，评价在全部关联产物落盘后完成。",
        "A 是原始 200700、200601、200900；B 是其他编码中进入种子邻域的点。两组互斥。种子分量仅为几何片段。",
        "",
        "| 场景 | Tower seed / 分量 | Line seed / 分量 | Tower expansion | 背景候选 | TL 端点对 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in scenes:
        lines.append(f"| {r['scene']} | {r['tower_seed']:,} / {r['tower_components']:,} | "
                     f"{r['line_seed']:,} / {r['line_components']:,} | {r['expansion']:,} | "
                     f"{r['candidate_background']:,} | {r['tl_pairs']:,} |")
    lines.extend(["","## V5 漏识别覆盖（A+B）","",
                  "| 场景 | 目标 | V5 漏识别 | 搜索未覆盖 | 无同类种子证据 | 有几何拟合 | 有 TL 观测 |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for r in coverage:
        if r["scope"]=="A+B":
            lines.append(f"| {r['scene']} | {r['target']} | {r['full_scene_missed']:,} | {r['missed_not_covered']:,} | "
                         f"{r['full_missed_without_seed_evidence']:,} | {r['missed_with_fitted_structure']:,} | "
                         f"{r['missed_with_tl_evidence']:,} |")
    lines.extend(["","## 合并样本诊断","",
                  "正类为 V5 漏识别的目标，负类为精标 Background。指标仅使用该特征有效的点，AP 的基准为有效样本正类占比。",
                  "无有效正类或负类时，ROC-AUC 和 AP 留空。合并结果按点计，逐场景结果见 CSV。","",
                  "| 特征 | 正类有效 / 总数 | 负类有效 / 总数 | ROC-AUC | AP | 正类占比（有效） |",
                  "|---|---:|---:|---:|---:|---:|"])
    def fmt(v):
        return "—" if v is None else f"{v:.4f}"
    for r in ranks:
        if r["scene"]!="ALL_VAL" or r["scope"]!="A+B" or r["comparison"]!="missed_target_vs_background":
            continue
        lines.append(f"| {r['feature']} | {r['valid_positive']:,} / {r['positives']:,} | {r['valid_negative']:,} / {r['negatives']:,} | "
                     f"{fmt(r['roc_auc'])} | {fmt(r['average_precision'])} | {fmt(r['valid_prevalence'])} |")
    paired = [r for r in ranks if r["scope"]=="A+B" and r["comparison"]=="ll_paired_common_valid"]
    lines.extend(["","## LL 方向与距离的配对比较","",
                  "每个场景仅比较方向和距离同时有效的同一批正负样本。","",
                  "| 场景 | 特征 | 有效正类 | 有效负类 | ROC-AUC | AP |",
                  "|---|---|---:|---:|---:|---:|"])
    for r in paired:
        lines.append(f"| {r['scene']} | {r['feature']} | {r['valid_positive']:,} | {r['valid_negative']:,} | "
                     f"{fmt(r['roc_auc'])} | {fmt(r['average_precision'])} |")
    n_proxy = sum(r["both_component_majorities_correct"] is True for r in pairs)
    lines.extend(["","## TL 候选关系","",
                  "TL 双端分量多数点分别属于 Tower 和 Line 的结果只用作共正确性代理，实际支撑关系缺少人工标注。",
                  f"TL 共有 {len(pairs):,} 个端点候选对，其中 {n_proxy:,} 对满足双端分量多数点类别正确。无观测的分量保留为未知。",
                  "未生成训练伪标签、未拟合传播阈值。","",
                  "[逐特征评价](feature_discriminability.csv) · [逐场景分量](seed_component_statistics.csv) · [TL 候选对](tl_relation_statistics.csv)",
                  "[分布图](figures/feature_distributions.png) · [PR 曲线](figures/precision_recall.png) · [覆盖率图](figures/candidate_coverage.png)",
                  f"逐点特征、种子索引及 PLY 见 {folder}，各 PLY 平移量写入头部及场景几何 JSON。"])
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("pilot","finish","self-check"), default="pilot")
    p.add_argument("--run-id")
    args = p.parse_args()
    fixed = read_json(HERE/"config.json")
    if args.stage == "self-check":
        self_check(fixed)
        return
    if args.stage == "pilot":
        assert args.run_id is None
        run_id = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        out, folder = EXP/run_id, DATA/run_id
        out.mkdir(parents=True,exist_ok=False)
        folder.mkdir(parents=True,exist_ok=False)
        print(f"运行编号：{run_id}",flush=True)
        try:
            self_check(fixed)
            config = dict(**fixed,run_id=run_id,git_base=subprocess.check_output(
                ["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                scripts_sha256=source_hashes(),preset_sha256=sha(HERE/"config.json"),
                inputs_sha256=check_dataset(fixed),data_output=str(folder),test_data_used=False)
            write_json(out/"config.json",config)
            reproduce_baseline(fixed,out/"baseline_reproduction.json")
            pilot = diagnose_scene(fixed["pilot_scene"],folder,fixed,out/"pilot_1116_seed_plan.png")
            print("1116 分量诊断：" + str(pilot["seed_stats"][:2]),flush=True)
            write_json(out/"pilot_check.json",dict(status="READY_FOR_GEOMETRIC_REVIEW",
                                                  counts=pilot["counts"],seed_stats=pilot["seed_stats"],finite=pilot["finite"]))
        except Exception as exc:
            write_json(out/"result.json",dict(status="FAIL",stage="pilot",message=str(exc)))
            raise
    else:
        assert args.run_id and args.run_id==Path(args.run_id).name
        out,folder = EXP/args.run_id,DATA/args.run_id
        assert not (out/"result.json").exists()
        pilot = read_json(out/"pilot_check.json")
        cfg = read_json(out/"config.json")
        assert pilot["status"]=="READY_FOR_GEOMETRIC_REVIEW"
        assert read_json(out/"baseline_reproduction.json")["status"]=="PASS"
        assert cfg["scripts_sha256"]==source_hashes() and cfg["preset_sha256"]==sha(HERE/"config.json")
        assert cfg["inputs_sha256"]==check_dataset(fixed)
        try:
            for sid in SCENES:
                if sid!=fixed["pilot_scene"]:
                    diagnose_scene(sid,folder,fixed)
            packages = {sid:read_json(folder/f"{sid}_geometry.json") for sid in SCENES}
            assert all(not pkg["fine_labels_used"] for pkg in packages.values())
            write_csv(out/"seed_statistics.csv",[r for pkg in packages.values() for r in pkg["seed_stats"]])
            write_csv(out/"seed_component_statistics.csv",[r for pkg in packages.values() for r in pkg["components"]])
            coverage,ranks,scenes,pairs = evaluate_run(out,folder,packages)
            summary(out,folder,coverage,ranks,scenes,pairs)
            write_json(out/"result.json",dict(status="PASS",scenes=SCENES,v5_baseline_exact=True,
                      relation_diagnostics_only=True,propagation_performed=False,training_performed=False,test_data_used=False,
                      scene_summary=scenes,large_data_directory=str(folder),experiment_directory=str(out)))
            print(f"TASP-0 完成：{out}\n逐点数据：{folder}",flush=True)
        except Exception as exc:
            write_json(out/"result.json",dict(status="FAIL",stage="finish",message=str(exc)))
            raise


if __name__ == "__main__":
    main()
