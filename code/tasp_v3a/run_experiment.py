"""运行冻结输入的塔线单轮联合传播，先冻结再读精标。"""
import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE=Path(__file__).resolve().parent
for k in ("tasp_v0","tasp_v1","tasp_v2a"):
    sys.path.insert(0,str(HERE.parent/k))
from inspect_data import ROOT,SOURCE,load_points,read_json,read_truth,sha,v5,write_csv,write_json
from run_diagnosis import read_npz,save_npz
from evaluate_propagation import memory_mib,ratio

from build_joint_candidates import add_diagnostics
from evaluate_joint_propagation import CODES,figures,regions_and_conflicts,scene_eval,scope_arrays,scoped_summary
from load_frozen_predictions import read_scene,references
from resolve_conflicts import PROVENANCE,SPECS,cases,gates_for,simulate
from review import conflict_regions,connection_index

EXP=ROOT/"experiments/tasp_v3a/joint_propagation"
DATA=ROOT/"data/processed/tasp_v3a"


def prepare(cfg,pools,line,tower,out,folder):
    scenes={}
    for sid in cfg["scenes"]:
        xyz,p=read_scene(sid,cfg,pools,line,tower)
        scenes[sid]=(xyz,add_diagnostics(sid,xyz,p,pools))
    total=sum(len(p["orig_idx"]) for _,p in scenes.values())
    nt=sum(int(p["D"].sum()) for _,p in scenes.values())
    both=sum(int((p["D"]&p["L0"]).sum()) for _,p in scenes.values())
    assert (total,nt,both)==(12571,2396,977)
    order=np.concatenate([scenes[s][1]["L0_score"][scenes[s][1]["L0"]] for s in cfg["scopes"]["TOPOLOGY_DEV"]])
    gates=gates_for(order,cfg["sensitivity_fractions"])
    records=[]
    for sid,(_,p) in scenes.items():
        selections=cases(p,gates)
        p["case_names"]=np.array(list(selections))
        p["eligible_predictions"]=np.stack([r[0] for r in selections.values()])
        p["eligible_provenance"]=np.stack([r[1] for r in selections.values()])
        path=folder/f"{sid}_joint_predictions.npz"
        save_npz(path,p)
        rec=dict(scene=sid,eligible=len(p["orig_idx"]),D=int(p["D"].sum()),L0=int(p["L0"].sum()),
                 F4=int(p["F4"].sum()),conflict_l0=int((p["L0"]&p["D"]).sum()),
                 conflict_f4=int((p["F4"]&p["D"]).sum()),file=str(path),sha256=sha(path))
        records.append(rec)
        print(sid,"预测冻结", {k:rec[k] for k in ("eligible","D","L0","conflict_l0")},flush=True)
    connection=connection_index(pools)
    roi=conflict_regions(scenes,pools,folder,cfg["review"])
    write_csv(out/"connection_review_manifest.csv",connection)
    write_csv(out/"conflict_region_review_manifest.csv",roi)
    assert all(sha(Path(r["file"]))==r["sha256"] for r in records)
    assert all(sha(Path(r["ply_path"]))==r["ply_sha256"] for r in connection+roi)
    write_json(out/"prediction_freeze.json",dict(status="PASS",precise_labels_opened=False,
                 scene_records=records,sensitivity_gates=gates,connection_samples=len(connection),
                 conflict_region_samples=roi))
    return records,gates,roi


def confusion_algebra(items):
    # 从单类传播矩阵和真实交集独立重建三种策略的全场混淆。
    cm={g:sum(r["cases"][g][0] for r in items) for g in SPECS}
    t=scope_arrays(items)
    truth=t["truth"]
    by=np.array([int(((truth==k)&t["D"]&t["L0"]).sum()) for k in CODES])
    combined=cm["J1"]+cm["J2"]-cm["J0"]
    for key,remove in (("J3",(2,)),("J4",(1,)),("J5",(1,2))):
        check=combined.copy()
        for c in remove:
            check[:,c]-=by
            check[:,3]+=by
        assert np.array_equal(cm[key],check)
    # J6 的 F4 额外从固定候选直接求原真值列转移。
    f=t["F4"]&~t["D"]
    count=np.array([int(((truth==k)&f).sum()) for k in CODES])
    check=cm["J1"].copy()
    check[:,2]+=count
    check[:,3]-=count
    assert np.array_equal(cm["J6"],check)
    return by


def evaluate(cfg,out,records,gates):
    manifest=dict(row.split(maxsplit=1)[::-1] for row in (ROOT/"data/manifests/frozen_inputs_v1.sha256").read_text().splitlines())
    items={}
    for r in records:
        sid=r["scene"]
        assert sha(Path(r["file"]))==r["sha256"]
        p=read_npz(Path(r["file"]))
        xyz,coarse,_,pred,prov=load_points(sid)
        assert np.array_equal(p["v5_prediction"],pred) and np.array_equal(p["v5_provenance"],prov)
        assert np.array_equal(p["orig_idx"],np.flatnonzero((coarse==200700)&(pred==255)))
        file=v5.FINE/f"{sid}.h5"
        assert sha(file)==manifest[str(file.relative_to(ROOT))]
        truth=read_truth(sid,xyz,coarse)
        items[sid]=scene_eval(truth,p)
    full=[items[s] for s in cfg["scopes"]["ALL_VAL"]]
    gt_both=confusion_algebra(full)
    assert gt_both.tolist()==[1,776,200,0]
    combined=scope_arrays(full)
    assert int(((combined["truth"]==1)&~combined["D"]&combined["L0"]).sum())==1613
    old=sum(v["baseline"] for v in full)[:3]
    assert [int(old[2,2]),int(old[:,2].sum()-old[2,2]),int(old[2].sum()-old[2,2])]==[48058,847,10578]
    assert [int(old[1,1]),int(old[:,1].sum()-old[1,1]),int(old[1].sum()-old[1,1])]==[17775,4362,6512]
    summary,quality,sens,regions,conflicts,breakdown=[],[],[],[],[],[]
    for name,scenes in cfg["scopes"].items():
        selected=[items[s] for s in scenes]
        truth=np.concatenate([v["truth"] for v in selected])
        D=np.concatenate([v["data"]["D"] for v in selected])
        assert int((truth==2).sum())==(0 if name=="0923" else (5956 if name=="1116" else 197 if name=="2428" else 6153))
        confusion_algebra(selected)
        for g in SPECS:
            a,b=scoped_summary(selected,name,g)
            summary.append(a)
            quality.append(b)
        for gate in gates:
            f=gate["fraction"]
            def get_mask(p):
                return p["L0"] if f==1 else (np.zeros(len(p["L0"]),bool) if gate["minimum_score"] is None else
                                             p["L0"]&(p["L0_score"]>=gate["minimum_score"]))
            kept=np.concatenate([get_mask(v["data"]) for v in selected])
            lt=sum(int(v["data"]["L0"].sum()) for v in selected)
            if name=="TOPOLOGY_DEV":
                assert int(kept.sum())==gate["topology_cut_count"]
            for g in ("J2","J3","J4","J5"):
                case=f"s{f:g}_{g}"
                a,b=scoped_summary(selected,name,case)
                fields={k:b[k] for k in ("new_total","new_valid_total","new_human_ignore","new_accuracy",
                                          "new_tower_accuracy","new_line_accuracy","new_tower_truth_tower","new_line_truth_line")}
                sens.append(dict(**{k:v for k,v in a.items() if k!="group"}, group=g,requested_fraction=f,
                                 topology_score_cutoff=gate["minimum_score"],retained_L0=int(kept.sum()),original_L0=lt,
                                 line_keep_fraction=ratio(int(kept.sum()),lt),conflict_candidates=int((D&kept).sum()),**fields))
        a,b,c=regions_and_conflicts(name,scope_arrays(selected))
        regions.extend(a)
        conflicts.extend(b)
        breakdown.extend(c)
    expected=[]
    overall={r["group"]:r for r in summary if r["scope"]=="ALL_VAL"}
    for g,vals in cfg["theory_percent"].items():
        for metric,guess in vals.items():
            actual=100*overall[g][metric]
            expected.append(dict(group=g,metric=metric,theory_percent=guess,actual_percent=actual,
                                 delta_percentage_points=actual-guess,within_0_02_percentage_points=abs(guess-actual)<=.02))
    write_json(out/"baseline_reproduction.json",dict(status="PASS",direct_full_and_transfer_confusions_exact=True,
               v5_tower_tp_fp_fn=[17775,4362,6512],v5_line_tp_fp_fn=[48058,847,10578],
               tower_d2_candidates=2396,l0_conflict_candidates=977,l0_conflict_true_classes=gt_both.tolist(),
               l0_exclusive_true_tower=1613,full_eligible=12571,overlap_both_resolved_per_strategy_exact=True,
               theoretical_comparison=expected))
    tables={"joint_propagation_metrics":summary,"per_scene_metrics":[r for r in summary if r["scope"] in cfg["scenes"]],
            "added_label_quality":quality,"confidence_sensitivity":sens,"candidate_overlap_statistics":regions,
            "unresolved_candidate_statistics":[r for r in regions if r["region"]=="neither"],
            "conflict_resolution_statistics":conflicts,"l0_exclusive_tower_source_statistics":breakdown,
            "theoretical_result_comparison":expected}
    for name,rows in tables.items():
        write_csv(out/f"{name}.csv",rows)
    figures(out/"figures",summary,sens)
    return summary,quality,conflicts,breakdown,expected,sens


def report(out,folder,metrics,quality,conflicts,breakdown,expected,sens,roi):
    def pct(x):
        return "—" if x is None else f"{x:.4%}"
    overall=[r for r in metrics if r["scope"]=="ALL_VAL"]
    added={r["group"]:r for r in quality if r["scope"]=="ALL_VAL"}
    lines=["# TASP-3A · 塔线联合传播基线","",
           "使用冻结 D 组 2 倍、L0 和 L3-F4 的原始点索引。一轮裁决，旧 V5 非 Ignore 标签逐点保护。"
           "1116 和 2428 为 TOPOLOGY_DEV，0923 曾参与此前开发，本轮用于鲁棒性评价。","",
           "| 组 | Tower IoU | Line IoU | Foreground mIoU | 新增监督 | 新增有效准确率 | 有效监督覆盖 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for m in overall:
        q=added[m["group"]]
        lines.append(f"| {m['group']} | {pct(m['tower_iou'])} | {pct(m['line_iou'])} | {pct(m['foreground_miou'])} | "
                     f"{q['new_total']:,} | {pct(q['new_accuracy'])} | {pct(m['valid_supervision_coverage'])} |")
    lines.extend(["","分类指标以全部有效精标点计算。预测 Ignore 的真实目标计入 FN。"
                  "新增准确率仅评价已新增且精标非 Ignore 的点。4×4 混淆表另保留人工 Ignore 行。","","## 理论值复核","",
                  "| 组 | 指标 | 理论 % | 实测 % | 差值百分点 |",
                  "|---|---|---:|---:|---:|"])
    for r in expected:
        lines.append(f"| {r['group']} | {r['metric']} | {r['theory_percent']:.4f} | {r['actual_percent']:.4f} | "
                     f"{r['delta_percentage_points']:+.5f} |")
    lines.extend(["","逐点完整预测与基线列移动的独立核算一致。"
                  "理论近似结果只用于报告差值。","",
                  "## 产物",
                  "",
                  "[五范围指标与混淆矩阵](joint_propagation_metrics.csv) · [新增质量](added_label_quality.csv) · [冲突裁决](conflict_resolution_statistics.csv)",
                  "[同分组敏感性](confidence_sensitivity.csv) · [独占误报来源](l0_exclusive_tower_source_statistics.csv) · [双方均未覆盖](unresolved_candidate_statistics.csv)",
                  f"[复用的 10 个核查样本](connection_review_manifest.csv) · [新增 {len(roi)} 个冲突区](conflict_region_review_manifest.csv)。"
                  "全部为待人工核查。物理协同与实例连接尚在核查范围。",
                  f"点级预测及新增局部 PLY 位于 {folder}。"])
    with (out/"summary.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    simulate()
    print("模拟验收通过：Tower 优先、Line 优先、冲突拒判和同分组不拆分",flush=True)
    if args.self_check:
        return
    cfg=read_json(HERE/"config.json")
    pools,line,tower,digests=references(cfg)
    start=perf_counter()
    rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out,folder=EXP/rid,DATA/rid
    out.mkdir(parents=True,exist_ok=False)
    folder.mkdir(parents=True,exist_ok=False)
    print(f"TASP-3A 运行编号 {rid}",flush=True)
    try:
        write_json(out/"config.json",dict(**cfg,input_sha256=digests,preset_sha256=sha(HERE/"config.json"),
                   script_sha256={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
                   git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                   numpy_version=np.__version__,python_version=platform.python_version(),
                   provenance_codes={**{v:k for k,v in SOURCE.items()},**PROVENANCE},
                   experiment=str(out),local_data=str(folder)))
        records,gates,roi=prepare(cfg,pools,line,tower,out,folder)
        m,q,c,b,e,s=evaluate(cfg,out,records,gates)
        report(out,folder,m,q,c,b,e,s,roi)
        write_json(out/"result.json",dict(status="PASS",experiment=str(out),local_data=str(folder),
                   frozen_data_and_code_verified=True,precise_labels_opened_after_freeze=True,old_predictions_preserved=True,
                   test_data_used=False,training_labels_generated=False,trained=False,recomputed_geometry=False,
                   exact_index_conflicts=977,review_manifest_pending=10,new_review_regions_pending=len(roi),
                   theoretical_comparison_within_display_precision=all(r["within_0_02_percentage_points"] for r in e),
                   wall_seconds=perf_counter()-start,peak_rss_mib=memory_mib()))
        print(f"TASP-3A 完成 {out}",flush=True)
    except Exception as exc:
        write_json(out/"result.json",dict(status="FAIL",error=repr(exc)))
        raise


if __name__=="__main__":
    main()
