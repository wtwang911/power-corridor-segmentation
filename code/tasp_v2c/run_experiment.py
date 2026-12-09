"""Reliable Seed-Guided Line Propagation，先冻结、后评价。"""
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
for name in ("tasp_v0","tasp_v1","tasp_v2a"):
    sys.path.insert(0,str(HERE.parent/name))
from inspect_data import ROOT,SCENES,SOURCE,load_points,read_json,read_truth,sha,v5,write_csv,write_json
from evaluate_propagation import confusion,counts,memory_mib,ratio
from run_diagnosis import read_npz,save_npz

from connection_review import review_connections
from evaluate import METHODS,DISTANCE_METHODS,concatenate,fixed_results,match_and_targets,plots
from propagate import masks_for,simulate

EXP=ROOT/"experiments/tasp_v2c/line_propagation"
DATA=ROOT/"data/processed/tasp_v2c"


def reference(cfg):
    paths={}
    digests={}
    for key,kind,exp in (("a","tasp_v2a","line_seed_discovery"),("b","tasp_v2b","line_fragment_reconstruction"),
                         ("t","tasp_v1","tower_propagation")):
        rid=cfg[{"a":"baseline_2a","b":"baseline_2b","t":"baseline_tower"}[key]]
        ex=ROOT/"experiments"/kind/exp/rid
        data=ROOT/"data/processed"/kind/rid
        paths[key]=(ex,data)
        assert read_json(ex/"result.json")["status"]=="PASS"
        for name in ("result.json","config.json","baseline_reproduction.json"):
            digests[str((ex/name).relative_to(ROOT))]=sha(ex/name)
    a,a_data=paths["a"]
    b,b_data=paths["b"]
    t,t_data=paths["t"]
    a_cfg=read_json(a/"config.json")
    b_cfg=read_json(b/"config.json")
    digests.update(a_cfg["input_sha256"])
    a_records={r["scene"]:r for r in read_json(a/"prediction_freeze.json")["scenes"]}
    b_records={r["scene"]:r for r in read_json(b/"prediction_freeze.json")["scenes"]}
    from inspect_data import read_csv
    tower={r["scene"]:r["sha256"] for r in read_csv(t/"scene_execution.csv")}
    for s in cfg["scenes"]:
        for name,r,base,root_field in (
            ("candidates.npz",a_records[s],a_data,"geometry_outputs_sha256"),
            ("eligible_proposals.npz",b_records[s],b_data,"hashes"),
            ("fragments.json",b_records[s],b_data,"hashes"),("edges.json",b_records[s],b_data,"hashes")):
            p=base/f"{s}_{name}"
            digests[str(p.relative_to(ROOT))]=r[root_field][str(p)]
        fn=t_data/f"{s}_predictions.npz"
        digests[str(fn.relative_to(ROOT))]=tower[s]
    for p in (a/"prediction_freeze.json",b/"prediction_freeze.json",t/"scene_execution.csv"):
        digests[str(p.relative_to(ROOT))]=sha(p)
    assert all(not p.startswith("data/processed/fine_labeled_v1/") for p in digests)
    assert all(sha(ROOT/p)==h for p,h in digests.items())
    split=read_json(v5.SPLITS/"split_manifest.json")
    assert cfg["dataset_version"]==a_cfg["data_version"]==b_cfg["version"]==split["version"]
    assert set(cfg["scenes"])==set(split["splits"]["val"])==set(SCENES)
    assert not set(cfg["scenes"])&(set(split["splits"]["train"])|set(split["splits"]["test"]))
    assert cfg["multipliers"][-1]==2.
    return paths,a_cfg,b_cfg,a_records,digests


def choose(q,payload,name):
    src=payload["orig_idx"]
    match=np.searchsorted(src,q)
    assert np.array_equal(src[match],q)
    return payload[name][match]


def scene(s,folder,paths,a_cfg,b_cfg,a_record,cfg):
    timer=perf_counter()
    xyz,coarse,cache,base,provenance=load_points(s)
    idx=np.flatnonzero((coarse==cfg["raw_semantic"]) & (coarse>=0) & (base==255))
    assert np.array_equal(idx,cache[(coarse[cache]==cfg["raw_semantic"])&(base[cache]==255)])
    assert np.all(np.diff(idx)>0)
    with np.load(v5.FEATURE_DIR/f"{s}_features.npz",allow_pickle=False) as f:
        assert np.array_equal(f["orig_idx"],cache) and f["scales"].tolist()==a_cfg["scales"]
        geometry=f["features"][np.searchsorted(cache,idx)]
    archived=read_npz(paths["a"][1]/f"{s}_candidates.npz",("cache_idx","cache_loose","v5_prediction","v5_provenance"))
    assert np.array_equal(cache,archived["cache_idx"]) and np.array_equal(base,archived["v5_prediction"])
    assert np.array_equal(provenance,archived["v5_provenance"])
    keys=["orig_idx","raw_code",*[f"{k}_A_200700_{name}" for k in ("F1","F4") for name in ("valid","score")]]
    b=read_npz(paths["b"][1]/f"{s}_eligible_proposals.npz",keys)
    assert np.array_equal(b["orig_idx"][b["raw_code"]==200700],idx)
    previous={f"{k}_{key}":choose(idx,b,f"{k}_A_200700_{key}") for k in ("F1","F4") for key in ("valid","score")}
    tower=read_npz(paths["t"][1]/f"{s}_predictions.npz",("orig_idx","d","multipliers","groups","added_masks","v5_prediction"))
    assert np.array_equal(tower["v5_prediction"],base)
    use=tower["added_masks"][tower["groups"].tolist().index("D"),tower["multipliers"].tolist().index(2.)]
    chosen=tower["orig_idx"][use]
    assert np.isin(chosen,idx).all()
    tmask=np.isin(idx,chosen,assume_unique=True)
    tscore=np.full(len(idx),np.nan)
    tscore[np.searchsorted(idx,chosen)]=np.exp(-.5*tower["d"][use]**2)
    seed=np.flatnonzero(provenance==SOURCE["Line_seed"])
    assert int(a_record["old_line_seeds"])==len(seed) and not np.isin(idx,seed).any()
    sigma=a_record["line_sigma_m"]
    feat,score,mask=masks_for(xyz,idx,seed,sigma,cfg,a_cfg,geometry,previous)
    assert np.array_equal(feat["loose_pass"],archived["cache_loose"][np.searchsorted(cache,idx)])
    assert np.array_equal(mask["L0"][0],feat["loose_pass"].sum(axis=1)>=a_cfg["loose"]["min_passed_scales"])
    p=folder/f"{s}_line_predictions.npz"
    save_npz(p,dict(orig_idx=idx,seed_orig_idx=seed,v5_prediction=base,v5_provenance=provenance,**feat,
                    tower_d2_mask=tmask,tower_d2_score=tscore,
                    **{"mask_"+k:np.stack(v) for k,v in mask.items()},**{"score_"+k:v for k,v in score.items()}))
    out=[]
    if s in cfg["review"]["scenes"]:
        pb=paths["b"][1]
        out=review_connections(s,xyz,read_json(pb/f"{s}_fragments.json"),read_json(pb/f"{s}_edges.json"),
                               folder,cfg["review"],b_cfg["merge"])
    record=dict(scene=s,eligible=len(idx),line_seed=len(seed),sigma_line_m=sigma,
                seed_local_search_radius_m=float(np.clip(sigma*cfg["reference"]["radius_sigma_factor"],
                                                         *cfg["reference"]["radius_bounds_m"])),
                distance_thresholds_m=[sigma*m for m in cfg["multipliers"]],
                tower_d2_proposals=int(tmask.sum()),predictions=str(p),sha256=sha(p),
                ply_sha256={r["relative_ply"]:sha(folder/r["relative_ply"]) for r in out},
                precise_labels_opened=False,seconds=perf_counter()-timer)
    print(f"{s} 预测冻结。候选 {len(idx):,}，旧种子 {len(seed):,}，L1/L2-D/L2-DA 最大档 "
          f"{[int(mask[k][-1].sum()) for k in DISTANCE_METHODS]}",flush=True)
    return record,out


def one_scene(s,record,folder,cfg):
    xyz,coarse,_,pred,pro=load_points(s)
    p=read_npz(folder/f"{s}_line_predictions.npz")
    idx=p["orig_idx"]
    assert np.array_equal(pred,p["v5_prediction"]) and np.array_equal(pro,p["v5_provenance"])
    assert np.array_equal(idx,np.flatnonzero((coarse==200700)&(pred==255)))
    assert not np.isin(idx,p["reference_orig_idx"]).any()
    refs=p["reference_orig_idx"]
    assert np.isin(refs[refs>=0],p["seed_orig_idx"]).all()
    assert np.array_equal((refs>=0).sum(axis=1),p["count"])
    frozen=dict(row.split(maxsplit=1)[::-1] for row in (ROOT/"data/manifests/frozen_inputs_v1.sha256").read_text().splitlines())
    gt_file=v5.FINE/f"{s}.h5"
    assert sha(gt_file)==frozen[str(gt_file.relative_to(ROOT))]
    fine=read_truth(s,xyz,coarse)
    truth=fine[idx]
    old=confusion(fine,pred)
    # 对每个固定建议直接重建全场预测，逐点确认已有标签保护。
    for k in METHODS:
        for mask in p["mask_"+k]:
            changed=pred.copy()
            changed[idx[mask]]=2
            assert np.array_equal(changed[pred!=255],pred[pred!=255])
            proposed=counts(truth[mask])
            cm=confusion(fine,changed)
            assert np.array_equal(cm[:,2],old[:,2]+proposed[:3])
            assert np.array_equal(cm[:,:2],old[:,:2])
    summarize=lambda mask: [len(truth[mask]),*(int((truth[mask]==k).sum()) for k in (2,1,0,255))]
    loose=[]
    for name,mask in [(f"K{k}",p["loose_pass"][:,i]) for i,k in enumerate((16,32,64))]+[("union",p["mask_L0"][0])]:
        n,line,tower,bg,ign=summarize(mask)
        loose.append(dict(scene=s,source=name,points=n,true_line=line,true_tower=tower,true_background=bg,human_ignore=ign))
    audit=dict(scene=s,candidates=len(idx),original_line_seeds=len(p["seed_orig_idx"]),query_overlap_with_seed=0,
               query_overlap_with_fit_members=0,queried_with_local_seed_members=int((p["count"]>0).sum()),
               enough_reference_points=int((p["count"]>=cfg["reference"]["min_points"]).sum()),
               parallel_risk_rejected=int(p["parallel_risk"].sum()),valid_reference_fit=int(p["fit_valid"].sum()),
               candidate_direction_valid=int(p["candidate_reliable_direction"].sum()),
               selected_L2_D=int(p["mask_L2-D"][-1].sum()),selected_L2_DA=int(p["mask_L2-DA"][-1].sum()))
    return dict(truth=truth,baseline=old,raw_counts=counts(pred),scale_masks={k:p["mask_"+k] for k in METHODS},
                score={k:p["score_"+k] for k in METHODS},tower=p["tower_d2_mask"],tower_score=p["tower_d2_score"]),audit,loose


def evaluate(out,folder,records,cfg):
    assert all(not r["precise_labels_opened"] for r in records)
    assert all(sha(Path(r["predictions"]))==r["sha256"] for r in records)
    assert all(sha(folder/p)==d for r in records for p,d in r["ply_sha256"].items())
    write_json(out/"prediction_freeze.json",dict(status="PASS",precise_labels_opened=False,scenes=records))
    all_items,audit,loose={},{},{}
    for r in records:
        s=r["scene"]
        all_items[s],audit[s],loose[s]=one_scene(s,r,folder,cfg)
    metrics,conflicts,distributions,n_match,tp_match,targets,coverage,references,geometry=[],[],[],[],[],[],[],[],[]
    rankings={}
    for name,scenes in cfg["scopes"].items():
        item=concatenate([all_items[s] for s in scenes])
        truth=item["truth"]
        counts_eligible=counts(truth)
        eligible_true=int(counts_eligible[2])
        eligible_v5_fn=int(item["baseline"][2].sum()-item["baseline"][2,2])
        coverage.append(dict(scope=name,eligible_candidates=len(truth),eligible_true_line=eligible_true,
                             eligible_true_tower=int(counts_eligible[1]),eligible_true_background=int(counts_eligible[0]),
                             eligible_human_ignore=int(counts_eligible[3]),v5_line_misses=eligible_v5_fn,
                             eligible_fraction_of_v5_misses=ratio(eligible_true,eligible_v5_fn)))
        references.append(dict(scope=name,**{k:sum(audit[s][k] for s in scenes) for k in audit[scenes[0]] if k!="scene"}))
        for rr in zip(*(loose[s] for s in scenes)):
            row={k:sum(r[k] for r in rr) for k in ("points","true_line","true_tower","true_background","human_ignore")}
            geometry.append(dict(scope=name,source=rr[0]["source"],**row,
                                 precision=ratio(row["true_line"],row["points"]-row["human_ignore"]),
                                 eligible_line_recovery=ratio(row["true_line"],eligible_true)))
        a,b,c=fixed_results(item,name,cfg)
        metrics.extend(a)
        conflicts.extend(b)
        distributions.extend(c)
        a,b,c,d=match_and_targets(item,name,cfg)
        n_match.extend(a)
        tp_match.extend(b)
        targets.extend(c)
        rankings[name]=d
    expected={"TOPOLOGY_DEV":12070,"ALL_VAL":12571}
    for r in coverage:
        if r["scope"] in expected:
            assert r["eligible_candidates"]==expected[r["scope"]] and r["eligible_true_line"]==6153
    top={r["group"]:r for r in metrics if r["scope"]=="TOPOLOGY_DEV" and r["group"] in ("L3-F1","L3-F4")}
    assert [(top[k]["new_line"],top[k]["new_tower"]) for k in ("L3-F1","L3-F4")]==[(1168,536),(1179,536)]
    by_scene_exact=all_items["1116"]["baseline"]+all_items["2428"]["baseline"]+all_items["0923"]["baseline"]
    tp=int(by_scene_exact[2,2])
    assert [tp,int(by_scene_exact[:,2].sum()-tp),int(by_scene_exact[2].sum()-tp)]==[48058,847,10578]
    assert sum(r["tower_d2_proposals"] for r in records)==2396
    write_json(out/"baseline_reproduction.json",dict(status="PASS",candidate_counts=expected,
                eligible_true_line=6153,v5_line_tp_fp_fn=[48058,847,10578],loose_candidates_exact=True,
                tower_d2_frozen_proposals=2396,l3_f1_line_tower=[1168,536],l3_f4_line_tower=[1179,536],
                l3_independent_reference=False,original_predictions_protected=True,reference_query_overlap=0))
    add=[{k:v for k,v in r.items() if k in ("scope","group","multiplier","added_precision","eligible_true_line","eligible_line_recovery")
          or k.startswith("new_")} for r in metrics]
    files={
        "eligible_candidate_coverage":coverage,"propagation_metrics":metrics,
        "per_scene_metrics":[r for r in metrics if r["scope"] in cfg["scenes"]],
        "added_label_statistics":add,"matched_recall_comparison":tp_match,"matched_added_count_comparison":n_match,
        "precision_target_diagnosis":targets,"independent_reference_audit":references,
        "tower_line_conflict_statistics":conflicts,"tower_line_conflict_scores":distributions,
        "loose_geometry_scale_statistics":geometry,
        "scene_execution":[{k:r[k] for k in ("scene","eligible","line_seed","sigma_line_m","seed_local_search_radius_m",
                              "distance_thresholds_m","tower_d2_proposals","seconds")} for r in records],
    }
    for name,rows in files.items():
        write_csv(out/f"{name}.csv",rows)
    plots(out/"figures",rankings,metrics)
    return coverage,metrics,targets,conflicts,references


def summary(out,folder,coverage,metrics,targets,conflicts,references,review):
    def pct(x):
        return "—" if x is None else f"{x:.2%}"
    lines=["# Reliable Seed-Guided Line Propagation", "",
           "TOPOLOGY_DEV 为 1116 与 2428，ALL_VAL 另含 0923。0923 曾参与此前开发，用于结构缺失及背景干扰评价。",
           "传播限定原始语义 200700 且 V5 为 Ignore。L0 复现 TASP-2A 任一尺度宽松几何。L2 的拟合点均为原 V5 Line seed。"
           "L3 沿用 TASP-2B 路径 A，可能涉及查询点参与片段构建。","",
           "## 主拓扑范围固定结果","",
           "| 方法 | 倍率 | 新增真 Line | 新增真 Tower | 新增背景 | 新增 Precision | 候选真 Line 恢复率 | 全场 Line IoU | 与冻结 Tower 冲突 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in metrics:
        if r["scope"]!="TOPOLOGY_DEV":
            continue
        cross=next(q["joint_points"] for q in conflicts if all(q[k]==r[k] for k in ("scope","group","multiplier")))
        lines.append(f"| {r['group']} | {r['multiplier']} | {r['new_line']:,} | {r['new_tower']:,} | "
                     f"{r['new_background']:,} | {pct(r['added_precision'])} | {pct(r['eligible_line_recovery'])} | "
                     f"{pct(r['line_iou'])} | {cross:,} |")
    lines.extend(["","## 开发集精确率诊断","",
                  "| 方法 | 90% 可达真 Line | 95% 可达真 Line |","|---|---:|---:|"])
    for k in METHODS:
        seq=[r for r in targets if r["scope"]=="TOPOLOGY_DEV" and r["group"]==k]
        fmt=lambda r: f'{r["new_line"]:,}' if r["reachable"] else "未达到"
        lines.append(f"| {k} | {fmt(seq[0])} | {fmt(seq[1])} |")
    lines.extend(["","工作点基于同分组边界和事后评价，完整的固定档结果与同量、同新增真阳性对照单独保存。"
                  "既有 Tower 和本轮 Line 建议只计算原始索引交集。新增 Line 指标仅从 V5 各自加上该组建议计算。","",
                  f"已按几何规则导出 {len(review)} 个连接样本，人工核查状态均为待审。","",
                  "[基线复现](baseline_reproduction.json) · [逐景结果](per_scene_metrics.csv) · [新增统计](added_label_statistics.csv)",
                  "[同召回对照](matched_recall_comparison.csv) · [同量对照](matched_added_count_comparison.csv) · [精确率诊断](precision_target_diagnosis.csv)",
                  "[独立参考](independent_reference_audit.csv) · [塔线冲突](tower_line_conflict_statistics.csv) · [人工核查清单](connection_review_manifest.csv)",
                  f"点级预测、种子成员索引和核查 PLY 位于 {folder}。"])
    with (out/"summary.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-check",action="store_true")
    args=p.parse_args()
    cfg=read_json(HERE/"config.json")
    simulate(cfg)
    if args.self_check:
        return
    paths,a,b,old,digests=reference(cfg)
    start=perf_counter()
    rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out,folder=EXP/rid,DATA/rid
    out.mkdir(parents=True,exist_ok=False)
    folder.mkdir(parents=True,exist_ok=False)
    print(f"TASP-2C 运行编号 {rid}",flush=True)
    try:
        write_json(out/"config.json",dict(**cfg,run_id=rid,input_sha256=digests,preset_sha256=sha(HERE/"config.json"),
                   script_sha256={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},python=sys.executable,
                   numpy_version=np.__version__,python_version=platform.python_version(),local_data=str(folder),
                   git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip()))
        records,review=[],[]
        for s in cfg["scenes"]:
            r,rows=scene(s,folder,paths,a,b,old[s],cfg)
            records.append(r)
            review.extend(rows)
        write_csv(out/"connection_review_manifest.csv",review)
        (out/"connection_review_notes.md").write_text(
            "# 物理连接人工核查\n\n当前样本均为待核查。建议按同一根导线、平行并线、其他结构、无法判定记录。"
            "选择只使用几何分层和风险门槛。PLY 灰色为局部语境，蓝色与橙色为两原片段，青色和粉色标端点。"
            "\n\n[编号、原始索引及平移参数](connection_review_manifest.csv)\n",encoding="utf-8")
        coverage,metrics,targets,conflicts,references=evaluate(out,folder,records,cfg)
        summary(out,folder,coverage,metrics,targets,conflicts,references,review)
        write_json(out/"result.json",dict(status="PASS",experiment=str(out),local_data=str(folder),
                   fixed_candidate_total=12571,topology_dev_candidates=12070,eligible_true_line=6153,
                   original_v5_labels_protected=True,seed_query_overlap=0,l0_and_l3_exact=True,
                   precise_labels_opened_after_freeze=True,tower_d2_preserved=True,conflicts_resolved=False,
                   test_data_used=False,trained=False,training_labels_generated=False,
                   human_review_status="PENDING_HUMAN_REVIEW",connection_review_count=len(review),
                   elapsed_seconds=perf_counter()-start,peak_rss_mib=memory_mib()))
        print(f"TASP-2C 完成 {out}",flush=True)
    except Exception as exc:
        write_json(out/"result.json",dict(status="FAIL",error=repr(exc)))
        raise


if __name__=="__main__":
    main()
