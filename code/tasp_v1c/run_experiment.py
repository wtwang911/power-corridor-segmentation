"""冻结 TASP-1C 三场景竞争决定，再进行标签隔离评价。"""
import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
for path in (HERE.parent/"tasp_v0", HERE.parent/"tasp_v1"):
    sys.path.insert(0,str(path))

from inspect_data import ROOT, SCENES, SOURCE, load_points, read_csv, read_json, read_truth, sha, v5, write_csv, write_json

from competitive_propagation import compete
from evaluate_competition import combine, feature_analysis, fixed_evaluation, matching, plots
from evaluate_propagation import confusion, counts, memory_mib
from line_competition_features import line_features
from tower_distance_propagation import BG, IGNORE, LINE, TOWER, apply_tower, candidates, distance_score
from tower_structure_propagation import structure_scores

OUT = ROOT / "experiments/tasp_v1c/tower_line_competition"
DATA = ROOT / "data/processed/tasp_v1c"


def frozen_inputs(cfg):
    run0,run1 = cfg["tasp0_run"],cfg["tasp1_run"]
    p0,p1 = (ROOT/"data/processed"/name/run for name,run in (("tasp_v0",run0),("tasp_v1",run1)))
    r0=ROOT/"experiments/tasp_v0/diagnosis"/run0
    r1=ROOT/"experiments/tasp_v1/tower_propagation"/run1
    saved=read_json(r1/"config.json")
    assert tuple(cfg["development_scenes"])==tuple(saved["scenes"])==SCENES
    assert cfg["distance_multipliers"]==saved["distance_multipliers"]
    assert saved["tasp0_run"]==run0 and cfg["data_version"]==saved["dataset_version"]
    assert not saved["test_data_used"] and read_json(r1/"result.json")["status"]=="PASS"
    assert read_json(r1/"baseline_reproduction.json")["status"]=="PASS"
    assert cmp_cfg(cfg)
    current={str(p.relative_to(ROOT)):sha(p) for p in sorted(HERE.glob("*.py"))}
    files=dict(saved["inputs_sha256"]) | saved["code_sha256"]
    execution = {row["scene"]: row["sha256"] for row in read_csv(r1/"scene_execution.csv")}
    for s in SCENES:
        files[str((p1/f"{s}_predictions.npz").relative_to(ROOT))]=execution[s]
    for name in ("config.json","result.json","baseline_reproduction.json","per_scene_metrics.csv","scene_execution.csv"):
        files[str((r1/name).relative_to(ROOT))]=sha(r1/name)
    # 精标哈希由 TASP-1 记录，留到全部预测落盘后才打开精标文件。
    assert all(not k.startswith("data/processed/fine_labeled_v1/") for k in files)
    assert all(sha(ROOT/p)==digest for p,digest in files.items())
    manifest=read_json(v5.SPLITS/"split_manifest.json")
    assert tuple(manifest["splits"]["val"])==SCENES
    assert not set(SCENES) & (set(manifest["splits"]["train"])|set(manifest["splits"]["test"]))
    return p0,p1,r1,saved,dict(script_sha256=current,inputs_sha256=files,preset_sha256=sha(HERE/"config.json"),
                              tasp0_reference=str(r0),tasp1_reference=str(r1))


def cmp_cfg(cfg):
    assert cfg["lambdas"] == [0.,.25,.5,1.]
    assert cfg["survival_min_competition"] == 0.
    assert cfg["distance_multipliers"] == sorted(cfg["distance_multipliers"])
    return True


def simulation(cfg):
    # 构造平行于 X 的真导线种子及近垂直塔种子，候选包含塔身、导线和远线邻点。
    xyz=np.array([[0,0,2.],[0,0,2.5],[.8,0,2.],[1.0,0,2.],[1.2,0,2.],
                  [.05,0,2.05],[.82,0,2.0],[.65,0,2.6],[4.,0,2.]])
    idx=np.array([5,6,7,8])
    tower_d=cKDTree(xyz[:2]).query(xyz[idx])[0]
    cached=dict(ll_nearest_3d_m=np.array([np.hypot(.75,.05),.02,np.hypot(.15,.6),2.8]),
                ll_orthogonal_m=np.array([np.nan,.0,np.nan,0.]), ll_fit_zone=np.array([np.nan,0.,np.nan,2.]),
                ll_angle_deg=np.array([np.nan,0.,np.nan,0.]), ll_local_rms_m=np.array([np.nan,0.,np.nan,0.]))
    line=line_features(xyz,idx,np.array([2,3,4]),.5,cached,cfg)
    assert np.array_equal(line["line_evidence"],[False,True,False,False])
    assert np.array_equal(line["line_distance_observed"],[True]*4)
    assert np.all(line["line_score_effective"][[0,2,3]]==0)
    d=tower_d/.5
    dh=np.maximum(d,[.1,1.65,1.5,8.])
    calc=compete(d,dh,line["line_score_effective"],cfg)
    assert np.isclose(calc["competition"][-1,1],np.exp(-d[1]**2/2)-np.exp(-(.02/.5)**2/2))
    assert calc["base_masks"][0,-1,1] and calc["base_masks"][1,-1,1]
    assert not calc["selection_masks"][0,-1,-1,1] and not calc["selection_masks"][1,-1,-1,1]
    assert np.array_equal(calc["selection_masks"][:,0],calc["base_masks"])
    assert np.all(calc["selection_masks"][:,-1,-1,0])
    base=np.array([1,1,2,2,0,255,255,255,255],dtype=np.uint8)
    mod=apply_tower(base,idx[calc["selection_masks"][0,-1,-1]])
    assert np.array_equal(mod[:5],base[:5]) and mod[6]==IGNORE
    print("模拟验收通过：竞争公式、局部导线拟合、远邻和缺拟合中性、λ=0、旧标签保护",flush=True)


def predict(sid, p0, p1, saved, target, cfg):
    began=perf_counter()
    xyz,coarse,_,replayed,source=load_points(sid)
    geometry=read_json(p0/f"{sid}_geometry.json")
    assert not geometry["fine_labels_used"] and geometry["outputs_use_raw_indices"]
    summary={r["kind"]:r for r in geometry["seed_stats"]}
    sigma_t,sigma_l=(summary[k]["radius_m"] for k in ("tower","line"))
    components=[r for r in geometry["components"] if r["kind"]=="tower"]
    with np.load(p0/f"{sid}_relations.npz",allow_pickle=False) as f:
        r={k:f[k] for k in ("orig_idx","tower_component","tt_nearest_3d_m","tt_height_continuity_gap_m",
            "tt_nearest_xy_m","tt_section_gap_m","ll_nearest_3d_m","ll_orthogonal_m","ll_fit_zone","ll_angle_deg","ll_local_rms_m")}
    rr=candidates(coarse,replayed,r,saved["candidate_raw_semantic"])
    idx=r["orig_idx"][rr]
    fitting={k:r[k][rr] for k in r if k.startswith("ll_")}
    d=distance_score(r["tt_nearest_3d_m"][rr],sigma_t)
    vertical=structure_scores(xyz[idx,2],r["tower_component"][rr],components,d,
        r["tt_height_continuity_gap_m"][rr],r["tt_nearest_xy_m"][rr],r["tt_section_gap_m"][rr],sigma_t,saved)
    seeds={}
    with np.load(p0/f"{sid}_seed_components.npz",allow_pickle=False) as f:
        assert np.array_equal(source[f["orig_idx"]],f["provenance"])
        for name in ("Tower_seed","Line_seed"):
            seeds[name]=f["orig_idx"][f["provenance"]==SOURCE[name]]
            assert np.array_equal(seeds[name],np.flatnonzero(source==SOURCE[name]))
    line=line_features(xyz,idx,seeds["Line_seed"],sigma_l,fitting,cfg)
    result=compete(d,vertical["dh"],line["line_score_effective"],cfg)
    with np.load(p1/f"{sid}_predictions.npz",allow_pickle=False) as original:
        assert np.array_equal(original["orig_idx"],idx)
        assert np.array_equal(original["v5_prediction"],replayed) and np.array_equal(original["v5_provenance"],source)
        assert np.array_equal(original["d"],d) and np.array_equal(original["dh"],vertical["dh"])
        assert np.array_equal(original["vertical"],vertical["vertical"])
        assert np.array_equal(original["tower_component"],r["tower_component"][rr])
        assert np.array_equal(result["base_masks"],original["added_masks"][:2])
        assert np.array_equal(result["selection_masks"][:,0],original["added_masks"][:2])
        view=original["visualize_orig_idx"]
    output=target/f"{sid}_competition.npz"
    with output.open("xb") as f:
        np.savez_compressed(f,orig_idx=idx,v5_prediction=replayed,v5_provenance=source,
            tower_seed_orig_idx=seeds["Tower_seed"],line_seed_orig_idx=seeds["Line_seed"],visualize_orig_idx=view,
            tower_distance_m=r["tt_nearest_3d_m"][rr],tower_distance_normalized=d,
            vertical_gap_m=r["tt_height_continuity_gap_m"][rr],vertical=vertical["vertical"],
            tower_component=r["tower_component"][rr],**line,**result)
    print(f"{sid} 固定预测冻结，候选 {len(idx):,}，有效 Line 证据 {int(line['line_evidence'].sum()):,}",flush=True)
    return dict(scene=sid,path=str(output),sha256=sha(output),candidates=len(idx),sigma_t_m=sigma_t,sigma_l_m=sigma_l,
                baseline_d_dh_masks_exact=True,lambda0_masks_exact=True,line_known=int(line["line_evidence"].sum()),
                seconds=perf_counter()-began,peak_rss_mib=memory_mib())


def export_visual(path, xyz, idx, truth, pred, source, view, former, chosen, viz):
    proposals=idx[former]
    if len(proposals):
        close=cKDTree(xyz[proposals]).query(xyz[view],distance_upper_bound=viz["around_proposals_m"])[0]
        view=np.union1d(view[np.isfinite(close)],proposals)
    origin=xyz[view[0]].astype(float) if len(view) else np.zeros(3)
    take, base=truth[view],pred[view]
    new=np.isin(view,idx[chosen],assume_unique=True)
    denied=np.isin(view,idx[former & ~chosen],assume_unique=True)
    data=np.empty(len(view),dtype=[("xyz","<f4",3),("rgb","u1",3),("orig_idx","<u4"),("v5","u1"),
                                   ("result","u1"),("fine","u1"),("provenance","u1"),("denied","u1")])
    data["xyz"]=xyz[view].astype(float)-origin
    data["orig_idx"],data["v5"],data["fine"],data["provenance"],data["denied"]=view,base,take,source[view],denied
    data["result"]=np.where(new,TOWER,base)
    color=data["rgb"]
    color[:]=[150,150,150]
    color[source[view]==SOURCE["Tower_seed"]]=[42,101,241]
    color[source[view]==SOURCE["Line_seed"]]=[151,70,216]
    color[new & (take==TOWER)]=[43,198,82]
    color[denied & (take==LINE)]=[36,209,215]
    color[denied & (take==TOWER)]=[245,215,40]
    color[new & np.isin(take,[BG,LINE])]=[236,56,53]
    color[take==IGNORE]=[62,62,62]
    attrs=[("float",k) for k in ("x","y","z")]+[("uchar",k) for k in ("red","green","blue")]
    attrs += [("uint","orig_idx")]+[("uchar",k) for k in ("v5_label","competition_label","fine_label","v5_provenance","rejected")]
    header=["ply","format binary_little_endian 1.0","comment original_xyz = stored_xyz + offset",
            "comment offset "+" ".join(map(str,origin)),f"element vertex {len(view)}",
            *(f"property {t} {k}" for t,k in attrs),"end_header"]
    with path.open("xb") as f:
        f.write(("\n".join(header)+"\n").encode("ascii"))
        data.tofile(f)
    return dict(file=path.name,offset_xyz=origin.tolist(),vertices=len(view),
                true_line_rejected=int((denied & (take==LINE)).sum()),
                true_tower_rejected=int((denied & (take==TOWER)).sum()))


def load_for_evaluation(sid, target, record, fine_sha, cfg):
    npz=target/f"{sid}_competition.npz"
    assert sha(npz)==record["sha256"]
    xyz,coarse,_,replayed,src=load_points(sid)
    fine_path=v5.FINE/f"{sid}.h5"
    assert sha(fine_path)==fine_sha
    truth=read_truth(sid,xyz,coarse)
    coordinates=[]
    with np.load(npz,allow_pickle=False) as z:
        idx=z["orig_idx"]
        base=z["v5_prediction"]
        assert np.array_equal(base,replayed) and np.array_equal(src,z["v5_provenance"])
        assert np.all(np.diff(idx)>0) and np.all(coarse[idx]==200700) and np.all(base[idx]==IGNORE)
        fields={k:z[k] for k in z.files if k not in ("orig_idx","v5_prediction","v5_provenance","visualize_orig_idx",
                                                     "tower_seed_orig_idx","line_seed_orig_idx")}
        masks=fields["selection_masks"]
        for m in masks.reshape(-1,len(idx)):
            pred=apply_tower(base,idx[m])
            assert np.array_equal(pred[base!=IGNORE],base[base!=IGNORE])
        viz=cfg["visualization"]
        if viz["scene"]==sid:
            j=cfg["lambdas"].index(viz["lambda"])
            k=cfg["distance_multipliers"].index(viz["distance_multiplier"])
            for i,name in enumerate(("dc","dhc")):
                f=target/f"{sid}_{name}_lambda_{viz['lambda']:g}.ply"
                info=export_visual(f,xyz,idx,truth,base,src,z["visualize_orig_idx"],fields["base_masks"][i,k],masks[i,j,k],viz)
                coordinates.append(dict(scene=sid,group=name.upper(),lambda_value=viz["lambda"],**info))
    return dict(scene=sid,fields=fields,truth=truth[idx],baseline=confusion(truth,base),raw=counts(base)),coordinates


def check_reproduction(metrics, data, rows, reference, target):
    fields=("new_total","new_tower","new_background","new_line","new_human_ignore","tower_tp","tower_fp","tower_fn",
            "tower_precision","tower_recall","tower_f1","tower_iou","line_tp","line_fp","line_fn","line_metrics_unchanged")
    old=[r for r in read_csv(reference/"per_scene_metrics.csv") if r["group"] in ("V5","D","DH")]
    index={(r["scene"],r["group"],float(r["multiplier"])):r for r in metrics if r["group"] in ("V5","D","DH")}
    assert len(old)==27
    for a in old:
        b=index[(a["scene"],a["group"],float(a["multiplier"]))]
        assert all(("" if b[k] is None else str(b[k]))==a[k] for k in fields),(a,b)
    zero=[r for r in metrics if r["group"] in ("DC","DHC") and r["lambda_value"]==0 and r["scene"]!="ALL_DEV"]
    assert len(zero)==24
    for z in zero:
        b=index[(z["scene"],z["corresponding_baseline"],z["multiplier"])]
        assert all(z[k]==b[k] for k in fields)
    assert data["truth"].size==7846
    assert all(r["line_metrics_unchanged"] for r in metrics)
    write_json(target/"baseline_reproduction.json",dict(status="PASS",tasp1_reference=str(reference),
               scenes=rows, archived_rows_exact=len(old),competing_zero_rows_exact=len(zero),
               exact_candidate_index_count=len(data["truth"]),baseline_masks_exact=True,
               lambda0_masks_exact=True,lambda0_original_rank=True,pointwise_protection=True,
               line_metrics_unchanged=True,precise_labels_used_after_freeze=True))


def report(out, cfg, metrics, cover, discrim, match_r, vert):
    def pct(v):
        return "—" if v is None else f"{v:.2%}"
    info=[r for r in cover if r["scene"]=="ALL_DEV"]
    all_cover=next(r for r in info if r["truth_group"]=="all_candidates")
    line_cover=next(r for r in info if r["truth_group"]=="Line")
    lines=["# TASP-1C · 塔线竞争关联", "",
           "保留 TASP-1 候选和固定种子，在三个开发场景完成预测冻结后读取精标。D、DH 全部四档和对应的零竞争掩码逐点复现。", "",
           f"候选 {all_cover['candidates']:,} 点，有效双类证据 {all_cover['both_evidence']:,} 点。"
           f"{line_cover['candidates']:,} 个真实 Line 候选中 {line_cover['line_unknown']:,} 个缺少有效 Line 证据。", "",
           "## 塔线区分度", "",
           "| 特征 | 正负有效样本 | ROC-AUC | AP | 有效正类占比 |",
           "|---|---:|---:|---:|---:|"]
    for r in discrim:
        if r["scene"]=="ALL_DEV" and r["scope"]=="all_eligible" and r["comparison"]=="Tower_vs_Line" and (
            r["feature"] in ("tower_score","line_distance_normalized","line_score_effective","line_orthogonal_m","line_angle_deg")
            or r["feature"].startswith("competition_")):
            auc,ap=(f"{r[k]:.4f}" if r[k] is not None else "—" for k in ("roc_auc","average_precision"))
            lines.append(f"| {r['feature']} | {r['valid_positive']:,} / {r['valid_negative']:,} | {auc} | {ap} | {pct(r['valid_prevalence'])} |")
    last=cfg["distance_multipliers"][-1]
    lines += ["","## 固定最大距离档","",
              "| 组 | λ | 真 Tower | 真 Line 误报 | Background 误报 | 新增 P | 最终 Tower P / R / F1 / IoU |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for r in metrics:
        if r["scene"]=="ALL_DEV" and r["multiplier"]==last:
            tower=" / ".join(pct(r[f"tower_{k}"]) for k in ("precision","recall","f1","iou"))
            lines.append(f"| {r['group']} | {r['lambda_value']:g} | {r['new_tower']:,} | {r['new_line']:,} | "
                         f"{r['new_background']:,} | {pct(r['new_valid_precision'])} | {tower} |")
    lines += ["", "## 同召回比较及下方表现", "",
              "同比例匹配共同可达新增真阳性，使用各组固定可选集合内的分数前缀。仅作离线比较。", ""]
    for family in ("distance_family", "height_family"):
        groups=[r for r in match_r if r["scene"]=="ALL_DEV" and r["match_family"]==family
                and r["fraction"]==1. and r["defined"] and (r["group"] in ("D","DH") or r["lambda_value"]>0)]
        if groups:
            row="，".join(f"{r['group']} λ={r['lambda_value']:g} 的新增 Line 误报 {r['new_line']}" for r in groups)
            lines.append(f"- {family} 在共同新增 TP {groups[0]['target_added_tp']:,} 时，{row}。")
    lines += ["", "| 组 | λ | 下方新增 Tower | 下方新增 Line 误报 | 下方新增 P | 下方恢复率 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in vert:
        if (r["scene"],r["multiplier"],r["vertical_position"],r["line_evidence_scope"])==("ALL_DEV",last,"below","all"):
            lines.append(f"| {r['group']} | {r['lambda_value']:g} | {r['added_tower']} | {r['added_line']} | "
                         f"{pct(r['added_precision'])} | {pct(r['tower_recovery'])} |")
    lines += ["", "[基线复现](baseline_reproduction.json) · [分场景证据覆盖](competition_coverage.csv) · "
              "[两种区分度](tower_vs_line_discriminability.csv) · [全部固定档](propagation_metrics.csv)",
              "[同召回](matched_recall_comparison.csv) · [同新增量](matched_added_count_comparison.csv) · "
              "[实际拒绝](rejected_candidate_statistics.csv) · [1116 分量](seed_component_competition.csv)",
              "[向下传播](vertical_direction_statistics.csv) · [传播 PR](figures/competition_precision_recall.png) · "
              "[下方统计图](figures/below_seed_propagation.png)"]
    with (out/"summary.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check",action="store_true")
    args=parser.parse_args()
    cfg=read_json(HERE/"config.json")
    assert cmp_cfg(cfg)
    simulation(cfg)
    if args.self_check:
        return
    p0,p1,r1,saved,manifest=frozen_inputs(cfg)
    rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out,target=OUT/rid,DATA/rid
    out.mkdir(parents=True,exist_ok=False)
    target.mkdir(parents=True,exist_ok=False)
    began=perf_counter()
    print(f"TASP-1C 运行编号 {rid}",flush=True)
    try:
        write_json(out/"config.json",dict(**cfg,**manifest,run_id=rid,python=sys.executable,
                   versions=dict(python=platform.python_version(),numpy=np.__version__),
                   git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                   output_local=str(target),development_only=True, propagation_iterations=1,test_data_used=False))
        records=[predict(s,p0,p1,saved,target,cfg) for s in SCENES]
        write_json(out/"prediction_freeze.json",dict(all_predictions_frozen=True,precise_labels_opened=False,scenes=records))
        fine=read_json(r1/"baseline_reproduction.json")["precise_labels_sha256"]
        assert all(sha(Path(r["path"]))==r["sha256"] for r in records)
        items,offsets=[],[]
        for r in records:
            s=r["scene"]
            item,positions=load_for_evaluation(s,target,r,fine[s],cfg)
            items.append(item)
            offsets.extend(positions)
        full=combine(items)
        metrics,rejection,vert,seed=fixed_evaluation([*items,full],cfg)
        check_reproduction(metrics,full,records,r1,out)
        stats,disc,cover=feature_analysis([*items,full],cfg)
        match_r,match_n=matching([*items,full],cfg)
        add=[{k:v for k,v in r.items() if k in ("scene","group","lambda_value","multiplier","coverage_delta",
             "corresponding_baseline_total","selected_unknown","selected_with_line_evidence") or k.startswith(("new_","eligible_"))} for r in metrics]
        tables={"competition_feature_statistics":stats,"tower_vs_line_discriminability":disc,
                "competition_coverage":cover,"propagation_metrics":metrics,"added_label_statistics":add,
                "matched_recall_comparison":match_r,"matched_added_count_comparison":match_n,
                "vertical_direction_statistics":vert,"rejected_candidate_statistics":rejection,
                "seed_component_competition":seed}
        for name,rows in tables.items():
            write_csv(out/f"{name}.csv",rows)
        plots(out/"figures",full,vert,cfg)
        write_json(target/"ply_offsets.json",offsets)
        report(out,cfg,metrics,cover,disc,match_r,vert)
        write_json(out/"result.json",dict(status="PASS",experiment=str(out),local_data=str(target),development_only=True,
                    candidate_count=len(full["truth"]),line_evidence_count=int(full["fields"]["line_evidence"].sum()),
                    d_dh_masks_exact=True,lambda0_exact=True,line_protected=True,network_trained=False,
                    test_data_used=False,training_data_generated=False,wall_seconds=perf_counter()-began,peak_rss_mib=memory_mib()))
        print(f"TASP-1C 完成 {out}",flush=True)
    except Exception as exc:
        write_json(out/"result.json",dict(status="FAIL",error=repr(exc)))
        raise


if __name__=="__main__":
    main()
