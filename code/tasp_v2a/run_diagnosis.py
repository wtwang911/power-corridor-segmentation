"""冻结导线候选、方向图与证据，再对三个开发场景读取精标。"""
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
for library in ("tasp_v0","tasp_v1"):
    sys.path.insert(0,str(HERE.parent/library))
from inspect_data import ROOT,SCENES,SOURCE,load_points,read_json,read_truth,sha,v5,write_csv,write_json
from evaluate_propagation import memory_mib,ratio

from build_directional_graph import graph,radius_for
from evaluate_line_evidence import EVIDENCE,GN,evidence_eval,figures,scene_statistics
from extract_line_candidates import extract
from extract_local_directions import local_directions
from inspect_line_components import evidence,inspect

EXP=ROOT/"experiments/tasp_v2a/line_seed_discovery"
DATA=ROOT/"data/processed/tasp_v2a"


def reference(cfg):
    assert tuple(cfg["scenes"])==SCENES
    v0=ROOT/"experiments/tasp_v0/diagnosis"/cfg["tasp0_run"]
    v1c=ROOT/"experiments/tasp_v1c/tower_line_competition"/cfg["tasp1c_run"]
    p0=ROOT/"data/processed/tasp_v0"/cfg["tasp0_run"]
    p1c=ROOT/"data/processed/tasp_v1c"/cfg["tasp1c_run"]
    old=read_json(v0/"config.json")
    old1=read_json(v1c/"config.json")
    assert old["dataset_version"]==old1["data_version"]==cfg["data_version"]
    assert read_json(v0/"baseline_reproduction.json")["status"]==read_json(v1c/"result.json")["status"]=="PASS"
    assert not old["test_data_used"] and not old1["test_data_used"]
    assert old1["line_distance_limit_sigma"]==cfg["evidence"]["near_sigma_multiplier"]
    assert old1["line_orthogonal_limit_sigma"]==cfg["evidence"]["orthogonal_sigma_multiplier"]
    assert old["line_fit"]["extension_m"]==cfg["evidence"]["extension_m"]
    assert [cfg["v5_strict"][k] for k in ("linearity_min","planarity_max","verticality_max")]==[
        v5.CONFIG[k] for k in ("linearity_line_min","planarity_line_max","verticality_line_max")]
    split=read_json(v5.SPLITS/"split_manifest.json")
    assert SCENES==tuple(split["splits"]["val"])
    assert not set(SCENES)&(set(split["splits"]["test"])|set(split["splits"]["train"]))
    freeze=read_json(v1c/"prediction_freeze.json")
    assert freeze["all_predictions_frozen"] and not freeze["precise_labels_opened"]
    digests={k:v for k,v in old["inputs_sha256"].items() if not k.startswith("data/processed/fine_labeled_v1/")}
    for r in freeze["scenes"]:
        assert r["scene"] in SCENES and r["path"]==str(p1c/f'{r["scene"]}_competition.npz')
        digests[str(Path(r["path"]).relative_to(ROOT))]=r["sha256"]
    for sid in SCENES:
        for suffix in ("seed_components.npz","geometry.json"):
            name=str((p0/f"{sid}_{suffix}").relative_to(ROOT))
            digests[name]=old1["inputs_sha256"][name]
    for path in (v0/"config.json",v0/"baseline_reproduction.json",v1c/"config.json",v1c/"prediction_freeze.json",
                 v1c/"competition_coverage.csv",v1c/"baseline_reproduction.json"):
        digests[str(path.relative_to(ROOT))]=sha(path)
    assert all(sha(ROOT/k)==v for k,v in digests.items())
    locked=dict(input_sha256=digests,preset_sha256=sha(HERE/"config.json"),
                script_sha256={p.name:sha(p) for p in sorted(HERE.glob("*.py"))})
    return p0,p1c,old,locked


def self_check(cfg):
    gcfg=cfg["graph"]
    xs=np.arange(24)*.15
    a=np.c_[xs,np.zeros((len(xs),2))]
    b=a+[0,.58,0]
    flat=np.r_[a,b]
    d=np.tile([1.,0,0],(len(flat),1))
    pair=graph(flat,d,np.ones(len(flat),bool),.67,gcfg)
    assert np.unique(pair["labels"][0]).size==np.unique(pair["labels"][1]).size==1
    assert np.unique(pair["labels"][2]).size==2
    assert pair["edge_masks"][2].sum()<pair["edge_masks"][1].sum()
    # 局部方向允许细曲线在实际距离内接过短缺口。
    x=np.r_[np.arange(8)*.14,1.50+np.arange(8)*.14]
    curve=np.c_[x,np.zeros(len(x)),.05*x**2]
    u=np.c_[np.ones(len(x)),np.zeros(len(x)),.1*x]
    u/=np.linalg.norm(u,axis=1)[:,None]
    curved=graph(curve,u,np.ones(len(x),bool),.65,gcfg)
    assert np.unique(curved["labels"][2]).size==1
    # 垂直接触的塔及相邻垂直于线路的建筑边缘只应进入距离图。
    vertical=np.c_[np.full(10,1.35),np.zeros(10),np.arange(1,11)*.15]
    building=np.c_[np.full(10,2.40),np.arange(1,11)*.15,np.full(10,.1)]
    joined=np.r_[a,vertical,building]
    axes=np.r_[np.tile([1.,0,0],(len(a),1)),np.tile([0.,0,1],(10,1)),np.tile([0.,1,0],(10,1))]
    joint=graph(joined,axes,np.ones(len(joined),bool),.54,gcfg)
    assert len(np.unique(joint["labels"][0]))==1 and len(np.unique(joint["labels"][2]))==3
    # 重复坐标保留索引，去除零长度边；全等点产生未知方向。
    geom=local_directions(np.zeros((80,3)),np.array([0,12]),cfg["scales"],cfg["pca"])
    assert not geom["reliable"].any() and geom["duplicate_neighbor"].all()
    dup=graph(np.r_[a[:2],a[:1]],np.array([[1.,0,0],[1.,0,0],[np.nan,np.nan,np.nan]]),
              np.array([True,True,False]),.22,gcfg)
    assert dup["zero_distance_edges"]==1 and np.unique(dup["labels"][2]).size==2
    # 无原始种子线路仍应具有合格片段，并在对自身查询时排除自身行。
    idx=np.arange(len(a))
    result=inspect("mock","G3",a,idx,np.full(len(a),200900),np.tile([1.,0,0],(len(a),1)),
                   np.ones(len(a),bool),np.zeros(len(a),int),np.zeros(len(a),bool),np.full(len(a),-1),
                   np.empty((0,3)),100.,.6,cfg["components"])
    assert result["qualified"].all() and result["independent"].all()
    joined=evidence(a,idx,np.zeros(len(a),int),result["anchors"],result["members"],idx,.6,.5,
                    cfg["components"],cfg["evidence"])
    assert joined["valid"].all() and not np.any(joined["anchor_orig_idx"]==idx)
    print("模拟验收通过：平行导线、断续曲线、垂直塔、建筑边缘、独立线、重复及退化方向",flush=True)


def save_npz(path, values):
    with path.open("xb") as f:
        np.savez_compressed(f,**values)


def stage_scene(sid, folder, p0,p1c,cfg):
    started=perf_counter()
    xyz,coarse,c=extract(sid,cfg)
    idx=c["orig_idx"]
    points=xyz[idx]
    base=read_json(p0/f"{sid}_geometry.json")
    assert not base["fine_labels_used"] and base["outputs_use_raw_indices"]
    sigma=next(r["radius_m"] for r in base["seed_stats"] if r["kind"]=="line")
    with np.load(p0/f"{sid}_seed_components.npz",allow_pickle=False) as z:
        seed,prov,ids=(z[k] for k in ("orig_idx","provenance","component"))
    assert np.array_equal(c["v5_provenance"][seed],prov)
    line=prov==SOURCE["Line_seed"]
    assert np.array_equal(idx[c["old_seed"]],seed[line])
    old_labels=np.full(len(idx),-1,dtype=np.int64)
    old_labels[c["old_seed"]]=ids[line]
    assert len(np.unique(old_labels[c["old_seed"]]))==sum(r["kind"]=="line" for r in base["components"])
    with np.load(p1c/f"{sid}_competition.npz",allow_pickle=False) as z:
        fixed={k:z[k] for k in ("orig_idx","line_evidence","line_distance_normalized","line_score_effective","base_masks","vertical")}
        assert np.array_equal(c["v5_prediction"],z["v5_prediction"]) and np.array_equal(c["v5_provenance"],z["v5_provenance"])
    qidx=fixed["orig_idx"]
    assert np.all(np.diff(qidx)>0) and np.all(coarse[qidx]==200700) and np.all(c["v5_prediction"][qidx]==255)
    out_e={k:fixed[k] for k in ("orig_idx","line_evidence","line_distance_normalized","line_score_effective")}
    out_e["down_d"]=fixed["base_masks"][0,-1]&(fixed["vertical"]<0)
    dirs=local_directions(xyz,idx,cfg["scales"],cfg["pca"])
    radius,near,tree=radius_for(points,sigma,cfg["graph"])
    g=graph(points,dirs["primary_direction"],dirs["reliable"],radius,cfg["graph"],tree)
    g["labels"]=np.vstack([old_labels,g["labels"]])
    g["orig_idx"]=idx
    diag=float(np.linalg.norm(np.ptp(xyz[:,:2],axis=0)))
    towers=xyz[seed[prov==SOURCE["Tower_seed"]]]
    grouped=[]
    for i,group in enumerate(GN):
        label=g["labels"][i]
        info=inspect(sid,group,points,idx,coarse[idx],dirs["primary_direction"],dirs["reliable"],label,
                     c["old_seed"],old_labels,towers,diag,radius,cfg["components"])
        grouped.append(info)
        if i:
            e=evidence(xyz,idx,label,info["anchors"],info["members"],qidx,radius,sigma,cfg["components"],cfg["evidence"])
            out_e.update({group+"_"+k:v for k,v in e.items()})
            if group=="G3":
                e=evidence(xyz,idx,label,info["anchors"]&info["independent"],info["members"],
                           qidx,radius,sigma,cfg["components"],cfg["evidence"])
                out_e.update({"G3_independent_"+k:v for k,v in e.items()})
    for name in ("anchors","qualified","independent"):
        g[name]=np.stack([d[name] for d in grouped])
    rows=[r for group in grouped for r in group["rows"]]
    paths=[]
    for name,fields in (("candidates",c),("directions",dirs),("graphs",g),("line_evidence",out_e)):
        p=folder/f"{sid}_{name}.npz"
        save_npz(p,fields)
        paths.append(p)
    rowfile=folder/f"{sid}_components.json"
    write_json(rowfile,rows)
    paths.append(rowfile)
    details={}
    for i,name in enumerate(GN):
        comp=grouped[i]["rows"]
        details[name]={"components":len(comp),"qualified":sum(r["qualified"] for r in comp),
                       "independent_qualified":sum(r["qualified"] and not r["contains_old_seed"] for r in comp),
                       "broad":sum(r["possible_parallel_or_broad"] for r in comp),
                       "scene_spanning":sum(r["scene_spanning"] for r in comp),
                       "largest_span_xy_m":max((r["span_xy_m"] for r in comp),default=0.),
                       "largest_accepted_span_xy_m":max((r["span_xy_m"] for r in comp if r["qualified"]),default=0.)}
    print(f"{sid} 几何冻结：候选 {len(idx):,}，G1–G3 边 {g['edge_masks'].sum(axis=1).tolist()}，"
          f"合格分量 {[details[x]['qualified'] for x in GN]}，峰值驻留内存 {memory_mib():.1f} MiB",flush=True)
    statement=dict(scene=sid,candidates=len(idx),old_line_seeds=int(c["old_seed"].sum()),line_sigma_m=sigma,
                   graph_radius_m=radius,scene_diagonal_m=diag,positive_candidate_nn_median_m=near,
                   reliable_direction=int(dirs["reliable"].sum()),edge_counts=g["edge_masks"].sum(axis=1).tolist(),
                   duplicate_zero_edges=g["zero_distance_edges"],structures=details,fixed_candidates=len(qidx),
                   old_evidence=int(out_e["line_evidence"].sum()),
                   new_evidence={name:int(out_e[name+"_valid"].sum()) for name in EVIDENCE},
                   geometry_outputs_sha256={str(p):sha(p) for p in paths},fine_labels_opened=False,
                   elapsed_seconds=perf_counter()-started,peak_rss_mib=memory_mib())
    return statement


def read_npz(path, keys=None):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (keys if keys is not None else f.files)}


def pilot_figure(out,folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    xyz,_,_,_,_=load_points("1116")
    g=read_npz(folder/"1116_graphs.npz",("orig_idx","labels","qualified"))
    points=xyz[g["orig_idx"]]
    points=points-points.min(axis=0)
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout="constrained",sharex=True,sharey=True)
    for j,ax in enumerate(axes,1):
        valid=g["qualified"][j]
        ax.scatter(points[~valid,0],points[~valid,1],s=.25,c="#b9b9b9")
        ax.scatter(points[valid,0],points[valid,1],s=1,c=g["labels"][j,valid]%19,cmap="tab20")
        ax.set(title=GN[j]+" · qualified fragments",xlabel="Local X (m)",ylabel="Local Y (m)",aspect="equal")
    fig.savefig(out/"pilot_1116_graphs.png",dpi=150)
    plt.close(fig)


def cloud(path, xyz, idx, colors, labels, flags):
    offset=xyz[idx[0]].astype(float) if len(idx) else np.zeros(3)
    points=np.empty(len(idx),dtype=[("xyz","<f4",3),("rgb","u1",3),("orig_idx","<u4"),
                                   ("component","<i4"),("qualified","u1")])
    points["xyz"]=xyz[idx].astype(float)-offset
    points["rgb"],points["orig_idx"],points["component"],points["qualified"]=colors,idx,labels,flags
    header=["ply","format binary_little_endian 1.0","comment original_xyz = stored_xyz + offset",
            "comment offset "+" ".join(map(str,offset)),f"element vertex {len(points)}",
            "property float x","property float y","property float z","property uchar red","property uchar green",
            "property uchar blue","property uint orig_idx","property int component","property uchar qualified","end_header"]
    with path.open("xb") as f:
        f.write(("\n".join(header)+"\n").encode("ascii"))
        points.tofile(f)
    return dict(file=path.name,vertices=len(idx),offset_xyz=offset.tolist())


def visualize(sid, folder, xyz, truth, c, g):
    from scipy.spatial import cKDTree
    idx=c["orig_idx"]
    rng=np.random.default_rng(0)
    exports=[]
    for i,group in enumerate(GN[1:],1):
        label=g["labels"][i]
        palette=rng.integers(38,243,(int(label.max())+1,3),dtype=np.uint8)
        exports.append(cloud(folder/f"{sid}_{group.lower()}_components.ply",xyz,idx,palette[label],label,g["qualified"][i]))
    # 以线候选附近的规则稀疏采样提供原始背景语境，并保留所有未覆盖真导线。
    sample=np.arange(0,len(xyz),128)
    rr=cKDTree(xyz[idx]).query(xyz[sample],distance_upper_bound=2.)[0]
    local=np.union1d(np.union1d(idx,sample[np.isfinite(rr)]),np.flatnonzero(truth==2))
    positions=np.searchsorted(local,idx)
    qualified=np.zeros(len(local),bool)
    labels=np.full(len(local),-1,dtype=np.int32)
    old=np.zeros(len(local),bool)
    qualified[positions]=g["qualified"][3]
    labels[positions]=g["labels"][3]
    old[positions]=c["old_seed"]
    gt=truth[local]
    rgb=np.full((len(local),3),148,dtype=np.uint8)
    rgb[gt==255]=[70,70,70]
    rgb[(gt==2)&~qualified&~old]=[248,216,35]
    rgb[qualified&(gt==2)]=[40,198,85]
    rgb[qualified&(gt==0)]=[236,56,49]
    rgb[qualified&(gt==1)]=[248,136,31]
    rgb[old]=[49,106,243]
    exports.append(cloud(folder/f"{sid}_g3_findings.ply",xyz,local,rgb,labels,qualified))
    return exports


def final_evaluation(out,folder,records,old,cfg):
    # 任何精标被打开前，对三场景候选、方向、图和关联文件统一核对。
    assert all(not r["fine_labels_opened"] for r in records)
    assert all(sha(Path(p))==h for r in records for p,h in r["geometry_outputs_sha256"].items())
    write_json(out/"prediction_freeze.json",dict(geometry_and_evidence_frozen=True,precise_labels_opened=False,scenes=records))
    generation,graphs,components,new,queries,exports=[],[],[],[],[],[]
    exact_metrics=[]
    for sid in SCENES:
        xyz,coarse,_,pred,prov=load_points(sid)
        file=v5.FINE/f"{sid}.h5"
        assert sha(file)==old["inputs_sha256"][str(file.relative_to(ROOT))]
        truth=read_truth(sid,xyz,coarse)
        exact_metrics.extend(v5.evaluate(sid,"full_scene",truth,pred))
        c=read_npz(folder/f"{sid}_candidates.npz")
        g=read_npz(folder/f"{sid}_graphs.npz",("orig_idx","labels","qualified","independent","pair","edge_masks"))
        assert np.array_equal(c["orig_idx"],g["orig_idx"]) and np.array_equal(c["v5_prediction"],pred)
        assert np.array_equal(c["v5_provenance"],prov)
        stats=read_json(folder/f"{sid}_components.json")
        gen,gr,cp,disc=scene_statistics(sid,truth,coarse,c,g,stats,cfg)
        generation.extend(gen)
        graphs.extend(gr)
        components.extend(cp)
        new.extend(disc)
        d=read_npz(folder/f"{sid}_line_evidence.npz")
        take=truth[d["orig_idx"]]
        d.update(scene=sid,truth=take,downline=(take==2)&d["down_d"])
        queries.append(d)
        exports.extend(dict(scene=sid,**r) for r in visualize(sid,folder,xyz,truth,c,g))
    pooled={k:np.concatenate([d[k] for d in queries]) for k in queries[0] if k!="scene"}
    pooled["scene"]="ALL_DEV"
    assert len(pooled["truth"])==7846 and int((pooled["truth"]==2).sum())==1595 and int((pooled["truth"]==1).sum())==5575
    old_valid=pooled["line_evidence"]
    assert (int(old_valid.sum()),int((old_valid&(pooled["truth"]==2)).sum()),
            int((old_valid&(pooled["truth"]==1)).sum()))==(309,70,148)
    assert int(pooled["downline"].sum())==233 and int((pooled["downline"]&old_valid).sum())==11
    expected={"Tower":[17775,4362,6512],"Line":[48058,847,10578]}
    got={cls:[sum(r[k] for r in exact_metrics if r["class"]==cls) for k in ("tp","fp","fn")] for cls in expected}
    assert expected==got
    cover,disc=evidence_eval([*queries,pooled])
    execution=[]
    for r in records:
        s=r["scene"]
        selected=[x for x in graphs if x["scene"]==s and x["source_scope"]=="all"]
        execution.append({**{k:r[k] for k in ("scene","candidates","old_line_seeds","line_sigma_m","graph_radius_m",
                            "reliable_direction","elapsed_seconds","peak_rss_mib","fixed_candidates","old_evidence")},
                          **{f'{x["group"]}_{k}':x[k] for x in selected for k in
                             ("components","qualified_components","independent_qualified_components","independent_line")},
                          **{f"{k}_candidate_evidence":v for k,v in r["new_evidence"].items()}})
    tables={"candidate_generation_statistics":generation,"line_component_statistics":components,
            "graph_ablation_metrics":graphs,"new_seed_precision_recall":new,
            "line_evidence_coverage_comparison":cover,"tower_vs_line_discriminability":disc,"scene_summary":execution}
    for name,rows in tables.items():
        write_csv(out/f"{name}.csv",rows)
    write_json(folder/"ply_offsets.json",exports)
    write_json(out/"baseline_reproduction.json",dict(status="PASS",line_seed_rule_exact=True,v5_full_scene_tower_line=got,
        reference_v0_components_exact=True,v1c_candidate_count=7846,old_line_evidence_summary={"all":309,"true_line":70,
        "true_tower":148,"downward_false_line":11},fixed_candidate_true_counts={"tower":5575,"line":1595},
        baseline_old_capacity_downward=233,precise_labels_opened_after_freeze=True))
    figures(out/"figures",graphs,new,cover)
    return generation,graphs,new,cover,disc


def summary(out,folder,gen,gr,new,cover,disc):
    def pct(v):
        return "—" if v is None else f"{v:.2%}"
    lines=["# TASP-2A · 导线种子发现与方向图诊断","",
           "开发场景为 0923、1116、2428。宽松候选、完整场景 PCA、方向图和对固定 Tower 候选的关联均在精标读取前冻结。V5 Line seed 规则及旧证据计数精确复核。","",
           "## 宽松候选来源","",
           "| 场景 | 来源 | 候选 | 真 Line | 真 Background | 真 Tower | Precision | 场景 Recall |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in gen:
        if r["rule"] not in ("strict_K64","loose_union"):
            continue
        lines.append(f"| {r['scene']} | {r['source']} | {r['points']:,} | {r['true_line']:,} | {r['true_background']:,} | "
                     f"{r['true_tower']:,} | {pct(r['precision'])} | {pct(r['scene_line_recall'])} |")
    lines.extend(["","## 合格无旧种子片段","",
                  "| 场景 | 图 | 点数 | 恢复漏导线 | 真 Background | 真 Tower | Precision |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for r in new:
        if r["source_scope"]=="all" and r["selection"]=="qualified_seed_free":
            lines.append(f"| {r['scene']} | {r['group']} | {r['points']:,} | {r['missed_line_recovered']:,} | "
                         f"{r['true_background']:,} | {r['true_tower']:,} | {pct(r['precision'])} |")
    lines.extend(["","## 固定 TASP-1C 候选的证据覆盖","",
                  "| 关联图 | 分组 | 旧 | 新 | 新增 | 旧或新 |",
                  "|---|---|---:|---:|---:|---:|"])
    for r in cover:
        if r["scene"]=="ALL_DEV":
            lines.append(f"| {r['group']} | {r['scope']} | {r['old_evidence']:,} | {r['new_evidence']:,} | "
                         f"{r['gained']:,} | {pct(r['old_or_new_coverage'])} |")
    lines.extend(["","区分度表分别报告固定候选整体与新旧证据同时有效的配对样本。"
                  "每项均包含有效正负样本数及 AP 基准占比。分类精标支持点级评价，实际物理导线的身份与连接仍待检查。","",
                  "[候选分布](candidate_generation_statistics.csv) · [分量明细](line_component_statistics.csv) · [图消融](graph_ablation_metrics.csv)",
                  "[独立种子](new_seed_precision_recall.csv) · [关联覆盖](line_evidence_coverage_comparison.csv) · [AUC 和 AP](tower_vs_line_discriminability.csv)",
                  "[片段图](figures/fragment_ablation.png) · [独立发现图](figures/seed_free_discovery.png) · [旧新覆盖图](figures/line_evidence_coverage.png)",
                  f"逐点候选、PCA、稀疏图、关联及带原始索引的 PLY 位于 {folder}。"])
    with (out/"summary.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("self-check","pilot","finish"),required=True)
    p.add_argument("--run-id")
    args=p.parse_args()
    cfg=read_json(HERE/"config.json")
    if args.stage=="self-check":
        self_check(cfg)
        return
    p0,p1c,old,locked=reference(cfg)
    started=perf_counter()
    if args.stage=="pilot":
        assert args.run_id is None
        rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        out,folder=EXP/rid,DATA/rid
        out.mkdir(parents=True,exist_ok=False)
        folder.mkdir(parents=True,exist_ok=False)
        print(f"TASP-2A 运行编号 {rid}",flush=True)
        try:
            self_check(cfg)
            write_json(out/"config.json",dict(**cfg,**locked,run_id=rid,python=sys.executable,
                       python_version=platform.python_version(),numpy_version=np.__version__,local_data=str(folder),
                       git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                       development_only=True,test_data_used=False))
            pilot=stage_scene(cfg["pilot_scene"],folder,p0,p1c,cfg)
            pilot_figure(out,folder)
            write_json(out/"pilot_check.json",dict(status="READY_FOR_GEOMETRIC_REVIEW",simulation_pass=True,**pilot))
            print(f"1116 试跑完成。检查后继续 --stage finish --run-id {rid}",flush=True)
        except Exception as exc:
            write_json(out/"result.json",dict(status="FAIL",stage="pilot",error=repr(exc)))
            raise
    else:
        assert args.run_id and args.run_id==Path(args.run_id).name
        out,folder=EXP/args.run_id,DATA/args.run_id
        saved=read_json(out/"config.json")
        pilot=read_json(out/"pilot_check.json")
        assert pilot["status"]=="READY_FOR_GEOMETRIC_REVIEW" and not pilot["fine_labels_opened"]
        assert all(saved[k]==v for k,v in locked.items()) and not (out/"result.json").exists()
        try:
            records=[pilot]
            for sid in SCENES:
                if sid!=cfg["pilot_scene"]:
                    records.append(stage_scene(sid,folder,p0,p1c,cfg))
            gen,gr,new,cover,disc=final_evaluation(out,folder,records,old,cfg)
            summary(out,folder,gen,gr,new,cover,disc)
            write_json(out/"result.json",dict(status="PASS",experiment=str(out),local_data=str(folder),v5_line_seed_exact=True,
                       fixed_query_indices_preserved=True,precise_labels_opened_after_freeze=True,development_only=True,
                       test_data_used=False,training_data_generated=False,tower_competition_rerun=False,
                       model_training=False,wall_seconds_finish=perf_counter()-started,
                       peak_rss_mib=max(memory_mib(),*(r["peak_rss_mib"] for r in records))))
            print(f"TASP-2A 完成 {out}",flush=True)
        except Exception as exc:
            write_json(out/"result.json",dict(status="FAIL",stage="finish",error=repr(exc)))
            raise


if __name__=="__main__":
    main()
