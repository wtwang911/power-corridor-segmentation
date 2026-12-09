"""先冻结三个场景的片段、连接和证据，再读取精标作五范围比较。"""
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
from evaluate_propagation import memory_mib
from build_directional_graph import graph
from extract_local_directions import local_directions
from inspect_line_components import inspect
from run_diagnosis import cloud,read_npz,save_npz

from build_line_fragments import split_nodes
from build_fragment_graph import proposals
from merge_line_fragments import connect
from fit_local_line_models import associate,model
from evaluate_fragment_evidence import GROUPS,MODES,ablation,edge_rows,figures,fragment_rows,query_evaluation

OUT=ROOT/"experiments/tasp_v2b/line_fragment_reconstruction"
DATA=ROOT/"data/processed/tasp_v2b"


def references(cfg):
    a=ROOT/"experiments/tasp_v2a/line_seed_discovery"/cfg["baseline_2a"]
    c=ROOT/"experiments/tasp_v1c/tower_line_competition"/cfg["baseline_1c"]
    n=read_json(a/"config.json")
    assert cfg["version"]==n["data_version"] and set(cfg["scenes"])==set(n["scenes"])==set(SCENES)
    split=read_json(v5.SPLITS/"split_manifest.json")
    assert set(cfg["scenes"])==set(split["splits"]["val"])
    assert not set(SCENES)&(set(split["splits"]["train"])|set(split["splits"]["test"]))
    assert all(read_json(p/"result.json")["status"]=="PASS" for p in (a,c))
    prior=read_json(a/"baseline_reproduction.json")
    assert prior["v1c_candidate_count"]==7846 and prior["line_seed_rule_exact"]
    frozen=read_json(a/"prediction_freeze.json")
    assert frozen["geometry_and_evidence_frozen"] and not frozen["precise_labels_opened"]
    hashes=n["input_sha256"].copy()
    for path in (a/"config.json",a/"scene_summary.csv",a/"baseline_reproduction.json",a/"prediction_freeze.json",c/"prediction_freeze.json"):
        hashes[str(path.relative_to(ROOT))]=sha(path)
    for r in frozen["scenes"]:
        for p,d in r["geometry_outputs_sha256"].items():
            hashes[str(Path(p).relative_to(ROOT))]=d
    for name,d in n["script_sha256"].items():
        hashes[str((HERE.parent/"tasp_v2a"/name).relative_to(ROOT))]=d
    assert all(not k.startswith("data/processed/fine_labeled_v1/") for k in hashes)
    assert all(sha(ROOT/k)==d for k,d in hashes.items())
    return n,{r["scene"]:r for r in frozen["scenes"]},dict(input_sha256=hashes,preset_sha256=sha(HERE/"config.json"),
                     script_sha256={p.name:sha(p) for p in sorted(HERE.glob("*.py"))})


def simulate(cfg):
    x=np.arange(10)*.15
    wires=[np.c_[x,np.zeros((len(x),2))],np.c_[2+x,np.zeros((len(x),2))],
           np.c_[x,np.full(len(x),.50),np.zeros(len(x))],
           np.c_[np.full(len(x),2.65),x,np.full(len(x),.20)],
           np.c_[x+3,np.full(len(x),8.),np.zeros(len(x))],
           np.c_[x+5,np.full(len(x),8.),np.zeros(len(x))],
           np.c_[np.full(len(x),2.30),np.full(len(x),.25),x]]
    xyz=np.concatenate(wires)
    rel=np.ones(len(xyz),bool)
    seed=np.repeat([True]*4+[False,False,True],10)
    nodes=[]
    for i in range(len(wires)):
        ids=np.arange(i*10,(i+1)*10)
        fit=model(xyz,ids,rel,seed,cfg["fit"])
        assert fit["status"]=="valid" if i!=6 else fit["status"]=="missing_evidence"
        nodes.append(dict(node=i,members=ids.tolist(),source=200700,path="A" if seed[ids].any() else "B",fit=fit))
    edges=proposals(xyz,nodes,.95,cfg["merge"])
    assert any({e["left"],e["right"]}=={0,1} and e["allow_direction"] for e in edges)
    assert any({e["left"],e["right"]}=={0,2} and e["parallel_risk"] and not e["allow_direction"] for e in edges)
    assert any(3 in (e["left"],e["right"]) and not e["allow_direction"] for e in edges)
    recon=connect(xyz,nodes,edges,"F4",rel,seed,cfg["fit"])
    assert any(set(n["parents"])=={0,1} for n in recon)
    assert any(set(n["parents"])=={4,5} and n["path"]=="B" for n in recon)
    assert not any(6 in (e["left"],e["right"]) for e in edges)
    q=np.array([4])
    only=[nodes[0]]
    full=associate(xyz,only,q,.55,cfg["query"],False)
    leave=associate(xyz,only,q,.55,cfg["query"],True)
    ref=only[0].copy()
    ref["members"]=[i for i in ref["members"] if i!=4]
    ref["fit"]=model(xyz,np.asarray(ref["members"]),rel,seed,cfg["fit"])
    independent=associate(xyz,[ref],q,.55,cfg["query"],True)
    assert full["self_nearest"][0] and full["distance_m"][0]==0 and leave["distance_m"][0]>0
    assert not independent["construction_overlap"][0] and independent["support_orig_idx"][0]!=q[0]
    print("模拟验收通过：断线、近距平行线、塔斜撑、建筑边缘、无旧种子连接、三种自证口径",flush=True)


def reference_graph(sid,xyz,coarse,idx,seed,old_labels,q,radius,tower,a_cfg):
    # 从完整参考点云中移除全部固定查询行，再重算多尺度方向及 G3。
    raw_mask=np.ones(len(xyz),bool)
    raw_mask[q]=False
    eligible=raw_mask[idx]
    ii=idx[eligible]
    pos=np.cumsum(raw_mask)-1
    d=local_directions(xyz[raw_mask],pos[ii],a_cfg["scales"],a_cfg["pca"])
    g=graph(xyz[ii],d["primary_direction"],d["reliable"],radius,a_cfg["graph"])
    labels=g["labels"][2]
    diag=float(np.linalg.norm(np.ptp(xyz[raw_mask,:2],axis=0)))
    check=inspect(sid,"G3",xyz[ii],ii,coarse[ii],d["primary_direction"],d["reliable"],labels,seed[ii],
                  old_labels[eligible],tower,diag,radius,a_cfg["components"])
    reliable=np.zeros(len(xyz),bool)
    reliable[ii]=d["reliable"]
    assert not np.any(reliable[q]) and not np.isin(ii,q).any()
    return ii,labels,check["qualified"],g["pair"][g["edge_masks"][2]],reliable


def reconstructions(xyz,coarse,idx,g,reliable,seed,sid,q,a_cfg,radius,tower,cfg):
    f0=split_nodes(xyz,coarse,idx,g["labels"][0],g["labels"][0]>=0,None,seed,reliable,cfg["fit"])
    f1=split_nodes(xyz,coarse,idx,g["labels"][3],g["qualified"][3],g["pair"][g["edge_masks"][2]],seed,reliable,cfg["fit"])
    rr,label,accept,edge,ref_rel=reference_graph(sid,xyz,coarse,idx,seed,g["labels"][0],q,radius,tower,a_cfg)
    ref0=split_nodes(xyz,coarse,idx,g["labels"][0],g["labels"][0]>=0,None,seed,ref_rel,cfg["fit"])
    ref1=split_nodes(xyz,coarse,rr,label,accept,edge,seed,ref_rel,cfg["fit"])
    relation={}
    models={}
    search=float(np.clip(radius*cfg["merge"]["radius_factor"],*cfg["merge"]["radius_bounds_m"]))
    for kind,nodes,rel in (("full",f1,reliable),("reference",ref1,ref_rel)):
        rows=proposals(xyz,nodes,search,cfg["merge"])
        assembled={"F0":f0 if kind=="full" else ref0,"F1":nodes}
        for label in GROUPS[2:]:
            assembled[label]=connect(xyz,nodes,rows,label,rel,seed,cfg["fit"])
        relation[kind]=rows
        models[kind]=assembled
    assert not np.isin(np.array([i for n in f0+ref1 for i in n["members"]]),q).any()
    return models,relation,search


def inspect_queries(xyz,code,candidate_idx,old,models,sigma,cfg):
    out={k:old[k] for k in ("orig_idx","down_d")}
    out.update(old_valid=old["line_evidence"],old_score=old["line_score_effective"],
               v2a_g3_valid=old["G3_valid"],v2a_g3_score=old["G3_line_score"])
    q=old["orig_idx"]
    assert np.all(code[q]==200700)
    extra=dict(orig_idx=candidate_idx,raw_code=code[candidate_idx])
    for group in GROUPS:
        for path in ("A","B"):
            for mode in MODES:
                phase="reference" if mode=="reference" else "full"
                nodes=[n for n in models[phase][group] if n["source"]==200700 and n["path"]==path]
                fields=associate(xyz,nodes,q,sigma,cfg["query"],mode!="inclusive")
                if mode=="reference":
                    assert not fields["construction_overlap"].any() and not fields["self_nearest"].any()
                for name,values in fields.items():
                    out[f"{group}_{path}_{mode}_{name}"]=values
            if group not in ("F1","F4"):
                continue
            for raw in cfg["codes"]:
                picked=code[candidate_idx]==raw
                nodes=[n for n in models["full"][group] if n["source"]==raw and n["path"]==path]
                evidence=associate(xyz,nodes,candidate_idx[picked],sigma,cfg["query"],True)
                valid=np.zeros(len(candidate_idx),bool)
                score=np.full(len(candidate_idx),np.nan,dtype=np.float32)
                valid[picked],score[picked]=evidence["valid"],evidence["score"]
                extra[f"{group}_{path}_{raw}_valid"]=valid
                extra[f"{group}_{path}_{raw}_score"]=score
    return out,extra


def stage(sid,folder,a_cfg,locked,cfg):
    began=perf_counter()
    xyz,coarse,_,pred,source=load_points(sid)
    assert pred.shape==source.shape
    old=ROOT/"data/processed/tasp_v2a"/cfg["baseline_2a"]
    c=read_npz(old/f"{sid}_candidates.npz",("orig_idx","v5_prediction","v5_provenance","cache_idx","old_seed"))
    g=read_npz(old/f"{sid}_graphs.npz",("orig_idx","labels","qualified","pair","edge_masks"))
    d=read_npz(old/f"{sid}_directions.npz",("orig_idx","reliable"))
    evidence=read_npz(old/f"{sid}_line_evidence.npz",("orig_idx","down_d","line_evidence","line_score_effective","G3_valid","G3_line_score"))
    idx=c["orig_idx"]
    assert np.array_equal(idx,g["orig_idx"]) and np.array_equal(idx,d["orig_idx"])
    assert np.array_equal(pred,c["v5_prediction"]) and np.array_equal(source,c["v5_provenance"])
    with np.load(ROOT/"data/processed/tasp_v1c"/cfg["baseline_1c"]/f"{sid}_competition.npz",allow_pickle=False) as z:
        assert np.array_equal(evidence["orig_idx"],z["orig_idx"])
        assert np.array_equal(evidence["line_evidence"],z["line_evidence"])
        assert np.array_equal(evidence["down_d"],z["base_masks"][0,-1]&(z["vertical"]<0))
        assert np.array_equal(pred,z["v5_prediction"])
    q=evidence["orig_idx"]
    assert np.all(pred[q]==255) and np.all(coarse[q]==200700)
    assert len(idx)==locked["candidates"] and len(q)==locked["fixed_candidates"]
    for i,key in enumerate(("G0","G1","G2","G3")):
        lab=g["labels"][i]
        assert np.unique(lab[lab>=0]).size==locked["structures"][key]["components"]
        assert np.unique(lab[g["qualified"][i]]).size==locked["structures"][key]["qualified"]
    seed=source==SOURCE["Line_seed"]
    assert np.array_equal(seed[idx],c["old_seed"]) and int(seed.sum())==locked["old_line_seeds"]
    assert np.array_equal(g["labels"][0]>=0,c["old_seed"])
    assert int(evidence["G3_valid"].sum())==locked["new_evidence"]["G3"]
    reliable=np.zeros(len(xyz),bool)
    reliable[idx]=d["reliable"]
    r,sigma=locked["graph_radius_m"],locked["line_sigma_m"]
    models,graph_rows,search=reconstructions(xyz,coarse,idx,g,reliable,seed,sid,q,a_cfg,r,xyz[source==SOURCE["Tower_seed"]],cfg)
    eligible=c["cache_idx"][pred[c["cache_idx"]]==255]
    fixed,extra=inspect_queries(xyz,coarse,eligible,evidence,models,sigma,cfg)
    paths=[folder/f"{sid}_{k}" for k in ("fragments.json","edges.json","fixed_evidence.npz","eligible_proposals.npz")]
    write_json(paths[0],models)
    write_json(paths[1],graph_rows)
    save_npz(paths[2],fixed)
    save_npz(paths[3],extra)
    diagnostics={}
    for phase,groups in models.items():
        diagnostics[phase]={group:dict(fragments=len(seq),valid=sum(n["fit"]["status"]=="valid" for n in seq),
              maximum_valid_width_m=max((n["fit"]["width_m"] for n in seq if n["fit"]["status"]=="valid"),default=0.),
              connections=sum(z.get(group,False) for z in graph_rows[phase]),
              parallel_risk_selected=sum(z.get(group,False) and z["parallel_risk"] for z in graph_rows[phase]))
              for group,seq in groups.items()}
    print(f"{sid} 几何已冻结，候选端点 {len(graph_rows['full']):,} 对，"
          f"F2/F3/F4 连接 {[diagnostics['full'][g]['connections'] for g in GROUPS[2:]]}，"
          f"RSS {memory_mib():.1f} MiB",flush=True)
    return dict(scene=sid,g0_components=locked["structures"]["G0"]["components"],
        g3_components=locked["structures"]["G3"]["components"],g3_qualified=locked["structures"]["G3"]["qualified"],
        g3_evidence=locked["new_evidence"]["G3"],fixed_candidates=len(q),eligible_points=len(eligible),
        connection_radius_m=search,diagnostics=diagnostics,hashes={str(p):sha(p) for p in paths},
        precise_labels_opened=False,seconds=perf_counter()-began,peak_rss_mib=memory_mib())


def visualize(scene,folder,xyz,models):
    output=[]
    rng=np.random.default_rng(17)
    for group in ("F1","F2","F4"):
        nodes=models["full"][group]
        ids=np.asarray([i for n in nodes for i in n["members"]],dtype=np.int64)
        sort=np.argsort(ids,kind="stable")
        labels=np.repeat(np.arange(len(nodes)),[len(n["members"]) for n in nodes])[sort]
        fit=np.repeat([n["fit"]["status"]=="valid" for n in nodes],[len(n["members"]) for n in nodes])[sort]
        color=rng.integers(40,240,(len(nodes),3),dtype=np.uint8)[labels]
        output.append(dict(scene=scene,group=group,**cloud(folder/f"{scene}_{group.lower()}_fragments.ply",xyz,ids[sort],color,labels,fit)))
    return output


def pilot_plot(out,folder,sid):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    models=read_json(folder/f"{sid}_fragments.json")["full"]
    xyz,_,_,_,_=load_points(sid)
    base=xyz.min(axis=0)
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained",sharex=True,sharey=True)
    for ax,group in zip(axes,("F1","F2","F4")):
        nodes=[r for r in models[group] if r["source"]==200700 and r["fit"]["status"]=="valid"]
        if nodes:
            indices=[r["members"] for r in nodes]
            x=xyz[np.concatenate(indices)]-base
            ax.scatter(x[:,0],x[:,1],s=.55,c=np.repeat([n["node"]%19 for n in nodes],[len(x) for x in indices]),cmap="tab20")
        ax.set(title=f"{group} · 1116",xlabel="Local X (m)",ylabel="Local Y (m)",aspect="equal")
    fig.savefig(out/"pilot_1116_fragments.png",dpi=145)
    plt.close(fig)


def evaluate(out,folder,records,cfg):
    assert all(not r["precise_labels_opened"] for r in records)
    assert all(sha(Path(p))==h for r in records for p,h in r["hashes"].items())
    write_json(out/"prediction_freeze.json",dict(status="PASS",scenes=records,precise_labels_opened=False))
    frozen=dict(row.split(maxsplit=1)[::-1] for row in (ROOT/"data/manifests/frozen_inputs_v1.sha256").read_text().splitlines())
    items,frags,edges,vis={},[],[],[]
    for sid in cfg["scenes"]:
        xyz,coarse,_,pred,source=load_points(sid)
        fine=v5.FINE/f"{sid}.h5"
        assert sha(fine)==frozen[str(fine.relative_to(ROOT))]
        truth=read_truth(sid,xyz,coarse)
        model=read_json(folder/f"{sid}_fragments.json")
        ph=read_json(folder/f"{sid}_edges.json")
        frags.extend(fragment_rows(sid,model,truth,pred))
        for name,rows in ph.items():
            edges.extend(edge_rows(sid,name,rows,truth))
        fixed=read_npz(folder/f"{sid}_fixed_evidence.npz")
        extra=read_npz(folder/f"{sid}_eligible_proposals.npz")
        fi,ei=fixed["orig_idx"],extra["orig_idx"]
        assert np.all(np.diff(fi)>0) and np.all(np.diff(ei)>0) and np.isin(fi,ei).all()
        assert np.all(pred[ei]==255) and np.array_equal(extra["raw_code"],coarse[ei])
        assert not np.isin([k for part in model["reference"].values() for n in part for k in n["members"]],fi).any()
        items[sid]=dict(fixed=fixed,eligible=extra,truth_fixed=truth[fi],truth_eligible=truth[ei])
        vis.extend(visualize(sid,folder,xyz,model))
    t=np.concatenate([i["truth_fixed"] for i in items.values()])
    def pool(k):
        return np.concatenate([i["fixed"][k] for i in items.values()])
    assert len(t)==7846 and int((t==2).sum())==1595 and int((t==1).sum())==5575
    assert int(pool("old_valid").sum())==309 and int(pool("v2a_g3_valid").sum())==2782
    d=(t==2)&pool("down_d")
    assert int(d.sum())==233 and int((d&pool("old_valid")).sum())==11 and int((d&pool("v2a_g3_valid")).sum())==104
    ab=ablation(frags,edges,cfg)
    cov,disc,audit,recover=query_evaluation(items,cfg)
    for name,value in (
        ("fragment_statistics",frags),("fragment_connection_statistics",edges),("fragment_ablation_metrics",ab),
        ("anchored_vs_independent_metrics",[r for r in ab if r["path"]!="combined"]),
        ("line_evidence_coverage_comparison",cov),("tower_vs_line_discriminability",disc),
        ("self_support_audit",audit),("eligible_line_recovery",recover)):
        write_csv(out/f"{name}.csv",value)
    write_json(folder/"ply_offsets.json",vis)
    write_json(out/"baseline_reproduction.json",dict(status="PASS",fixed_candidates=7846,old_v1c_evidence=309,
        g3_evidence=2782,downward_v5_d_line_errors=233,old_downward_evidence=11,g3_downward_evidence=104,
        g0_g3_reproduced_per_scene={r["scene"]:{k:r[k] for k in ("g0_components","g3_components","g3_qualified","g3_evidence")}
                                  for r in records},allow_test_data=False))
    figures(out/"figures",ab,cov)
    return ab,cov,disc,audit,recover


def summary(out,folder,ab,cov,disc,audit,recover):
    def pct(v):
        return "—" if v is None else f"{v:.2%}"
    lines=["# TASP-2B · 导线片段结构重建","",
           "1116 为主要结构开发场景，2428 用作稀疏辅助开发。0923 缺少真实塔和可观测连接，按同规则用于背景干扰鲁棒性诊断。"
           "它已参与此前开发。TOPOLOGY_DEV 合并 1116 与 2428，ALL_VAL 合并三景。",
           "F0 沿用原始种子片段。F1 沿用 G3 合格成员并按原始编码保留诱导连通部分，作为 F2–F4 同源对照。"
           "各组一轮互斥配对，路径 A 与 B 分别计算。连接质量仅有几何和点级代理。","",
           "## 主拓扑范围的 Electric 片段","",
           "| 组 | 片段数 | 连接数 | 近邻平行风险 | 异类边 / 有效边 | 合格真 Line | 点级 Precision |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for r in ab:
        if (r["scope"],r["construction"],r["source"],r["path"])==("TOPOLOGY_DEV","full",200700,"combined"):
            lines.append(f"| {r['group']} | {r['fragments']:,} | {r['accepted_connections']:,} | {r['parallel_risk_connections']:,} | "
                         f"{r['heterogeneous_edges']} / {r['evaluable_edges']} | {r['qualified_line']:,} | {pct(r['qualified_precision'])} |")
    lines.extend(["","## F4 固定候选的关联证据","",
                  "| 范围 | 真值范围 | 支撑方式 | 旧 TASP-1C | G3 | F4 有效 / 总数 |",
                  "|---|---|---|---:|---:|---:|"])
    for r in cov:
        if r["group"]=="F4" and r["path"]=="combined" and r["scope"] in ("TOPOLOGY_DEV","ALL_VAL") and r["truth_scope"] in ("true_line","true_tower","downward_d_line_errors"):
            lines.append(f"| {r['scope']} | {r['truth_scope']} | {r['mode']} | {r['old']} | {r['g3']} | {r['new']} / {r['total']} |")
    lines.extend(["","参考口径重建了排除全部固定查询行的 KNN 方向、G3 和片段连接。"
                  "直接包含查询点的分数仅用于自证审计。排除单点的口径仍可使用其他局部片段点。",
                  "固定候选的 AUC/AP 用 Tower 作正类。配对评价仅使用两个对照均有效的同一批点。"
                  "路径合并只用于离线汇总，取两类片段的证据并集及最高强度。",
                  "潜在扩充范围为粗语义候选缓存中的 V5 Ignore。200700 为主范围，200900、200601 单独诊断。",
                  "所有统计均为开发集分析，原 V5.1 伪标签和 Tower 结果沿用冻结状态。","","[片段消融](fragment_ablation_metrics.csv) · [逐连接](fragment_connection_statistics.csv) · "
                  "[证据覆盖](line_evidence_coverage_comparison.csv) · [同样本区分度](tower_vs_line_discriminability.csv)",
                  "[自证审计](self_support_audit.csv) · [潜在恢复](eligible_line_recovery.csv) · [可复跑配置](config.json)",
                  f"原索引、片段图、查询证据和局部 PLY 位于 {folder}。"])
    with (out/"summary.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("self-check","pilot","finish"),required=True)
    p.add_argument("--run-id")
    args=p.parse_args()
    cfg=read_json(HERE/"config.json")
    if args.stage=="self-check":
        simulate(cfg)
        return
    a,old,locked=references(cfg)
    start=perf_counter()
    if args.stage=="pilot":
        assert args.run_id is None
        rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        out,folder=OUT/rid,DATA/rid
        out.mkdir(parents=True,exist_ok=False)
        folder.mkdir(parents=True,exist_ok=False)
        print(f"TASP-2B 运行编号 {rid}",flush=True)
        try:
            simulate(cfg)
            write_json(out/"config.json",dict(**cfg,**locked,run_id=rid,python=sys.executable,python_version=platform.python_version(),
                numpy_version=np.__version__,git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                results_local=str(folder),test_used=False))
            r=stage("1116",folder,a,old["1116"],cfg)
            pilot_plot(out,folder,"1116")
            write_json(out/"pilot_check.json",dict(status="READY_FOR_GEOMETRIC_REVIEW",simulation_pass=True,**r))
            print(f"1116 试跑完成。审查后继续 --stage finish --run-id {rid}",flush=True)
        except Exception as e:
            write_json(out/"result.json",dict(status="FAIL",stage="pilot",error=repr(e)))
            raise
    else:
        assert args.run_id and args.run_id==Path(args.run_id).name
        out,folder=OUT/args.run_id,DATA/args.run_id
        assert not (out/"result.json").exists()
        saved=read_json(out/"config.json")
        pilot=read_json(out/"pilot_check.json")
        assert pilot["status"]=="READY_FOR_GEOMETRIC_REVIEW" and not pilot["precise_labels_opened"]
        assert all(saved[k]==v for k,v in locked.items())
        try:
            rec=[pilot]+[stage(s,folder,a,old[s],cfg) for s in ("2428","0923")]
            ab,cov,disc,audit,recover=evaluate(out,folder,rec,cfg)
            summary(out,folder,ab,cov,disc,audit,recover)
            write_json(out/"result.json",dict(status="PASS",experiment=str(out),local_data=str(folder),evaluation_scopes=cfg["scopes"],
                baseline_g0_g3_exact=True,fixed_query_count=7846,precise_labels_opened_after_freeze=True,trained=False,
                test_data_used=False,tower_competition_run=False,training_pseudo_labels_created=False,
                seconds_finish=perf_counter()-start,peak_rss_mib=max(memory_mib(),*(r["peak_rss_mib"] for r in rec))))
            print(f"TASP-2B 完成 {out}",flush=True)
        except Exception as e:
            write_json(out/"result.json",dict(status="FAIL",stage="finish",error=repr(e)))
            raise


if __name__=="__main__":
    main()
