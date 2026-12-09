"""TASP-3B 双向几何支撑实验，先冻结索引和预测，再读取精标。"""
import argparse
import platform
import subprocess
import sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from time import perf_counter

import numpy as np

HERE=Path(__file__).resolve().parent
for package in ("tasp_v0","tasp_v1","tasp_v2a","tasp_v3a"):
    sys.path.insert(0,str(HERE.parent/package))
from inspect_data import ROOT,SCENES,load_points,read_csv,read_json,read_truth,sha,v5,write_csv,write_json
from run_diagnosis import read_npz,save_npz
from evaluate_joint_propagation import scene_eval
from evaluate_propagation import memory_mib

import build_tower_support_regions as towers
import build_reliable_line_fragments as lines
from build_tower_line_relations import build as relation_graph
from bidirectional_support import evidence,predict,scores,simulate
from evaluate_joint_relations import GROUPS,WORK,case_name,run_eval,figures
from support_review import review

EXP=ROOT/"experiments/tasp_v3b/bidirectional_support"
DATA=ROOT/"data/processed/tasp_v3b"


def inputs(cfg):
    paths=dict(joint=ROOT/"experiments/tasp_v3a/joint_propagation"/cfg["joint_run"],
               geom=ROOT/"data/processed/tasp_v0"/cfg["seed_geometry_run"],
               fragments=ROOT/"data/processed/tasp_v2b"/cfg["fragment_run"],
               line=ROOT/"data/processed/tasp_v2c"/cfg["line_run"])
    jc=read_json(paths["joint"]/"config.json")
    assert cfg["scopes"]==jc["scopes"] and cfg["data_version"]==jc["data_version"]
    assert read_json(paths["joint"]/"result.json")["status"]=="PASS"
    split=read_json(v5.SPLITS/"split_manifest.json")
    assert set(cfg["scenes"])==set(SCENES)==set(split["splits"]["val"])
    assert not set(SCENES)&set(split["splits"]["test"])
    older=ROOT/"experiments/tasp_v2b/line_fragment_reconstruction"/cfg["fragment_run"]
    oc=read_json(older/"config.json")
    of={r["scene"]:r for r in read_json(older/"prediction_freeze.json")["scenes"]}
    old=read_json(paths["joint"]/"prediction_freeze.json")
    assert not old["precise_labels_opened"]
    records={r["scene"]:r for r in old["scene_records"]}
    h=dict(jc["input_sha256"])
    h.update({f"code/tasp_v3a/{name}":d for name,d in jc["script_sha256"].items()})
    for s in cfg["scenes"]:
        p=paths["geom"]/f"{s}_seed_components.npz"
        h[str(p.relative_to(ROOT))]=oc["input_sha256"][str(p.relative_to(ROOT))]
        p=paths["fragments"]/f"{s}_fragments.json"
        h[str(p.relative_to(ROOT))]=of[s]["hashes"][str(p)]
        h[str(Path(records[s]["file"]).relative_to(ROOT))]=records[s]["sha256"]
    for name in ("prediction_freeze.json","config.json","result.json","joint_propagation_metrics.csv",
                 "confidence_sensitivity.csv","added_label_quality.csv","connection_review_manifest.csv","conflict_region_review_manifest.csv"):
        f=paths["joint"]/name
        h[str(f.relative_to(ROOT))]=sha(f)
    assert all(not p.startswith("data/processed/fine_labeled_v1/") for p in h)
    assert all(sha(ROOT/k)==d for k,d in h.items())
    return paths,records,old["sensitivity_gates"],h


def stage(s,paths,record,gates,folder,cfg):
    xyz,coarse,_,base,source=load_points(s)
    prior=read_npz(Path(record["file"]))
    q=prior["orig_idx"]
    assert np.array_equal(base,prior["v5_prediction"]) and np.array_equal(source,prior["v5_provenance"])
    assert np.array_equal(q,np.flatnonzero((coarse==200700)&(base==255)))
    guide=read_npz(paths["line"]/f"{s}_line_predictions.npz",
                   ("orig_idx","candidate_direction","candidate_reliable_direction"))
    assert np.array_equal(guide["orig_idx"],q)
    case={n:p for n,p in zip(prior["case_names"],prior["eligible_predictions"])}
    old_cases={"J0":case["J0"],"J3-50":case["s0.5_J3"],"J3-75":case["s0.75_J3"],"J3-100":case["J3"]}
    assert np.array_equal(case["J3"],case["s1_J3"])
    assert np.all(case["J0"]==255)
    line_keep={}
    for work in (50,75,100):
        g=next(r for r in gates if r["fraction"]==work/100)
        assert g["minimum_score"] is not None
        keep=prior["L0"] if work==100 else prior["L0"]&(prior["L0_score"]>=g["minimum_score"])
        base_plan=np.where(prior["D"],1,np.where(keep,2,255))
        assert np.array_equal(base_plan,old_cases[f"J3-{work}"])
        line_keep[work]=keep
    regions,tids,owners=towers.build(xyz,source,paths["geom"]/f"{s}_geometry.json",
                                   paths["geom"]/f"{s}_seed_components.npz",cfg["tower"])
    fragments=lines.build(paths["fragments"]/f"{s}_fragments.json",source,cfg["line"])
    lids=np.concatenate([f["ids"] for f in fragments.values()]) if fragments else np.empty(0,dtype=int)
    assert not np.isin(q,tids).any() and not np.isin(q,lids).any()
    assert not np.intersect1d(tids,lids).size
    rel=[dict(scene=s,**r) for r in relation_graph(xyz,regions,tids,owners,fragments,cfg["relation"],cfg["tower"])]
    t=towers.candidate_regions(xyz,q,regions,tids,owners,cfg["tower"])
    l=lines.candidate_parts(xyz,q,fragments,guide["candidate_direction"],guide["candidate_reliable_direction"],cfg["line"])
    ev=evidence(xyz,q,t,l,regions,rel,prior["L0"],cfg)
    outputs=old_cases.copy()
    ranking={k:np.full(len(q),np.nan) for k in old_cases}
    for work in WORK:
        old=old_cases[f"J3-{work}"]
        y=predict(old,ev)
        confidence=scores(old,y,ev,prior["D_score"],prior["L0_score"])
        for g,one,rank in zip(GROUPS,y,confidence):
            key=case_name(work,g)
            outputs[key]=one
            ranking[key]=rank
            if g=="B0":
                assert np.array_equal(one,old)
    keep=("orig_idx","v5_prediction","v5_provenance","D","L0","F4","loose_pass","tower_seed_distance_m",
          "tower_vertical_zone","tower_component","tower_component_height_m","tower_axis_distance_m","line_seed_distance_m",
          "tower_threshold_m")
    packed={k:prior[k] for k in keep}
    packed.update(ev,**{f"j3_{w}":old_cases[f"J3-{w}"] for w in WORK},
                  **{f"l0_keep_{w}":line_keep[w] for w in (50,75,100)},
                  case_names=np.array(list(outputs)),eligible_predictions=np.stack(list(outputs.values())),
                  ranking=np.stack([ranking[k] for k in outputs]),
                  tower_reference_orig_idx=tids,line_reference_orig_idx=lids,
                  nearest_local_tower=t["component"],nearest_reliable_fragment=l["component"])
    p=folder/f"{s}_support_predictions.npz"
    save_npz(p,packed)
    geom=folder/f"{s}_tower_line_relations.json"
    write_json(geom,rel)
    record=dict(scene=s,eligible=len(q),tower_regions=len(regions),reliable_line_fragments=len(fragments),
                tower_reference_points=len(tids),line_reference_points=len(lids),reference_intersection=0,
                potential_relations=len(rel),geometric_relations=sum(r["geometric_support"] for r in rel),
                tower_direction_support=int(ev["support_tower"].sum()),line_direction_support=int(ev["support_line"].sum()),
                file=str(p),sha256=sha(p),relations_path=str(geom),relations_sha256=sha(geom))
    print(s,"关联冻结", {k:record[k] for k in ("potential_relations","geometric_relations","tower_direction_support","line_direction_support")},flush=True)
    return xyz,record,rel


def evaluate(cfg,paths,records,out):
    manifest=dict(row.split(maxsplit=1)[::-1] for row in (ROOT/"data/manifests/frozen_inputs_v1.sha256").read_text().splitlines())
    items={}
    for r in records:
        s=r["scene"]
        p=read_npz(Path(r["file"]))
        xyz,coarse,_,pred,source=load_points(s)
        assert np.array_equal(p["v5_prediction"],pred) and np.array_equal(p["v5_provenance"],source)
        assert np.array_equal(p["orig_idx"],np.flatnonzero((coarse==200700)&(pred==255)))
        fine=v5.FINE/f"{s}.h5"
        assert sha(fine)==manifest[str(fine.relative_to(ROOT))]
        gt=read_truth(s,xyz,coarse)
        items[s]=scene_eval(gt,p)
        items[s]["case_index"]={n:i for i,n in enumerate(p["case_names"])}
    base,ab,quality,delta,conflicts,cover,match=run_eval(items,cfg)
    old_main={(r["scope"],r["group"]):r for r in read_csv(paths["joint"]/"joint_propagation_metrics.csv")}
    old_quality={(r["scope"],r["group"]):r for r in read_csv(paths["joint"]/"added_label_quality.csv")}
    old_sens={(r["scope"],r["requested_fraction"]):r for r in read_csv(paths["joint"]/"confidence_sensitivity.csv") if r["group"]=="J3"}
    reports=[]
    for r in base:
        s,k=r["scope"],r["group"]
        if k in ("J0","J3-100"):
            name="J0" if k=="J0" else "J3"
            main=old_main[s,name]
            q=old_quality[s,name]
        else:
            main=q=old_sens[s,"0.5" if k=="J3-50" else "0.75"]
        assert r["complete_confusion"]==read_confusion(main["complete_confusion"])
        assert r["foreground_miou"]==float(main["foreground_miou"])
        assert r["new_total"]==int(q["new_total"])
        if r["new_accuracy"] is not None:
            assert r["new_accuracy"]==float(q["new_accuracy"])
        reports.append(dict(scope=s,group=k,exact=True,foreground_miou=r["foreground_miou"],
                            new_total=r["new_total"],new_accuracy=r["new_accuracy"]))
    overall=[r for r in delta if r["scope"]=="ALL_VAL" and r["group"]=="B0" and r["workpoint"]==75]
    check={r["region"]:r["points"] for r in overall}
    assert check["full_original_conflict"]==977 and check["full_l0_only_true_tower"]==1613
    write_json(out/"baseline_reproduction.json",dict(status="PASS",bitwise_gate_predictions=True,
               full_confusions_and_quality_exact=True,validated=reports,diagnostic_pool_sizes=check))
    for name,rows in (("joint_ablation_metrics",ab),("added_label_quality",quality),
                      ("corrected_vs_corrupted_statistics",delta),("conflict_resolution_statistics",conflicts),
                      ("bidirectional_coverage",cover),("matched_quality",match),
                      ("robustness_0923",[r for r in quality if r["scope"]=="0923"])):
        write_csv(out/f"{name}.csv",rows)
    figures(out/"figures",ab,delta,cover)
    return ab,quality,delta,cover,check,match


def read_confusion(text):
    import json
    return json.loads(text)


def checks(cfg):
    simulate()
    xyz=np.array([[0.,0.,1.],[0.,0.,2.],[-1.,0.,2.],[-3.,0.,2.],[9.,9.,0.],[-9.,-9.,0.]])
    reg={0:dict(id=0,sections=np.array([[1.,2.,-.2,-.2,.2,.2],[2.,3.,-.2,-.2,.2,.2]]),
                lo=1.,hi=2.,n=2,indices=np.array([0,1]),z=np.array([1.,2.]))}
    ls={0:dict(end_idx=np.array([2,3]),tangents=np.array([[1.,0.,0.],[-1.,0.,0.]]),
               length=2.,width=.10,rms=.04)}
    rows=relation_graph(xyz,reg,np.array([0,1]),np.array([0,0]),ls,cfg["relation"],cfg["tower"])
    assert any(r["geometric_support"] and r["line_endpoint_orig_idx"]==2 for r in rows)
    bad={0:dict(ls[0],tangents=-ls[0]["tangents"])}
    rows=relation_graph(xyz,reg,np.array([0,1]),np.array([0,0]),bad,cfg["relation"],cfg["tower"])
    assert rows and not any(r["geometric_support"] for r in rows)
    truncated=xyz.copy()
    truncated[5,0]=-1.05
    truncated[3,0]=-1.10
    rows=relation_graph(truncated,reg,np.array([0,1]),np.array([0,0]),ls,cfg["relation"],cfg["tower"])
    assert rows and all(r["boundary_unknown"] and not r["geometric_support"] for r in rows)
    print("模拟验收通过：可兼容端点、反向切线、场景截断和双向类别裁决",flush=True)


def report(out,folder,ab,quality,delta,cover,check,records,n_review):
    def pct(v):
        return "—" if v is None else f"{v:.4%}"
    text=["# TASP-3B · 塔线双向几何支撑","",
          "沿用冻结的原始 V5 Tower seed 分层区域和仅由原 V5 Line seed 拟合的 F0 片段。"
          "端点关系只表示几何兼容性，截断与证据不足的情况保留未决。"
          "1116、2428 构成 TOPOLOGY_DEV，0923 按同一规则评价背景干扰。","",
          "## ALL_VAL 实测消融","",
          "| 工作点 | 组 | Tower IoU | Line IoU | 前景 mIoU | 新增有效准确率 | 新增点 | 正确改判 | 损伤正确标签 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in ab:
        if r["scope"]!="ALL_VAL":
            continue
        k=(r["scope"],r["workpoint"],r["group"])
        q=next(v for v in quality if (v["scope"],v["workpoint"],v["group"])==k)
        a=next(v for v in delta if (v["scope"],v["workpoint"],v["group"])==k and v["region"]=="full_eligible")
        text.append(f"| J3-{r['workpoint']} | {r['group']} | {pct(r['tower_iou'])} | {pct(r['line_iou'])} | "
                    f"{pct(r['foreground_miou'])} | {pct(q['new_accuracy'])} | {q['new_total']:,} | {a['corrected']:,} | {a['corrupted']:,} |")
    text.extend(["","B0 为冻结基线，B1 为共用搜索空间内的普通邻近，B2、B3 分别只启用 Line→Tower、Tower→Line，"
                 "B4 同时启用两路。双证据时仅塔核心内优先 Tower，其余保持基线。"
                 "候选与原种子参考成员的原始索引无重叠。","","## 关系及诊断分母","",
                 "| 场景 | 潜在端点对 | 几何相容端点对 | Line→Tower 有效点 | Tower→Line 有效点 |",
                 "|---|---:|---:|---:|---:|"])
    for r in records:
        text.append(f"| {r['scene']} | {r['potential_relations']:,} | {r['geometric_relations']:,} | "
                    f"{r['tower_direction_support']:,} | {r['line_direction_support']:,} |")
    text.extend(["",f"原始完整 D／L0 冲突 {check['full_original_conflict']:,} 点。J3-75 实际保留冲突 "
                 f"{check['working_point_conflict']:,} 点。完整 L0 独占真 Tower 有 {check['full_l0_only_true_tower']:,}，"
                 f"J3-75 实际保留 {check['working_point_l0_only_true_tower']:,}。其余报告分母分开统计。",
                 "共有数量和真阳性工作点基于相同类内提议排名，仅用于事后诊断。"
                 "精度和 IoU 的人工 Ignore 处理沿用 TASP-3A。","",
                 f"沿用旧 13 个待审文件，增加 {n_review} 份待审的潜在塔线关系样本。"
                 "旧导线片段连接与新塔线关系分列，所有物理连接仍待人工核查。","",
                 "[五范围消融](joint_ablation_metrics.csv) · [新增质量](added_label_quality.csv) · [同量及同真阳性](matched_quality.csv)",
                 "[正确改判与损伤](corrected_vs_corrupted_statistics.csv) · [有效覆盖](bidirectional_coverage.csv) · [冲突](conflict_resolution_statistics.csv)",
                 "[关系明细](tower_line_relation_statistics.csv) · [待审样本](connection_review_manifest.csv)",
                 f"预测、关系及新 PLY 位于 {folder}。"])
    with (out/"summary.md").open("x",encoding="utf-8") as f:
        f.write("\n".join(text)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-check",action="store_true")
    args=p.parse_args()
    cfg=read_json(HERE/"config.json")
    checks(cfg)
    if args.self_check:
        return
    paths,prior,gates,hashes=inputs(cfg)
    start=perf_counter()
    rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    out,folder=EXP/rid,DATA/rid
    out.mkdir(parents=True,exist_ok=False)
    folder.mkdir(parents=True,exist_ok=False)
    print(f"TASP-3B 运行编号 {rid}",flush=True)
    try:
        write_json(out/"config.json",dict(**cfg,input_sha256=hashes,sensitivity_gates=gates,preset_sha256=sha(HERE/"config.json"),
                   script_sha256={s.name:sha(s) for s in sorted(HERE.glob("*.py"))},
                   git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                   numpy_version=np.__version__,python_version=platform.python_version(),
                   experiment=str(out),local_data=str(folder)))
        xyz,records,rels={},[],{}
        for s in cfg["scenes"]:
            xyz[s],record,rels[s]=stage(s,paths,prior[s],gates,folder,cfg)
            records.append(record)
        samples,fresh=review(paths["joint"],rels,xyz,folder,cfg["review_radius_m"])
        del xyz
        write_csv(out/"connection_review_manifest.csv",samples)
        write_csv(out/"tower_line_relation_statistics.csv",[r for v in rels.values() for r in v])
        write_csv(out/"reference_statistics.csv",records)
        assert all(sha(Path(r["file"]))==r["sha256"] and sha(Path(r["relations_path"]))==r["relations_sha256"] for r in records)
        assert all(sha(Path(s["ply_path"]))==s["ply_sha256"] for s in samples)
        write_json(out/"prediction_freeze.json",dict(status="PASS",precise_labels_opened=False,scenes=records,
                   review_manifest_sha256=sha(out/"connection_review_manifest.csv")))
        ab,quality,delta,cover,check,match=evaluate(cfg,paths,records,out)
        report(out,folder,ab,quality,delta,cover,check,records,len(fresh))
        write_json(out/"result.json",dict(status="PASS",experiment=str(out),local_data=str(folder),
                   original_v5_prediction_preserved=True,precise_labels_opened_after_freeze=True,
                   baselines_exact=True,training_labels_generated=False,trained=False,test_data_used=False,
                   no_automatic_parameter_selection=True,old_review_pending=13,new_review_pending=len(fresh),
                   elapsed_seconds=perf_counter()-start,peak_rss_mib=memory_mib()))
        print(f"TASP-3B 完成 {out}",flush=True)
    except Exception as e:
        write_json(out/"result.json",dict(status="FAIL",error=repr(e)))
        raise


if __name__=="__main__":
    main()
