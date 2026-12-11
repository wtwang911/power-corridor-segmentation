"""从实际混淆矩阵、检查点、训练日志汇总同协议同轮配对结果。"""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from runtime import (ROOT, CFG, SCENES, SCOPES, archived, csv_out, read_csv, read_json, same_hash, sha, write_json)
from compare_point_predictions import score_columns

GROUPS=("F0","F1","F2")
FIELDS=("foreground_miou","miou","oa","background_iou","tower_precision","tower_recall","tower_f1","tower_iou",
        "line_precision","line_recall","line_f1","line_iou","background_to_tower","background_to_line",
        "tower_to_background","tower_to_line","line_to_tower","background_errors")
PAIRS=(("F1","F0"),("F2","F1"),("F2","F0"))


def flat(protocol,epoch,seed,group,scope,cm,source):
    cm=np.asarray(cm,dtype=np.int64)
    stats=score_columns(cm)
    return dict(protocol=protocol,epoch=epoch,seed=seed,group=group,scope=scope,source=source,
                **stats,tower_to_background=int(cm[1,0]),background_errors=int(cm[0,1]+cm[0,2]))


def scopes(entry):
    return {"ALL_VAL":entry,"TOPOLOGY_DEV":entry["topology_dev"],**entry["by_scene"]}


def figures(out,rows,history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder=out/"figures"
    folder.mkdir(exist_ok=True)
    color={"F0":"#3f5573","F1":"#008879","F2":"#ad5b38"}
    f,axes=plt.subplots(1,2,figsize=(9.5,4.4),layout="constrained")
    for ax,protocol in zip(axes,("G0","G2")):
        for group in GROUPS:
            rows_g=[r for r in rows if (r["protocol"],r["epoch"],r["scope"],r["group"])==(protocol,5,"ALL_VAL",group)]
            ax.scatter([100*r["tower_recall"] for r in rows_g],[100*r["line_iou"] for r in rows_g],
                       label=group,color=color[group],s=40,alpha=.78)
        ax.set(xlabel="Tower recall (%)",ylabel="Line IoU (%)",title=f"{protocol} | Epoch 5")
        ax.grid(alpha=.22)
    axes[0].legend()
    f.savefig(folder/"tower_recall_vs_line_iou.png",dpi=160)
    plt.close(f)
    f,axes=plt.subplots(1,2,figsize=(9.5,4.4),layout="constrained")
    for group in GROUPS:
        for ax,key in zip(axes,("train_loss","foreground_miou")):
            values=[]
            for epoch in range(1,6):
                source=history if key=="train_loss" else rows
                subset=[r[key] for r in source if r["group"]==group and r["epoch"]==epoch and
                        (key=="train_loss" or (r["protocol"],r["scope"])==("G0","ALL_VAL"))]
                values.append(mean(subset)*(1 if key=="train_loss" else 100))
            ax.plot(range(1,6),values,marker="o",label=group,color=color[group])
            ax.set(xlabel="Epoch",ylabel="Loss" if key=="train_loss" else "Foreground mIoU (%)")
            ax.grid(alpha=.22)
    axes[0].legend()
    f.savefig(folder/"training_and_g0_curves.png",dpi=160)
    plt.close(f)


def summarize(out):
    stage=read_json(out/"result.json")
    assert stage["status"]=="EVALUATIONS_PASS" and stage["new_trainings"]==6
    ref=read_json(out/"baseline_run_reference.json")
    baseline_path=Path(ref["baseline"])
    base_cfg=read_json(baseline_path/"config.json")
    tag=base_cfg["experiment"]["baseline_tag"]
    old_g0=read_csv(archived(baseline_path/"per_scene_comparison.csv",CFG["baseline_tag"]))
    old_g0={(int(r["seed"]),int(r["epoch"]),r["scope"]):r for r in old_g0 if r["group"]=="P1" and r["stage"]=="RAW"}
    old_g2=[r for r in read_csv(Path(ref["historical_g2"])) if r["method"]=="G2"]
    historical=[r for r in read_csv(Path(ref["weight_manifest"])) if r["group"]=="P1" and r["stage"]=="RAW" and r["kind"]=="epoch"]
    assert len(old_g0)==75 and len(old_g2)==len(historical)==15
    rows,history,resources,weight_index=[],[],[],[]
    keys={k:int for k in ("epoch","optimizer_steps","cumulative_train_points")}
    keys.update({k:float for k in ("train_loss","train_seconds","validation_seconds","peak_allocated_mib",
                                   "peak_reserved_mib","validation_peak_allocated_mib")})
    for seed in CFG["seeds"]:
        for group in GROUPS:
            folder=Path(ref["model_source"][str(seed)]["path"]).parent if group=="F0" else out/f"seed_{seed}"/group
            his=read_csv(archived(folder/"history.csv",tag) if group=="F0" else folder/"history.csv")
            checks=read_csv(archived(folder/"epoch_state_audit.csv",tag) if group=="F0" else folder/"epoch_state_audit.csv")
            steps=read_csv(archived(folder/"training_steps.csv",tag) if group=="F0" else folder/"training_steps.csv")
            assert len(his)==len(checks)==5 and len(steps)==1260
            for i,(h,hc) in enumerate(zip(his,checks),1):
                assert int(h["optimizer_steps"])==i*252==int(hc["step"])
                sub=steps[(i-1)*252:i*252]
                grades=np.array([float(r["gradient_l2"]) for r in sub])
                assert np.isfinite(grades).all() and np.isclose(grades.mean(),float(hc["gradient_l2_mean"]))
                path=folder/f"epoch_{i:03}.pt"
                if group=="F0":
                    previous,=[k for k in historical if int(k["seed"])==seed and int(k["epoch"])==i]
                    assert str(path)==previous["path"] and previous["sha256"]==hc["checkpoint_sha256"]
                same_hash(path,hc["checkpoint_sha256"])
                assert hc["bn_sha256_before"]==hc["bn_sha256_after"]
                weight_index.append(dict(group=group,seed=seed,epoch=i,optimizer_steps=i*252,path=str(path),
                                         sha256=hc["checkpoint_sha256"],reused=group=="F0"))
                history.append(dict(group=group,seed=seed,**{k:t(h[k]) for k,t in keys.items()},
                                    gradient_l2_mean=float(grades.mean()),gradient_l2_std=float(grades.std(ddof=1)),
                                    gradient_l2_max=float(grades.max()),source=str(folder/"history.csv")))
                for ky,metric in (("train_seconds","train"),("validation_seconds","G0")):
                    resources.append(dict(stage=metric,group=group,seed=seed,epoch=i,scene="ALL",seconds=float(h[ky]),
                        allocated_mib=float(h["peak_allocated_mib" if metric=="train" else "validation_peak_allocated_mib"]),
                        cache_bytes=None,notes="reported by V7 train_one; G0 caches XYZ graphs on CPU"))
                q=folder/f"validation_epoch_{i:03}.json"
                if group=="F0":
                    archived(q,tag)
                for scope,entry in scopes(read_json(q)).items():
                    row=flat("G0",i,seed,group,scope,entry["confusion_matrix"],str(q))
                    if group=="F0":
                        assert float(old_g0[seed,i,scope]["foreground_miou"])==row["foreground_miou"]
                    rows.append(row)
            if group=="F0":
                for r in old_g2:
                    if int(r["seed"])==seed:
                        row=flat("G2",5,seed,"F0",r["scope"],json.loads(r["confusion_matrix"]),ref["historical_g2"])
                        assert float(r["foreground_miou"])==row["foreground_miou"]
                        rows.append(row)
            else:
                q=folder/"validation_g2_epoch_005.json"
                for scope,entry in scopes(read_json(q)).items():
                    rows.append(flat("G2",5,seed,group,scope,entry["confusion_matrix"],str(q)))
    assert len(weight_index)==45 and len(rows)==270 and len(history)==45
    for r in rows:
        if r["scope"]=="ALL_VAL":
            assert r["valid_points"]==6511006
    for r in read_csv(out/"geometry_feature_audit.csv"):
        resources.append(dict(stage="geometry",group="shared",seed=None,epoch=None,scene=r["scene"],
                              seconds=float(r["seconds"]),allocated_mib=None,cache_bytes=int(r["cache_bytes"]),
                              notes=f'full-scene KDTree and {r["queries"]} geometry queries'))
    log=read_json(out/"g2_evaluation_audit.json")
    resources.append(dict(stage="G2",group="F1+F2",seed=None,epoch=5,scene="ALL",seconds=log["seconds"],
                          allocated_mib=log["peak_allocated_mib"],cache_bytes=None,notes="wall time for six models sharing each graph"))
    for r in log["models"]:
        resources.append(dict(stage="G2",group=r["group"],seed=r["seed"],epoch=5,scene="ALL",seconds=r["forward_seconds"],
                              allocated_mib=None,cache_bytes=None,notes="forward and readback, shared graph creation excluded"))
    g2_ref=[r for r in read_csv(Path(ref["diagnosis"])/"resource_statistics.csv") if r["scope"]=="full_scene" and r["method"]=="G2"]
    for seed in CFG["seeds"]:
        g=[r for r in g2_ref if int(r["seed"])==seed]
        assert len(g)==3
        resources.append(dict(stage="G2",group="F0",seed=seed,epoch=5,scene="ALL",
                              seconds=sum(float(r["forward_seconds"]) for r in g),
                              allocated_mib=max(float(r["cuda_peak_allocated_mib"]) for r in g),cache_bytes=None,
                              notes="V7.5 forward and readback; G0/G2 timing modes differ"))
    csv_out(out/"checkpoint_manifest_all.csv",weight_index)
    csv_out(out/"training_history.csv",history)
    csv_out(out/"resource_statistics.csv",resources)
    for p,name in (("G0","epoch_metrics_g0.csv"),("G2","final_metrics_g2.csv")):
        csv_out(out/name,[r for r in rows if r["protocol"]==p])
    csv_out(out/"per_scene_comparison.csv",[r for r in rows if r["scope"] in (*SCENES,"TOPOLOGY_DEV")])
    csv_out(out/"class_confusion_comparison.csv",[{k:v for k,v in r.items()
            if k in ("protocol","epoch","seed","group","scope","valid_points","confusion_matrix") or "_to_" in k
            or k.startswith(("predicted_","true_"))} for r in rows])
    summaries,pair_rows=[],[]
    groups=defaultdict(dict)
    for r in rows:
        groups[r["protocol"],r["epoch"],r["scope"]][r["group"],r["seed"]]=r
    for (method,epoch,scope),table in sorted(groups.items()):
        for metric in FIELDS:
            for group in GROUPS:
                vals=[table[group,s][metric] for s in CFG["seeds"] if table[group,s][metric] is not None]
                summaries.append(dict(protocol=method,epoch=epoch,scope=scope,metric=metric,group=group,
                    mean=mean(vals) if vals else None,sample_std=stdev(vals) if len(vals)>1 else None,samples=len(vals)))
            for group,baseline in PAIRS:
                deltas={}
                for seed in CFG["seeds"]:
                    a,b=(table[k,seed][metric] for k in (group,baseline))
                    if a is not None and b is not None:
                        deltas[seed]=a-b
                for seed,d in deltas.items():
                    pair_rows.append(dict(protocol=method,epoch=epoch,scope=scope,metric=metric,group=group,
                        reference=baseline,seed=seed,delta=d,mean_delta=mean(deltas.values()),
                        sample_std=stdev(deltas.values()) if len(deltas)>1 else None,positive=sum(x>0 for x in deltas.values()),
                        sample_count=len(deltas)))
    csv_out(out/"mean_std_comparison.csv",summaries)
    csv_out(out/"paired_improvement.csv",pair_rows)
    figures(out,rows,history)
    summary_text(out,summaries,pair_rows,resources)
    write_json(out/"result.json",dict(status="PASS",run_id=out.name,new_trainings=6,reused_trainings=3,
        optimizer_steps_per_training=1260,g0_epoch_evaluations=45,g2_epoch5_evaluations=9,weight_records=len(weight_index),
        normalization_sha256=sha(out/"normalization_parameters.json"),test_data_used=False,
        code_sha256={p.name:sha(p) for p in sorted(ROOT.iterdir()) if p.suffix in (".py",".json",".md")},
        report=str(out/"summary.md")))
    print("V8_PASS",out,flush=True)


def summary_text(out,rows,pairs,resources):
    from runtime import read_csv
    d={(r["protocol"],r["epoch"],r["scope"],r["group"],r["metric"]):r for r in rows}
    lines=["# V8.0 · 全场景多尺度几何输入消融","",
           "三组采用 TASP-4A、S0、E2、FP32 与 BN momentum 0.01。F0 复用 V7.4 P1 的 G0 及 V7.5 的冻结 G2 末轮。"
           "新增六次训练每次 5 轮、1,260 次 Adam 更新。F1 输入 9 维，F2 输入 21 维。"
           "额外卷积通道零初始化，同形状张量与 F0 一致。F1 与 F2 输入卷积参数量相差 96。","",
           "PCA 特征只使用原始 XYZ。21 个训练场景缓存 867,140 个 S0 唯一点，三个验证场景缓存 6,511,249 个原始点。"
           "K64 前缀用于 K16、K32，近邻查询不排除查询点。每尺度使用样本协方差，原方法的退化阈值为 1e-12。"
           "本次缓存的退化与非有限值计数均为零。H、R 使用训练唯一点拟合的 log1p 标准化，其他四维维持原定义。","",
           "## 末轮整景结果","",
           "| 协议 | 组 | 前景 mIoU | Tower IoU | Tower Recall | Line IoU | Line Recall | 背景误检 |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("G0","G2"):
        for group in GROUPS:
            cols=[d[mode,5,"ALL_VAL",group,m] for m in ("foreground_miou","tower_iou","tower_recall","line_iou","line_recall")]
            count=d[mode,5,"ALL_VAL",group,"background_errors"]["mean"]
            lines.append(f"| {mode} | {group} | "+" | ".join(f"{r['mean']:.4%} ± {r['sample_std']*100:.4f}" for r in cols)+f" | {count:,.0f} |")
    lines+=["","比例为三种子均值，± 后为样本标准差，单位为百分点。背景误检为平均点数。","",
             "## 同协议配对","",
             "| 协议 | 比较 | 前景 mIoU 差 | Tower Recall 差 | Line IoU 差 | 前景胜出次数 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for mode in ("G0","G2"):
        for g,b in PAIRS:
            cols=[next(r for r in pairs if (r["protocol"],r["epoch"],r["scope"],r["group"],r["reference"],r["metric"])
                   ==(mode,5,"ALL_VAL",g,b,k)) for k in ("foreground_miou","tower_recall","line_iou")]
            lines.append(f"| {mode} | {g}−{b} | "+" | ".join(f"{r['mean_delta']*100:+.4f}" for r in cols)
                         +f" | {cols[0]['positive']}/{cols[0]['sample_count']} |")
    lines+=["","差值单位为百分点。逐种子与逐轮差值见配对表。","",
             "## 2428 与资源开销","",
             "| 协议 | 组 | 前景 mIoU | Tower Recall | Line IoU | Line→Tower | Tower→Background |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("G0","G2"):
        for g in GROUPS:
            a=[d[mode,5,"2428",g,k]["mean"] for k in ("foreground_miou","tower_recall","line_iou","line_to_tower","tower_to_background")]
            lines.append(f"| {mode} | {g} | {a[0]:.4%} | {a[1]:.4%} | {a[2]:.4%} | {a[3]:,.0f} | {a[4]:,.0f} |")
    geometry=[r for r in resources if r["stage"]=="geometry"]
    total=sum(r["cache_bytes"] for r in geometry)
    time=sum(r["seconds"] for r in geometry)
    complexity=read_csv(out/"model_complexity.csv")
    by_group={r["group"]:r["parameters"] for r in complexity}
    lines+=["",f"几何缓存 {total/2**20:.1f} MiB，逐场景构建、提取与落盘累计 {time:.1f} 秒。"
             f"F0、F1、F2 参数量分别为 {by_group['F0']}、{by_group['F1']}、{by_group['F2']}。"
             "G0 使用 1,591 个冻结 Morton 块，G2 使用 3,860 个冻结空间 KNN 块。"
             "两协议的结果分别汇总，所有评估使用同一批 6,511,006 个有效验证点。","",
             "[资源统计](resource_statistics.csv) · [配对差值](paired_improvement.csv) · "
             "[完整混淆](class_confusion_comparison.csv) · [权重校验](checkpoint_manifest_all.csv)"]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
