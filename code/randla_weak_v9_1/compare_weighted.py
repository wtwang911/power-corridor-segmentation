"""固定轮与预设轮最佳分开统计。所有场景共用 ALL_VAL 的最佳轮。"""
import json
import sys
from pathlib import Path
from statistics import mean, stdev

from runtime91 import (CFG, CLASSES, HERE, ROOT, SEEDS, SCOPES, PROJECT, read_json, read_csv, csv_out,
                       write_json, source_hashes, same_hash, sha)
from compare_results_v8 import flat
from compare_long import aggregate
import numpy as np

GROUPS=("W0","W1")
METHODS=("G2","G0")
METRICS=("foreground_miou","tower_precision","tower_recall","tower_iou","line_precision","line_recall","line_iou",
         "background_errors","tower_to_background","line_to_tower","tower_to_line")


def prepare_scores(out):
    rows=[]
    for p in METHODS:
        for r in read_csv(out/("epoch_metrics_"+p.lower()+".csv")):
            rows.append(flat(p,int(r["epoch"]),int(r["seed"]),r["group"],r["scope"],json.loads(r["confusion_matrix"]),r["source"]))
    table={(x["protocol"],x["seed"],x["group"],x["epoch"],x["scope"]):x for x in rows}
    assert len(rows)==len(table)==390
    for p in METHODS:
        for s in SEEDS:
            for g in GROUPS:
                for e in CFG["epochs_"+p.lower()]:
                    cm={sc:np.array(json.loads(table[p,s,g,e,sc]["confusion_matrix"])) for sc in SCOPES}
                    assert np.array_equal(cm["1116"]+cm["2428"],cm["TOPOLOGY_DEV"])
                    assert np.array_equal(cm["TOPOLOGY_DEV"]+cm["0923"],cm["ALL_VAL"])
                    assert cm["ALL_VAL"].sum(1).tolist()==[6428083,24287,58636]
    return rows


def paired(rows):
    # 复用 V9.0 配对汇总。L0、L1 仅为函数的两个位置名，出表前还原 W0、W1。
    mapped=[dict(r,group={"W0":"L0","W1":"L1"}[r["group"]]) for r in rows]
    summary,deltas,best=aggregate(mapped)
    for r in summary+best:
        r["group"]={"L0":"W0","L1":"W1"}[r["group"]]
    deltas=[{k.replace("L0","W0").replace("L1","W1"):("W1-W0" if k=="comparison" else v)
             for k,v in row.items()} for row in deltas]
    return summary,deltas,best


def diagnostics(out):
    logs=read_csv(out/"training_history.csv")
    cls=read_csv(out/"classwise_weight_contribution.csv")
    assert len(logs)==120 and len(cls)==360
    lookup={}
    for r in logs:
        g,s,e=r["group"],int(r["seed"]),int(r["epoch"])
        keys=("unweighted_block_ce","unweighted_point_ce","gradient_l2_mean","train_seconds","peak_mib")
        rec={k:float(r[k]) for k in keys}
        entries=[t for t in cls if (t["group"],int(t["seed"]),int(t["epoch"]))==(g,s,e)]
        assert [int(t["events"]) for t in entries]==CFG["expected_events"][:3]
        assert abs(sum(float(t["numerator_fraction"]) for t in entries)-1)<1e-10
        if g=="W1":
            assert abs(sum(float(t["normalized_block_contribution"]) for t in entries)-float(r["train_loss"]))<1e-6
        for t in entries:
            for k in ("mean_ce","pseudo_accuracy","mass_fraction","numerator_fraction"):
                rec[t["label"]+"_"+k]=float(t[k])
        for c in CLASSES[1:]:
            rec["fit_gap_bg_"+c]=rec["Background_pseudo_accuracy"]-rec[c+"_pseudo_accuracy"]
        assert np.isfinite(list(rec.values())).all()
        lookup[g,s,e]=rec
    resources=[]; pairs=[]
    for g in GROUPS:
        for s in SEEDS:
            hist=[lookup[g,s,e] for e in range(1,21)]
            resources.append(dict(group=g,seed=s,reused=g=="W0",optimizer_steps=5040,
                train_seconds=sum(t["train_seconds"] for t in hist),peak_mib=max(t["peak_mib"] for t in hist)))
    for e in range(1,21):
        for k in lookup["W0",42,e]:
            a,b=[[lookup[g,s,e][k] for s in SEEDS] for g in GROUPS]
            for name,sample in (("W0",a),("W1",b),("W1-W0",[y-x for x,y in zip(a,b)])):
                pairs.append(dict(group=name,epoch=e,metric=k,seed42=sample[0],seed43=sample[1],seed44=sample[2],
                                  mean=mean(sample),sample_std=stdev(sample)))
    csv_out(out/"training_diagnostics.csv",pairs)
    csv_out(out/"resource_statistics.csv",resources)
    return pairs


def plot(out,stats,diagnosis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=out/"figures"
    dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for ax,k,title in zip(axes.flat,("foreground_miou","tower_iou","line_iou","background_errors","tower_recall","line_recall"),
                 ("Foreground mIoU (%)","Tower IoU (%)","Line IoU (%)","Background false positives","Tower recall (%)","Line recall (%)")):
        for g,color in zip(GROUPS,("#13577a","#c6511b")):
            cells=[r for r in stats if r["protocol"]=="G2" and r["scope"]=="ALL_VAL" and r["group"]==g
                   and r["metric"]==k and isinstance(r["epoch"],int)]
            factor=1 if k=="background_errors" else 100
            ax.errorbar([r["epoch"] for r in cells],[factor*r["mean"] for r in cells],
                        yerr=[factor*r["sample_std"] for r in cells],color=color,marker="o",capsize=3,label=g)
        ax.set(title=title,xticks=CFG["epochs_g2"],xlabel="Evaluated epoch")
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle("G2 / ALL_VAL    |    mean and sample SD across 3 paired seeds")
    fig.savefig(dest/"g2_class_balance.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,6.4),layout="constrained")
    for i,(metric,scale) in enumerate((("pseudo_accuracy",100),("mean_ce",1))):
        for j,c in enumerate(CLASSES):
            ax=axes[i,j]
            for g,col in zip(GROUPS,("#13577a","#c6511b")):
                series=[scale*r["mean"] for r in diagnosis if (r["group"],r["metric"])==(g,c+"_"+metric)]
                ax.plot(range(1,21),series,color=col,label=g)
            ax.set(title=c+(" label agreement (%)" if i==0 else " unweighted CE"),xticks=[1,5,10,15,20])
            ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle("Training against TASP-4A pseudo-labels    |    mean across seeds")
    fig.savefig(dest/"pseudo_fit.png",dpi=160)
    plt.close(fig)


def report(out,stats,deltas,best,diag):
    db={(t["protocol"],t["scope"],t["group"],t["epoch"],t["metric"]):t for t in stats}
    def fmt(v):
        return "—" if v is None else f"{100*v:.4f}"
    doc=["# V9.1 · 平方根类别权重对照","",
        "预设主指标为 G2 第 20 轮 ALL_VAL 前景 mIoU。W0 复用 V9.0 L0，W1 仅改变损失类别权重。三种子配对，百分比后附样本标准差（百分点）。无测试数据、无 N2。",
        "","[实验解读](interpretation.md) · [训练诊断](training_diagnostics.csv) · [归档索引](artifact_manifest.csv)"]
    for p in METHODS:
        doc+=["",f"## {p} 前景 mIoU","","| 轮次 | W0 等权 | W1 加权 | 配对差 | W1 胜出 |","|---|---:|---:|---:|---:|"]
        for e in (*CFG["epochs_"+p.lower()],"late_mean","best_scheduled"):
            a,b=[db[p,"ALL_VAL",g,e,"foreground_miou"] for g in GROUPS]
            q=next(t for t in deltas if (t["protocol"],t["scope"],t["epoch"],t["metric"])==(p,"ALL_VAL",e,"foreground_miou"))
            label={"late_mean":"10、15、20 轮平均","best_scheduled":"预设轮中最佳"}.get(e,e)
            values=[fmt(t["mean"])+" ± "+fmt(t["sample_std"]) for t in (a,b,q)]
            doc.append(f'| {label} | {" | ".join(values)} | {q["positive_deltas"]}/3 |')
    doc+=["","最佳轮仅限该协议实际评价的轮次，各种子按 ALL_VAL 选择，场景分解沿用该轮。末三次先在每个种子内求平均，再跨种子汇总。",
          "","## G2 第 20 轮类别与混淆","","| 指标 | W0 | W1 | W1−W0 |","|---|---:|---:|---:|"]
    for i,k in enumerate(METRICS):
        a,b=[db["G2","ALL_VAL",g,20,k]["mean"] for g in GROUPS]
        cells=[fmt(x) if i<7 else f"{x:,.1f}" for x in (a,b,b-a)]
        doc.append(f'| {k} | {" | ".join(cells)} |')
    doc+=["","前七行为百分比及百分点差，末四行为点数均值及差值。","",
          "![验证曲线](figures/g2_class_balance.png)","","## G2 第 20 轮场景分解","","| 场景 | 组 | 前景 mIoU | Tower P | Tower R | Tower IoU | Line P | Line R | Line IoU |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in SCOPES:
        for g in GROUPS:
            vals=[fmt(db["G2",scope,g,20,k]["mean"]) for k in METRICS[:7]]
            doc.append(f'| {scope} | {g} | {" | ".join(vals)} |')
    doc+=["","0923 无真实 Tower，无法定义的指标留空。三种子不支持强统计显著性结论。",
          "","## 训练拟合与代价","","| 类别 | W0 未加权 CE | W1 未加权 CE | W0 拟合率 | W1 拟合率 |","|---|---:|---:|---:|---:|"]
    for c in CLASSES:
        vals=[next(x["mean"] for x in diag if (x["epoch"],x["group"],x["metric"])==(20,g,c+"_"+name))
              for name in ("mean_ce","pseudo_accuracy") for g in GROUPS]
        doc.append(f"| {c} | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.2%} | {vals[3]:.2%} |")
    doc+=["","仅衡量对训练伪标签的拟合。比较时查看同口径未加权 CE；两组优化目标的数值不能直接比较。",
          "","![训练拟合](figures/pseudo_fit.png)","","[配对差](paired_improvement.csv) · [逐场景](per_scene_comparison.csv) · [预设最佳](best_scheduled.csv) · [耗时与显存](resource_statistics.csv)"]
    (out/"summary.md").write_text("\n".join(doc)+"\n",encoding="utf-8")


def main(out):
    assert read_json(out/"evaluation_audit.json")["status"]=="PASS"
    rows=prepare_scores(out)
    summary,deltas,best=paired(rows)
    csv_out(out/"mean_std_comparison.csv",summary)
    csv_out(out/"paired_improvement.csv",deltas)
    csv_out(out/"best_scheduled.csv",best)
    csv_out(out/"per_scene_comparison.csv",[r for r in rows if r["scope"]!="ALL_VAL"])
    csv_out(out/"class_confusion_comparison.csv",[{k:v for k,v in r.items() if "_to_" in k or k.startswith(("predicted_","true_"))
            or k in ("protocol","scope","group","seed","epoch","confusion_matrix","background_errors")} for r in rows])
    diag=diagnostics(out)
    plot(out,summary,diag)
    report(out,summary,deltas,best,diag)
    write_json(out/"result.json",dict(status="PASS",run_id=out.name,primary=CFG["primary"],new_runs=3,reused=3,
        epochs=20,optimizer_updates_per_run=5040,training_updates=15120,smoke_steps_excluded=6,new_checkpoints=60,
        reused_checkpoints=60,validation_g2_new=24,validation_g0_new=15,uses_test=False,n2=False,
        code_sha256=source_hashes(),command=[sys.executable,"-Bu",*sys.argv],
        hashes={k:sha(out/k) for k in ("class_weight_audit.json","config.json","evaluation_audit.json","checkpoint_manifest.csv")},
        primary_stats=[x for x in summary if (x["protocol"],x["scope"],x["epoch"],x["metric"])==("G2","ALL_VAL",20,"foreground_miou")]))
    print("SUMMARY_PASS",out)


if __name__=="__main__":
    main(ROOT/sys.argv[1])
