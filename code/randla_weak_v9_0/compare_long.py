"""汇总所有计划轮次，同一随机种子内相减，逐场景沿用 ALL_VAL 的择轮结果。"""
import json
import sys
from statistics import mean, stdev

from runtime90 import (CFG, E, SEEDS, GROUPS, SCOPES, read_json, read_csv, csv_out, write_json,
                       source_hashes, sha, same_hash, resolve, PROJECT, HERE)
import numpy as np
from compare_results_v8 import flat

METHODS=("G2","G0")
LATE=(10,15,20)
COLORS={"L0":"#175981","L1":"#ce5b1b"}


def stats(seq):
    vals=[x for x in seq if x is not None]
    return dict(mean=mean(vals) if vals else None,sample_std=stdev(vals) if len(vals)>1 else None,n=len(vals))


def aggregate(rows):
    # 不将未定义的类别精度替换成零。配对时取两边均有定义的种子。
    table={(r["protocol"],r["group"],r["seed"],r["epoch"],r["scope"]):r for r in rows}
    keys=[k for k in rows[0] if k not in ("protocol","group","seed","epoch","scope","source","confusion_matrix")]
    summaries=[]; pairs=[]; chosen=[]
    for p in METHODS:
        epochs=CFG["epochs_"+p.lower()]
        for which in (*epochs,"late_mean","best_scheduled"):
            selection={}
            for g in GROUPS:
                for seed in SEEDS:
                    if which=="best_scheduled":
                        best=max(epochs,key=lambda e:table[p,g,seed,e,"ALL_VAL"]["foreground_miou"])
                        selection[g,seed]=(best,)
                        chosen.append(table[p,g,seed,best,"ALL_VAL"])
                    else:
                        selection[g,seed]=LATE if which=="late_mean" else (which,)
            for scope in SCOPES:
                for k in keys:
                    base=dict(protocol=p,scope=scope,epoch=which,metric=k)
                    val={}
                    for g in GROUPS:
                        for seed in SEEDS:
                            x=[table[p,g,seed,e,scope][k] for e in selection[g,seed]]
                            val[g,seed]=mean(x) if None not in x else None
                        summaries.append(dict(**base,group=g,**stats(val[g,s] for s in SEEDS)))
                    diffs={s:val["L1",s]-val["L0",s] for s in SEEDS if None not in (val["L1",s],val["L0",s])}
                    for s in SEEDS:
                        pairs.append(dict(**base,comparison="L1-L0",seed=s,
                            L0_epochs="/".join(map(str,selection["L0",s])),L1_epochs="/".join(map(str,selection["L1",s])),
                            L0=val["L0",s],L1=val["L1",s],delta=diffs.get(s),
                            **stats(diffs.values()),positive_deltas=sum(x>0 for x in diffs.values())))
    return summaries,pairs,chosen


def charts(out,summary,training,coverage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figdir=out/"figures"
    figdir.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,k,title in zip(axes.flat,("foreground_miou","tower_recall","line_iou","background_errors"),
                            ("Foreground mIoU (%)","Tower recall (%)","Line IoU (%)","Background false positives")):
        for g in GROUPS:
            points=[x for x in summary if x["protocol"]=="G2" and x["scope"]=="ALL_VAL" and x["group"]==g
                    and x["metric"]==k and isinstance(x["epoch"],int)]
            scale=1 if k=="background_errors" else 100
            ax.errorbar([x["epoch"] for x in points],[scale*x["mean"] for x in points],
                        yerr=[scale*x["sample_std"] for x in points],color=COLORS[g],marker="o",capsize=3,label=g)
        ax.set(title=title,xticks=CFG["epochs_g2"],xlabel="Evaluated epoch")
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle("G2 / ALL_VAL     |     3 seeds, mean and sample SD")
    fig.savefig(figdir/"g2_fixed_epochs.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.9),layout="constrained")
    for ax,data,k,title in zip(axes,(training,coverage,coverage),("train_loss","tasp_tower_coverage","tasp_line_coverage"),
                                    ("Mean block loss (E2)","New Tower coverage (%)","New Line coverage (%)")):
        for g in GROUPS:
            series=np.array([[float(r[k]) for r in data if r["group"]==g and int(r["seed"])==s] for s in SEEDS])
            xs=range(1,E+1)
            series*=1 if k=="train_loss" else 100
            ax.plot(xs,series.mean(0),color=COLORS[g],label=g)
            ax.fill_between(xs,series.min(0),series.max(0),color=COLORS[g],alpha=.17)
        ax.set(title=title,xlabel="Training epoch",xticks=[1,5,10,15,20])
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("Training supervision     |     mean and seed range")
    fig.savefig(figdir/"supervision.png",dpi=160)
    plt.close(fig)


def report(out,summaries,pairs,chosen,coverage,training):
    def lookup(p,g,e,k,scope="ALL_VAL"):
        row,=[t for t in summaries if (t["protocol"],t["scope"],t["group"],t["epoch"],t["metric"])==(p,scope,g,e,k)]
        return row
    text=["# V9.0 · 固定与动态目标感知采样的长程训练对照","",
          "TASP-4A 监督，固定学习率 0.001，BN momentum 0.01。42、43、44 从头训练。主评价固定为第 20 轮 G2 ALL_VAL 前景 mIoU。每次整景评分剔除人工 Ignore 后有 6,511,006 个有效点。","",
          "每个单元格为三种子百分比均值，± 后为样本标准差（百分点）。末三次先按种子平均第 10、15、20 轮。最佳仅在该协议预定评价轮中按各自 ALL_VAL 选择，平局取较早轮，不能代表全部 20 轮的峰值。"]
    for p in METHODS:
        text+=["",f"## {p} 前景 mIoU","","| 轮次 | L0 固定 | L1 动态 | 配对差（百分点） | L1 胜出 |","|---|---:|---:|---:|---:|"]
        for e in (*CFG["epochs_"+p.lower()],"late_mean","best_scheduled"):
            a,b=[lookup(p,g,e,"foreground_miou") for g in GROUPS]
            q=next(t for t in pairs if (t["protocol"],t["scope"],t["epoch"],t["metric"])==(p,"ALL_VAL",e,"foreground_miou"))
            label={"late_mean":"末三次平均","best_scheduled":"预设轮中最佳"}.get(e,e)
            vals=[f'{100*t["mean"]:.4f} ± {100*t["sample_std"]:.4f}' for t in (a,b,q)]
            text.append(f'| {label} | {" | ".join(vals)} | {q["positive_deltas"]}/3 |')
    text+=["","## G2 第 20 轮整景表现","","| 组 | Tower IoU | Tower Recall | Line IoU | Line Recall | 背景误检 | Tower→背景 | Tower→Line | Line→Tower |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        vals=[lookup("G2",g,E,k)["mean"] for k in ("tower_iou","tower_recall","line_iou","line_recall",
                                                    "background_errors","tower_to_background","tower_to_line","line_to_tower")]
        text.append("| "+g+" | "+" | ".join([f"{x:.4%}" for x in vals[:4]]+[f"{x:,.1f}" for x in vals[4:]])+" |")
    text+=["","![预设评价轮对照](figures/g2_fixed_epochs.png)","","## 训练暴露量与局限",""]
    for g in GROUPS:
        end=[r for r in coverage if r["group"]==g and int(r["epoch"])==E]
        n,t,l,c=[mean(float(r[k]) for r in end) for k in ("cumulative_unique_points","tasp_tower_coverage","tasp_line_coverage","line_top3_share")]
        text.append(f"- {g} 每次 20,643,840 点次，平均唯一点 {n:,.1f}。新增 Tower / Line 覆盖为 {t:.2%} / {l:.2%}，Line 点次最多的三个场景占 {c:.2%}。")
    text+=["","![伪标签暴露](figures/supervision.png)","",
           "分类交叉熵和训练正确率仅衡量伪标签拟合。开发集有场景和类别不均衡，三组配对种子不足以证明显著性或独立泛化。0923 缺少真实 Tower，未定义的指标留空。未使用测试数据、额外特征、校准或新模块。",
           "","[各种子同轮结果](seed_comparison.csv) · [配对差](paired_improvement.csv) · [场景指标](per_scene_comparison.csv) · [复现证据](baseline_reproduction.json)"]
    (out/"summary.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main(out,data):
    proof=read_json(out/"baseline_reproduction.json")
    assert proof["status"]=="PASS"
    plan=read_json(out/"sampling_plan_audit.json")
    for file,h in plan["files"].items():
        same_hash(data/file,h)
    for filename in ("config","training_config","baseline_reproduction"):
        for name,digest in read_json(out/(filename+".json"))["code_sha256" if filename!="baseline_reproduction" else "source_sha256"].items():
            same_hash(HERE/name,digest)
    rows=[]
    for p in METHODS:
        actual=read_csv(out/("epoch_metrics_"+p.lower()+".csv"))
        for r in actual:
            matrix=np.array(json.loads(r["confusion_matrix"]))
            assert matrix.shape==(3,3) and matrix.sum()==int(r["valid_points"])
            if r["scope"]=="ALL_VAL":
                assert matrix.sum(1).tolist()==[6428083,24287,58636]
            rows.append(flat(p,int(r["epoch"]),int(r["seed"]),r["group"],r["scope"],matrix,r["source"]))
    assert len(rows)==390
    summaries,pairs,chosen=aggregate(rows)
    csv_out(out/"best_scheduled.csv",chosen)
    csv_out(out/"mean_std_comparison.csv",summaries)
    csv_out(out/"paired_improvement.csv",pairs)
    csv_out(out/"per_scene_comparison.csv",[r for r in rows if r["scope"]!="ALL_VAL"])
    csv_out(out/"class_confusion_comparison.csv",[{k:v for k,v in r.items() if "_to_" in k or k.startswith(("predicted_","true_"))
            or k in ("protocol","scope","group","seed","epoch","confusion_matrix","background_errors")} for r in rows])
    training=read_csv(out/"training_history.csv")
    coverage=read_csv(out/"cumulative_unique_coverage.csv")
    classes=read_csv(out/"classwise_training_loss.csv")
    totals=read_csv(out/"sampling_exposure_by_epoch.csv")
    assert len(classes)==360 and len(training)==len(coverage)==len(totals)==120
    for c in classes:
        t,=[x for x in totals if all(c[k]==x[k] for k in ("seed","group","epoch"))]
        assert c["events"]==t[c["label"].lower()+"_point_events"]
    assert len(read_csv(out/"bn_statistics.csv"))==4320
    resources=[]; detailed=[]
    for g in GROUPS:
        for s in SEEDS:
            hist=[t for t in training if t["group"]==g and int(t["seed"])==s]
            cum=0
            for e,t in enumerate(hist,1):
                assert int(t["epoch"])==e and int(t["optimizer_steps"])==e*252
                cum+=float(t["train_seconds"])
                if e in CFG["epochs_g2"]:
                    r,=[x for x in rows if (x["group"],x["seed"],x["epoch"],x["protocol"],x["scope"])==(g,s,e,"G2","ALL_VAL")]
                    u,=[x for x in coverage if (x["group"],int(x["seed"]),int(x["epoch"]))==(g,s,e)]
                    detailed.append(dict(**r,cumulative_train_seconds=cum,epoch_peak_mib=t["peak_mib"],loss=t["train_loss"],
                                         **{k:v for k,v in u.items() if "coverage" in k or k=="cumulative_unique_points"}))
            resources.append(dict(group=g,seed=s,train_seconds=cum,peak_mib=max(float(x["peak_mib"]) for x in hist),
                                  updates=252*len(hist),steps_per_epoch=252))
    csv_out(out/"seed_comparison.csv",detailed)
    csv_out(out/"resource_statistics.csv",resources)
    charts(out,summaries,training,coverage)
    report(out,summaries,pairs,chosen,coverage,training)
    write_json(out/"result.json",dict(status="PASS",run_id=out.name,primary=CFG["primary"],runs=6,epochs=120,updates_per_run=5040,
        checkpoints=120,validation_g2=48,validation_g0=30,scoped_metrics=390,uses_test=False,uses_n2=False,
        training_from_scratch=True,supervision="TASP-4A E2",code_sha256=source_hashes(),
        config_sha256=sha(out/"config.json"),manifest_sha256=sha(out/"checkpoint_manifest.csv"),
        sampling_sha256=sha(out/"sampling_plan_audit.json"),data=str(data),output=str(out),
        primary_stats=[x for x in summaries if x["scope"]=="ALL_VAL" and x["protocol"]=="G2" and
                       x["epoch"]==E and x["metric"]=="foreground_miou"]))
    print("PASS",out)


if __name__=="__main__":
    main(*resolve(sys.argv[1]))

