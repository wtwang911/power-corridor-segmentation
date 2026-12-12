"""固定预算和各自最佳轮分开汇总，同种子配对。"""
from collections import defaultdict
import statistics

from runtime81 import csv_out, SEEDS

KEYS=("foreground_miou","miou","oa","background_iou","tower_precision","tower_recall","tower_f1",
      "tower_iou","line_precision","line_recall","line_f1","line_iou","background_errors",
      "background_to_tower","background_to_line","tower_to_background","tower_to_line","line_to_tower")


def statistics_of(x):
    return (statistics.mean(x),statistics.stdev(x) if len(x)>1 else None) if x else (None,None)


def comparisons(out,rows,groups,title,description):
    tab={(r["protocol"],r["epoch"],r["scope"],r["group"],r["seed"]):r for r in rows}
    assert len(tab)==len(rows)
    modes=sorted({r["protocol"] for r in rows})
    scopes=sorted({r["scope"] for r in rows})
    best={}
    for mode in modes:
        for group in groups:
            for seed in SEEDS:
                best[mode,group,seed]=max(range(1,6),key=lambda e:tab[mode,e,"ALL_VAL",group,seed]["foreground_miou"])
    best_rows=[]
    for (mode,g,s),e in best.items():
        for scope in scopes:
            best_rows.append(tab[mode,e,scope,g,s])
    csv_out(out/"best_checkpoint_metrics.csv",best_rows)
    summary,pairs,confusion=[],[],[]
    for r in rows:
        confusion.append({k:v for k,v in r.items() if "_to_" in k or k in
                         ("protocol","epoch","seed","group","scope","confusion_matrix","valid_points")
                         or k.startswith(("predicted_","true_"))})
    matched=((groups[1],groups[0]),(groups[2],groups[1]),(groups[2],groups[0]))
    for mode in modes:
        for epoch in (*range(1,6),"BEST"):
            for scope in scopes:
                store={}
                for group in groups:
                    picked={s:best[mode,group,s] if epoch=="BEST" else epoch for s in SEEDS}
                    for metric in KEYS:
                        x={s:tab[mode,e,scope,group,s][metric] for s,e in picked.items()}
                        val=[v for v in x.values() if v is not None]
                        m,std=statistics_of(val)
                        summary.append(dict(protocol=mode,epoch=epoch,scope=scope,group=group,metric=metric,
                                            mean=m,sample_std=std,count=len(val)))
                        store[group,metric]=(x,picked)
                for group,base in matched:
                    for metric in KEYS:
                        (x,xe),(y,ye)=store[group,metric],store[base,metric]
                        d={s:x[s]-y[s] for s in SEEDS if x[s] is not None and y[s] is not None}
                        m,std=statistics_of(list(d.values()))
                        for s,diff in d.items():
                            pairs.append(dict(protocol=mode,epoch=epoch,scope=scope,group=group,reference=base,metric=metric,
                                seed=s,group_epoch=xe[s],reference_epoch=ye[s],delta=diff,mean_delta=m,sample_std=std,
                                wins=sum(q>0 for q in d.values()),count=len(d)))
    csv_out(out/"mean_std_comparison.csv",summary)
    csv_out(out/"paired_improvement.csv",pairs)
    csv_out(out/"class_confusion_comparison.csv",confusion)
    csv_out(out/"per_scene_comparison.csv",[r for r in rows if r["scope"]!="ALL_VAL"])
    report(out,summary,pairs,best,modes,groups,title,description)
    return summary,pairs


def report(out,summary,pairs,best,modes,groups,title,description):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    ref={(r["protocol"],r["epoch"],r["scope"],r["group"],r["metric"]):r for r in summary}
    lines=[f"# {title}","",description,"",
           "## 固定末轮整景","",
           "| 协议 | 组 | 前景 mIoU | Tower IoU | Tower Recall | Line IoU | Line Recall | 背景误检 |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in modes:
        for group in groups:
            take=lambda m:ref[mode,5,"ALL_VAL",group,m]
            ratios=[take(m) for m in ("foreground_miou","tower_iou","tower_recall","line_iou","line_recall")]
            lines.append(f"| {mode} | {group} | "+" | ".join(f"{r['mean']:.4%} ± {r['sample_std']*100:.4f}" for r in ratios)
                         +f" | {take('background_errors')['mean']:,.0f} |")
    lines+=["","比例为三种子均值。± 后为样本标准差，单位为百分点。背景误检为平均点数。","",
            "## 前景 mIoU 逐轮曲线与最佳轮","",
            "| 协议 | 组 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 各自最佳轮均值 | 42 / 43 / 44 最佳轮 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for mode in modes:
        for g in groups:
            values=[ref[mode,e,"ALL_VAL",g,"foreground_miou"]["mean"] for e in (*range(1,6),"BEST")]
            picked=" / ".join(str(best[mode,g,s]) for s in SEEDS)
            lines.append(f"| {mode} | {g} | "+" | ".join(f"{v:.4%}" for v in values)+f" | {picked} |")
    lines+=["","各组分别以整景前景 mIoU 取每个种子的最佳轮。同协议同轮的配对结果为主。","",
            "## 末轮配对","",
            "| 协议 | 比较 | 前景 mIoU 差 | Tower Recall 差 | Line IoU 差 | 前景胜出 |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for mode in modes:
        for g,b in ((groups[1],groups[0]),(groups[2],groups[1]),(groups[2],groups[0])):
            a=[next(q for q in pairs if (q["protocol"],q["epoch"],q["scope"],q["group"],q["reference"],q["metric"])
                    ==(mode,5,"ALL_VAL",g,b,k)) for k in ("foreground_miou","tower_recall","line_iou")]
            lines.append(f"| {mode} | {g}−{b} | "+" | ".join(f"{r['mean_delta']*100:+.4f}" for r in a)
                         +f" | {a[0]['wins']}/{a[0]['count']} |")
    lines+=["","差值单位为百分点。","",
            "[逐种子配对](paired_improvement.csv) · [最佳轮指标](best_checkpoint_metrics.csv) · [逐场景](per_scene_comparison.csv)"]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    figure=out/"figures"
    figure.mkdir(exist_ok=True)
    f,axes=plt.subplots(len(modes),3,figsize=(11,3.3*len(modes)),squeeze=False,layout="constrained")
    for row,mode in zip(axes,modes):
        for ax,key,label in zip(row,("foreground_miou","tower_recall","line_iou"),("Foreground mIoU","Tower recall","Line IoU")):
            for g in groups:
                y=[ref[mode,e,"ALL_VAL",g,key]["mean"]*100 for e in range(1,6)]
                ax.plot(range(1,6),y,marker="o",label=g)
            ax.set(xlabel="Epoch",ylabel="%",title=f"{mode} | {label}")
            ax.grid(alpha=.25)
    axes[0,0].legend()
    f.savefig(figure/"validation_epoch_curves.png",dpi=160)
    plt.close(f)
