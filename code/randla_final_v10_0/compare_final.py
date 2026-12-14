"""在同一协议与范围内先逐种子配对，再求均值及样本标准差。"""
import json
import sys
from statistics import mean, stdev
import numpy as np
from runtime10 import (CFG, SEEDS, GROUPS, HIST, SCOPES, Path, past, read_csv, read_json,
                       csv_out, sources, write_json, run_dir)
from compare_results_v8 import flat, scopes, FIELDS

METRICS = (*FIELDS,"background_precision","background_recall","background_f1","line_to_background")
ERRORS = {m for m in METRICS if "_to_" in m or m=="background_errors"}


def read_scores(out):
    db = {}
    for p in ("G0","G2"):
        for item in read_csv(out/f"epoch_metrics_{p.lower()}.csv"):
            g,s,e,sc = item["group"],int(item["seed"]),int(item["epoch"]),item["scope"]
            assert p==item["protocol"] and g in GROUPS and s in SEEDS and sc in SCOPES and e in CFG["epochs_"+p.lower()]
            cm = json.loads(item["confusion_matrix"])
            r = flat(p,e,s,g,sc,cm,item["source"])
            for k,v in r.items():
                if k not in ("protocol","scope","source","group","confusion_matrix"):
                    assert item[k]=="" if v is None else float(item[k])==v
            assert scopes(read_json(Path(item["source"]))["metrics"])[sc]["confusion_matrix"]==cm
            r["line_to_background"] = cm[2][0]
            key = p,s,g,e,sc
            assert key not in db
            db[key] = r
    assert len(db)==975
    for (p,s,g,e,sc),r in db.items():
        if sc!="ALL_VAL":
            continue
        cm = {t:np.array(json.loads(db[p,s,g,e,t]["confusion_matrix"])) for t in SCOPES}
        assert np.array_equal(cm["1116"]+cm["2428"],cm["TOPOLOGY_DEV"])
        assert np.array_equal(cm["TOPOLOGY_DEV"]+cm["0923"],cm["ALL_VAL"])
        assert cm[sc].sum(1).tolist()==[6428083,24287,58636]
        x = cm[sc]
        iou = x.diagonal()/(x.sum(0)+x.sum(1)-x.diagonal())
        assert abs(r["foreground_miou"]-iou[1:].mean())<1e-14
    return db


def summary(values):
    valid = [v for v in values if v is not None]
    return dict(zip(("seed42","seed43","seed44"),values),n=len(valid),
                mean=mean(valid) if valid else None,sample_std=stdev(valid) if len(valid)>1 else None)


def select(db,p,s,g,period):
    if period=="scheduled_best":
        return [max(CFG["epochs_"+p.lower()],key=lambda e:db[p,s,g,e,"ALL_VAL"]["foreground_miou"])]
    return CFG["late"] if period=="late_mean" else [int(period)]


def aggregate(db):
    groups,pairs,interactions,overview = [],[],[],[]
    for p in ("G2","G0"):
        for period in [*CFG["epochs_"+p.lower()],"late_mean","scheduled_best"]:
            for sc in SCOPES:
                common = dict(protocol=p,scope=sc,period=period)
                vals = {}
                for g in GROUPS:
                    # 最佳轮只按 ALL_VAL 选择，逐景沿用该轮，不能逐景重新择优。
                    epochs = [select(db,p,s,g,period) for s in SEEDS]
                    by_seed = [[db[p,s,g,e,sc] for e in es] for s,es in zip(SEEDS,epochs)]
                    row = dict(**common,group=g,**{f"epochs_{s}":"/".join(map(str,es)) for s,es in zip(SEEDS,epochs)})
                    for metric in METRICS:
                        v = [None if any(t[metric] is None for t in ts) else mean(t[metric] for t in ts) for ts in by_seed]
                        vals[g,metric] = v
                        stats = summary(v)
                        groups.append(dict(**common,group=g,metric=metric,**stats))
                        row[metric] = stats["mean"]
                        row[metric+"_sd"] = stats["sample_std"]
                    overview.append(row)
                for metric in METRICS:
                    sign = -1 if metric in ERRORS else 1
                    for a,b in CFG["paired"]:
                        left,right = vals["A"+a,metric],vals["A"+b,metric]
                        ds = [x-y if None not in (x,y) else None for x,y in zip(left,right)]
                        pairs.append(dict(**common,comparison=f"A{a}-A{b}",metric=metric,**summary(ds),
                            preferred="lower" if sign==-1 else "higher",wins=sum(x is not None and sign*x>0 for x in ds),
                            ties=sum(x==0 for x in ds)))
                    # 交互只在同轮计算。最佳轮即使恰好相同也不在此处相减。
                    if isinstance(period,int):
                        ds = [None if None in v else (v[3]-v[2])-(v[1]-v[0])
                              for v in zip(*(vals[g,metric] for g in GROUPS[1:]))]
                        interactions.append(dict(**common,metric=metric,**summary(ds),
                            positive=sum(x is not None and x>0 for x in ds),
                            favorable=sum(x is not None and x*sign>0 for x in ds)))
    return groups,pairs,interactions,overview


def resources(out):
    rows = []
    for g in GROUPS:
        hist = g in HIST
        calls = read_csv(past(g,"inference_resources.csv") if hist else out/"inference_resources.csv")
        for s in SEEDS:
            runs = [r for r in read_csv(out/"training_history.csv") if r["group"]==g and int(r["seed"])==s]
            assert len(runs)==20
            rec = dict(group=g,seed=s,reused=hist,train_seconds=sum(float(x["train_seconds"]) for x in runs),
                train_peak_mib=max(float(x["peak_mib"]) for x in runs))
            for p in ("G2","G0"):
                r, = [x for x in calls if x["protocol"]==p and int(x["seed"])==s and x.get("role","M1")=="M1"]
                rec[p+"_shared_seconds_per_model"] = float(r["seconds"])/int(r["models"])
                rec[p+"_shared_peak_mib"] = float(r["peak_allocated_mib"])
            rows.append(rec)
    return rows


def plot(out,table,pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    colors = ["#667085","#235696","#008575","#c15c21","#753da3"]
    fig,ax = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for axes,k,label in zip(ax.flat,("foreground_miou","tower_iou","line_iou","line_to_tower"),
                            ("Foreground mIoU (%)","Tower IoU (%)","Line IoU (%)","Line → Tower (points)")):
        for g,color in zip(GROUPS,colors):
            rows = [r for r in table if r["protocol"]=="G2" and r["scope"]=="ALL_VAL"
                    and r["group"]==g and type(r["period"]) is int]
            axes.plot([r["period"] for r in rows],[r[k]*(1 if k in ERRORS else 100) for r in rows],
                      marker="o",ms=4,color=color,label=g)
        axes.set(ylabel=label,xlabel="Evaluated epoch",xticks=CFG["epochs_g2"])
        axes.grid(alpha=.2)
    ax[0,0].legend(ncol=3,fontsize=8)
    fig.suptitle("G2 · ALL_VAL · three paired seeds")
    fig.savefig(folder/"g2_trajectories.png",dpi=165)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,4.5),layout="constrained")
    rows = [r for r in pairs if r["protocol"]=="G2" and r["scope"]=="ALL_VAL" and
            r["period"]==20 and r["metric"]=="foreground_miou"]
    for i,s in enumerate(SEEDS):
        ax.scatter([100*r[f"seed{s}"] for r in rows],np.arange(len(rows))+(i-1)*.13,
                   s=32,color=colors[i+1],label=f"Seed {s}")
    ax.axvline(0,color="#666",lw=1)
    ax.set(yticks=np.arange(len(rows)),yticklabels=[r["comparison"] for r in rows],
           xlabel="Paired change in foreground mIoU (percentage points)",title="G2 · ALL_VAL · epoch 20")
    ax.grid(axis="x",alpha=.2)
    ax.legend(ncol=3,fontsize=8)
    fig.savefig(folder/"paired_effects.png",dpi=165)
    plt.close(fig)


def run(out):
    assert read_json(out/"baseline_reproduction.json")["status"]=="PASS"
    db = read_scores(out)
    groups,pairs,interactions,table = aggregate(db)
    csv_out(out/"mean_std_comparison.csv",groups)
    csv_out(out/"paired_improvement.csv",pairs)
    csv_out(out/"factorial_interaction.csv",interactions)
    csv_out(out/"final_ablation_table.csv",table)
    csv_out(out/"per_scene_comparison.csv",[r for r in db.values() if r["scope"]!="ALL_VAL"])
    csv_out(out/"class_confusion_comparison.csv",list(db.values()))
    csv_out(out/"resource_statistics.csv",resources(out))
    plot(out,table,pairs)
    write_json(out/"comparison_audit.json",dict(status="PASS",scored_rows=len(db),interactions=len(interactions),
               pair_rows=len(pairs),code_sha256=sources(),command=[sys.executable,"-Bu",*sys.argv]))
    print("COMPARISON_PASS",len(table),len(interactions),flush=True)


if __name__=="__main__":
    run(run_dir(sys.argv[1]))
