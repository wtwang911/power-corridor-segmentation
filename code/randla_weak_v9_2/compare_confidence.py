"""固定轮与预设轮最佳分开统计。所有场景共用 ALL_VAL 的最佳轮。"""
import json
import sys
from statistics import mean, stdev

from runtime92 import (CFG, GROUPS, ROOT, SEEDS, SCOPES, read_json, read_csv, csv_out,
                       write_json, source_hashes, sha)
from compare_results_v8 import flat
from compare_long import aggregate
import numpy as np

METHODS=("G2","G0")
METRICS=("foreground_miou","tower_precision","tower_recall","tower_iou","line_precision","line_recall","line_iou",
         "background_errors","tower_to_background","line_to_tower","tower_to_line","background_to_tower","background_to_line")


def prepare_scores(out):
    rows=[]
    for p in METHODS:
        for r in read_csv(out/("epoch_metrics_"+p.lower()+".csv")):
            rows.append(flat(p,int(r["epoch"]),int(r["seed"]),r["group"],r["scope"],json.loads(r["confusion_matrix"]),r["source"]))
    table={(x["protocol"],x["seed"],x["group"],x["epoch"],x["scope"]):x for x in rows}
    assert len(rows)==len(table)==585
    for p in METHODS:
        for s in SEEDS:
            for g in GROUPS:
                for e in CFG["epochs_"+p.lower()]:
                    cm={sc:np.array(json.loads(table[p,s,g,e,sc]["confusion_matrix"])) for sc in SCOPES}
                    assert np.array_equal(cm["1116"]+cm["2428"],cm["TOPOLOGY_DEV"])
                    assert np.array_equal(cm["TOPOLOGY_DEV"]+cm["0923"],cm["ALL_VAL"])
                    assert cm["ALL_VAL"].sum(1).tolist()==[6428083,24287,58636]
    return rows


PAIRS = (("C0","C1"),("C0","C2"),("C1","C2"))


def paired(rows):
    # 旧版聚合器接收两组，每次保留完整配对，单组均值与最佳轮表按组去重。
    summaries, best, deltas = [], [], []
    seen = set()
    for a,b in PAIRS:
        mapping = {a:"L0",b:"L1"}
        reverse = {v:k for k,v in mapping.items()}
        sr,ds,bs = aggregate([dict(x,group=mapping[x["group"]]) for x in rows if x["group"] in mapping])
        for source,target in ((sr,summaries),(bs,best)):
            for r in source:
                g = reverse[r["group"]]
                if g not in seen:
                    target.append(dict(r,group=g))
        seen.update([a,b])
        for r in ds:
            # 每个种子均保留正负方向。错分数量以减少为改善。
            errors = r["metric"].endswith("_errors") or "_to_" in r["metric"]
            delta = r["delta"]
            row = {k.replace("L0","reference").replace("L1","alternative"):v for k,v in r.items()}
            row.update(comparison=b+"-"+a,reference_group=a,alternative_group=b,
                       negative_is_better=errors,improved=None if delta is None else (delta<0 if errors else delta>0))
            deltas.append(row)
    for i in range(0,len(deltas),3):
        group = deltas[i:i+3]
        assert [r["seed"] for r in group]==SEEDS
        for r in group:
            r["wins"] = sum(x["improved"] is True for x in group)
    return summaries,deltas,best


def training(out):
    rows = read_csv(out/"training_history.csv")
    resources = []
    for g in GROUPS:
        for s in SEEDS:
            logs = [r for r in rows if (r["group"],int(r["seed"]))==(g,s)]
            assert [int(r["optimizer_steps"]) for r in logs]==list(range(252,5041,252))
            resources.append(dict(group=g,seed=s,reused=g=="C0",optimizer_steps=5040,
                                  train_seconds=sum(float(r["train_seconds"]) for r in logs),
                                  peak_mib=max(float(r["peak_mib"]) for r in logs)))
    csv_out(out/"resource_statistics.csv",resources)
    stats = []
    for level,name in (("class","classwise_training_loss"),("source","provenance_training_loss"),
                       ("confidence","confidence_training_loss"),("probe","checkpoint_fit_probe")):
        table = {}
        for r in read_csv(out/(name+".csv")):
            key = (level,r.get("level",level),r["label"],r["group"],int(r["epoch"]))
            table.setdefault(key,[]).append(r)
        for (kind,stratum,label,g,e),runs in table.items():
            assert sorted(int(x["seed"]) for x in runs)==SEEDS
            row = dict(kind=kind,stratum=stratum,label=label,group=g,epoch=e,events=int(runs[0]["events"]))
            for k in ("mean_ce","pseudo_accuracy","weight_mass","numerator","normalized_block_contribution"):
                vals = [float(x[k]) for x in runs if x.get(k)]
                row[k] = mean(vals) if vals else None
                row[k+"_std"] = stdev(vals) if vals else None
            stats.append(row)
    csv_out(out/"training_diagnostics.csv",stats)
    return stats


def plot(out,summary,diag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    colors = {"C0":"#355881","C1":"#be5419","C2":"#008875"}
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for ax,k,title in zip(axes.flat,("foreground_miou","tower_iou","line_iou","tower_precision","tower_recall","background_errors"),
                          ("Foreground mIoU (%)","Tower IoU (%)","Line IoU (%)","Tower precision (%)","Tower recall (%)","Background false positives")):
        for g in GROUPS:
            data = [x for x in summary if x["protocol"]=="G2" and x["scope"]=="ALL_VAL" and x["group"]==g
                    and x["metric"]==k and isinstance(x["epoch"],int)]
            factor = 1 if k=="background_errors" else 100
            ax.errorbar([x["epoch"] for x in data],[factor*x["mean"] for x in data],
                        yerr=[factor*x["sample_std"] for x in data],color=colors[g],marker="o",capsize=2,label=g)
        ax.set(title=title,xticks=CFG["epochs_g2"],xlabel="Scheduled epoch")
        ax.grid(alpha=.18)
    axes[0,0].legend()
    fig.suptitle("G2 / ALL_VAL    |    Mean and sample SD across three paired seeds")
    fig.savefig(folder/"g2_comparison.png",dpi=160)
    plt.close(fig)
    labels = ["Tower_seed","Tower_expansion","TASP_Tower_propagation","Line_seed","TASP_Line_propagation"]
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),layout="constrained",sharey=True)
    for g,ax in zip(GROUPS[1:],axes):
        for label in labels:
            data = sorted((x["epoch"],x["pseudo_accuracy"]*100) for x in diag
                          if x["group"]==g and x["kind"]=="source" and x["label"]==label)
            ax.plot(*zip(*data),label=label.replace("_"," "))
        ax.set(title=g,xticks=[1,5,10,15,20],xlabel="Training epoch",ylim=(0,101))
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Agreement with pseudo labels (%)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Online training fit by source    |    Three-seed means")
    fig.savefig(folder/"source_fit.png",dpi=160)
    plt.close(fig)


def report(out,summary,deltas,diag):
    db = {(r["protocol"],r["scope"],r["group"],r["epoch"],r["metric"]):r for r in summary}
    def fmt(x):
        return "—" if x is None else f"{x*100:.4f}"
    doc = ["# V9.2 伪标签置信度感知损失","","三个配对随机种子 42、43、44。C0 复用 V9.0 L0。仅改变块内权重。主指标为 G2 ALL_VAL 第 20 轮前景 mIoU。结果仅来自验证场景。",
           "","[详细解读](interpretation.md) · [置信度审计](confidence_audit.json) · [逐种子配对](paired_improvement.csv) · [文件清单](artifact_manifest.csv)","",
           "252 个固定块中 C1 的相对权重改变 136 块，C2 改变 126 块。Tower 和 Line 块内含两档置信度的块分别有 112 和 79 个。原始种子为 1，历史扩充和 TASP 新增点均为 0.5，无法用这一字段区分两类扩充。"]
    for p in METHODS:
        doc += ["",f"## {p} 前景 mIoU","","均值与样本标准差用百分数表示，配对差用百分点表示，括号内为胜出种子数。","","| 轮次 | C0 | C1 | C2 | C1−C0 | C2−C0 | C2−C1 |","|---|---:|---:|---:|---:|---:|---:|"]
        for e in (*CFG["epochs_"+p.lower()],"late_mean","best_scheduled"):
            rows = [db[p,"ALL_VAL",g,e,"foreground_miou"] for g in GROUPS]
            cells = [fmt(x["mean"])+" ± "+fmt(x["sample_std"]) for x in rows]
            for a,b in PAIRS:
                q = next(r for r in deltas if (r["protocol"],r["scope"],r["epoch"],r["metric"],r["comparison"])==
                         (p,"ALL_VAL",e,"foreground_miou",b+"-"+a))
                cells.append(f'{q["mean"]*100:+.4f} ({q["wins"]}/3)')
            label = {"late_mean":"10、15、20 轮平均","best_scheduled":"预设轮中最佳"}.get(e,e)
            doc.append(f'| {label} | {" | ".join(cells)} |')
    doc += ["","末三次先在每个种子内平均。最佳仅在该协议预设轮中按各自 ALL_VAL 选择，逐场景沿用该轮。三种子不足以证明统计显著性。","","![类别曲线](figures/g2_comparison.png)","",
            "## G2 末轮类别与混淆","","| 指标 | C0 | C1 | C2 |","|---|---:|---:|---:|"]
    for i,k in enumerate(METRICS):
        vs = [db["G2","ALL_VAL",g,20,k]["mean"] for g in GROUPS]
        cells = [fmt(x)+"%" if i<7 else f"{x:,.1f}" for x in vs]
        doc.append(f'| {k} | {" | ".join(cells)} |')
    doc += ["","## G2 末轮场景表现（%）","","| 场景 | 组 | 前景 mIoU | Tower P | Tower R | Tower IoU | Line P | Line R | Line IoU |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in SCOPES:
        for g in GROUPS:
            vals = [fmt(db["G2",scope,g,20,k]["mean"]) for k in METRICS[:7]]
            doc.append(f'| {scope} | {g} | {" | ".join(vals)} |')
    doc += ["","0923 无真实 Tower。分母为零时指标未定义，均值仅包含有定义的种子。","","## 末轮伪标签拟合","","每格为平均未加权 CE 和拟合率。历史 C0 只有按类在线记录。为按来源公平比较，另以末轮检查点对相同 S0 做 eval 回放，保持模型和 BN 不变。两种口径分别汇报。","","| 口径 | 类别或来源 | C0 | C1 | C2 |","|---|---|---:|---:|---:|"]
    for kind,level in (("class","class"),("source","source"),("confidence","confidence"),("probe","source")):
        rows = [r for r in diag if (r["kind"],r["stratum"],r["epoch"])==(kind,level,20)]
        for label in dict.fromkeys(r["label"] for r in rows):
            look = {r["group"]:r for r in rows if r["label"]==label}
            vals = [f'{look[g]["mean_ce"]:.4f} / {look[g]["pseudo_accuracy"]:.2%}' if g in look else "—" for g in GROUPS]
            doc.append(f'| {"回放" if kind=="probe" else "在线"} | {label} | {" | ".join(vals)} |')
    doc += ["","拟合率仅相对于伪标签。优化目标的数值不直接横比。逐块损失贡献为每块该类分子除以整块权重总量后跨块平均，与累计分子占比和梯度贡献分开。","","![来源拟合](figures/source_fit.png)"]
    (out/"summary.md").write_text("\n".join(doc)+"\n",encoding="utf-8")


def main(out):
    assert read_json(out/"evaluation_audit.json")["status"]==read_json(out/"fit_probe_audit.json")["status"]=="PASS"
    rows = prepare_scores(out)
    summary,deltas,best = paired(rows)
    csv_out(out/"mean_std_comparison.csv",summary)
    csv_out(out/"paired_improvement.csv",deltas)
    csv_out(out/"best_scheduled.csv",best)
    csv_out(out/"per_scene_comparison.csv",[r for r in rows if r["scope"]!="ALL_VAL"])
    csv_out(out/"class_confusion_comparison.csv",[{k:v for k,v in r.items() if "_to_" in k or k.startswith(("predicted_","true_"))
            or k in ("protocol","scope","group","seed","epoch","confusion_matrix","background_errors")} for r in rows])
    diag = training(out)
    plot(out,summary,diag)
    report(out,summary,deltas,diag)
    write_json(out/"result.json",dict(status="PASS",run_id=out.name,primary=CFG["primary"],new_runs=6,reused=3,
        epochs=20,optimizer_updates_per_run=5040,training_updates=30240,smoke_steps_excluded=9,new_checkpoints=120,
        reused_checkpoints=60,validation_g2_new=48,validation_g0_new=30,uses_test=False,n2=False,
        code_sha256=source_hashes(),command=[sys.executable,"-Bu",*sys.argv],
        hashes={k:sha(out/k) for k in ("confidence_audit.json","config.json","evaluation_audit.json","checkpoint_manifest.csv")},
        primary_stats=[x for x in summary if (x["protocol"],x["scope"],x["epoch"],x["metric"])==("G2","ALL_VAL",20,"foreground_miou")]))
    print("SUMMARY_PASS",out)


if __name__=="__main__":
    main(ROOT/sys.argv[1])
