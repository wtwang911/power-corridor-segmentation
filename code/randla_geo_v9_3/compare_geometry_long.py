"""沿用 V9.0 的同种子对照，区分固定轮、末三次均值和预设轮最佳。"""
from statistics import mean, stdev
import json
import sys
from runtime93 import (CFG, GROUPS, SEEDS, SCOPES, CHANNELS, read_csv, read_json, frozen,
                       csv_out, write_json, sources, run_dir)
from compare_long import aggregate
from compare_results_v8 import flat

METRICS = ("foreground_miou","tower_precision","tower_recall","tower_iou","line_precision","line_recall",
           "line_iou","background_iou","miou","oa","background_to_tower","background_to_line",
           "background_errors","tower_to_background","line_to_tower","tower_to_line")


def scores(out):
    rows = []
    for p in ("G2","G0"):
        for x in read_csv(out/f"epoch_metrics_{p.lower()}.csv"):
            g,s,e = x["group"],int(x["seed"]),int(x["epoch"])
            assert g in GROUPS and s in SEEDS and e in CFG["epochs_"+p.lower()]
            r = flat(p,e,s,g,x["scope"],json.loads(x["confusion_matrix"]),x["source"])
            for k in METRICS:
                assert x[k]=="" if r[k] is None else float(x[k])==r[k]
            rows.append(r)
    assert len(rows)==len({(x["protocol"],x["seed"],x["epoch"],x["group"],x["scope"]) for x in rows})==390
    return rows


def compare(rows):
    # L0、L1 仅作为历史聚合器的位置参数，输出前恢复几何组名。
    sr,ds,best = aggregate([dict(r,group=r["group"].replace("M","L")) for r in rows])
    for r in sr+best:
        r["group"] = r["group"].replace("L","M")
    pairs = []
    for i in range(0,len(ds),3):
        group = ds[i:i+3]
        metric = group[0]["metric"]
        assert [x["seed"] for x in group]==SEEDS
        direction = -1 if "_to_" in metric or metric=="background_errors" else 1
        wins = sum(x["delta"] is not None and direction*x["delta"]>0 for x in group)
        for x in group:
            r = {k.replace("L0","M0").replace("L1","M1"):v for k,v in x.items()}
            r.update(comparison="M1-M0",wins=wins if metric in METRICS else None,
                     direction=("lower" if direction<0 else "higher") if metric in METRICS else "count")
            pairs.append(r)
    return sr,pairs,best


def resources(out):
    history = read_csv(out/"training_history.csv")
    timings = read_csv(out/"inference_resources.csv")
    past = read_csv(frozen("inference_resources.csv"))
    rows = []
    for g in GROUPS:
        for seed in SEEDS:
            h = [r for r in history if r["group"]==g and int(r["seed"])==seed]
            assert [int(t["optimizer_steps"]) for t in h]==list(range(252,5041,252))
            r = dict(seed=seed,group=g,parameters=1236539 if g=="M0" else 1236683,
                     train_seconds=sum(float(x["train_seconds"]) for x in h),
                     peak_mib=max(float(x["peak_mib"]) for x in h),updates=5040,reused=g=="M0")
            for p in ("G2","G0"):
                # 历史推理多模型共用同一输入，时间只能按模型均摊。
                t, = [x for x in (past if g=="M0" else timings) if int(x["seed"])==seed
                      and x["protocol"]==p and x.get("role","M1")=="M1"]
                r[p+"_batch_models"] = int(t["models"])
                r[p+"_batch_seconds"] = float(t["seconds"])
                r[p+"_amortized_seconds"] = float(t["seconds"])/int(t["models"])
                r[p+"_batch_peak_mib"] = float(t["peak_allocated_mib"])
            rows.append(r)
    csv_out(out/"resource_statistics.csv",rows)


def plots(out,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    target = out/"figures"
    target.mkdir(exist_ok=True)
    fig,axes = plt.subplots(2,3,figsize=(13,7),layout="constrained")
    for ax,k,title in zip(axes.flat,("foreground_miou","tower_iou","line_iou","tower_recall","line_to_tower","background_errors"),
                           ("Foreground mIoU (%)","Tower IoU (%)","Line IoU (%)","Tower recall (%)","Line predicted as Tower","Background false positives")):
        for g,color in zip(GROUPS,("#27587e","#bb5527")):
            data = [r for r in summary if (r["protocol"],r["scope"],r["group"],r["metric"])==("G2","ALL_VAL",g,k)
                    and isinstance(r["epoch"],int)]
            a = 1 if k in ("line_to_tower","background_errors") else 100
            ax.errorbar([r["epoch"] for r in data],[a*r["mean"] for r in data],
                        yerr=[a*r["sample_std"] for r in data],marker="o",color=color,label=g,capsize=2)
        ax.set(title=title,xticks=CFG["epochs_g2"],xlabel="Scheduled epoch")
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle("G2 / ALL_VAL    |    M0 XYZ vs M1 XYZ + geometry    |    3 seeds, mean and sample SD")
    fig.savefig(target/"g2_comparison.png",dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    data = read_csv(out/"projection_contribution.csv")
    for ax,k,title in zip(axes,("weight_l2","grad_l2_mean","response_rms"),
                          ("Weight norm","Mean block gradient norm","Linear response RMS")):
        for key in CHANNELS:
            x = [mean(float(r[k]) for r in data if r["channel"]==key and r["group"]=="M1" and int(r["epoch"])==e)
                 for e in range(1,21)]
            ax.plot(range(1,21),x,label=key)
        ax.set(title=title,xticks=(1,5,10,15,20),xlabel="Training epoch")
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.suptitle("M1 input projection    |    Three-seed averages on fixed S0 blocks")
    fig.savefig(target/"projection.png",dpi=160)
    plt.close(fig)


def report(out,sr,pairs,rows):
    db = {(r["protocol"],r["scope"],r["group"],r["epoch"],r["metric"]):r for r in sr}
    def fmt(v):
        return "—" if v is None else f"{100*v:.4f}"
    doc = ["# V9.3 多尺度几何特征长程复核","","M0 复用 V9.0 L0。M1 从头训练 V8.0 F2，经 21 维输入映射到 8 个通道。TASP-4A、S0、E2、XYZ 邻域、20 轮、三个配对种子。主指标固定为第 20 轮 G2 ALL_VAL 前景 mIoU。",
           "","[实验解读](interpretation.md) · [逐种子配对](paired_improvement.csv) · [复现检查](baseline_reproduction.json) · [清单](artifact_manifest.csv)"]
    for p in ("G2","G0"):
        doc += ["",f"## {p} 前景 mIoU（%）","","均值 ± 样本标准差。配对差以百分点计。","","| 轮次 | M0 | M1 | M1−M0 | 胜出 |","|---|---:|---:|---:|---:|"]
        for e in (*CFG["epochs_"+p.lower()],"late_mean","best_scheduled"):
            a,b = [db[p,"ALL_VAL",g,e,"foreground_miou"] for g in GROUPS]
            q = next(r for r in pairs if (r["protocol"],r["scope"],r["epoch"],r["metric"])==(p,"ALL_VAL",e,"foreground_miou"))
            cells = [fmt(t["mean"])+" ± "+fmt(t["sample_std"]) for t in (a,b,q)]
            label = {"late_mean":"10、15、20 轮平均","best_scheduled":"预设轮中最佳"}.get(e,e)
            doc.append(f'| {label} | {" | ".join(cells)} | {q["wins"]}/3 |')
    doc += ["","末三次均值先在各个种子内计算。预设轮最佳仅在实际安排的评价轮中按各自 ALL_VAL 选择，各场景沿用同一轮。历史 G0 第 2 至 4 轮回放只用于复核。","",
            "## G2 逐种子前景 mIoU（%）","","| 轮次 | 42 M0 | 42 M1 | 43 M0 | 43 M1 | 44 M0 | 44 M1 |","|---|---:|---:|---:|---:|---:|---:|"]
    for e in CFG["epochs_g2"]:
        cells = [fmt(next(r["foreground_miou"] for r in rows if (r["protocol"],r["scope"],r["epoch"],r["seed"],r["group"])==
                     ("G2","ALL_VAL",e,s,g))) for s in SEEDS for g in GROUPS]
        doc.append(f'| {e} | {" | ".join(cells)} |')
    doc += ["","![整景结果](figures/g2_comparison.png)","","## 末轮 G2 ALL_VAL","","| 指标 | M0 | M1 | 差值 | M1 胜出 |","|---|---:|---:|---:|---:|"]
    for i,k in enumerate(METRICS):
        q = next(t for t in pairs if (t["protocol"],t["scope"],t["epoch"],t["metric"])==("G2","ALL_VAL",20,k))
        a,b = [db["G2","ALL_VAL",g,20,k]["mean"] for g in GROUPS]
        cells = [fmt(v) if i<10 else f"{v:,.1f}" for v in (a,b,b-a)]
        doc.append(f'| {k} | {" | ".join(cells)} | {q["wins"]}/3 |')
    doc += ["","前十项以百分数及百分点差表示，错误项以点数表示，减少记为胜出。","","## 末轮 G2 逐场景均值（%）","",
            "| 场景 | 组 | 前景 mIoU | Tower P | Tower R | Tower IoU | Line P | Line R | Line IoU |","|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scope in SCOPES:
        for g in GROUPS:
            cells = [fmt(db["G2",scope,g,20,k]["mean"]) for k in METRICS[:7]]
            doc.append(f'| {scope} | {g} | {" | ".join(cells)} |')
    doc += ["","0923 缺少真实 Tower，未定义值不填零。仅验证集三种子探索，不能据此推断统计显著性。","",
            "## 输入通道与拟合诊断","","[首层响应](projection_contribution.csv) 基于全部 252 个 S0 训练块和独立模型副本。输入响应和权重范数受特征尺度与相关性影响，不能据此判断单独移除某一尺度的精度损失。训练拟合率只相对于伪标签。","",
            "![首层诊断](figures/projection.png)","","[耗时与显存](resource_statistics.csv) · [各类训练 CE](classwise_training_loss.csv) · [逐景指标](per_scene_comparison.csv)"]
    (out/"summary.md").write_text("\n".join(doc)+"\n",encoding="utf-8")


def main(out):
    assert read_json(out/"baseline_reproduction.json")["status"]==read_json(out/"projection_audit.json")["status"]=="PASS"
    rows = scores(out)
    summary,pairs,best = compare(rows)
    csv_out(out/"mean_std_comparison.csv",summary)
    csv_out(out/"paired_improvement.csv",pairs)
    csv_out(out/"best_scheduled.csv",best)
    csv_out(out/"per_scene_comparison.csv",[r for r in rows if r["scope"]!="ALL_VAL"])
    csv_out(out/"class_confusion_comparison.csv",[{k:v for k,v in r.items() if "_to_" in k or k.startswith(("predicted_","true_"))
            or k in ("protocol","scope","group","seed","epoch","confusion_matrix","background_errors")} for r in rows])
    resources(out)
    plots(out,summary)
    report(out,summary,pairs,rows)
    write_json(out/"comparison_audit.json",dict(status="PASS",code_sha256=sources(),command=[sys.executable,"-Bu",*sys.argv],
        primary=[r for r in summary if (r["protocol"],r["scope"],r["epoch"],r["metric"])==("G2","ALL_VAL",20,"foreground_miou")]))
    print("COMPARISON_PASS",out)


if __name__=="__main__":
    main(run_dir(sys.argv[1]))
