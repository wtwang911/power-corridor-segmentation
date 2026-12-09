"""汇总多种子固定轮次及种子内配对结果。"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
from types import SimpleNamespace

from run import OUTPUT, SEEDS, VERSIONS, original, read_csv, read_json, sha

import numpy as np
import torch
from compare_results import score_columns
from diagnostics import batchnorm_summary
from sampling import write_csv

SCOPES = ("ALL_VAL", "TOPOLOGY_DEV", "0923", "1116", "2428")
COMPARISONS = (("V7-B", "V7-A"), ("V7-C", "V7-A"), ("V7-C", "V7-B"))
METRICS = ("foreground_miou", "miou", "oa", "background_iou", "tower_iou", "line_iou",
           "tower_precision", "tower_recall", "tower_f1", "line_precision", "line_recall", "line_f1",
           "background_to_tower", "background_to_line", "tower_to_line", "line_to_tower")


def scopes(scores):
    return dict(ALL_VAL=scores,TOPOLOGY_DEV=scores["topology_dev"],**scores["by_scene"])


def statistics(values):
    a = np.asarray([v for v in values if v is not None], dtype=np.float64)
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,sample_std=float(a.std(ddof=1)) if len(a)>1 else None)


def records(seed, version, hist, scores, best_epoch):
    for checkpoint, epoch_list in (("epoch",range(1,6)),("best",(best_epoch,)),("final",(5,))):
        for epoch in epoch_list:
            h = hist[epoch-1]
            for scope, s in scopes(scores[epoch-1]).items():
                yield dict(seed=seed,version=version,checkpoint=checkpoint,epoch=epoch,scope=scope,
                           train_loss=float(h["train_loss"]),train_seconds=float(h["train_seconds"]),
                           validation_seconds=float(h["validation_seconds"]),peak_allocated_mib=float(h["peak_allocated_mib"]),
                           optimizer_steps=int(h["optimizer_steps"]), **score_columns(s),**s["errors"])


def loss_and_gradient(diag, key, prefix):
    return {f"{prefix}_{stat}":diag.get(key,{}).get(stat) for stat in ("count","mean","sample_std","min","p25","median","p75","p95","max")}


def stable_record(out, seed, version, history, epoch, scores, saved_bn):
    directory=out/f"seed_{seed}"/version
    raw = directory/f"diagnostics_epoch_{epoch:03}.json"
    diag = read_json(raw) if raw.is_file() else {}
    bn = diag.get("batchnorm",saved_bn.get(epoch,{}))
    val=scores[epoch-1]
    loss={**loss_and_gradient(diag,"loss","block_loss"),**loss_and_gradient(diag,"gradient_l2_norm","gradient_l2")}
    names=[f"prediction_{c}" for c in ("background","tower","line")]
    names += [f"prediction_supervised_{c}" for c in ("background","tower","line")]
    names += [f"pseudo_{k}" for k in val["errors"]]
    metrics={f"train_{k}":diag.get("training_totals",{}).get(k) for k in names}
    metrics.update({f"val_prediction_{c}":int(val["pred_counts"][i]) for i,c in enumerate(("background","tower","line"))})
    metrics.update({f"val_{k}":v for k,v in val["errors"].items()})
    return dict(seed=seed,version=version,epoch=epoch,diagnostics_source="live" if diag else "archive",
                train_loss=float(history[epoch-1]["train_loss"]),validation_line_iou=val["classes"]["Line"]["iou"],
                model_eval_observed=diag.get("validation_eval_mode"),validation_forwards=diag.get("validation_forwards"),
                bn_source="live" if diag else "checkpoint" if bn else "unavailable",
                bn_layers=len(bn["layers"]) if bn else None,bn_finite_and_nonnegative=bn.get("finite_and_nonnegative"),
                bn_readonly_eval=diag.get("batchnorm_unchanged_after_eval"),
                bn_sha256=bn.get("buffer_sha256"),**loss,**metrics)


def read_experiment(out):
    all_records,confusion,stability,tail=[],[],[],[]
    baseline_bn={}
    cfg=read_json(out/"config.json")["reference_protocol"]
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    for seed in SEEDS:
        for version in VERSIONS:
            directory=out/f"seed_{seed}"/version
            history=read_csv(directory/"history.csv")
            result=read_json(directory/"result.json")
            best=read_json(directory/"best.json")
            assert result["status"]=="PASS" and result["steps"]==1260
            assert [int(row["optimizer_steps"]) for row in history]==[252,504,756,1008,1260]
            scores=[read_json(directory/f"validation_epoch_{e:03}.json") for e in range(1,6)]
            for h,s in zip(history,scores):
                assert float(h["foreground_miou"])==s["foreground_miou"]
            best_epoch=max(range(1,6),key=lambda e:scores[e-1]["foreground_miou"])
            assert best["epoch"]==best_epoch and best["scores"]==scores[best_epoch-1]
            bn={}
            for kind, epoch in (("best",best_epoch),("last",5)):
                ckpt=torch.load(directory/f"{kind}.pt",weights_only=True,map_location="cpu")
                assert ckpt["epoch"]==epoch and ckpt["label_variant"]==version and ckpt["config"]["seed"]==seed
                assert {int(v["step"].item()) for v in ckpt["optimizer"]["state"].values()}=={epoch*252}
                if seed==42:
                    model=Network(SimpleNamespace(**cfg["model"]))
                    model.load_state_dict(ckpt["model"])
                    bn[epoch]=batchnorm_summary(model)
                    assert bn[epoch]["finite_and_nonnegative"]
            if seed==42:
                baseline_bn[version]=bn
            else:
                observed=read_csv(directory/"block_diagnostics.csv")
                assert len(observed)==1260
                for e in range(1,6):
                    diag=read_json(directory/f"diagnostics_epoch_{e:03}.json")
                    rows=observed[(e-1)*252:e*252]
                    assert [int(r["step"]) for r in rows]==list(range(1,253))
                    assert all(int(r["epoch"])==e for r in rows)
                    assert np.isclose(np.mean([float(r["loss"]) for r in rows]),float(history[e-1]["train_loss"]),rtol=0,atol=1e-12)
                    assert sum(diag["training_totals"][f"prediction_{c}"] for c in ("background","tower","line"))==1032192
                    assert diag["batchnorm"]["finite_and_nonnegative"] and diag["validation_eval_mode"] and diag["batchnorm_unchanged_after_eval"]
            for epoch, score in enumerate(scores,1):
                all_scope=scopes(score)
                by=[np.array(all_scope[k]["confusion_matrix"]) for k in SCOPES[2:]]
                assert np.array_equal(all_scope["ALL_VAL"]["confusion_matrix"],sum(by))
                assert np.array_equal(all_scope["TOPOLOGY_DEV"]["confusion_matrix"],sum(by[1:]))
                for scope, metrics in all_scope.items():
                    cm=np.asarray(metrics["confusion_matrix"])
                    assert int(cm.sum())==metrics["valid_points"]
                    labels=("background","tower","line")
                    confusion.append(dict(seed=seed,version=version,epoch=epoch,scope=scope,valid_points=metrics["valid_points"],
                                          **{f"true_{labels[i]}_pred_{labels[j]}":int(cm[i,j]) for i,j in np.ndindex(3,3)},
                                          **{f"predicted_{c}":int(cm[:,j].sum()) for j,c in enumerate(labels)},**metrics["errors"]))
                stability.append(stable_record(out,seed,version,history,epoch,scores,bn))
            vals=[s["classes"]["Line"]["iou"] for s in scores]
            tail.append(dict(seed=seed,version=version,line_iou_epoch4=vals[3],line_iou_epoch5=vals[4],
                             earlier_peak_line_iou=max(vals[:4]),below_earlier_peak=vals[4]<max(vals[:4]),
                             lower_than_epoch4=vals[4]<vals[3],below_0_45_percent=vals[4]<.0045))
            all_records.extend(records(seed,version,history,scores,best_epoch))
    original.write_json(out/"seed_42_checkpoint_batchnorm.json",baseline_bn)
    return all_records,confusion,stability,tail


def aggregate(rows):
    grouped=defaultdict(list)
    for row in rows:
        key=row["scope"],row["version"],row["checkpoint"],row["epoch"] if row["checkpoint"]=="epoch" else None
        grouped[key].append(row)
    return [dict(scope=scope,version=v,checkpoint=c,epoch=e,metric=k,**statistics([r[k] for r in data]))
            for (scope,v,c,e), data in grouped.items() for k in (*METRICS,"train_loss","train_seconds","peak_allocated_mib")]


def pair(rows):
    by_key={(r["seed"],r["version"],r["scope"],r["checkpoint"],r["epoch"] if r["checkpoint"]=="epoch" else None):r for r in rows}
    details,summary=[],[]
    for scope in SCOPES:
        for checkpoint, epochs in (("epoch",range(1,6)),("best",(None,)),("final",(None,))):
            for epoch in epochs:
                for left,right in COMPARISONS:
                    for metric in ("foreground_miou","tower_iou","line_iou","background_to_tower","background_to_line"):
                        deltas=[]
                        for seed in SEEDS:
                            a,b=(by_key[seed,v,scope,checkpoint,epoch] for v in (left,right))
                            av,bv=a[metric],b[metric]
                            d=None if av is None or bv is None else av-bv
                            deltas.append(d)
                            details.append(dict(scope=scope,checkpoint=checkpoint,matched_epoch=epoch,left=left,right=right,metric=metric,
                                                seed=seed,left_epoch=a["epoch"],right_epoch=b["epoch"],left_value=av,right_value=bv,delta=d))
                        summary.append(dict(scope=scope,checkpoint=checkpoint,matched_epoch=epoch,left=left,right=right,metric=metric,
                                            **statistics(deltas),positive=sum(d>0 for d in deltas if d is not None),
                                            tied=sum(d==0 for d in deltas if d is not None),
                                            negative=sum(d<0 for d in deltas if d is not None)))
    return details,summary


def figures(out, stats, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    target=out/"figures"
    target.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    for ax,metric,title in zip(axes,("foreground_miou","line_iou"),("Foreground mIoU","Line IoU")):
        for version in VERSIONS:
            r=sorted((r for r in stats if r["scope"]=="ALL_VAL" and r["metric"]==metric and
                      r["version"]==version and r["checkpoint"]=="epoch"),key=lambda r:r["epoch"])
            epochs=np.array([r["epoch"] for r in r])
            mean=np.array([r["mean"]*100 for r in r])
            sd=np.array([r["sample_std"]*100 for r in r])
            line,=ax.plot(epochs,mean,marker="o",label=version)
            ax.fill_between(epochs,np.maximum(0,mean-sd),mean+sd,alpha=.16,color=line.get_color())
        ax.set(xlabel="Epoch",ylabel=f"{title} (%)",xticks=np.arange(1,6))
        ax.grid(alpha=.25)
    axes[0].legend(title="Mean ± sample SD")
    fig.savefig(target/"epoch_mean_sd.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.25),sharey=True,layout="constrained")
    for ax, seed in zip(axes,SEEDS):
        for version in VERSIONS:
            r=sorted((r for r in rows if r["seed"]==seed and r["version"]==version and
                      r["scope"]=="ALL_VAL" and r["checkpoint"]=="epoch"),key=lambda r:r["epoch"])
            ax.plot([r["epoch"] for r in r],[100*r["line_iou"] for r in r],marker="o",label=version)
        ax.set(title=f"Seed {seed}",xlabel="Epoch",xticks=np.arange(1,6))
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Line IoU (%)")
    axes[-1].legend()
    fig.savefig(target/"line_iou_by_seed.png",dpi=155)
    plt.close(fig)


def report(out, stats, paired, tail):
    stats_map={(r["scope"],r["version"],r["checkpoint"],r["epoch"],r["metric"]):r for r in stats}
    def scores(version,checkpoint,metric,scope="ALL_VAL"):
        r=stats_map[scope,version,checkpoint,None,metric]
        return f'{100*r["mean"]:.4f}% ± {100*r["sample_std"]:.4f} 个百分点'
    def select(left,right,checkpoint,metric,scope="ALL_VAL",epoch=None):
        r,=[r for r in paired if (r["scope"],r["left"],r["right"],r["checkpoint"],r["metric"],r["matched_epoch"])==
           (scope,left,right,checkpoint,metric,epoch)]
        return r
    lines=["# V7.0-R · 三个配对随机种子", "",
           "复用种子 42 的三组 V7.0 记录。种子 43、44 各完成 A、B、C 三组，各组 5 轮和 1,260 次更新。"
           "同一种子共享初始化、块索引、每轮顺序、Adam 初始状态与确定性设置。", "",
           "| 标签组 | 最佳前景 mIoU | 第 5 轮前景 mIoU | 最佳模型 Tower IoU | 最佳模型 Line IoU |",
           "|---|---:|---:|---:|---:|"]
    for v in VERSIONS:
        lines.append(f'| {v} | {scores(v,"best","foreground_miou")} | {scores(v,"final","foreground_miou")} | '
                     f'{scores(v,"best","tower_iou")} | {scores(v,"best","line_iou")} |')
    lines.extend(["", "均值和样本标准差按三个种子计算。最佳轮按照原协议用 ALL_VAL 前景 mIoU 选取。"
                  "固定轮次的结果另列，以便区分同轮比较和各组分别选峰值的比较。", "",
                  "| 配对 | 最佳前景 mIoU 平均差／胜出种子 | 第 5 轮平均差／胜出种子 | 最佳 Line IoU 平均差／胜出种子 |",
                  "|---|---:|---:|---:|"])
    for a,b in COMPARISONS:
        groups=[select(a,b,c,m) for c,m in (("best","foreground_miou"),("final","foreground_miou"),("best","line_iou"))]
        formatted=[f'{r["mean"]*100:+.4f} 个百分点／{r["positive"]}/{r["n"]}' for r in groups]
        lines.append(f"| {a} − {b} | " + " | ".join(formatted)+" |")
    lines.extend(["", "### 固定轮次配对", "",
                  "| 比较 | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for a,b in COMPARISONS:
        rr=[select(a,b,"epoch","foreground_miou",epoch=e) for e in range(1,6)]
        lines.append(f"| {a} − {b} | " +
                     " | ".join(f'{r["mean"]*100:+.4f} 个百分点／{r["positive"]}/3' for r in rr)+" |")
    lines.extend(["", "每格依次列出平均差和较高前景 mIoU 的种子数。逐个配对差值保留在 CSV。", "",
                  "### 场景差异与第 5 轮", "",
                  "| 验证范围 | 4A − V5.1 最佳配对前景 mIoU | 4B − V5.1 最佳配对前景 mIoU |",
                  "|---|---:|---:|"])
    for scope in SCOPES:
        diff=[select(v,"V7-A","best","foreground_miou",scope=scope) for v in ("V7-B","V7-C")]
        lines.append(f"| {scope} | " + " | ".join(f'{r["mean"]*100:+.4f} 个百分点／{r["positive"]}/{r["n"]}' for r in diff)+" |")
    lines.extend(["", f'9 次训练中有 {sum(r["below_earlier_peak"] for r in tail)} 次第 5 轮 Line IoU 低于前四轮峰值，'
                  f'{sum(r["lower_than_epoch4"] for r in tail)} 次低于第 4 轮，'
                  f'{sum(r["below_0_45_percent"] for r in tail)} 次低于 0.45%。', "",
                  "种子 43、44 记录了梯度和 BN。所有这些验证前向实际处于 eval，BN 缓冲区在整景评价前后逐字节一致。"
                  "种子 42 的逐块 Loss、梯度、训练预测及运行时 eval 标记未留存，BN 仅从原最优及末轮权重读取。"
                  "这些观察用于描述训练波动。实验未分离 BN 的因果贡献。", "",
                  "三种子结果是当前数据划分上的初步配对证据。三个验证场景曾参与方法开发，统计强度与独立泛化仍有限。未使用测试集。", "",
                  "[逐个种子及轮次](multiseed_metrics.csv) · [均值和样本标准差](mean_std_comparison.csv) · "
                  "[逐个配对差值](paired_improvement.csv) · [逐景结果](per_scene_comparison.csv) · [只读训练诊断](training_stability_statistics.csv)"])
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir",type=Path)
    out=p.parse_args().run_dir.resolve()
    assert out.parent==OUTPUT.resolve()
    result=read_json(out/"result.json")
    assert result["status"] in ("TRAINING_PASS","PASS") and result["new_trainings"]==6 and result["reused_trainings"]==3
    rows,confusion,stability,tail=read_experiment(out)
    assert len(rows)==315 and len(confusion)==225 and len(stability)==45
    stats=aggregate(rows)
    paired,paired_summary=pair(rows)
    write_csv(out/"multiseed_metrics.csv",[r for r in rows if r["scope"]=="ALL_VAL"])
    write_csv(out/"per_scene_comparison.csv",rows)
    write_csv(out/"mean_std_comparison.csv",stats)
    write_csv(out/"per_epoch_comparison.csv",[r for r in stats if r["checkpoint"]=="epoch"])
    write_csv(out/"paired_improvement.csv",paired)
    write_csv(out/"paired_improvement_summary.csv",paired_summary)
    write_csv(out/"class_confusion_diagnosis.csv",confusion)
    write_csv(out/"training_stability_statistics.csv",stability)
    write_csv(out/"line_epoch5_diagnosis.csv",tail)
    figures(out,stats,rows)
    report(out,stats,paired_summary,tail)
    result.update(status="PASS",stage="summary_complete",summary_source_sha256=sha(Path(__file__)),
                  validation_epochs_verified=45,checkpoints_verified=18,training_block_diagnostics_count=7560)
    original.write_json(out/"result.json",result)
    print("PASS",out)


if __name__=="__main__":
    main()
