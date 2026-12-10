"""按种子比较固定采样、动态采样及目标中心池，只读汇总。"""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

from dynamic_sampling import CFG,GROUPS,OUTPUT,SEEDS,original,read_json,sha

import numpy as np
import torch
from scipy.stats import spearmanr

from compare_results import score_columns
from run import read_csv
from sampling import write_csv
from summarize import scopes,stable_record,statistics

PAIRS=(("S1","S0"),("S2","S1"))
METRICS=("foreground_miou","tower_iou","line_iou","miou","oa","background_to_tower","background_to_line",
         "tower_to_line","line_to_tower","line_to_tower_fraction")
SCOPES=("ALL_VAL","TOPOLOGY_DEV","0923","1116","2428")


def read_results(out,reference):
    full,stability,tail,resources, confusion=[],[],[],[],[]
    observed={}
    runtime={(x["seed"],x["group"]):x for x in read_json(out/"runtime_diagnostics.json")["experiments"]}
    s0_bn=read_json(Path(reference["seeds"]["42"]["source"]).parents[1]/"seed_42_checkpoint_batchnorm.json")["V7-B"]
    for seed,group in product(SEEDS,GROUPS):
        folder=out/f"seed_{seed}"/group
        best=read_json(folder/"best.json")
        result=read_json(folder/"result.json")
        hist=read_csv(folder/"history.csv")
        assert result["status"]=="PASS" and result["steps"]==1260 and [int(r["optimizer_steps"]) for r in hist]==[252,504,756,1008,1260]
        all_scores=[read_json(folder/f"validation_epoch_{e:03}.json") for e in range(1,6)]
        best_epoch=max(range(1,6),key=lambda e:all_scores[e-1]["foreground_miou"])
        assert best_epoch==best["epoch"] and best["scores"]==all_scores[best_epoch-1]
        for filename,epoch in (("best.pt",best_epoch),("last.pt",5)):
            weights=torch.load(folder/filename,map_location="cpu",weights_only=True)
            assert weights["epoch"]==epoch and weights["config"]["seed"]==seed
            assert weights["label_variant"]==("V7-B" if group=="S0" else group)
            assert {int(v["step"].item()) for v in weights["optimizer"]["state"].values()}=={epoch*252}
        for e,all_score in enumerate(all_scores,1):
            detail=scopes(all_score)
            assert np.array_equal(detail["ALL_VAL"]["confusion_matrix"],sum(np.asarray(detail[k]["confusion_matrix"]) for k in SCOPES[2:]))
            assert np.array_equal(detail["TOPOLOGY_DEV"]["confusion_matrix"],sum(np.asarray(detail[k]["confusion_matrix"]) for k in ("1116","2428")))
            assert all_score["foreground_miou"]==float(hist[e-1]["foreground_miou"]) and all_score["valid_points"]==int(hist[e-1]["valid_points"])
            stable=stable_record(out,seed,group,hist,e,all_scores,{int(k):b for k,b in s0_bn.items()} if (seed,group)==(42,"S0") else {})
            if group!="S0":
                assert stable["model_eval_observed"] and stable["bn_finite_and_nonnegative"] and stable["bn_readonly_eval"]
            stability.append(stable)
            for scope,score in detail.items():
                cm=np.array(score["confusion_matrix"])
                name=("background","tower","line")
                confusion.append(dict(seed=seed,group=group,epoch=e,scope=scope,
                        **{f"true_{name[i]}_pred_{name[j]}":int(cm[i,j]) for i,j in np.ndindex(3,3)},
                        **score["errors"]))
                valid_line=int(cm[2].sum())
                row=dict(seed=seed,group=group,scope=scope,epoch=e,optimizer_steps=int(hist[e-1]["optimizer_steps"]),
                         train_loss=float(hist[e-1]["train_loss"]),**score_columns(score),**score["errors"],
                         line_to_tower_fraction=float(cm[2,1]/valid_line) if valid_line else None)
                full.append(dict(checkpoint="epoch",**row))
                if e==best_epoch:
                    full.append(dict(checkpoint="best",**row))
                if e==5:
                    full.append(dict(checkpoint="final",**row))
        path=folder/"block_diagnostics.csv"
        if path.is_file():
            blocks=read_csv(path)
            assert len(blocks)==1260
            for b in blocks:
                observed[seed,group,int(b["epoch"]),int(b["step"])]=b
        if group!="S0":
            assert path.is_file()
        lines=[s["classes"]["Line"]["iou"] for s in all_scores]
        end=all_scores[-1]
        tail.append(dict(seed=seed,group=group,line_iou_epoch4=lines[3],line_iou_epoch5=lines[4],
                         earlier_peak=max(lines[:4]),below_epoch4=lines[4]<lines[3],below_earlier_peak=lines[4]<max(lines[:4]),
                         below_0_45_percent=lines[4]<.0045,
                         true_line_pred_tower_fraction=end["confusion_matrix"][2][1]/end["gt_counts"][2]))
        res=runtime.get((seed,group),{})
        resources.append(dict(seed=seed,group=group,train_seconds=sum(float(r["train_seconds"]) for r in hist),
                         validation_seconds=sum(float(r["validation_seconds"]) for r in hist),
                         max_train_allocated_mib=max(float(r["peak_allocated_mib"]) for r in hist),
                         max_train_reserved_mib=max(float(r["peak_reserved_mib"]) for r in hist),
                         max_val_allocated_mib=max(float(r["validation_peak_allocated_mib"]) for r in hist),
                         group_wall_seconds=res.get("wall_seconds"),process_peak_rss_mib=res.get("process_peak_rss_mib")))
    return full,stability,tail,resources,observed,confusion


def comparisons(rows):
    matched=defaultdict(list)
    for r in rows:
        matched[r["scope"],r["group"],r["checkpoint"],r["epoch"] if r["checkpoint"]=="epoch" else None].append(r)
    aggs=[]
    for (scope,group,kind,epoch),subset in matched.items():
        assert sorted(r["seed"] for r in subset)==list(SEEDS)
        for k in (*METRICS,"train_loss","tower_precision","tower_recall","tower_f1","line_precision","line_recall","line_f1"):
            aggs.append(dict(scope=scope,group=group,checkpoint=kind,epoch=epoch,metric=k,**statistics([r[k] for r in subset])))
    pair_rows,means=[],[]
    for scope in SCOPES:
        for kind,epochs in (("epoch",range(1,6)),("best",(None,)),("final",(None,))):
            for epoch,left_right in product(epochs,PAIRS):
                left,right=left_right
                a,b=(matched[scope,g,kind,epoch] for g in (left,right))
                for metric in METRICS:
                    values=[]
                    for l,r in zip(a,b):
                        assert l["seed"]==r["seed"]
                        d=l[metric]-r[metric] if l[metric] is not None and r[metric] is not None else None
                        values.append(d)
                        pair_rows.append(dict(scope=scope,checkpoint=kind,matched_epoch=epoch,left=left,right=right,
                                              seed=l["seed"],left_epoch=l["epoch"],right_epoch=r["epoch"],metric=metric,
                                              left_value=l[metric],right_value=r[metric],delta=d))
                    means.append(dict(scope=scope,checkpoint=kind,matched_epoch=epoch,left=left,right=right,metric=metric,
                                    **statistics(values),positive=sum(d>0 for d in values if d is not None),
                                    negative=sum(d<0 for d in values if d is not None),ties=sum(d==0 for d in values if d is not None)))
    return aggs,pair_rows,means


def last_blocks(out,observed,rows):
    planned=read_csv(out/"planned_last_blocks.csv")
    exposure={(int(r["seed"]),r["group"],int(r["epoch"])):r for r in read_csv(out/"sampling_exposure_by_epoch.csv")}
    scores={(r["seed"],r["group"],r["epoch"]):r for r in rows if r["scope"]=="ALL_VAL" and r["checkpoint"]=="epoch"}
    by_epoch=defaultdict(list)
    for r in planned:
        key=int(r["seed"]),r["group"],int(r["epoch"])
        actual=observed.get((*key,int(r["training_position"])))
        if actual:
            assert (actual["scene"],actual["block"])==(r["scene"],r["block"])
            assert all(int(actual[f"supervision_{k}_points"])==int(r[f"{k}_point_events"]) for k in ("background","tower","line","ignore"))
        r.update(observed_loss=float(actual["loss"]) if actual else None,
                 observed_gradient_l2=float(actual["gradient_l2_norm"]) if actual else None,
                 epoch_line_iou=scores[key]["line_iou"],epoch_line_to_tower_fraction=scores[key]["line_to_tower_fraction"])
        by_epoch[key].append(r)
    epoch_rows=[]
    for (seed,group,epoch),picked in by_epoch.items():
        assert len(picked)==CFG["last_blocks"]
        n=len(picked)*4096
        fractions={k:sum(int(r[f"{k}_point_events"]) for r in picked)/n for k in ("background","tower","line","ignore")}
        overall=exposure[seed,group,epoch]
        row=dict(seed=seed,group=group,epoch=epoch,blocks=len(picked),**{f"tail_{k}_fraction":v for k,v in fractions.items()},
                 tail_supervised_fraction=1-fractions["ignore"],
                 tail_foreground_fraction=fractions["tower"]+fractions["line"],
                 full_epoch_foreground_fraction=float(overall["foreground_fraction"]),
                 tail_line_fraction_minus_epoch=fractions["line"]-int(overall["line_point_events"])/int(overall["point_events"]),
                 epoch_line_iou=scores[seed,group,epoch]["line_iou"],
                 epoch_line_to_tower_fraction=scores[seed,group,epoch]["line_to_tower_fraction"])
        epoch_rows.append(row)
    correlations=[]
    for group in GROUPS:
        # 按组使用动态窗口的 12 个种子轮次，报告方向与大小，仅作描述。
        chosen=[r for r in epoch_rows if r["group"]==group and r["epoch"]>=2]
        for feature,outcome in product(("tail_line_fraction","tail_line_fraction_minus_epoch","tail_foreground_fraction"),
                                       ("epoch_line_iou","epoch_line_to_tower_fraction")):
            x,y=([r[field] for r in chosen] for field in (feature,outcome))
            correl=float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None
            correlations.append(dict(group=group,feature=feature,outcome=outcome,epoch_observations=len(chosen),
                                     independent_seeds=3,spearman_rho=correl))
    write_csv(out/"last_blocks_diagnosis.csv",planned)
    write_csv(out/"last_blocks_epoch_statistics.csv",epoch_rows)
    write_csv(out/"last_blocks_exploratory_association.csv",correlations)


def center_reuse(out):
    rows=read_csv(out/"sampling_per_block.csv")
    unique={}
    results=[]
    for seed,group,mode in product(SEEDS,GROUPS,("Tower","Line","Uniform","UniformFallback")):
        prior=set()
        for epoch in range(1,6):
            a=[(r["scene"],r["center_orig_idx"]) for r in rows if (int(r["seed"]),r["group"],int(r["epoch"]),r["actual_mode"])==(seed,group,epoch,mode)]
            now=set(a)
            results.append(dict(seed=seed,group=group,epoch=epoch,mode=mode,center_events=len(a),unique_centers=len(now),
                                same_epoch_repeats=len(a)-len(now),unique_seen_before=len(now&prior),cumulative_unique_centers=len(now|prior)))
            prior.update(now)
    write_csv(out/"center_reuse_statistics.csv",results)


def make_figures(out,aggregate,covered):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure=out/"figures"
    figure.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,label in zip(axes,("foreground_miou","line_iou")):
        for g in GROUPS:
            r=sorted([x for x in aggregate if (x["scope"],x["group"],x["checkpoint"],x["metric"])==("ALL_VAL",g,"epoch",label)],key=lambda x:x["epoch"])
            e=[x["epoch"] for x in r]; m=np.array([x["mean"]*100 for x in r]); s=np.array([x["sample_std"]*100 for x in r])
            line,=ax.plot(e,m,label=g,marker="o")
            ax.fill_between(e,np.maximum(0,m-s),m+s,color=line.get_color(),alpha=.2)
        ax.set(xlabel="Epoch",ylabel="Foreground mIoU (%)" if label=="foreground_miou" else "Line IoU (%)",xticks=range(1,6))
        ax.legend()
    fig.savefig(figure/"network_comparison.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,k,label in zip(axes,("tasp_tower_coverage","tasp_line_coverage"),("Tower","Line")):
        for g in GROUPS:
            xs=range(1,6)
            means=[np.mean([float(r[k])*100 for r in covered if r["group"]==g and int(r["epoch"])==e]) for e in xs]
            ax.plot(list(xs),means,label=g,marker="o")
        ax.set(xlabel="Epoch",ylabel=f"Cumulative unique added {label} coverage (%)",xticks=range(1,6),ylim=(0,100))
        ax.legend()
    fig.savefig(figure/"added_label_coverage.png",dpi=155)
    plt.close(fig)


def summary(out, aggregate, pair_mean, covered, tail, resources):
    def avg(rows,field):
        return float(np.mean([float(r[field]) for r in rows]))
    def point(row):
        return f'{row["mean"]*100:.4f}% ± {row["sample_std"]*100:.4f}'
    def metric(group,key,kind,scope="ALL_VAL"):
        row,=[r for r in aggregate if (r["scope"],r["group"],r["checkpoint"],r["metric"])==(scope,group,kind,key)]
        return row
    def pair(left,right,kind,key,scope="ALL_VAL",epoch=None):
        row,=[r for r in pair_mean if (r["left"],r["right"],r["checkpoint"],r["metric"],r["scope"],r["matched_epoch"])==
             (left,right,kind,key,scope,epoch)]
        return row
    text=["# V7.1 · 动态目标感知采样", "",
          "三个种子各复用历史 S0，并分别完成 S1、S2 的 5 轮等权 E2 训练。三组监督均为 4A，首轮使用同一批索引和顺序。"
          "S1 使用 V5.1 目标中心池，S2 使用 4A 目标中心池。网络、损失和整景评估沿用 V7。", "",
          "| 组 | 五轮累计唯一原始点均值 | 新 Tower 覆盖 | 新 Line 覆盖 | 最佳前景 mIoU | 第 5 轮前景 mIoU | 第 5 轮 Line IoU |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for g in GROUPS:
        end=[r for r in covered if r["group"]==g and int(r["epoch"])==5]
        text.append(f'| {g} | {avg(end,"cumulative_unique_points"):,.0f} | {avg(end,"tasp_tower_coverage"):.2%} | '
                    f'{avg(end,"tasp_line_coverage"):.2%} | {point(metric(g,"foreground_miou","best"))} | '
                    f'{point(metric(g,"foreground_miou","final"))} | {point(metric(g,"line_iou","final"))} |')
    text.extend(["", "模型指标为均值和样本标准差，标准差单位为百分点。覆盖率按训练集新增伪标签的累计去重计数计算。", "",
                 "| 配对前景 mIoU | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 第 5 轮 | 各自最佳轮 |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for a,b in PAIRS:
        diffs=[pair(a,b,"epoch","foreground_miou",epoch=e) for e in range(1,6)]+[pair(a,b,"best","foreground_miou")]
        text.append(f'| {a} − {b} | '+" | ".join(f'{r["mean"]*100:+.4f} ／ {r["positive"]}/3' for r in diffs)+" |")
    text.extend(["", "每格为平均差（百分点）和胜出种子数。首轮所有比较均采用历史首轮监督和顺序。", "",
                 "| 组 | 最佳模型 Tower IoU | 最佳模型 Line IoU | 2428 最佳前景 mIoU | 平均训练秒 | 最大训练显存 MiB | 第 5 轮 Line IoU 较第 4 轮下降 |",
                 "|---|---:|---:|---:|---:|---:|---:|"])
    for g in GROUPS:
        r=[v for v in resources if v["group"]==g]
        line=[t for t in tail if t["group"]==g]
        text.append(f'| {g} | {point(metric(g,"tower_iou","best"))} | {point(metric(g,"line_iou","best"))} | '
                    f'{point(metric(g,"foreground_miou","best","2428"))} | {avg(r,"train_seconds"):.1f} | '
                    f'{max(x["max_train_allocated_mib"] for x in r):.2f} | {sum(x["below_epoch4"] for x in line)}/3 |')
    text.extend(["", "主进程内存是累计 RSS 峰值，训练时间包含只读观察开销。采样计划用时与训练计时单独记录。"
                 "末 20 块统计及与验证误差的相关性为描述性证据。验证范围沿用三个已参与开发的场景。", "",
                 "[同轮及最佳配对](paired_improvement.csv) · [逐景指标](per_scene_comparison.csv) · "
                 "[末块诊断](last_blocks_diagnosis.csv) · [混淆与误检计数](class_confusion_diagnosis.csv) · [训练与内存开销](resource_statistics.csv)"])
    (out/"summary.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    assert out.parent==OUTPUT
    result=read_json(out/"result.json")
    assert result["status"] in ("TRAINING_PASS","PASS") and len(result["completed"])==9
    reference=read_json(out/"baseline_run_reference.json")
    first=read_json(out/"first_epoch_reproduction.json")["checks"]
    assert len(first)==6 and all(p["status"]=="PASS" for p in first.values())
    rows,stability,tail,resources,observed,confusion=read_results(out,reference)
    assert len(rows)==315 and len(stability)==45 and len(confusion)==225
    aggregate,paired,mean_pair=comparisons(rows)
    write_csv(out/"multiseed_metrics.csv",[r for r in rows if r["scope"]=="ALL_VAL"])
    write_csv(out/"per_scene_comparison.csv",rows)
    write_csv(out/"mean_std_comparison.csv",aggregate)
    write_csv(out/"per_epoch_comparison.csv",[r for r in aggregate if r["checkpoint"]=="epoch"])
    write_csv(out/"paired_improvement.csv",paired)
    write_csv(out/"paired_improvement_summary.csv",mean_pair)
    write_csv(out/"training_stability_statistics.csv",stability)
    write_csv(out/"class_confusion_diagnosis.csv",confusion)
    write_csv(out/"line_epoch5_diagnosis.csv",tail)
    write_csv(out/"resource_statistics.csv",resources)
    last_blocks(out,observed,rows)
    center_reuse(out)
    covered=[r for r in read_csv(out/"cumulative_unique_coverage.csv") if r["scope"]=="ALL_TRAIN"]
    make_figures(out,aggregate,covered)
    summary(out,aggregate,mean_pair,covered,tail,resources)
    original.write_json(out/"result.json",dict(result,status="PASS",stage="summary_complete",verified_validation_epochs=45,
                        verified_checkpoints=18,summary_code_sha256=sha(Path(__file__))))
    print("PASS",out)


if __name__=="__main__":
    main()
