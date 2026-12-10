"""核验逐轮权重并汇总 momentum 与统一校准的配对结果。"""
import argparse
from pathlib import Path

from configure_bn_momentum import CFG,OUTPUT,original,read_json,sha

import numpy as np
import torch
from reproducibility_check import tensor_sha256
from run import read_csv
from sampling import write_csv
from train import score_columns

MODES=(*CFG["groups"],"N2")
PAIR=(("M1","M0"),("M2","M0"),("M2","M1"),("N2","M0"),("N2","M1"),("N2","M2"))
METRICS=("foreground_miou","tower_iou","line_iou","background_iou","miou","oa","tower_precision","tower_recall","tower_f1",
         "line_precision","line_recall","line_f1","background_to_tower","background_to_line","background_errors",
         "tower_to_line","line_to_tower","line_to_tower_fraction","predicted_background","predicted_tower","predicted_line")


def read_checkpoint(path,epoch):
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["epoch"]==epoch
    assert {int(v["step"].item()) for v in state["optimizer"]["state"].values()}=={epoch*252}
    return state


def details(scores):
    return dict(ALL_VAL=scores,TOPOLOGY_DEV=scores["topology_dev"],**scores["by_scene"])


def flatten(seed,mode,epoch,scores,loss=None,grad=None):
    for scope, score in details(scores).items():
        matrix=score["confusion_matrix"]
        gt_line=sum(matrix[2])
        yield dict(seed=seed,mode=mode,epoch=epoch,scope=scope,train_loss=loss,gradient_l2_mean=grad,
                    **score_columns(score),**score["errors"],background_errors=matrix[0][1]+matrix[0][2],
                    line_to_tower_fraction=matrix[2][1]/gt_line if gt_line else None,
                    **dict(zip(("predicted_background","predicted_tower","predicted_line"),score["pred_counts"])))


def load_results(out):
    rows,calibrated,confusion,stats,parameter,optimizer,weights=[],[],[],[],[],[],[]
    for seed in CFG["seeds"]:
        source=out/f"seed_{seed}"
        audits={g:read_csv(source/g/"epoch_state_audit.csv") for g in CFG["groups"]}
        steps={g:read_csv(source/g/"training_steps.csv") for g in CFG["groups"]}
        for g,a in audits.items():
            assert len(a)==5 and all(r["model_eval"]=="True" and r["bn_sha256_before"]==r["bn_sha256_after"] for r in a)
            assert len(steps[g])==1260
        for mode in MODES:
            folder=source/mode if mode!="N2" else out/"N2"/f"seed_{seed}"
            if mode!="N2":
                history=read_csv(folder/"history.csv")
                assert len(history)==5 and read_json(folder/"result.json")["steps"]==1260
                stats.extend(read_csv(folder/"bn_statistics.csv"))
                best=read_json(folder/"best.json")["epoch"]
                for name,e in (("best",best),("last",5)):
                    f=folder/f"{name}.pt"
                    state=read_checkpoint(f,e)
                    epoch_state=read_checkpoint(folder/f"epoch_{e:03}.pt",e)
                    assert tensor_sha256(state["model"].items())==tensor_sha256(epoch_state["model"].items())
                    weights.append(dict(seed=seed,mode=mode,epoch=e,kind=name,steps=e*252,path=str(f),sha256=sha(f)))
            for epoch in range(1,6):
                if mode!="N2":
                    a=audits[mode][epoch-1]; b=audits["M0"][epoch-1]
                    assert int(a["epoch"])==epoch and int(a["step"])==epoch*252
                    file=folder/f"epoch_{epoch:03}.pt"
                    assert sha(file)==a["checkpoint_sha256"]
                    state=read_checkpoint(file,epoch)
                    assert state["optimizer_steps"]==epoch*252 and state["momentum"]==CFG["groups"][mode]
                    weights.append(dict(seed=seed,mode=mode,epoch=epoch,kind="epoch",steps=epoch*252,path=str(file),sha256=sha(file)))
                    low=(epoch-1)*252; high=epoch*252
                    step_a, step_b=steps[mode][low:high],steps["M0"][low:high]
                    identities={f"all_steps_{k}_exact":all(x[k]==y[k] for x,y in zip(step_a,step_b))
                                for k in ("training_loss","gradient_sha256","input_sha256","supervision_sha256","parameter_sha256","non_bn_sha256")}
                    assert all(identities.values())
                    parameter.append(dict(seed=seed,mode=mode,epoch=epoch,**identities,
                            parameter_sha256=a["parameter_sha256"],parameter_exact=a["parameter_sha256"]==b["parameter_sha256"],
                            non_bn_sha256=a["non_bn_sha256"],non_bn_exact=a["non_bn_sha256"]==b["non_bn_sha256"],
                            bn_sha256=a["bn_sha256"],bn_exact=a["bn_sha256"]==b["bn_sha256"]))
                    assert parameter[-1]["parameter_exact"] and parameter[-1]["non_bn_exact"]
                    optimizer.append(dict(seed=seed,mode=mode,epoch=epoch,optimizer_steps=epoch*252,optimizer_sha256=a["optimizer_sha256"],
                            epoch_exact=a["optimizer_sha256"]==b["optimizer_sha256"],all_steps_exact=all(x["optimizer_sha256"]==y["optimizer_sha256"] for x,y in zip(step_a,step_b))))
                    assert optimizer[-1]["epoch_exact"] and optimizer[-1]["all_steps_exact"]
                    score=read_json(folder/f"validation_epoch_{epoch:03}.json")
                    h=history[epoch-1]
                    assert float(h["foreground_miou"])==score["foreground_miou"]
                    records=list(flatten(seed,mode,epoch,score,float(h["train_loss"]),float(a["gradient_l2_mean"])))
                else:
                    packet=read_json(folder/f"evaluation_epoch_{epoch:03}.json")
                    assert packet["calibration"]["parameter_sha256_before"]==packet["calibration"]["parameter_sha256_after"]
                    assert packet["calibration"]["non_bn_state_unchanged"] and packet["compatible_modes"]==list(CFG["groups"])
                    assert packet["eval_audit"]["model_eval"] and packet["eval_audit"]["bn_sha256_before"]==packet["eval_audit"]["bn_sha256_after"]
                    assert sha(Path(packet["source"]))==packet["source_sha256"] and sha(Path(packet["weight_path"]))==packet["weight_sha256"]
                    score=packet["scores"]
                    records=list(flatten(seed,mode,epoch,score))
                    calibrated.extend(dict(**r,source="M0",reused_for="M1 M2",
                                           weight_sha256=packet["weight_sha256"],plan_sha256=packet["plan_sha256"]) for r in records)
                rows.extend(records)
                scope_data=details(score)
                summed=sum(np.array(scope_data[s]["confusion_matrix"]) for s in CFG["validation_scopes"][2:])
                assert np.array_equal(summed,scope_data["ALL_VAL"]["confusion_matrix"])
                for scope,data in scope_data.items():
                    matrix=data["confusion_matrix"]
                    names=("background","tower","line")
                    confusion.append(dict(seed=seed,mode=mode,epoch=epoch,scope=scope,**data["errors"],
                              **{f"true_{a}_pred_{b}":matrix[i][j] for i,a in enumerate(names) for j,b in enumerate(names)}))
    assert len(weights)==63 and len(parameter)==len(optimizer)==45 and len(calibrated)==75
    return rows,calibrated,confusion,stats,parameter,optimizer,weights


def statistics(vals):
    seq=[v for v in vals if v is not None]
    return dict(n=len(seq),mean=float(np.mean(seq)) if seq else None,
                sample_std=float(np.std(seq,ddof=1)) if len(seq)>1 else None)


def compare(rows):
    index={(r["seed"],r["mode"],r["epoch"],r["scope"]):r for r in rows}
    selections={(seed,mode):max(range(1,6),key=lambda e:index[seed,mode,e,"ALL_VAL"]["foreground_miou"])
                for seed in CFG["seeds"] for mode in MODES}
    def at(seed,mode,epoch,scope):
        return index[seed,mode,epoch if epoch else selections[seed,mode],scope]
    aggregates=[]; pairs=[]
    for scope in CFG["validation_scopes"]:
        for epoch in (*range(1,6),None):
            category="epoch" if epoch else "best"
            for metric in METRICS:
                for mode in MODES:
                    v=[at(s,mode,epoch,scope)[metric] for s in CFG["seeds"]]
                    aggregates.append(dict(kind=category,scope=scope,epoch=epoch,mode=mode,reference=None,metric=metric,**statistics(v)))
                for left,right in PAIR:
                    differences=[]
                    for seed in CFG["seeds"]:
                        l,r=at(seed,left,epoch,scope),at(seed,right,epoch,scope)
                        delta=l[metric]-r[metric] if l[metric] is not None and r[metric] is not None else None
                        differences.append(delta)
                        pairs.append(dict(kind=category,scope=scope,epoch=epoch,seed=seed,mode=left,reference=right,
                                          mode_epoch=l["epoch"],reference_epoch=r["epoch"],metric=metric,
                                          value=l[metric],reference_value=r[metric],delta=delta))
                    aggregates.append(dict(kind=category,scope=scope,epoch=epoch,mode=left,reference=right,metric=metric,**statistics(differences)))
    return aggregates,pairs,selections


def plot(out,rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    figure=out/"figures"; figure.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for ax,(key,label,factor) in zip(axes.flat,(
        ("foreground_miou","Foreground mIoU (%)",100),("line_iou","Line IoU (%)",100),
        ("line_to_tower","Line → Tower (points)",1),("background_errors","Background false positives (points)",1))):
        for mode in MODES:
            data=[r for r in rows if (r["kind"],r["scope"],r["mode"],r["reference"],r["metric"])==("epoch","ALL_VAL",mode,None,key)]
            x=[r["epoch"] for r in data]
            mean=np.array([r["mean"]*factor for r in data]); sd=np.array([r["sample_std"]*factor for r in data])
            line,=ax.plot(x,mean,label=mode,marker="o",linestyle="--" if mode=="N2" else "-")
            ax.fill_between(x,np.maximum(0,mean-sd),mean+sd,color=line.get_color(),alpha=.12)
        ax.set(xlabel="Epoch",ylabel=label,xticks=range(1,6))
    axes[0,0].legend()
    fig.savefig(figure/"bn_momentum_epoch_curves.png",dpi=160)
    plt.close(fig)


def summary(out,aggregate,selected):
    def value(mode,epoch,metric):
        row,=[r for r in aggregate if (r["scope"],r["epoch"],r["mode"],r["reference"],r["metric"])==("ALL_VAL",epoch,mode,None,metric)]
        return row["mean"],row["sample_std"]
    def pct(mode,e,k):
        m,s=value(mode,e,k)
        return f"{m:.4%} ± {100*s:.4f}"
    text=["# V7.3 · BatchNorm momentum 控制实验","",
          "0.99 来自本地 PyTorch upstream 的 `network/pytorch_utils.py` 第 108 行。"
          "36 个有效 BN 均采用该值，V7 训练路径没有调用 momentum 调度器。"
          "PyTorch 2.10.0+cu126 的人工张量验收确认 0.99 对当前批次赋予 99% 的更新权重。"
          "本地 TensorFlow 参考也出现了字面量 0.99，其 API 对旧统计赋予同名系数。源码支持语义差异，移植意图仍缺乏证据。","",
          "M0 复现三个种子的历史逐轮 Loss 和全范围混淆矩阵。每个种子共 1,260 步，"
          "M1、M2 与 M0 的逐步输入、监督、Loss、梯度、可学习参数、非 BN 状态和 Adam 哈希一致。"
          "N2 在 15 个 M0 检查点的独立副本上执行，各轮结果对应三组相同的参数状态。","",
          "| 组 | 各自最佳前景 mIoU | 第5轮前景 mIoU | 第5轮 Tower IoU | 第5轮 Line IoU | 第5轮真实 Line→Tower | 第5轮背景误检均值 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        text.append(f'| {mode} | {pct(mode,None,"foreground_miou")} | {pct(mode,5,"foreground_miou")} | '
                    f'{pct(mode,5,"tower_iou")} | {pct(mode,5,"line_iou")} | {value(mode,5,"line_to_tower_fraction")[0]:.2%} | '
                    f'{value(mode,5,"background_errors")[0]:,.0f} |')
    text.extend(["","百分数为三种子平均值，± 后为样本标准差（百分点）。最佳按各组各自的 ALL_VAL 前景 mIoU 选轮。",
                 "", "| 组 | 第1轮前景 mIoU | 第2轮 | 第3轮 | 第4轮 | 第5轮 | 最佳轮 42／43／44 |",
                     "|---|---:|---:|---:|---:|---:|---:|"])
    for mode in MODES:
        text.append(f"| {mode} | "+" | ".join(f'{value(mode,e,"foreground_miou")[0]:.4%}' for e in range(1,6))+
                    " | "+"／".join(str(selected[s,mode]) for s in CFG["seeds"])+" |")
    text.extend(["","[配对差值](paired_improvement.csv) · [逐场景结果](per_scene_comparison.csv) · "
                  "[逐步参数与输入验收](parameter_trajectory_comparison.csv) · [优化器验收](optimizer_state_comparison.csv)"])
    (out/"summary.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    assert out.parent==OUTPUT
    result=read_json(out/"result.json")
    assert result["status"] in ("EVALUATION_PASS","PASS") and (result["trainings"],result["calibrations"])==(9,15)
    assert all(v["status"]=="PASS" for v in read_json(out/"baseline_reproduction.json").values())
    assert all(v["status"]=="PASS" for v in read_json(out/"first_divergence_diagnosis.json").values())
    rows,n2,confuse,stats,params,opt,weights=load_results(out)
    assert len(rows)==len(confuse)==300 and len(stats)==45*36
    aggregate,pairs,selected=compare(rows)
    for name,data in (("epoch_metrics.csv",[r for r in rows if r["mode"]!="N2" and r["scope"]=="ALL_VAL"]),
                      ("epoch_calibration_metrics.csv",n2),("per_scene_comparison.csv",rows),("class_confusion_comparison.csv",confuse),
                      ("bn_statistics_by_epoch.csv",stats),("parameter_trajectory_comparison.csv",params),
                      ("optimizer_state_comparison.csv",opt),("checkpoint_manifest.csv",weights),
                      ("mean_std_comparison.csv",aggregate),("paired_improvement.csv",pairs)):
        write_csv(out/name,data)
    plot(out,aggregate)
    summary(out,aggregate,selected)
    original.write_json(out/"result.json",dict(result,status="PASS",stage="summary_complete",checkpoints_verified=63,
                       optimizer_updates_per_run=1260,training_steps_total=11340,summary_code_sha256=sha(Path(__file__))))
    print("PASS",out,flush=True)


if __name__=="__main__":
    main()
