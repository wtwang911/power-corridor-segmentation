"""汇总三个种子的配对变化，并核对校准权重的序列化结果。"""
import argparse
from pathlib import Path

from load_checkpoints import CFG,HERE,OUTPUT,load_checkpoint,original,read_json,sha

import numpy as np
from train import score_columns
from reproducibility_check import tensor_sha256
from run import read_csv
from sampling import write_csv


METRICS = ("foreground_miou","tower_iou","line_iou","miou","oa","background_iou",
           "tower_precision","tower_recall","tower_f1","line_precision","line_recall","line_f1",
           "background_to_tower","background_to_line","background_errors","tower_to_line","line_to_tower","line_to_tower_fraction")


def aggregate(values):
    values=[v for v in values if v is not None]
    return dict(n=len(values),mean=float(np.mean(values)) if values else None,
                sample_std=float(np.std(values,ddof=1)) if len(values)>1 else None)


def scopes(scores):
    return dict(ALL_VAL=scores,TOPOLOGY_DEV=scores["topology_dev"],**scores["by_scene"])


def integrity(row, package):
    audit=package["calibration"]
    path=Path(package["weight_path"])
    stored=load_checkpoint(path,package["weight_sha256"])
    source=load_checkpoint(Path(row["source"]),row["file_sha256"])
    a,b=source["model"],stored["model"]
    allowed=set(stored["bn_keys"])
    expected={f'{layer["layer"]}.{k}' for layer in package["layers"] for k in ("running_mean","running_var","num_batches_tracked")}
    assert allowed==expected and a.keys()==b.keys()
    original_hash=tensor_sha256((k,v) for k,v in a.items() if k not in allowed)
    written_hash=tensor_sha256((k,v) for k,v in b.items() if k not in allowed)
    assert original_hash==written_hash and audit["parameter_sha256_before"]==audit["parameter_sha256_after"]
    assert tensor_sha256((k,v) for k,v in b.items() if k in allowed)==audit["bn_sha256_after"]
    assert package["evaluation"]["bn_sha256_before"]==package["evaluation"]["bn_sha256_after"]==audit["bn_sha256_after"]
    assert stored["source_state_sha256"]==row["state_sha256"] and stored["method"]==package["method"]
    assert all(int(v)==252 for k,v in b.items() if k in allowed and k.endswith(".num_batches_tracked"))
    return a,b


def load_results(out):
    rows=read_csv(out/"checkpoint_manifest.csv")
    results={}
    flat, confused, audits, stats, orders=[],[],[],[],[]
    reverified={}
    for row in rows:
        state,logical=row["state_sha256"],row["logical_id"]
        seed,group,kind,epoch=int(row["seed"]),row["group"],row["checkpoint"],int(row["epoch"])
        reverse=group=="S0" and kind=="last"
        methods=CFG["methods"]+(["N1_reverse"] if reverse else [])
        keys=dict(seed=seed,group=group,checkpoint=kind,epoch=epoch,logical_id=logical)
        for method in methods:
            signature=state,method
            if signature not in results:
                results[signature]=read_json(out/"scores"/f"{state}_{method}.json")
            rec=results[signature]
            assert rec["evaluation"]["model_eval"] and rec["evaluation"]["bn_sha256_before"]==rec["evaluation"]["bn_sha256_after"]
            if method!="N0":
                if signature not in reverified:
                    integrity(row,rec)
                    reverified[signature]=True
                audits.append(dict(**keys,method=method,**rec["calibration"],serialized_non_bn_exact=True,
                                   evaluation_bn_unchanged=True,weight_path=rec["weight_path"],weight_sha256=rec["weight_sha256"]))
                stats.extend(dict(**keys,method=method,**layer) for layer in rec["layers"])
            for scope,score in scopes(rec["scores"]).items():
                cm=score["confusion_matrix"]
                pred={f"predicted_{name}":v for name,v in zip(("background","tower","line"),score["pred_counts"])}
                metric={**score_columns(score),**score["errors"],**pred,
                        "background_errors":cm[0][1]+cm[0][2],
                        "line_to_tower_fraction":cm[2][1]/sum(cm[2]) if sum(cm[2]) else None}
                flat.append(dict(**keys,scope=scope,method=method,**metric))
                confused.append(dict(**keys,scope=scope,method=method,**score["errors"],**pred,
                    **{f"true_{a}_pred_{b}":cm[i][j] for i,a in enumerate(("background","tower","line"))
                       for j,b in enumerate(("background","tower","line"))}))
        if reverse:
            earlier=results[state,"N1"]; later=results[state,"N1_reverse"]
            a=load_checkpoint(Path(earlier["weight_path"]),earlier["weight_sha256"])
            b=load_checkpoint(Path(later["weight_path"]),later["weight_sha256"])
            bufs=a["bn_keys"]
            diffs={key:(a["model"][key].double()-b["model"][key].double()).abs().max().item() for key in bufs}
            for scope,forward in scopes(earlier["scores"]).items():
                backward=scopes(later["scores"])[scope]
                orders.append(dict(**keys,scope=scope,forward_bn_sha256=earlier["calibration"]["bn_sha256_after"],
                    reverse_bn_sha256=later["calibration"]["bn_sha256_after"],max_running_mean_abs_delta=max(v for k,v in diffs.items() if k.endswith("running_mean")),
                    max_running_var_abs_delta=max(v for k,v in diffs.items() if k.endswith("running_var")),
                    differing_layers=len({k.rpartition(".")[0] for k,v in diffs.items() if v}),
                    confusion_exact=forward["confusion_matrix"]==backward["confusion_matrix"],
                    line_iou_delta=backward["classes"]["Line"]["iou"]-forward["classes"]["Line"]["iou"],
                    foreground_miou_delta=backward["foreground_miou"]-forward["foreground_miou"],
                    line_to_tower_delta=backward["errors"]["line_to_tower"]-forward["errors"]["line_to_tower"]))
    return flat,confused,audits,stats,orders


def comparisons(rows):
    bykey={(r["group"],r["seed"],r["checkpoint"],r["method"],r["scope"]):r for r in rows}
    paired,aggregates=[],[]
    for group in CFG["groups"]:
        for kind in CFG["checkpoints"]:
            for method in ("N1","N2"):
                for scope in CFG["scopes"]:
                    for metric in METRICS:
                        values=[]
                        for seed in CFG["seeds"]:
                            a,b=(bykey[group,seed,kind,m,scope][metric] for m in ("N0",method))
                            delta=b-a if a is not None and b is not None else None
                            values.append(delta)
                            paired.append(dict(group=group,checkpoint=kind,method=method,scope=scope,metric=metric,
                                               seed=seed,original=a,calibrated=b,delta=delta))
                        aggregates.append(dict(group=group,checkpoint=kind,method=method,scope=scope,metric=metric,
                            **aggregate(values),positive=sum(v>0 for v in values if v is not None),
                            negative=sum(v<0 for v in values if v is not None),ties=sum(v==0 for v in values if v is not None)))
    return paired,aggregates


def plot(out, rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    target=out/"figures"
    target.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained",sharex=True)
    for col,kind in enumerate(CFG["checkpoints"]):
        for ridx,(metric,label) in enumerate((("foreground_miou","Foreground mIoU"),("line_iou","Line IoU"))):
            ax=axes[ridx,col]
            for i,g in enumerate(CFG["groups"]):
                for j,method in enumerate(("N1","N2")):
                    r,=[x for x in rows if (x["group"],x["checkpoint"],x["method"],x["scope"],x["metric"])==(g,kind,method,"ALL_VAL",metric)]
                    ax.errorbar(i+(.18 if j else -.18),r["mean"]*100,yerr=r["sample_std"]*100,fmt="o",capsize=4,
                                color=("tab:blue","tab:orange")[j],label=method if i==0 else None)
            ax.axhline(0,color=".5",linewidth=1)
            ax.set(xticks=range(3),xticklabels=CFG["groups"],ylabel=f"Change in {label} (pp)",title=kind)
    axes[0,0].legend()
    fig.savefig(target/"paired_bn_calibration.png",dpi=160)
    plt.close(fig)


def write_summary(out, rows, means, order, result):
    def mean(group,kind,method,key):
        return aggregate([x[key] for x in rows if (x["group"],x["checkpoint"],x["method"],x["scope"])==(group,kind,method,"ALL_VAL")])["mean"]

    def diff(g,k,m,metric):
        r,=[r for r in means if (r["group"],r["checkpoint"],r["method"],r["scope"],r["metric"])==(g,k,m,"ALL_VAL",metric)]
        return f'{100*r["mean"]:+.4f} ± {100*r["sample_std"]:.4f}'

    text=["# V7.2 · BatchNorm 统计校准",
          "",f'全部 18 个原始逻辑检查点通过精确复现。共有 {result["original_unique_evaluated"]} 个唯一原始状态，'
             f'{result["calibrated_evaluations"]} 份独立校准权重。'
             "SHA-256 及重载检查确认模型参数和其他非 BN 状态逐字节保持一致。全部验证均处于 eval，BN 哈希在验证前后相同。",
          "", "N1 和 N2 各使用同一冻结的 21 个训练景、252 块和 1,032,192 点次。N1 复用固定目标感知块，"
              "N2 在每景 Morton 空间块的 12 个等宽区间内取中点。累计 BN 更新汇总的是批次统计，方差并非全体采样点并集的总体方差。",
          "", "| 组 | 检查点 | 方法 | 前景 mIoU N0 → 校准 | 前景变化均值 ± SD（百分点） | Line IoU N0 → 校准 | Line 变化均值 ± SD（百分点） |",
          "|---|---|---|---:|---:|---:|---:|"]
    for kind in ("last","best"):
        for group in CFG["groups"]:
            for method in ("N1","N2"):
                text.append(f'| {group} | {kind} | {method} | {mean(group,kind,"N0","foreground_miou"):.4%} → '
                            f'{mean(group,kind,method,"foreground_miou"):.4%} | {diff(group,kind,method,"foreground_miou")} | '
                            f'{mean(group,kind,"N0","line_iou"):.4%} → {mean(group,kind,method,"line_iou"):.4%} | {diff(group,kind,method,"line_iou")} |')
    text.extend(["","## 逆序诊断","",
                 "| 种子 | BN 运行方差最大绝对差 | ALL_VAL 混淆是否相同 | 前景 mIoU 变化（百分点） | Line IoU 变化（百分点） |",
                 "|---:|---:|---|---:|---:|"])
    for r in order:
        if r["scope"]=="ALL_VAL":
            text.append(f'| {r["seed"]} | {r["max_running_var_abs_delta"]:.4g} | {"一致" if r["confusion_exact"] else "有差异"} | '
                        f'{r["foreground_miou_delta"]*100:+.6f} | {r["line_iou_delta"]*100:+.6f} |')
    text.extend(["","逐种子配对差值、各场景指标、误检数和 BN 分层统计均保留原值。"
                 "推理干预可衡量当前固定权重对运行统计的敏感性，训练后期退化仍需要独立验证其因果机制。","",
                 "[配对差值](paired_improvement.csv) · [均值及样本标准差](mean_std_comparison.csv) · "
                 "[类别混淆](class_confusion_comparison.csv) · [参数保护](parameter_integrity_audit.csv)"])
    (out/"summary.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    assert out.parent==OUTPUT
    result=read_json(out/"result.json")
    assert result["status"] in ("EVALUATION_PASS","PASS") and result["optimizer_steps"]==0
    baseline=read_json(out/"baseline_reproduction.json")
    assert baseline["status"]=="PASS" and len(baseline["logical_checks"])==18
    rows,confused,audits,stats,orders=load_results(out)
    assert len(rows)==len(confused)==285 and len(audits)==39 and len(orders)==15
    paired,means=comparisons(rows)
    write_csv(out/"calibration_metrics.csv",[r for r in rows if r["scope"]=="ALL_VAL"])
    write_csv(out/"per_scene_comparison.csv",rows)
    write_csv(out/"class_confusion_comparison.csv",confused)
    write_csv(out/"parameter_integrity_audit.csv",audits)
    write_csv(out/"bn_statistics_comparison.csv",stats)
    write_csv(out/"paired_improvement.csv",paired)
    write_csv(out/"mean_std_comparison.csv",means)
    write_csv(out/"calibration_order_sensitivity.csv",orders)
    plot(out,means)
    write_summary(out,rows,means,orders,result)
    original.write_json(out/"result.json",dict(result,status="PASS",stage="summary_complete",summary_code_sha256=sha(Path(__file__)),
                        logical_parameter_audits=len(audits),paired_metric_rows=len(paired)))
    print("PASS",out,flush=True)


if __name__=="__main__":
    main()
