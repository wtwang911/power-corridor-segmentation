"""按种子汇总原始 BN 与 N2，并核对旧 0.99 检查点证据。"""
import argparse
from pathlib import Path
from types import SimpleNamespace

from train_label_ablation import CFG,OUTPUT,PROJECT,archived,original,previous,read_json,sha

import numpy as np
import torch
from reproducibility_check import tensor_sha256
from run import read_csv
from sampling import write_csv
from train import score_columns

GROUPS=tuple(CFG["groups"])
SEEDS=tuple(CFG["seeds"])
REGIMES=("RAW","N2")
PAIRS=(("P1","P0"),("P2","P0"),("P2","P1"))
METRICS=("foreground_miou","tower_iou","line_iou","background_iou","miou","oa",
         "tower_precision","tower_recall","tower_f1","line_precision","line_recall","line_f1",
         "background_precision","background_recall","background_f1",
         "background_to_tower","background_to_line","background_errors","tower_to_line","line_to_tower",
         "line_to_tower_fraction","predicted_background","predicted_tower","predicted_line")


def details(scores):
    return dict(ALL_VAL=scores,TOPOLOGY_DEV=scores["topology_dev"],**scores["by_scene"])


def metric(score):
    cm=score["confusion_matrix"]
    line=sum(cm[2])
    return dict(**score_columns(score),**score["errors"],background_errors=cm[0][1]+cm[0][2],
                line_to_tower_fraction=cm[2][1]/line if line else None,
                **dict(zip(("predicted_background","predicted_tower","predicted_line"),score["pred_counts"])))


def exact_non_bn(state):
    endings=(".running_mean",".running_var",".num_batches_tracked")
    return tensor_sha256((k,v) for k,v in state["model"].items() if not k.endswith(endings))


def read_weight(path,epoch):
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["epoch"]==epoch
    assert {int(v["step"].item()) for v in state["optimizer"]["state"].values()}=={epoch*252}
    return state


def validation_check(score):
    ss=details(score)
    mats={s:np.asarray(v["confusion_matrix"]) for s,v in ss.items()}
    assert np.array_equal(mats["ALL_VAL"],sum(mats[s] for s in CFG["scopes"][2:]))
    assert np.array_equal(mats["TOPOLOGY_DEV"],sum(mats[s] for s in ("1116","2428")))
    assert score["valid_points"]==int(mats["ALL_VAL"].sum())


def collect(out):
    reference=read_json(out/"baseline_run_reference.json")
    settings=read_json(out/"config.json")
    source=Path(reference["source"])
    experiment=read_json(archived(source/"config.json"))["experiment"]
    historic_v71=read_json(PROJECT/experiment["history"]/"config.json")
    old=Path(historic_v71["baseline_path"])
    trace_proof=read_json(out/"input_trajectory_audit.json")
    measurements=[]; confusion=[]; traces=[]; checkpoints=[]; history=[]; bn=[]
    old_metrics={}
    for seed in SEEDS:
        shared=source/f"seed_{seed}"/"M2"
        shared_steps=read_csv(shared/"training_steps.csv")
        for group in GROUPS:
            reused=group=="P1"
            supervision=CFG["groups"][group]
            raw=shared if reused else out/f"seed_{seed}"/group
            cal=source/"N2"/f"seed_{seed}" if reused else raw/"N2"
            raw_history=read_csv(raw/"history.csv")
            steps=read_csv(raw/"training_steps.csv")
            state_rows=read_csv(raw/"epoch_state_audit.csv")
            assert [int(r["optimizer_steps"]) for r in raw_history]==[252,504,756,1008,1260]
            assert len(steps)==1260 and len(state_rows)==5
            assert all(r["model_eval"]=="True" and r["bn_sha256_before"]==r["bn_sha256_after"] for r in state_rows)
            stage=read_json(raw/"result.json")
            assert stage["status"]=="PASS" and stage["steps"]==1260
            best=read_json(raw/"best.json")["epoch"]
            for row in read_csv(raw/"bn_statistics.csv"):
                bn.append(dict(**{k:v for k,v in row.items() if k!="group"},group=group,reused=reused))
            for kind,epoch in (("best",best),("last",5)):
                path=raw/f"{kind}.pt"
                state=read_weight(path,epoch)
                checkpoint=read_weight(raw/f"epoch_{epoch:03}.pt",epoch)
                assert tensor_sha256(state["model"].items())==tensor_sha256(checkpoint["model"].items())
                checkpoints.append(dict(seed=seed,group=group,stage="RAW",epoch=epoch,kind=kind,path=str(path),sha256=sha(path),reused=reused))
            historical=old/f"seed_{seed}"/supervision
            old_hist=read_csv(archived(historical/"history.csv",CFG["history_tag"]))
            old_weights={}
            p1_replay=source/f"seed_{seed}"/"M0"
            prev_repro=read_json(source/"baseline_reproduction.json")[str(seed)]
            assert prev_repro["status"]=="PASS"
            for kind in ("last","best"):
                p=historical/f"{kind}.pt"
                st=torch.load(p,map_location="cpu",weights_only=True)
                e=st["epoch"]
                old_weights[e]=(str(p),sha(p),exact_non_bn(st),previous.optimizer_hash(SimpleNamespace(state_dict=lambda:st["optimizer"])))
            for epoch in range(1,6):
                h=raw_history[epoch-1]; trace=state_rows[epoch-1]
                row_start=(epoch-1)*252; row_end=epoch*252
                cur=steps[row_start:row_end]; ref=shared_steps[row_start:row_end]
                exact_order=all((a["input_sha256"],a["scene"],a["block"])==(b["input_sha256"],b["scene"],b["block"]) for a,b in zip(cur,ref))
                assert exact_order and (reused or trace_proof[str(seed)][group]["geometry_and_order_exact"])
                traces.append(dict(seed=seed,group=group,epoch=epoch,weight_momentum=CFG["momentum"],reused=reused,
                    input_and_order_exact_to_p1=exact_order,
                    different_supervision_steps=sum(a["supervision_sha256"]!=b["supervision_sha256"] for a,b in zip(cur,ref)),
                    parameter_sha256=trace["parameter_sha256"],optimizer_sha256=trace["optimizer_sha256"],
                    non_bn_sha256=trace["non_bn_sha256"],parameter_exact_to_p1=trace["parameter_sha256"]==ref[-1]["parameter_sha256"]))
                wp=raw/f"epoch_{epoch:03}.pt"
                current=read_weight(wp,epoch)
                assert current["config"]["bn_momentum"]==CFG["momentum"] and current["label_variant"]==supervision
                raw_sha=sha(wp)
                assert raw_sha==trace["checkpoint_sha256"]
                checkpoints.append(dict(seed=seed,group=group,stage="RAW",epoch=epoch,kind="epoch",path=str(wp),sha256=raw_sha,reused=reused))
                name=f"validation_epoch_{epoch:03}.json"
                raw_score=read_json(raw/name)
                assert float(h["foreground_miou"])==raw_score["foreground_miou"]
                packet=read_json(cal/f"evaluation_epoch_{epoch:03}.json")
                assert packet["plan_sha256"]==settings["n2_plan_sha256"] and packet["eval_audit"]["model_eval"]
                assert packet["eval_audit"]["bn_sha256_before"]==packet["eval_audit"]["bn_sha256_after"]
                assert packet["calibration"]["parameter_sha256_before"]==packet["calibration"]["parameter_sha256_after"]
                cpath=Path(packet["weight_path"])
                assert sha(cpath)==packet["weight_sha256"] and sha(Path(packet["source"]))==packet["source_sha256"]
                assert exact_non_bn(torch.load(cpath,map_location="cpu",weights_only=True))==exact_non_bn(current)
                checkpoints.append(dict(seed=seed,group=group,stage="N2",epoch=epoch,kind="epoch",path=str(cpath),sha256=packet["weight_sha256"],reused=reused))
                for method,scores in zip(REGIMES,(raw_score,packet["scores"])):
                    validation_check(scores)
                    for scope,score in details(scores).items():
                        assert scope in CFG["scopes"]
                        keys=dict(seed=seed,group=group,stage=method,epoch=epoch,scope=scope,reused=reused)
                        measurements.append(dict(**keys,**metric(score),train_loss=float(h["train_loss"]) if method=="RAW" else None,
                                    grad_l2_mean=float(trace["gradient_l2_mean"]) if method=="RAW" else None,
                                    train_seconds=float(h["train_seconds"]) if method=="RAW" else None,
                                    allocated_mib=float(h["peak_allocated_mib"]) if method=="RAW" else None))
                        matrix=score["confusion_matrix"]; names=("background","tower","line")
                        confusion.append(dict(**keys,**score["errors"],
                                **dict(zip(("predicted_background","predicted_tower","predicted_line"),score["pred_counts"])),
                                **{f"true_{a}_pred_{b}":matrix[i][j] for i,a in enumerate(names) for j,b in enumerate(names)}))
                before=read_json(archived(historical/name,CFG["history_tag"]))
                old_metrics[seed,group,epoch]=before
                loss_exact=float(h["train_loss"])==float(old_hist[epoch-1]["train_loss"])
                historical_weight=old_weights.get(epoch)
                direct=exact_non_bn(current)==historical_weight[2] if historical_weight else None
                direct_opt=previous.optimizer_hash(SimpleNamespace(state_dict=lambda:current["optimizer"]))==historical_weight[3] if historical_weight else None
                if reused:
                    replay=read_weight(p1_replay/f"epoch_{epoch:03}.pt",epoch)
                    assert loss_exact and exact_non_bn(replay)==exact_non_bn(current)
                    assert read_json(p1_replay/name)==before and (direct is None or direct)
                for scope,score in details(raw_score).items():
                    historic=metric(details(before)[scope]); new=metric(score)
                    history.append(dict(seed=seed,group=group,epoch=epoch,scope=scope,
                        stored_historical_weight=historical_weight[0] if historical_weight else None,
                        stored_weight_sha256=historical_weight[1] if historical_weight else None,
                        stored_non_bn_exact=direct,stored_adam_exact=direct_opt,epoch_train_loss_exact=loss_exact,
                        controlled_momentum_replay_verified=reused,
                        historical_training_trajectory_available=False,
                        evidence="V7.3 exact M0 replay and paired step hashes" if reused else
                            "matching saved historical endpoint" if direct else "saved endpoint absent" if direct is None else "saved endpoint differs",
                        **{f"old_{k}":historic[k] for k in METRICS},
                        **{f"current_{k}":new[k] for k in METRICS},
                        **{f"delta_{k}":new[k]-historic[k] if new[k] is not None and historic[k] is not None else None for k in METRICS}))
    assert len(measurements)==len(confusion)==450 and len(history)==225 and len(checkpoints)==108 and len(traces)==45
    return measurements,confusion,traces,checkpoints,history,bn,old_metrics


def statistics(v):
    valid=[x for x in v if x is not None]
    return dict(n=len(valid),mean=float(np.mean(valid)) if valid else None,
                sample_std=float(np.std(valid,ddof=1)) if len(valid)>1 else None,
                wins=sum(x>0 for x in valid),losses=sum(x<0 for x in valid),ties=sum(x==0 for x in valid))


def comparisons(rows,old):
    lookup={(r["seed"],r["group"],r["stage"],r["epoch"],r["scope"]):r for r in rows}
    selected={(s,g,b):max(range(1,6),key=lambda e:lookup[s,g,b,e,"ALL_VAL"]["foreground_miou"])
              for s in SEEDS for g in GROUPS for b in REGIMES}
    groups=[];paired=[];historical_pairs=[]
    for stage in REGIMES:
        for scope in CFG["scopes"]:
            for e in (1,2,3,4,5,None):
                kind="fixed_epoch" if e else "best_by_foreground_miou"
                def row(s,g):return lookup[s,g,stage,e or selected[s,g,stage],scope]
                for k in METRICS:
                    for g in GROUPS:
                        a=statistics([row(s,g)[k] for s in SEEDS])
                        groups.append(dict(stage=stage,scope=scope,kind=kind,epoch=e,metric=k,group=g,reference=None,**a))
                    for l,r in PAIRS:
                        diffs=[]
                        for s in SEEDS:
                            a,b=row(s,l),row(s,r)
                            v,w=a[k],b[k]
                            delta=v-w if v is not None and w is not None else None
                            diffs.append(delta)
                            paired.append(dict(stage=stage,scope=scope,kind=kind,epoch=e,metric=k,seed=s,group=l,reference=r,
                                               group_epoch=a["epoch"],reference_epoch=b["epoch"],value=v,reference_value=w,delta=delta))
                            if stage=="RAW" and e:
                                x,y=[metric(details(old[s,g,e])[scope])[k] for g in (l,r)]
                                previous_delta=x-y if x is not None and y is not None else None
                                historical_pairs.append(dict(seed=s,scope=scope,epoch=e,metric=k,group=l,reference=r,
                                    historical_label_gap=previous_delta,current_label_gap=delta,
                                    gap_change=delta-previous_delta if delta is not None and previous_delta is not None else None))
                        groups.append(dict(stage=stage,scope=scope,kind=kind,epoch=e,metric=k,group=l,reference=r,**statistics(diffs)))
    return groups,paired,historical_pairs,selected


def figures(out,stats):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    target=out/"figures"; target.mkdir(exist_ok=True)
    for st in REGIMES:
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
        for ax,key,label,scale in zip(axes.flat,("foreground_miou","line_iou","line_recall","line_to_tower"),
            ("Foreground mIoU (%)","Line IoU (%)","Line recall (%)","Line → Tower (points)"),(100,100,100,1)):
            for group in GROUPS:
                rec=[r for r in stats if (r["stage"],r["scope"],r["group"],r["reference"],r["metric"],r["kind"])==
                     (st,"ALL_VAL",group,None,key,"fixed_epoch")]
                x=[r["epoch"] for r in rec]; mean=np.array([r["mean"]*scale for r in rec]); sd=np.array([r["sample_std"]*scale for r in rec])
                l,=ax.plot(x,mean,label=group,marker="o")
                ax.fill_between(x,np.maximum(0,mean-sd),mean+sd,alpha=.12,color=l.get_color())
            ax.set(xlabel="Epoch",ylabel=label,xticks=range(1,6))
        axes[0,0].legend()
        fig.suptitle(st)
        fig.savefig(target/f"label_ablation_{st.lower()}.png",dpi=160)
        plt.close(fig)


def report(out,stats,selected):
    def result(stage,g,e,k,scope="ALL_VAL",ref=None):
        row,=[r for r in stats if (r["stage"],r["scope"],r["group"],r["reference"],r["epoch"],r["metric"])==(stage,scope,g,ref,e,k)]
        return row
    def pct(stage,g,e,k,scope="ALL_VAL"):
        r=result(stage,g,e,k,scope)
        return f'{r["mean"]:.4%} ± {100*r["sample_std"]:.4f}'
    text=["# V7.4 · 稳定 BN 下的伪标签对照","",
          "三个种子均使用 momentum 0.01。P0 为 V5.1，P1 为 TASP-4A，P2 为 TASP-4B。"
          "P1 的数据、初始化、Adam、模型和采样协议与 V7.3 M2 一致，复用其原始逐轮检查点与 N2 结果。"
          "P0、P2 新增六次训练和 30 次训练集校准。",""]
    for st in REGIMES:
        text.extend([f"## {st}","",
            "| 组 | 最佳前景 mIoU | 第 5 轮前景 mIoU | 第 5 轮 Tower IoU | 第 5 轮 Line IoU | 第 5 轮 Line Recall | 第 5 轮 Line→Tower | 2428 第 5 轮前景 mIoU |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for g in GROUPS:
            values=[pct(st,g,e,k) for e,k in ((None,"foreground_miou"),(5,"foreground_miou"),(5,"tower_iou"),(5,"line_iou"),(5,"line_recall"))]
            text.append(f'| {g} | '+" | ".join(values)+f' | {result(st,g,5,"line_to_tower_fraction")["mean"]:.2%} | {pct(st,g,5,"foreground_miou","2428")} |')
        text.extend(["","| 配对 | 最佳前景 mIoU 差值／胜出种子 | 第 5 轮前景 mIoU 差值／胜出种子 | 第 5 轮 Line IoU 差值／胜出种子 |",
                     "|---|---:|---:|---:|"])
        for a,b in PAIRS:
            rs=[result(st,a,e,k,ref=b) for e,k in ((None,"foreground_miou"),(5,"foreground_miou"),(5,"line_iou"))]
            text.append(f"| {a} − {b} | "+" | ".join(f'{100*r["mean"]:+.4f} ／ {r["wins"]}/3' for r in rs)+" |")
        best_epochs="，".join(g+" "+"/".join(str(selected[s,g,st]) for s in SEEDS) for g in GROUPS)
        text.extend(["","均值及样本标准差按三个种子计算。最佳按各评价协议自己的 ALL_VAL 前景 mIoU 选轮。"
                     "表内配对差值的单位是百分点。各组最佳轮次按三个种子顺序列出。"+best_epochs+"。",""])
    text.extend(["[三种子逐个配对](paired_improvement.csv) · [逐场景指标](per_scene_comparison.csv) · "
                 "[历史 0.99 可验证范围](historical_bn_comparison.csv) · [原始混淆计数与预测数](class_confusion_comparison.csv)"])
    (out/"summary.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    assert out.parent==OUTPUT
    result=read_json(out/"result.json")
    assert result["status"] in ("EVALUATION_PASS","PASS") and (result["new_trainings"],result["reused_trainings"],result["calibrations"])==(6,3,30)
    rows,confuse,traces,weights,history,bn,old=collect(out)
    stats,paired,history_pair,selected=comparisons(rows,old)
    for name,data in (("epoch_metrics.csv",[r for r in rows if r["stage"]=="RAW" and r["scope"]=="ALL_VAL"]),
                      ("epoch_calibration_metrics.csv",[r for r in rows if r["stage"]=="N2"]),("per_scene_comparison.csv",rows),
                      ("class_confusion_comparison.csv",confuse),("parameter_trajectory_comparison.csv",traces),
                      ("checkpoint_manifest.csv",weights),("historical_bn_comparison.csv",history),
                      ("historical_label_pair_comparison.csv",history_pair),("bn_statistics_by_epoch.csv",bn),
                      ("mean_std_comparison.csv",stats),("paired_improvement.csv",paired)):
        write_csv(out/name,data)
    figures(out,stats)
    report(out,stats,selected)
    original.write_json(out/"result.json",dict(result,status="PASS",stage="summary_complete",validated_raw_epochs=45,validated_n2_epochs=45,
                                               validated_weight_records=len(weights),optimizer_steps_per_training=1260,
                                               summary_code_sha256=sha(Path(__file__))))
    print("PASS",out,flush=True)


if __name__=="__main__":
    main()
