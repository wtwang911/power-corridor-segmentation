"""使用已保存检查点完成 G2 逐轮评价和末轮诊断。"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from runtime81 import (CFG81, LARGE, OUT, SCOPES, SEEDS, V80, csv_out, network_for, read_csv, read_json,
                       reference, same_hash, sha, sources, v80_file, write_json)
from common import configure, state_hashes
from comparison81 import comparisons
from compare_results_v8 import flat, scopes
from context_model import factory
from epoch_evaluation import FrozenBlocks, evaluate
from relation_diagnostics import collect, analyze

GROUPS=("R0","R1","R2")


def models_for(weights,epochs,net,r):
    for w in weights:
        e,s,g=int(w["epoch"]),int(w["seed"]),w["group"]
        if e not in epochs:
            continue
        path=Path(w["path"])
        same_hash(path,w["sha256"])
        m=factory(net,g)(SimpleNamespace(**r["protocol"]["model"])).cuda()
        configure(m,CFG81["bn_momentum"])
        data=torch.load(path,map_location="cpu",weights_only=True)
        assert (data["epoch"],data["seed"],data["group"],data["optimizer_steps"])==(e,s,g,252*e)
        m.load_state_dict(data["model"],strict=True)
        assert state_hashes(m)["state_sha256"]==w["model_sha256"]
        yield (s,g,e),m


def training_statistics(out):
    history,resources=[],[]
    keep=("train_loss","train_seconds","validation_seconds","peak_allocated_mib","validation_peak_allocated_mib")
    for q in read_csv(v80_file("training_history.csv")):
        if q["group"]=="F0":
            history.append(dict(seed=int(q["seed"]),group="R0",epoch=int(q["epoch"]),steps=int(q["optimizer_steps"]),
                           **{k:float(q[k]) for k in keep},total_gradient_l2=float(q["gradient_l2_mean"]),
                           gsci_gradient_l2=None,branch1_gradient_l2=None,branch2_gradient_l2=None))
    for s in SEEDS:
        for g in GROUPS[1:]:
            folder=out/f"seed_{s}"/g
            steps=read_csv(folder/"training_steps.csv")
            assert len(steps)==1260
            h=read_csv(folder/"history.csv")
            assert len(h)==5
            for e,q in enumerate(h,1):
                trace=steps[(e-1)*252:e*252]
                assert int(q["optimizer_steps"])==e*252
                gradients={k:float(np.mean([float(t[k]) for t in trace])) for k in
                           ("total_gradient_l2","gsci_gradient_l2","branch1_gradient_l2","branch2_gradient_l2")}
                assert gradients["gsci_gradient_l2"]>0 and gradients["branch1_gradient_l2"]>0 and gradients["branch2_gradient_l2"]>0
                history.append(dict(seed=s,group=g,epoch=e,steps=e*252,**{k:float(q[k]) for k in keep},**gradients))
    assert len(history)==45
    for q in history:
        for stage,t,m in (("train","train_seconds","peak_allocated_mib"),("G0","validation_seconds","validation_peak_allocated_mib")):
            resources.append(dict(stage=stage,group=q["group"],seed=q["seed"],epoch=q["epoch"],
                                  seconds=q[t],peak_allocated_mib=q[m],models=1,note="training or complete G0 wall time"))
    csv_out(out/"training_history.csv",history)
    return resources


def all_rows(out,baseline,metrics_folder):
    rows=[]
    for protocol,source in (("G0",v80_file("epoch_metrics_g0.csv")),("G2",Path(baseline["g2_reassessment"])/"epoch_metrics_g2.csv")):
        for q in read_csv(source):
            if q["group"]=="F0":
                rows.append(flat(protocol,int(q["epoch"]),int(q["seed"]),"R0",q["scope"],
                                 json.loads(q["confusion_matrix"]),str(source)))
    for g in GROUPS[1:]:
        for seed in SEEDS:
            folder=out/f"seed_{seed}"/g
            for e in range(1,6):
                src=folder/f"validation_epoch_{e:03}.json"
                src2=metrics_folder/f"{seed}_{g}_{e:03}.json"
                for protocol,path in (("G0",src),("G2",src2)):
                    for scope,s in scopes(read_json(path)).items():
                        rows.append(flat(protocol,e,seed,g,scope,s["confusion_matrix"],str(path)))
    assert len(rows)==450 and len({(x["protocol"],x["epoch"],x["seed"],x["group"],x["scope"]) for x in rows})==450
    assert all(r["valid_points"]==6511006 for r in rows if r["scope"]=="ALL_VAL")
    return rows


def finish(out,eager=False):
    progress=read_json(out/"result.json")
    assert progress["status"]=="TRAINING_PASS" and progress["new_trainings"]==6
    conf=read_json(out/"config.json")
    use_graph=conf["use_cuda_graph"] and not eager
    baseline=read_json(out/"baseline_run_reference.json")
    r,_=reference()
    assert r==baseline["ref"]
    same_hash(Path(baseline["g2_reassessment"])/"epoch_metrics_g2.csv",baseline["reassessment_g2_sha256"])
    net=network_for(r)
    plan=FrozenBlocks(r,"G2")
    quality=read_json(out/"feature_integrity_audit.json")
    quality["g2"]=plan.audit
    write_json(out/"feature_integrity_audit.json",quality)
    weights=read_csv(out/"checkpoint_manifest.csv")
    assert len(weights)==30
    destination=out/"g2_checkpoints"
    destination.mkdir(exist_ok=True)
    local=LARGE/out.name
    local.mkdir(parents=True,exist_ok=True)
    resources=training_statistics(out)

    def target(seed,group,e):
        return destination/f"{seed}_{group}_{e:03}.json"

    for epochs in ((1,2),(3,4)):
        packet_file=out/f"g2_audit_epochs_{epochs[0]}_{epochs[1]}.json"
        models={k:("XYZ",m) for k,m in models_for(weights,epochs,net,r)} if not packet_file.exists() else {}
        if models:
            assert len(models)==12
            result,audit=evaluate(plan,models,use_graph=use_graph)
            hashes=audit.pop("state_hashes")
            for (s,g,e),q in result.items():
                write_json(target(s,g,e),q)
            write_json(packet_file,dict(epochs=epochs,states=[dict(seed=s,group=g,epoch=e,**h)
                                                          for (s,g,e),h in hashes.items()],**audit))
            del models
            torch.cuda.empty_cache()
        audit=read_json(packet_file)
        assert audit["status"]=="PASS" and len(audit["states"])==12
        resources.append(dict(stage="G2",group="R1+R2",seed=None,epoch="-".join(map(str,epochs)),seconds=audit["seconds"],
                              peak_allocated_mib=audit["peak_allocated_mib"],models=12,note="shared G2 blocks"))
        print("R81_G2_PASS",epochs,flush=True)
    phase=out/"relation_prediction_manifest.json"
    if not phase.exists():
        models={(s,g):m for (s,g,_),m in models_for(weights,(5,),net,r)}
        assert len(models)==6
        files,audit=collect(plan,models,local,use_graph=use_graph)
        write_json(phase,dict(files=files,audit=audit))
        del models
        torch.cuda.empty_cache()
    f=read_json(phase)
    assert f["audit"]["frozen_all_predictions"] and len(f["files"])==18
    result=analyze(out,plan,f["files"])
    for (s,g),q in result.items():
        write_json(target(s,g,5),q)
    resources.append(dict(stage="G2-relations",group="R1+R2",seed=None,epoch=5,seconds=f["audit"]["seconds"],
                          peak_allocated_mib=f["audit"]["peak_allocated_mib"],models=6,note="G2 forwards and frozen diagnostic tensors"))
    rows=all_rows(out,baseline,destination)
    for p in ("G0","G2"):
        csv_out(out/f"epoch_metrics_{p.lower()}.csv",[r for r in rows if r["protocol"]==p])
    csv_out(out/"resource_statistics.csv",resources)
    comparisons(out,rows,GROUPS,"V8.1 · 几何感知语义上下文交互",
                "主要评价为固定第 5 轮 G2。R0 复用历史 XYZ 检查点，R1/R2 仅改变两分支收到的脱离梯度的类别支持。"
                "分类头前向一次，输出为初始 logits 加零起点残差。分支为点级软上下文，物理连接尚未经验证。")
    for w in weights:
        same_hash(Path(w["path"]),w["sha256"])
    write_json(out/"result.json",dict(status="PASS",new_trainings=6,reused_trainings=3,new_g0_evaluations=30,
        new_g2_evaluations=30,reused_g2_evaluations=15,epochs=5,optimizer_steps_per_training=1260,
        use_n2=False,test_used=False,primary=CFG81["primary_metric"],prediction_files=len(f["files"]),
        code_sha256=sources(),cache=str(local),reference=str(V80),g2_reassessment=baseline["g2_reassessment"]))
    print("R81_PASS",out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--eager",action="store_true")
    a=parser.parse_args()
    assert Path(a.run_id).name==a.run_id
    finish(OUT/a.run_id,eager=a.eager)
