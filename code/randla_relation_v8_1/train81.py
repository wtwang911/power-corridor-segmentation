"""训练恒定 S0/E2 的上下文分支，G0 每轮、G2 从保存权重评价。"""
import argparse
import sys
import traceback
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import torch

from runtime81 import (CFG81, PROJECT, OUT, R_OUT, V80, SEEDS, archived, csv_out, original,
                       read_csv, read_json, reference, same_hash, sha, sources, write_json, network_for)
from common import configure
from context_model import factory
from epoch_evaluation import FrozenBlocks, evaluate
from initialization81 import audits
from run import pair_schedule
from sampling import load_blocks
from train_momentum_ablation import FixedInputs

GROUPS=("R1","R2")
SUP=CFG81["supervision"]


def positive_grads(group):
    values=[p.grad.detach() for p in group.parameters() if p.grad is not None]
    return float(torch.nn.utils.get_total_norm(values,error_if_nonfinite=True))


def train_one(out,net,cfg,seed,group,blocks,orders,exposure,cache,plan,initial,graph):
    model,optimizer,digest=original.initialize(cfg,factory(net,group),"cuda")
    assert digest==initial["initial_sha256"]
    configure(model,CFG81["bn_momentum"])
    original_step=original.training_step
    trace,weights,resource=[],[],[]
    parent=out/f"seed_{seed}"
    parent.mkdir(exist_ok=True)
    folder=parent/group

    def step(net,opt,block,version):
        assert version==group
        result=original_step(net,opt,block,SUP)
        mods=net.gsci
        trace.append(dict(step=len(trace)+1,block=block["block"],scene=block["scene"],loss=result["loss"],
            total_gradient_l2=positive_grads(net),gsci_gradient_l2=positive_grads(mods),
            branch1_gradient_l2=positive_grads(mods.branches[0]),branch2_gradient_l2=positive_grads(mods.branches[1]),
            residual_output_gradient_l2=positive_grads(mods.output)))
        return result

    def eval_epoch(net,_):
        epoch,rest=divmod(len(trace),252)
        assert rest==0 and 1<=epoch<=5
        from calibrate_batchnorm import bn_modules
        assert all(int(m.num_batches_tracked)==epoch*252 for m in bn_modules(net).values())
        result,audit=evaluate(plan,{group:("XYZ",net)},use_graph=graph)
        hashes=audit.pop("state_hashes")[group]
        dest=folder/f"epoch_{epoch:03}.pt"
        torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict(),config=cfg,
                        optimizer_steps=epoch*252,epoch=epoch,seed=seed,group=group),dest)
        weights.append(dict(group=group,seed=seed,epoch=epoch,optimizer_steps=epoch*252,
                            path=str(dest),sha256=sha(dest),bn_sha256=hashes["bn_sha256"],model_sha256=hashes["state_sha256"]))
        assert all(g["gsci_gradient_l2"]>=0 for g in trace)
        csv_out(folder/"training_steps.csv",trace)
        csv_out(folder/"checkpoint_manifest.csv",weights)
        resource.append(dict(epoch=epoch,**audit,model=hashes))
        write_json(folder/"g0_inference_audit.json",resource)
        return result[group]

    print(f"R81 TRAIN {seed}/{group}",flush=True)
    with patch.object(original,"make_inputs",cache.inputs),patch.object(original,"make_supervision",cache.targets),         patch.object(original,"training_step",step),patch.object(original,"evaluate",eval_epoch):
        original.train_one(parent,group,cfg,model,optimizer,blocks,orders,None,exposure)
    assert len(trace)==1260 and len(weights)==5
    print(f"R81 TRAIN_PASS {seed}/{group}",flush=True)
    return weights


def run(out,ref,control,reanalysis,use_graph,progress):
    proto=ref["protocol"]
    network=network_for(ref)
    v80r=read_json(reanalysis/"result.json")
    assert v80r["status"]=="PASS" and v80r["new_evaluations"]==36 and v80r["reused_evaluations"]==9
    write_json(out/"baseline_run_reference.json",dict(source=str(V80),g2_reassessment=str(reanalysis),
               reassessment_result_sha256=sha(reanalysis/"result.json"),reassessment_g2_sha256=sha(reanalysis/"epoch_metrics_g2.csv"),
               v80_g0_sha256=sha(V80/"epoch_metrics_g0.csv"),R0="F0 paired XYZ, fixed historical checkpoints",
               records=[w for w in control if w["group"]=="F0"],ref=ref))
    write_json(out/"config.json",dict(config=CFG81,protocol=proto,first_git_commit=original.git(PROJECT,"rev-parse","HEAD"),
               code_sha256=sources(),command=[sys.executable,"-B",*sys.argv],injection="upstream fc3 input, 32 channels after dropout",
               support_r1="both (p_Tower+p_Line)/2",support_r2="detached split p_Tower and p_Line",
               soft_support_gate="mean absolute effective branch mass scales residual",
               no_self_and_no_coincident=True,use_cuda_graph=use_graph,test_used=False,auxiliary_loss=False))
    blocks,exposure,gates,_,_=load_blocks(proto,out)
    assert len(blocks)==252 and all(x["passed"] for x in gates)
    same_hash(out/"label_audit.csv",sha(Path(ref["labels"])))
    cache=FixedInputs(blocks,SUP)
    v73=Path(ref["model_source"]["42"]["path"]).parent/"training_steps.csv"
    source=read_csv(archived(v73,"randla-v7.3-bn-momentum"))[:252]
    lookup={(r["scene"],int(r["block"])):(r["input_sha256"],r["supervision_sha256"]) for r in source}
    assert len(lookup)==252 and all(cache.signature[id(b["xyz"])]==lookup[b["scene"],b["block"]] for b in blocks)
    assert all(cache.inputs(b["xyz"],"cuda")["features"].shape==(1,3,4096) for b in blocks)
    plan=FrozenBlocks(ref,"G0",cache_cpu=True)
    write_json(out/"feature_integrity_audit.json",dict(status="PASS",input_channels=3,
               input_sources=["XYZ","pre-existing XYZ K16","upstream decoder features","detached initial class probabilities"],
               point_index_and_e2_sha_exact_against_v73=True,blocks=len(blocks),g0=plan.audit,reads_test=False,
               feature_geometry="identical in training and validation"))
    ini=read_json(Path(ref["initial"]))
    preflight,schedules=[],{}
    initialization={}
    for seed in SEEDS:
        cc={**proto,"seed":seed,"bn_momentum":CFG81["bn_momentum"],"gsci":CFG81}
        orders,recipe=pair_schedule(blocks,cc)
        old=ini[str(seed)]
        assert recipe["shuffled_order_sha256"]==old["order_sha256"] and recipe["sample_index_sha256"]==old["sample_sha256"]
        a=audits(network,cc,old,blocks,orders[0],cache)
        initialization[seed]=dict(status="PASS",models=a,order_sha256=recipe["shuffled_order_sha256"],
                                  input_sha256=recipe["sample_index_sha256"])
        schedules[seed]=orders
        for k,q in a.items():
            preflight.append(dict(seed=seed,group=k,parameters=q["parameters"],added_parameters=q["added_parameters"],
                                  forward_ms=q["forward_ms"],forward_peak_mib=q["forward_peak_mib"]))
    write_json(out/"initialization_audit.json",initialization)
    csv_out(out/"model_complexity.csv",preflight)
    print("R81_PREFLIGHT_PASS",flush=True)
    weights=[]
    for seed in SEEDS:
        c={**proto,"seed":seed,"bn_momentum":CFG81["bn_momentum"],"gsci":CFG81}
        for group in GROUPS:
            progress.update(phase=f"train_{seed}_{group}")
            weights.extend(train_one(out,network,c,seed,group,blocks,schedules[seed],exposure[SUP],cache,plan,
                                      initialization[seed]["models"][group],use_graph))
            progress["new_trainings"]+=1
            csv_out(out/"checkpoint_manifest.csv",weights)
            write_json(out/"result.json",dict(status="RUNNING",**progress))
    assert len(weights)==30
    plan.cache.clear()
    write_json(out/"result.json",dict(status="TRAINING_PASS",new_trainings=6))
    print("R81_TRAINING_PASS",out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("reassessment",type=Path)
    p.add_argument("--eager",action="store_true")
    p.add_argument("--train-only",action="store_true")
    args=p.parse_args()
    ref,weights=reference()
    reanalysis=args.reassessment.resolve()
    assert reanalysis.parent==R_OUT
    assert read_json(reanalysis/"result.json")["status"]=="PASS"
    out=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("R81_RUN",out,flush=True)
    progress=dict(new_trainings=0,phase="preflight")
    try:
        run(out,ref,weights,reanalysis,not args.eager,progress)
    except Exception:
        write_json(out/"result.json",dict(status="FAIL",**progress,traceback=traceback.format_exc()))
        raise
    if not args.train_only:
        from finish81 import finish
        finish(out)


if __name__=="__main__":
    main()
