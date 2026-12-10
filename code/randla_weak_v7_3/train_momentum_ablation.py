"""复用 V7 训练更新。逐步核对三种 momentum 的实际参数轨迹。"""
from datetime import datetime
import hashlib
import json
import random
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

from configure_bn_momentum import CFG,HERE,OUTPUT,PROJECT,configure,metadata,original,read_json,sha

import numpy as np
import torch
from torch.nn.utils import get_total_norm
from audit_bn_configuration import audit,unit_test
from calibrate_batchnorm import allowed_buffers,bn_modules
from dataset import RAW
from diagnostics import batchnorm_summary
from evaluate_calibration import Evaluation
from evaluate_epoch_calibration import run_epoch_calibration
from reproducibility_check import inputs_sha256,supervision_sha256,tensor_sha256
from randla_weak_v6.evaluate import FINE
from run import gpu_settings,pair_schedule,read_csv
from sampling import load_blocks,write_csv

EQUAL_FIELDS=("parameter_sha256","optimizer_sha256","non_bn_sha256","gradient_sha256","training_loss","input_sha256","supervision_sha256","scene","block")


def packed_digest(named):
    # 一次从 GPU 复制连续字节，分别纳入每个张量的名称、类型和形状。
    tensors=list(named)
    checksum=hashlib.sha256(repr([(k,str(t.dtype),tuple(t.shape),str(t.device)) for k,t in tensors]).encode())
    cpu=[]; gpu=[]
    for _,tensor in tensors:
        raw=tensor.detach().contiguous().reshape(-1).view(torch.uint8)
        (gpu if raw.is_cuda else cpu).append(raw)
    for group in (cpu,gpu):
        if group:
            checksum.update(torch.cat(group).cpu().numpy().tobytes())
    return checksum.hexdigest()


def optimizer_hash(optimizer):
    state=optimizer.state_dict()
    groups=json.dumps(state["param_groups"],sort_keys=True)
    order=sorted(state["state"])
    items=[(f"{step}/{name}",value) for step in order for name,value in sorted(state["state"][step].items())]
    assert all(isinstance(value,torch.Tensor) for _,value in items)
    return hashlib.sha256((groups+packed_digest(items)).encode()).hexdigest()


class FixedInputs:
    def __init__(self,blocks,version):
        self.items={}
        self.signature={}
        self.supervision={}
        for b in blocks:
            xyz=b["xyz"]
            d=b["labels_by_version"][version]
            t=original.make_inputs(xyz,"cuda")
            target,weight=original.make_supervision(d,"E2","cuda")
            self.items[id(xyz)]=(xyz,t)
            self.supervision[id(d)]=(d,target,weight)
            self.signature[id(xyz)]=(inputs_sha256(t,b["orig_idx"]),supervision_sha256(target,weight))

    def inputs(self, xyz, device):
        assert device=="cuda"
        source,items=self.items[id(xyz)]
        assert source is xyz
        return dict(items)

    def targets(self, data, mode, device):
        source,target,weight=self.supervision[id(data)]
        assert mode=="E2" and device=="cuda" and source is data
        return target,weight


def archive_file(path,tag):
    assert original.git(PROJECT,"hash-object",str(path))==original.git(PROJECT,"rev-parse",f"{tag}:{path.relative_to(PROJECT)}"),path
    return path


def pair_trajectory(base,other):
    for i,(a,b) in enumerate(zip(base,other),1):
        fields=[field for field in EQUAL_FIELDS if a[field]!=b[field]]
        if fields:
            return dict(status="FAIL",step=i,epoch=(i-1)//252+1,epoch_step=(i-1)%252+1,fields=fields,
                        reference=a,observed=b,previous_match=(i>1),
                        involved_source="code/randla_weak_v7/train.py::training_step and upstream BN forward")
    assert len(base)==len(other)==1260
    return dict(status="PASS",steps=1260,first_difference=None)


def bn_rows(model, previous, seed, group, epoch):
    stats=batchnorm_summary(model)
    assert stats["finite_and_nonnegative"]
    result=[]
    for row in stats["layers"]:
        name=row["layer"]; m=bn_modules(model)[name]
        assert m.momentum==CFG["groups"][group] and row["tracked_batches"]==epoch*252
        mean=m.running_mean.detach().cpu().clone()
        var=m.running_var.detach().cpu().clone()
        record=dict(seed=seed,group=group,epoch=epoch,momentum=m.momentum,**row,
                    running_mean_sha256=tensor_sha256([(name,mean)]),running_var_sha256=tensor_sha256([(name,var)]),
                    running_mean_epoch_l2=torch.linalg.vector_norm((mean-previous[name][0]).double()).item(),
                    running_var_epoch_l2=torch.linalg.vector_norm((var-previous[name][1]).double()).item())
        result.append(record)
        previous[name]=(mean,var)
    return result,stats["buffer_sha256"]


def train_group(out,network,cfg,seed,group,blocks,orders,validation,exposure,cache,expected_initial):
    folder=out/f"seed_{seed}"/group
    model,opt,initial=original.initialize(cfg,network,"cuda")
    assert initial==expected_initial
    momentum=CFG["groups"][group]
    configure(model,momentum)
    assert tensor_sha256(model.state_dict().items())==initial
    prev={name:(m.running_mean.detach().cpu().clone(),m.running_var.detach().cpu().clone()) for name,m in bn_modules(model).items()}
    params=list(model.named_parameters())
    allowed=allowed_buffers(model)
    non_bn=[(k,v) for k,v in model.state_dict().items() if k not in allowed]
    same_names=[k for k,v in params]==[k for k,v in non_bn]
    trace=[]; epoch_rows=[]; all_bn=[]
    raw_step=original.training_step
    version=CFG["supervision"]
    def step(net,opt,block,run_group):
        # 原训练函数执行前向、反向、Adam 更新。此处只读输入和输出。
        assert all(m.training and m.momentum==momentum for m in bn_modules(net).values())
        assert run_group==group
        rec=raw_step(net,opt,block,version)
        gradients=[(k,p.grad) for k,p in params if p.grad is not None]
        grad=get_total_norm([g.detach() for _,g in gradients],error_if_nonfinite=True).item()
        par=packed_digest(params)
        input_hash,supervision_hash=cache.signature[id(block["xyz"])]
        trace.append(dict(step=len(trace)+1,scene=block["scene"],block=block["block"],training_loss=rec["loss"],
                          gradient_l2=grad,gradient_sha256=packed_digest(gradients),parameter_sha256=par,
                          optimizer_sha256=optimizer_hash(opt),non_bn_sha256=par if same_names else packed_digest(non_bn),
                          input_sha256=input_hash,supervision_sha256=supervision_hash))
        return rec

    def evaluate(net, scenes):
        epoch=len(trace)//252
        assert len(trace)==epoch*252 and 1<=epoch<=CFG["epochs"]
        scores,val_audit=validation.run(net)
        new_rows,bn_signature=bn_rows(net,prev,seed,group,epoch)
        all_bn.extend(new_rows)
        state=dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,optimizer_steps=epoch*252,config=cfg,
                   label_variant=version,group=group,momentum=momentum)
        dest=folder/f"epoch_{epoch:03}.pt"
        torch.save(state,dest)
        save=trace[-1]
        epoch_rows.append(dict(seed=seed,group=group,epoch=epoch,step=len(trace),parameter_sha256=save["parameter_sha256"],
                          non_bn_sha256=save["non_bn_sha256"],optimizer_sha256=save["optimizer_sha256"],
                          bn_sha256=bn_signature,checkpoint=str(dest),checkpoint_sha256=sha(dest),
                          gradient_l2_mean=float(np.mean([x["gradient_l2"] for x in trace[-252:]])),
                          **val_audit))
        write_csv(folder/"training_steps.csv",trace)
        write_csv(folder/"epoch_state_audit.csv",epoch_rows)
        write_csv(folder/"bn_statistics.csv",all_bn)
        return scores

    folder.parent.mkdir(parents=True,exist_ok=True)
    print(f"TRAIN {seed}/{group} momentum={momentum}",flush=True)
    # 保留 V7 的种子复位、批次顺序和选模规则。
    for reset in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
        reset(seed)
    with patch.object(original,"make_inputs",cache.inputs),patch.object(original,"make_supervision",cache.targets), \
         patch.object(original,"training_step",step),patch.object(original,"evaluate",evaluate):
        original.train_one(folder.parent,group,cfg,model,opt,blocks,orders,None,exposure)
    assert len(trace)==1260
    print(f"TRAIN_PASS {seed}/{group}",flush=True)
    return trace


def historical_check(out,historical,seed):
    source=historical/f"seed_{seed}"/"S0"
    new=out/f"seed_{seed}"/"M0"
    tag=CFG["history_tag"]
    hist=read_csv(archive_file(source/"history.csv",tag))
    now=read_csv(new/"history.csv")
    assert len(hist)==len(now)==5
    report=[]
    for i,(a,b) in enumerate(zip(hist,now),1):
        name=f"validation_epoch_{i:03}.json"
        aa=read_json(archive_file(source/name,tag)); bb=read_json(new/name)
        report.append(dict(epoch=i,loss_exact=float(a["train_loss"])==float(b["train_loss"]),whole_metrics_exact=aa==bb,
                          history_loss=float(a["train_loss"]),current_loss=float(b["train_loss"]),
                          historical_confusion=aa["confusion_matrix"],current_confusion=bb["confusion_matrix"]))
    states={}
    for key in ("best","last"):
        old=torch.load(source/f"{key}.pt",map_location="cpu",weights_only=True)
        current=torch.load(new/f"{key}.pt",map_location="cpu",weights_only=True)
        states[key]=old["epoch"]==current["epoch"] and tensor_sha256(old["model"].items())==tensor_sha256(current["model"].items())
    return dict(status="PASS" if all(r["loss_exact"] and r["whole_metrics_exact"] for r in report) and all(states.values()) else "FAIL",
                epochs=report,saved_states_exact=states)


def run(out,progress):
    history=PROJECT/CFG["history"]
    protocol=read_json(archive_file(history/"config.json",CFG["history_tag"]))["fixed_protocol"]
    base=Path(read_json(history/"config.json")["baseline_path"])
    n2=PROJECT/CFG["calibration"]/"calibration_plan_audit.json"
    assert read_json(archive_file(n2,CFG["calibration_tag"]))["status"]=="PASS"
    gpu_settings(protocol)
    original.write_json(out/"config.json",dict(experiment=CFG,protocol=protocol,n2_plan_sha256=sha(n2),
                        source_commit=original.git(PROJECT,"rev-parse","HEAD"),
                        implementation_sha256={p.name:sha(p) for p in HERE.glob("*.py") if p.name!="compare_results.py"},
                        config_sha256=sha(HERE/"config.json"),command=[sys.executable,"-B",*sys.argv],
                        diagnostic_input_cache="original V7 input and supervision outputs kept immutable on CUDA",
                        test_data_used=False))
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    probe,_,_=original.initialize(protocol,Network,"cpu")
    audit(out,probe)
    unit_test(out)
    del probe
    blocks, exposure, gates, _, _=load_blocks(protocol,out)
    assert len(blocks)==252 and all(x["passed"] for x in gates)
    assert sha(out/"label_audit.csv")==sha(base/"label_audit.csv")
    assert sha(out/"sampling_exposure_audit.csv")==sha(base/"sampling_exposure_audit.csv")
    cache=FixedInputs(blocks,CFG["supervision"])
    val_hashes=read_json(archive_file(base/"validation_input_sha256.json","randla-v7.0r-multiseed"))
    assert set(val_hashes)==set(CFG["validation_scopes"][2:])
    for sid,d in val_hashes.items():
        assert sha(RAW/f"{sid}.h5")==d["raw"] and sha(FINE/f"{sid}.h5")==d["fine"]
    validation=Evaluation(original.prepare_validation())
    historic_initial=read_json(archive_file(base/"initial_state_audit.json","randla-v7.0r-multiseed"))["seeds"]
    order_audit=read_json(archive_file(history/"sampling_order.json",CFG["history_tag"]))["orders"]
    initial={}; trained={}; reproduced={}
    for seed in CFG["seeds"]:
        cfg={**protocol,"seed":seed}
        orders,template=pair_schedule(blocks,cfg)
        expected=historic_initial[str(seed)]
        assert template["sample_index_sha256"]==expected["sample_index_sha256"]
        assert template["shuffled_block_ids"]==order_audit[str(seed)]
        initial[str(seed)]={"model_sha256":expected["training_initial_states"]["V7-B"],"order_sha256":template["shuffled_order_sha256"],
                            "sample_sha256":template["sample_index_sha256"],"checked_groups":[]}
        original.write_json(out/"initial_state_audit.json",initial)
        traces={}
        for group in CFG["groups"]:
            progress["stage"]=f"{seed}/{group}"
            c={**cfg,"bn_momentum":CFG["groups"][group]}
            traces[group]=train_group(out,Network,c,seed,group,blocks,orders,validation,exposure[CFG["supervision"]],
                                      cache,initial[str(seed)]["model_sha256"])
            progress["trainings"]+=1
            initial[str(seed)]["checked_groups"].append(group)
            original.write_json(out/"initial_state_audit.json",initial)
            if group=="M0":
                reproduced[str(seed)]=historical_check(out,history,seed)
                original.write_json(out/"baseline_reproduction.json",reproduced)
                assert reproduced[str(seed)]["status"]=="PASS",f"M0 未精确复现 S0：{seed}"
        checks={g:pair_trajectory(traces["M0"],traces[g]) for g in ("M1","M2")}
        ok=all(x["status"]=="PASS" for x in checks.values())
        trained[str(seed)]=dict(status="PASS" if ok else "FAIL",comparisons=checks)
        original.write_json(out/"first_divergence_diagnosis.json",trained)
        assert ok,f"{seed} 的最早训练差异已记录"
        print(f"TRAJECTORY_PASS {seed} M0/M1/M2 1260",flush=True)
    del cache
    torch.cuda.empty_cache()
    progress["stage"]="n2"
    run_epoch_calibration(out,Network,protocol,validation,trained,progress)


def main():
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    progress=dict(stage="setup",trainings=0,calibrations=0)
    start=time.perf_counter()
    print("RUN_DIR",out,flush=True)
    try:
        run(out,progress)
    except BaseException as error:
        original.write_json(out/"result.json",dict(status="FAIL",**progress,error=str(error),traceback=traceback.format_exc()))
        raise
    progress["stage"]="evaluation_complete"
    original.write_json(out/"result.json",dict(status="EVALUATION_PASS",**progress,elapsed_seconds=time.perf_counter()-start,test_data_used=False))
    print("EVALUATION_PASS",out,flush=True)


if __name__=="__main__":
    main()
