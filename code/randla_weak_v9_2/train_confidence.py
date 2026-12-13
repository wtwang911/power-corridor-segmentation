"""V9.2 固定 S0，复用 V9.0 单步更新和 V9.1 初始化。"""
import sys
import time
import traceback
from datetime import datetime
from unittest.mock import patch
import numpy as np
from runtime92 import (CFG, SEEDS, E, ROOT, CLASSES, DATA, SAVED, old, original, source_hashes, reference, network_for,
                       frozen, read_csv, csv_out, write_json, sha, PROJECT, GROUPS, archived, HERE)
import torch
from train_weighted import initialize, inputs
from confidence_audit import audit
from confidence_weighted_loss import weighted_ce, unit_tests


def source_stats(ce, logits, y, w, mask):
    # 来源互斥。按块归一化贡献在跨块求平均前计算。
    with torch.no_grad():
        mass = mask*w.double()
        numerator = (mass*ce).sum(1)
        hits = ((logits.argmax(1)==y)&mask).sum(1)
        return torch.stack([mask.sum(1), (ce.double()*mask).sum(1), hits,
                            mass.sum(1), numerator, numerator/w.sum()])


def batch(blocks,cache,matrix):
    tables = []
    for j,b in enumerate(blocks):
        y = b["labels_by_version"]["V7-B"]
        src = torch.as_tensor(y["provenance"],device="cuda")
        mask = src==torch.arange(7,device="cuda")[:,None]
        tables.append((mask,{g:torch.as_tensor(m[j],device="cuda")[None] for g,m in matrix.items()}))
    def load(j,g):
        x,y,valid = inputs(cache,blocks[j])
        mask,ws = tables[j]
        assert torch.equal(valid,ws["C0"])
        return x,y,ws[g],mask
    return load


def step(model,opt,load,j,g):
    x,y,w,mask = load(j,g)
    if g=="C2":
        for k in range(3):
            m = y==k
            if abs(((w.double()-1)*m).sum().item())>=.0003:
                raise ValueError(f"块 {j} 的类别 {k} 权重总量不符")
    # 限定替换到当前单步。复用原前向、反向、Adam、有限性检查及梯度范数。
    def loss_fn(logits,target,weights):
        loss,ce = weighted_ce(logits,target,weights)
        loss_fn.stats = source_stats(ce,logits,target,weights,mask)
        return loss
    with patch.object(original,"weighted_cross_entropy",loss_fn):
        loss,norm,stats = old.step(model,opt,x,y,w)
    assert abs(loss_fn.stats[5].sum().item()-loss)<1e-6
    return loss,norm,stats,loss_fn.stats


def smoke(network,cfg,load,seq):
    report = unit_tests(original.weighted_cross_entropy)
    expected = read_csv(frozen("seed_42/L0/steps.csv"))
    for g in GROUPS:
        net,opt,_ = initialize(network,cfg,42)
        values = []
        for i,j in enumerate(seq[:3]):
            loss,norm,_,_ = step(net,opt,load,j,g)
            assert np.isfinite([loss,norm]).all()
            if g=="C0":
                assert loss==float(expected[i]["loss"]) and norm==float(expected[i]["gradient_l2"])
            values.append(dict(step=i+1,loss=loss,grad=norm))
        report[g+"_checks"] = values
        del net,opt
    return dict(report,status="PASS",C0_exact=True,formal_restart=True)


def split_rows(header,total,names):
    def row(cols,label):
        n,ce,hits,mass,num,part = total[:,cols].sum(1)
        return dict(**header,label=label,events=int(n),correct=int(hits),pseudo_accuracy=hits/n,mean_ce=ce/n,
                    weight_mass=mass,numerator=num,normalized_block_contribution=part/252)
    classes = [row(ids,label) for ids,label in zip(([0,1],[2,4,5],[3,6]),CLASSES)]
    provenance = [dict(row([i],names[i]),provenance=i) for i in range(7)]
    levels = [row([0,1,2,3],"1.0"),row([4,5,6],"0.5")]
    return classes,provenance,levels


def train(out,network,cfg,blocks,load,seq,g,initial,names):
    s = cfg["seed"]
    folder = out/f"seed_{s}"/g
    folder.mkdir(parents=True)
    model,opt,h = initialize(network,cfg,s)
    init = dict(C0=h,model=old.state_hashes(model)["state_sha256"],adam=old.optimizer_hash(opt),
                initial_exact=True,order_exact=True)
    assert init["model"]==h["model"]
    initial[f"{s}_{g}"] = init
    write_json(out/"initial_state_audit.json",initial)
    before = {n:(m.running_mean.detach().cpu().clone(),m.running_var.detach().cpu().clone())
              for n,m in old.bn_modules(model).items()}
    logs = {k:[] for k in ("history","classwise","bn","provenance","confidence")}
    trace = []
    print("TRAIN",s,g,flush=True)
    for e,order in enumerate(seq,1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        total = torch.zeros((6,7),device="cuda",dtype=torch.float64)
        unweighted = []
        t0 = time.perf_counter()
        for j in order:
            b = blocks[j]
            loss,norm,stats,sources = step(model,opt,load,j,g)
            total += sources
            unweighted.append(stats[1].sum()/stats[0].sum())
            trace.append(dict(step=len(trace)+1,scene=b["scene"],block=b["block"],epoch=e,loss=loss,gradient_l2=norm))
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t0
        peak = torch.cuda.max_memory_allocated()/2**20
        assert len(trace)==252*e
        obs,_ = old.bn_rows(model,before,s,"M2",e)
        logs["bn"].extend(dict(r,group=g) for r in obs)
        header = dict(seed=s,group=g,epoch=e)
        avg = float(np.mean([r["loss"] for r in trace[-252:]]))
        classes,prov,levels = split_rows(header,total.cpu().numpy(),names)
        assert abs(avg-sum(r["normalized_block_contribution"] for r in classes))<1e-6
        assert [r["events"] for r in classes]==CFG["expected_events"][:3]
        logs["classwise"].extend(classes)
        logs["provenance"].extend(prov)
        logs["confidence"].extend(levels)
        path = folder/f"epoch_{e:03}.pt"
        torch.save(dict(**header,model=model.state_dict(),optimizer=opt.state_dict(),optimizer_steps=len(trace),
                        label_variant="V7-B",config=cfg,momentum=.01),path)
        grads = [x["gradient_l2"] for x in trace[-252:]]
        logs["history"].append(dict(**header,optimizer_steps=len(trace),train_loss=avg,
                            gradient_l2_mean=float(np.mean(grads)),gradient_l2_max=max(grads),train_seconds=elapsed,
                            peak_mib=peak,checkpoint=str(path),sha256=sha(path),adam_sha256=old.optimizer_hash(opt),
                            **old.state_hashes(model),unweighted_block_ce=torch.stack(unweighted).mean().item()))
        for name,rows in dict(logs,steps=trace).items():
            csv_out(folder/(name+".csv"),rows)
        print("EPOCH",s,g,e,round(avg,6),round(elapsed,2),flush=True)
    assert len(trace)==5040
    return logs


def main(out):
    ref,plan,protocol = reference()
    for name in ("runtime91.py","train_weighted.py","class_balanced_loss.py"):
        archived(HERE.parent/"randla_weak_v9_1"/name,"randla-v9.1-class-balanced-loss")
    assert all(CFG[k]==old.CFG[k] for k in ("epochs","epochs_g0","epochs_g2","seeds","primary","supervision"))
    network = network_for(ref)
    blocks,cache,orders,matrix,c0,sources = audit(out,ref,plan,protocol)
    names = ("config.json","result.json","verification_audit.json","training_history.csv","classwise_training_loss.csv",
             "sampling_plan_audit.json","checkpoint_manifest.csv","epoch_metrics_g0.csv","epoch_metrics_g2.csv",
             "sampling_order.json","baseline_run_reference.json","bn_statistics.csv")
    write_json(out/"baseline_run_reference.json",dict(source=str(SAVED),sampling=str(DATA),reference=ref,
             tag=CFG["tag"],commit=original.git(PROJECT,"rev-parse",CFG["tag"]+"^{}"),weights=c0,
             files={name:sha(frozen(name)) for name in names}))
    common = dict(ref["protocol"],epochs=E,bn_momentum=.01,dynamic_sampling=False,
                selection=CFG["primary"],git_head=original.git(PROJECT,"rev-parse","HEAD"),
                command=[sys.executable,"-Bu",*sys.argv],sampling_order_sha256=plan["orders_sha256"],
                class_weights=None,mode="confidence CE")
    common.pop("seed",None)
    write_json(out/"config.json",dict(experiment=CFG,protocol=common,code_sha256=source_hashes(),
               confidence_audit_sha256=sha(out/"confidence_audit.json"),baseline_sha256=sha(out/"baseline_run_reference.json"),
               torch=str(torch.__version__),uses_test=False,training_from_scratch=True,
               imports={str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(old.Path(m.__file__).resolve()
                  for m in list(sys.modules.values()) if getattr(m,"__file__",None) and str(m.__file__).startswith(str(PROJECT/"code")) and str(m.__file__).endswith(".py")))}))
    load = batch(blocks,cache,matrix)
    tested = smoke(network,dict(common,seed=42),load,orders[42][0])
    write_json(out/"loss_unit_test.json",tested)
    print("SMOKE_PASS",tested,flush=True)
    first = {}
    runs = [train(out,network,dict(common,seed=s,weight_policy=g),blocks,load,orders[s],g,first,sources)
            for s in SEEDS for g in GROUPS[1:]]
    def collect(key):
        return [x for run in runs for x in run[key]]
    def historical(name):
        return [dict(x,group="C0") for x in read_csv(frozen(name+".csv")) if x["group"]=="L0"]
    history = collect("history")+[dict(x,unweighted_block_ce=x["train_loss"]) for x in historical("training_history")]
    classes = collect("classwise")
    # 历史记录只含逐类均值，不反推逐块归一化的贡献及在线来源拟合。
    for x in historical("classwise_training_loss"):
        n = int(x["events"])
        classes.append(dict(x,weight_mass=n,numerator=n*float(x["mean_ce"]),normalized_block_contribution=""))
    for x in classes:
        group = [r for r in classes if all(str(x[k])==str(r[k]) for k in ("group","seed","epoch"))]
        x["numerator_fraction"] = x["numerator"]/sum(r["numerator"] for r in group)
    csv_out(out/"training_history.csv",history)
    csv_out(out/"classwise_training_loss.csv",classes)
    csv_out(out/"classwise_weight_contribution.csv",[{k:r[k] for k in ("seed","group","epoch","label","events",
            "weight_mass","numerator","numerator_fraction","normalized_block_contribution")} for r in classes])
    csv_out(out/"bn_statistics.csv",collect("bn")+historical("bn_statistics"))
    for name in ("provenance","confidence"):
        csv_out(out/(name+"_training_loss.csv"),collect(name))
    write_json(out/"training_status.json",dict(status="PASS",new_runs=6,reused=3,optimizer_updates_per_new_run=5040,
                                              C2_block_mass_checks=15120))
    print("TRAINING_PASS",out,flush=True)


if __name__=="__main__":
    out = ROOT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("RUN",out,flush=True)
    try:
        main(out)
    except Exception:
        write_json(out/"training_status.json",dict(status="FAIL",traceback=traceback.format_exc()))
        raise
