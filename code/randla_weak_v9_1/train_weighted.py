"""从相同初始化执行三组 W1。只在 V9.0 训练步内启用冻结的类别权重。"""
import random
import sys
import time
import traceback
from datetime import datetime

import numpy as np
from runtime91 import (CFG, SEEDS, E, ROOT, CLASSES, DATA, SAVED, old, original, source_hashes, reference, network_for,
                       frozen, read_csv, read_json, csv_out, write_json, sha, PROJECT)
import torch
from audit_loss_weights import audit
from class_balanced_loss import use_weights, unit_tests


def initialize(network,cfg,s):
    model,opt,h=original.initialize(cfg,network)
    old.configure(model,.01)
    history=read_json(frozen(f"seed_{s}/L0/initial.json"))
    assert history["model"]==h and history["adam"]==old.optimizer_hash(opt)
    assert history["order"]==cfg["sampling_order_sha256"]
    assert all(m.momentum==.01 for m in old.bn_modules(model).values())
    for reset in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
        reset(s)
    return model,opt,history


def inputs(cache,b):
    return (cache.inputs(b["xyz"],"cuda"),*cache.targets(b["labels_by_version"]["V7-B"],"E2","cuda"))


def smoke(network,cfg,blocks,cache,seq,weights):
    # 预定首三个块。先用全一权重复现 W0，再以独立模型检查 W1，均不续训。
    expected=read_csv(frozen("seed_42/L0/steps.csv"))
    report=unit_tests(weights)
    for name,w in (("ones",torch.ones_like(weights)),("W1",weights)):
        net,opt,_=initialize(network,cfg,42)
        values=[]
        with use_weights(w):
            for i,j in enumerate(seq[:3]):
                loss,grad,stat=old.step(net,opt,*inputs(cache,blocks[j]))
                assert np.isfinite([loss,grad]).all()
                check=(w.double()@stat[1])/(w.double()@stat[0])
                assert abs(loss-check.item())<1e-5
                if name=="ones":
                    assert loss==float(expected[i]["loss"]) and grad==float(expected[i]["gradient_l2"])
                values.append(dict(step=i+1,loss=loss,grad=grad))
        report[name]=values
        del net,opt
    return report


def train(out,network,cfg,blocks,cache,seq,weights,initial):
    s=cfg["seed"]
    folder=out/f"seed_{s}"/"W1"
    folder.mkdir(parents=True)
    model,opt,h=initialize(network,cfg,s)
    initial[str(s)]=dict(W0=h,model=old.state_hashes(model)["state_sha256"],adam=old.optimizer_hash(opt),
                         initial_exact=True,order_exact=True,steps=0)
    assert initial[str(s)]["model"]==h["model"]
    write_json(out/"initial_state_audit.json",initial)
    before={n:(m.running_mean.detach().cpu().clone(),m.running_var.detach().cpu().clone()) for n,m in old.bn_modules(model).items()}
    history=[]; trace=[]; classes=[]; bn=[]
    print("TRAIN",s,flush=True)
    for e,order in enumerate(seq,1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        total=torch.zeros((3,3),device="cuda",dtype=torch.float64)
        unweighted=[]; normalized=torch.zeros(3,device="cuda",dtype=torch.float64)
        t0=time.perf_counter()
        with use_weights(weights):
            for j in order:
                b=blocks[j]
                loss,norm,stats=old.step(model,opt,*inputs(cache,b))
                total+=stats
                n,ce,_=stats
                # 仅记录原始 CE 和按块归一化后的分子贡献，不增加参与反向传播的损失。
                unweighted.append(ce.sum()/n.sum())
                normalized+=weights*ce/(weights.double()@n)
                trace.append(dict(step=len(trace)+1,scene=b["scene"],block=b["block"],epoch=e,loss=loss,gradient_l2=norm))
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-t0
        peak=torch.cuda.max_memory_allocated()/2**20
        assert len(trace)==252*e
        obs,_=old.bn_rows(model,before,s,"M2",e)
        bn.extend(dict(r,group="W1") for r in obs)
        header=dict(seed=s,group="W1",epoch=e)
        avg=float(np.mean([r["loss"] for r in trace[-252:]]))
        assert abs(avg-normalized.sum().item()/252)<1e-6
        assert total[0].tolist()==CFG["expected_events"][:3]
        for label,(n,ce,hits),part in zip(CLASSES,total.cpu().numpy().T,(normalized/252).tolist()):
            classes.append(dict(**header,label=label,events=int(n),correct=int(hits),pseudo_accuracy=hits/n,mean_ce=ce/n,
                                normalized_block_contribution=part))
        path=folder/f"epoch_{e:03}.pt"
        torch.save(dict(**header,model=model.state_dict(),optimizer=opt.state_dict(),optimizer_steps=len(trace),
                        label_variant="V7-B",config=cfg,momentum=.01),path)
        grads=[x["gradient_l2"] for x in trace[-252:]]
        history.append(dict(**header,optimizer_steps=len(trace),train_loss=avg,
                            gradient_l2_mean=float(np.mean(grads)),gradient_l2_max=max(grads),train_seconds=elapsed,
                            peak_mib=peak,checkpoint=str(path),sha256=sha(path),adam_sha256=old.optimizer_hash(opt),
                            **old.state_hashes(model),unweighted_block_ce=torch.stack(unweighted).mean().item()))
        for name,rows in (("steps",trace),("history",history),("classwise",classes),("bn",bn)):
            csv_out(folder/(name+".csv"),rows)
        print("EPOCH",s,e,round(avg,6),round(elapsed,2),flush=True)
    assert len(trace)==5040
    return history,classes,bn


def main(out):
    ref,plan,protocol=reference()
    network=network_for(ref)
    blocks,cache,orders,weights,w0=audit(out,ref,plan,protocol)
    names=("config.json","result.json","verification_audit.json","training_history.csv","classwise_training_loss.csv",
           "sampling_plan_audit.json","checkpoint_manifest.csv","epoch_metrics_g0.csv","epoch_metrics_g2.csv",
           "sampling_order.json","baseline_run_reference.json","bn_statistics.csv")
    write_json(out/"baseline_run_reference.json",dict(source=str(SAVED),sampling=str(DATA),reference=ref,
             tag=CFG["tag"],commit=original.git(PROJECT,"rev-parse",CFG["tag"]+"^{}"),weights=w0,
             files={name:sha(frozen(name)) for name in names}))
    common=dict(ref["protocol"],epochs=E,bn_momentum=.01,dynamic_sampling=False,
                selection=CFG["primary"],git_head=original.git(PROJECT,"rev-parse","HEAD"),
                command=[sys.executable,"-Bu",*sys.argv],sampling_order_sha256=plan["orders_sha256"],
                class_weights=weights.tolist(),mode="E2 + class weights only")
    common.pop("seed",None)
    write_json(out/"config.json",dict(experiment=CFG,protocol_W1=common,code_sha256=source_hashes(),
               class_weight_audit_sha256=sha(out/"class_weight_audit.json"),baseline_sha256=sha(out/"baseline_run_reference.json"),
               torch=str(torch.__version__),uses_test=False,training_from_scratch=True,
               imports={str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(old.Path(m.__file__).resolve()
                  for m in list(sys.modules.values()) if getattr(m,"__file__",None) and str(m.__file__).startswith(str(PROJECT/"code")) and str(m.__file__).endswith(".py")))}))
    tested=smoke(network,dict(common,seed=42),blocks,cache,orders[42][0],weights)
    write_json(out/"loss_unit_test.json",tested)
    print("SMOKE_PASS",tested,flush=True)
    history=[]; classes=[]; bn=[]; first={}
    for s in SEEDS:
        h,c,b=train(out,network,dict(common,seed=s),blocks,cache,orders[s],weights,first)
        history.extend(h);classes.extend(c);bn.extend(b)
    # W0 保留指向原文件的链接。旧记录未逐块记录分类分子，避免把全轮比例伪装成块归一化贡献。
    def historical(name):
        return [dict(x,group="W0") for x in read_csv(frozen(name+".csv")) if x["group"]=="L0"]
    history+=[dict(x,unweighted_block_ce=x["train_loss"]) for x in historical("training_history")]
    classes+=[dict(x,normalized_block_contribution="") for x in historical("classwise_training_loss")]
    bn+=historical("bn_statistics")
    numerators=[]
    for h in history:
        subset=[x for x in classes if all(str(h[k])==str(x[k]) for k in ("seed","epoch","group"))]
        assert len(subset)==3
        w=np.asarray(common["class_weights"] if h["group"]=="W1" else [1.,1.,1.])
        assert [x["label"] for x in subset]==list(CLASSES)
        mass=w*np.array([int(x["events"]) for x in subset])
        num=mass*np.array([float(x["mean_ce"]) for x in subset])
        h["weighted_loss"]=h["train_loss"]
        h["unweighted_point_ce"]=sum(float(x["mean_ce"])*int(x["events"]) for x in subset)/sum(int(x["events"]) for x in subset)
        h["total_weight"]=mass.sum()
        for i,x in enumerate(subset):
            numerators.append(dict(**x,class_weight=w[i],weight_mass=mass[i],mass_fraction=mass[i]/mass.sum(),
                                   numerator=num[i],numerator_fraction=num[i]/num.sum()))
    csv_out(out/"training_history.csv",history)
    csv_out(out/"classwise_training_loss.csv",classes)
    csv_out(out/"classwise_weight_contribution.csv",numerators)
    csv_out(out/"bn_statistics.csv",bn)
    write_json(out/"training_status.json",dict(status="PASS",new_runs=3,reused=3,optimizer_updates_per_new_run=5040))
    print("TRAINING_PASS",out,flush=True)


if __name__=="__main__":
    out=ROOT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("RUN",out,flush=True)
    try:
        main(out)
    except Exception:
        write_json(out/"training_status.json",dict(status="FAIL",traceback=traceback.format_exc()))
        raise
