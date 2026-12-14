"""只训练 A0 与 A4。模型、固定采样、训练步及损失归约均调用原实现。"""
import random
import sys
import time
import traceback
from datetime import datetime
import numpy as np
from runtime10 import (CFG, SEEDS, E, ROOT, C1, F2, PROJECT, CLASSES, TAG74, Path, old, original,
                       network_for, reference, prior_rows, sources, archived, tensor_sha256, sha,
                       read_json, write_json, read_csv, csv_out, same_hash, torch)
from audit_inputs import verify_prior, prepare
from train_weighted import initialize as xyz_init
from train_geometry_long import initialize as geo_init, check_step
import train_confidence as c1
from confidence_weighted_loss import unit_tests


def initialize(factory,cfg,g):
    s = cfg["seed"]
    baseline = read_json(F2/"initialization_audit.json")[str(s)]
    other = read_json(C1/"initial_state_audit.json")[f"{s}_C1"]
    if g=="A0":
        model,opt,info = xyz_init(factory,cfg,s)
        assert info["model"]==baseline["M0"]==other["model"]
    else:
        model,opt,info = geo_init(factory,cfg,s)
        assert info==baseline and info["M0"]==other["model"]
    assert old.optimizer_hash(opt)==baseline["adam"]==other["adam"]
    assert all(m.momentum==.01 for m in old.bn_modules(model).values())
    for reset in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
        reset(s)
    return model,opt,info


def smoke(factory,cfg,load,mat):
    report = unit_tests(original.weighted_cross_entropy)
    # 选取实际存在两种有效权重、且含 Ignore 的前三个固定块，独立临时模型。
    subset = [i for i,m in enumerate(mat["C1"]) if len(np.unique(m))==3][:3]
    assert len(subset)==3
    net,opt,_ = initialize(factory,cfg,"A4")
    checks = []
    for i in subset:
        loss,norm,_,parts = c1.step(net,opt,load,i,"C1")
        manual = float(parts[4].sum()/parts[3].sum())
        assert np.isfinite([loss,norm]).all() and norm>0 and abs(loss-manual)<1e-6
        checks.append(dict(slot=i,loss=loss,gradient_l2=norm,manual=manual))
    return dict(status="PASS",tests=report["C1"],checks=checks,discarded=True)


def train(out,factory,cfg,g,blocks,plain,load,seq,events,initial,checks,prior):
    s = cfg["seed"]
    folder = out/f"seed_{s}"/g
    folder.mkdir(parents=True)
    net,opt,info = initialize(factory,cfg,g)
    initial[f"{s}_{g}"] = info
    write_json(out/"initialization_audit.json",initial)
    if g=="A0":
        source = prior/f"seed_{s}/P0"
        steps,epochs,p0 = [read_csv(archived(source/(name+".csv"),TAG74))
                           for name in ("training_steps","epoch_state_audit","history")]
        assert info["model"]==read_json(archived(prior/"initial_state_audit.json",TAG74))[str(s)]["model_sha256"]
    logs,classes,trace,bn = [],[],[],[]
    before = {n:(m.running_mean.detach().cpu().clone(),m.running_var.detach().cpu().clone())
              for n,m in old.bn_modules(net).items()}
    print("START",g,s,flush=True)
    for e,order in enumerate(seq,1):
        net.train()
        total = torch.zeros(3,3,device="cuda",dtype=torch.float64)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for j in order:
            block = blocks[j]
            if g=="A0":
                data = block["labels_by_version"]["V7-A"]
                x = plain.inputs(block["xyz"],"cuda")
                y,w = plain.targets(data,"E2","cuda")
                loss,norm,stats = old.step(net,opt,x,y,w)
            else:
                loss,norm,stats,_ = c1.step(net,opt,load,j,"C1")
            total += stats
            row = dict(step=len(trace)+1,epoch=e,scene=block["scene"],block=block["block"],loss=loss,gradient_l2=norm)
            if g=="A0" and e<=5:
                a,b = plain.signature[id(block["xyz"])]
                check_step(folder,dict(row,input_sha256=a,supervision_sha256=b),steps[len(trace)],net,opt)
            trace.append(row)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        peak = torch.cuda.max_memory_allocated()/2**20
        assert len(trace)==e*252 and total[0].tolist()==events[:3]
        header = dict(seed=s,group=g,epoch=e)
        for label,(n,ce,hits) in zip(CLASSES,total.cpu().numpy().T):
            classes.append(dict(**header,label=label,events=int(n),correct=int(hits),pseudo_accuracy=hits/n,mean_ce=ce/n))
        obs,_ = old.bn_rows(net,before,s,"M2",e)
        bn.extend(dict(x,group=g) for x in obs)
        state = old.state_hashes(net)
        adam = old.optimizer_hash(opt)
        mean = float(np.mean([t["loss"] for t in trace[-252:]]))
        if g=="A0" and e<=5:
            r = epochs[e-1]
            path = Path(r["checkpoint"])
            same_hash(path,r["checkpoint_sha256"])
            ck = torch.load(path,map_location="cpu",weights_only=True)
            exact = dict(stepwise_input_target_loss_grad_params_adam=True,
                         state=tensor_sha256(ck["model"].items())==state["state_sha256"],
                         epoch_loss=mean==float(p0[e-1]["train_loss"]),adam=adam==r["optimizer_sha256"])
            checks.append(dict(**header,exact=exact,steps=252,reference=str(path),sha256=r["checkpoint_sha256"]))
            write_json(out/"training_reproduction.json",checks)
            assert all(exact.values()),checks[-1]
        path = folder/f"epoch_{e:03}.pt"
        torch.save(dict(**header,model=net.state_dict(),optimizer=opt.state_dict(),optimizer_steps=len(trace),
                    label_variant="V7-A" if g=="A0" else "V7-B",config=cfg,momentum=.01),path)
        norms = [r["gradient_l2"] for r in trace[-252:]]
        logs.append(dict(**header,optimizer_steps=len(trace),train_loss=mean,gradient_l2_mean=float(np.mean(norms)),
            gradient_l2_max=max(norms),train_seconds=elapsed,peak_mib=peak,checkpoint=str(path),sha256=sha(path),
            adam_sha256=adam,**state))
        for name,rows in (("history",logs),("classwise",classes),("steps",trace),("bn",bn)):
            csv_out(folder/(name+".csv"),rows)
        print("EPOCH",g,s,e,round(mean,6),round(elapsed,2),"P0_EXACT" if g=="A0" and e<=5 else "",flush=True)
    return logs,classes


def main(out):
    ref,plan,protocol = reference()
    factory = network_for(ref)
    verify_prior(out,ref,plan)
    blocks,plain,full,mat,orders,events = prepare(out,ref,plan,protocol)
    load = c1.batch(blocks,full,mat)
    common = dict(ref["protocol"],epochs=E,bn_momentum=.01,selection=CFG["primary"],sampling_order_sha256=plan["orders_sha256"],
                  git_head=original.git(PROJECT,"rev-parse","HEAD"),command=[sys.executable,"-Bu",*sys.argv])
    common.pop("seed",None)
    assert common["lr"]==.001 and not common["dynamic_sampling"] and common["mode"]=="E2"
    protocols = dict(A0=dict(common,input_channels=3,feature_group="XYZ"),
                     A4=dict(common,input_channels=21,feature_group="F2",input="centered XYZ + normalized K16 K32 K64",
                             mode="confidence CE",weight_policy="C1"))
    imports = {str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(Path(m.__file__).resolve()
               for m in list(sys.modules.values()) if getattr(m,"__file__",None)
               and str(m.__file__).startswith(str(PROJECT/"code")) and str(m.__file__).endswith(".py")))}
    write_json(out/"config.json",dict(experiment=CFG,protocols=protocols,torch=str(torch.__version__),
               code_sha256=sources(),imports=imports,input_audit_sha256=sha(out/"label_integrity_audit.json")))
    write_json(out/"loss_unit_test.json",smoke(factory,dict(protocols["A4"],seed=42),load,mat))
    print("A4_SMOKE_PASS",flush=True)
    initial,checks = {},[]
    runs = [train(out,factory,dict(protocols[g],seed=s),g,blocks,plain,load,orders[s],
                  events["V7-A" if g=="A0" else "V7-B"],initial,checks,Path(ref["baseline"]))
            for g in ("A0","A4") for s in SEEDS]
    for i,name in enumerate(("training_history","classwise_training_loss")):
        rows = [r for run in runs for r in run[i]]
        # 历史 C1 额外记录的贡献列仍可从来源文件查阅。公共表保持一致字段。
        csv_out(out/(name+".csv"),rows+[{k:r[k] for k in rows[0]} for r in prior_rows(name)])
    assert len(checks)==15
    write_json(out/"training_status.json",dict(status="PASS",new_runs=6,reused=9,updates=30240,P0_exact_steps=3780))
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
