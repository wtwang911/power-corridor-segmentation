"""M1 从头训练。仅将 V8 F2 的 21 维特征送入原输入映射层。"""
from datetime import datetime
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np
from runtime93 import (CFG, ROOT, E, SAVED, V80, HERE, PROJECT, SEEDS, CHANNELS, CLASSES,
                       network_for, original, old, network_factory, random_state, sources, sha,
                       read_json, write_json, read_csv, csv_out, same_hash, tensor_sha256)
from audit_geometry_cache import references, audit
from train_momentum_ablation import packed_digest, optimizer_hash
import torch


def initialize(factory,cfg,seed):
    xyz,opt,h = original.initialize(cfg,factory)
    ref = read_json(SAVED/f"seed_{seed}/L0/initial.json")
    past = read_json(V80/"initialization_audit.json")[str(seed)]["groups"]["F2"]
    assert h==ref["model"]==past["shared_f0_state_sha256"]
    assert optimizer_hash(opt)==ref["adam"]==past["adam_initial_sha256"]
    model,adam,digest = original.initialize(cfg,network_factory(factory,21))
    old.configure(model,.01)
    assert random_state()==past["rng"]
    assert digest==past["initial_state_sha256"] and not adam.state
    assert optimizer_hash(adam)==ref["adam"]
    a,b = xyz.state_dict(),model.state_dict()
    key = past["expanded_tensor"]
    assert key=="fc0.conv.weight" and b[key].shape==(8,21,1)
    assert a.keys()==b.keys() and torch.equal(a[key],b[key][:,:3])
    assert b[key][:,3:].count_nonzero().item()==0
    assert all(torch.equal(a[k],b[k]) for k in a if k!=key)
    params = [sum(t.numel() for t in m.parameters()) for m in (xyz,model)]
    assert params==[1236539,1236683] and len(a)-1==past["equal_same_shape_tensors"]
    info = dict(seed=seed,M0=h,M1=digest,adam=ref["adam"],rng=random_state(),F2_exact=True,
                shared_identical=len(a)-1,extra_zero=True,xyz_exact=True,
                parameters=params,expanded_tensor=key,order=ref["order"])
    return model,adam,info


def check_step(folder,row,past,model,opt):
    # 沿用历史摘要的设备、张量顺序、字节编码。只读检查，不消耗训练随机流。
    params = list(model.named_parameters())
    grads = [(k,p.grad) for k,p in params if p.grad is not None]
    actual = dict(gradient_sha256=packed_digest(grads),parameter_sha256=packed_digest(params),
                  optimizer_sha256=optimizer_hash(opt),input_sha256=row["input_sha256"],
                  supervision_sha256=row["supervision_sha256"])
    bad = [k for k in actual if actual[k]!=past[k]]
    if float(past["training_loss"])!=row["loss"] or float(past["gradient_l2"])!=row["gradient_l2"]:
        bad.append("loss_or_gradient_norm")
    if bad:
        write_json(folder/"first_difference.json",dict(actual=dict(row,**actual),expected=past,fields=bad))
        raise RuntimeError(f'历史 F2 在第 {row["step"]} 步出现差异 {bad}')


def train(out,factory,cfg,blocks,cache,orders,initial,checks):
    s = cfg["seed"]
    folder = out/f"seed_{s}/M1"
    folder.mkdir(parents=True)
    hist = V80/f"seed_{s}/F2"
    steps = read_csv(hist/"training_steps.csv")
    epochs = read_csv(hist/"epoch_state_audit.csv")
    model,opt,init = initialize(factory,cfg,s)
    initial[s] = init
    write_json(out/"initialization_audit.json",initial)
    assert init["order"]==cfg["sampling_order_sha256"]
    before = {n:(m.running_mean.detach().cpu().clone(),m.running_var.detach().cpu().clone())
              for n,m in old.bn_modules(model).items()}
    # 原训练器的随机状态复位发生在实例化之后，训练期间不交叉执行验证。
    for reset in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
        reset(s)
    logs,classes,bn,trace,channels = [],[],[],[],[]
    projection = dict(model.named_parameters())[init["expanded_tensor"]]
    print("START",s,init["parameters"],flush=True)
    for e,order in enumerate(orders,1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        total = torch.zeros(3,3,device="cuda",dtype=torch.float64)
        grad = []
        start = time.perf_counter()
        for j in order:
            b = blocks[j]
            x = cache.inputs(b["xyz"],"cuda")
            y,w = cache.targets(b["labels_by_version"]["V7-B"],"E2","cuda")
            inp,target = cache.signature[id(b["xyz"])]
            loss,norm,stat = old.step(model,opt,x,y,w)
            total += stat
            grad.append(torch.stack([torch.linalg.vector_norm(projection.grad[:,a:z].detach())
                                     for a,z in CHANNELS.values()]))
            row = dict(step=len(trace)+1,epoch=e,scene=b["scene"],block=b["block"],loss=loss,gradient_l2=norm,
                       input_sha256=inp,supervision_sha256=target,F2_checked=e<=5)
            if e<=5:
                check_step(folder,row,steps[len(trace)],model,opt)
            trace.append(row)
        torch.cuda.synchronize()
        secs = time.perf_counter()-start
        mem = torch.cuda.max_memory_allocated()/2**20
        assert len(trace)==252*e
        obs,_ = old.bn_rows(model,before,s,"M2",e)
        bn.extend(dict(x,group="M1") for x in obs)
        header = dict(seed=s,group="M1",epoch=e)
        assert total[0].tolist()==[925670,46903,26267]
        for label,(n,ce,hits) in zip(CLASSES,total.cpu().numpy().T):
            classes.append(dict(**header,label=label,events=int(n),correct=int(hits),pseudo_accuracy=hits/n,mean_ce=ce/n))
        grads = torch.stack(grad).cpu().numpy()
        assert np.isfinite(grads).all()
        for i,(k,(a,z)) in enumerate(CHANNELS.items()):
            channels.append(dict(**header,channel=k,weight_l2=projection.detach()[:,a:z].norm().item(),
                grad_l2_mean=float(grads[:,i].mean(dtype=np.float64)),grad_l2_max=float(grads[:,i].max())))
        state = old.state_hashes(model)
        adam = optimizer_hash(opt)
        if e<=5:
            r = epochs[e-1]
            prior = Path(r["checkpoint"])
            same_hash(prior,r["checkpoint_sha256"])
            saved = torch.load(prior,map_location="cpu",weights_only=True)
            assert int(saved["epoch"])==e and saved["optimizer_steps"]==e*252
            exact = dict(full_model=state["state_sha256"]==r["state_sha256"]==tensor_sha256(saved["model"].items()),
                         Adam=adam==r["optimizer_sha256"],input_target=True,step_losses=True,gradients=True,parameters=True)
            checks.append(dict(**header,exact=exact,steps=252,reference=str(prior),sha256=r["checkpoint_sha256"]))
            write_json(out/"training_reproduction.json",checks)
            assert all(exact.values()),checks[-1]
            del saved
        path = folder/f"epoch_{e:03}.pt"
        torch.save(dict(**header,model=model.state_dict(),optimizer=opt.state_dict(),optimizer_steps=len(trace),
                        label_variant="V7-B",config=cfg,momentum=.01),path)
        norms = [r["gradient_l2"] for r in trace[-252:]]
        mean = float(np.mean([r["loss"] for r in trace[-252:]]))
        logs.append(dict(**header,optimizer_steps=len(trace),train_loss=mean,gradient_l2_mean=float(np.mean(norms)),
                    gradient_l2_max=max(norms),train_seconds=secs,peak_mib=mem,checkpoint=str(path),sha256=sha(path),
                    adam_sha256=adam,**state))
        for name,rows in (("history",logs),("classwise",classes),("bn",bn),("steps",trace),("channels",channels)):
            csv_out(folder/(name+".csv"),rows)
        print("EPOCH",s,e,round(mean,6),round(secs,2),"F2_EXACT" if e<=5 else "",flush=True)
    return logs,classes,bn,channels


def main(out):
    ref,plan,protocol = references(out)
    factory = network_for(ref)
    blocks,cache,orders = audit(out,ref,plan,protocol)
    cfg = dict(ref["protocol"],epochs=E,bn_momentum=.01,dynamic_sampling=False,input_channels=21,
               feature_group="F2",input="centered XYZ + normalized K16 K32 K64",mode="E2",class_weights=None,
               selection=CFG["primary"],sampling_order_sha256=plan["orders_sha256"])
    assert cfg["lr"]==.001 and cfg["ignore"]==255 and cfg["batch_size"]==1
    imports = {str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(Path(m.__file__).resolve()
               for m in list(sys.modules.values()) if getattr(m,"__file__",None)
               and str(m.__file__).startswith(str(PROJECT/"code")) and str(m.__file__).endswith(".py")))}
    write_json(out/"config.json",dict(experiment=CFG,protocol_M1=cfg,protocol_M0=protocol["protocol"],
        git_head=original.git(PROJECT,"rev-parse","HEAD"),command=[sys.executable,"-Bu",*sys.argv],
        code_sha256=sources(),imports=imports,torch=str(torch.__version__),test_data_used=False,
        audit_hashes={k:sha(out/k) for k in ("geometry_cache_audit.json","feature_alignment_audit.json",
                                          "baseline_run_reference.json","training_block_fingerprints.csv")}))
    initial,checks = {},[]
    runs = [train(out,factory,dict(cfg,seed=s),blocks,cache,orders[s],initial,checks) for s in SEEDS]
    for i,name in enumerate(("training_history","classwise_training_loss","bn_statistics","geometry_channel_statistics")):
        rows = [] if i==3 else [dict(r,group="M0") for r in read_csv(SAVED/(name+".csv")) if r["group"]=="L0"]
        csv_out(out/(name+".csv"),rows+[r for run in runs for r in run[i]])
    csv_out(out/"model_complexity.csv",[dict(seed=s,group=g,channels=width,parameters=initial[s]["parameters"][i])
               for s in SEEDS for i,(g,width) in enumerate((("M0",3),("M1",21)))])
    assert len(checks)==15
    write_json(out/"training_status.json",dict(status="PASS",new_runs=3,reused=3,updates=15120,exact_F2_steps=3780))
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
