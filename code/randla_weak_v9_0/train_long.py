"""固定预算下执行 S0 / S1。评价在独立进程中读取逐轮快照，训练不消费任何验证结果。"""
import random
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from runtime90 import (CFG, SEEDS, GROUPS, E, HERE, PROJECT, ds, network_for, original, read_csv,
                       read_json, write_json, csv_out, same_hash, sha, source_hashes, resolve, archived, tensor_sha256)
import numpy as np
import torch
from common import configure, state_hashes
from train_momentum_ablation import FixedInputs, bn_rows, bn_modules, optimizer_hash
from reproducibility_check import inputs_sha256, supervision_sha256
from run import pair_schedule


def prepare(ctx,data,audit,seed=None):
    # 每次只保留一个种子的动态块。完整坐标以 float64 中心化后转换为 float32。
    by_epoch=[[] for _ in range(E-1 if seed else 1)]
    for sid in ctx["scenes"]:
        xyz,versions,checks=ds.scene_inputs(ctx,sid,with_pool=False)
        assert all(audit["inputs"][sid][k]==v for k,v in checks.items())
        path=ds.plan_path(data,seed,"S1" if seed else "S0",sid)
        rows=ds.load_plan(path,audit["files"][str(path.relative_to(data))])["orig_idx"]
        if not seed:
            rows=rows[None]
        assert len(rows)==len(by_epoch)
        for blocks,indices in zip(by_epoch,rows):
            for slot,idx in enumerate(indices):
                coords=xyz[idx]
                payload={k:v[idx] for k,v in versions["V7-B"].items()}
                blocks.append(dict(scene=sid,block=slot,orig_idx=idx.copy(),
                    xyz=np.ascontiguousarray((coords-coords.mean(0)).astype(np.float32)),
                    labels_by_version={"V7-B":payload}))
    assert all(len(x)==252 for x in by_epoch)
    return by_epoch


def cpu_block(block):
    return original.make_inputs(block["xyz"],"cpu")


def step(model,opt,inputs,y,w):
    # 与 V7 相同的前向、E2、反向与 Adam。合并有限性检查，避免逐个张量同步。
    opt.zero_grad(set_to_none=True)
    logits=model(inputs)["logits"]
    assert logits.shape==(1,3,4096)
    loss=original.weighted_cross_entropy(logits,y,w)
    loss.backward()
    grads=[p.grad.detach() for p in model.parameters() if p.grad is not None]
    norm=torch.nn.utils.get_total_norm(grads,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        assert torch.isfinite(torch.nn.utils.parameters_to_vector(model.parameters())).all()
        # 下列逐类统计只读，不参与损失归约和反向传播。
        ce=torch.nn.functional.cross_entropy(logits,y,ignore_index=255,reduction="none")
        pred=logits.argmax(1)
        masks=(y==torch.arange(3,device="cuda")[:,None])
        stats=torch.stack([masks.sum(1), (ce.double()*masks).sum(1), ((pred==y)&masks).sum(1)])
    return loss.item(),norm.item(),stats


def train(out,ref,net,seed,group,fixed,cache,rest,order,initial,weights,hist_dir):
    folder=out/f"seed_{seed}"/group
    folder.mkdir(parents=True)
    cfg=dict(ref["protocol"],seed=seed,epochs=E,bn_momentum=.01,dynamic_sampling=group=="L1",
             selection=CFG["primary"],git_head=original.git(PROJECT,"rev-parse","HEAD"),
             command=[sys.executable,"-Bu",*sys.argv],sampling_order_sha256=sha(out/"sampling_order.json"))
    model,opt,digest=original.initialize(cfg,net)
    configure(model,.01)
    assert digest==initial["model_sha256"] and optimizer_hash(opt)==initial["adam_initial_sha256"]
    before={n:(m.running_mean.detach().cpu().clone(),m.running_var.detach().cpu().clone()) for n,m in bn_modules(model).items()}
    historical=read_csv(archived(hist_dir/"training_steps.csv","randla-v7.3-bn-momentum"))
    history=read_csv(archived(hist_dir/"history.csv","randla-v7.3-bn-momentum"))
    checks=[]; logs=[]; classes=[]; bn=[]; trace=[]
    write_json(folder/"initial.json",dict(model=digest,adam=optimizer_hash(opt),seed=seed,group=group,
                                      order=cfg["sampling_order_sha256"],training_from_scratch=True))
    for reset in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
        reset(seed)
    print("START",seed,group,flush=True)
    for epoch,indices in enumerate(order,1):
        t0=time.perf_counter()
        dynamic=group=="L1" and epoch>1
        check=epoch<=(1 if group=="L1" else 5)
        blocks=rest[epoch-2] if dynamic else fixed
        model.train()
        torch.cuda.reset_peak_memory_stats()
        total=torch.zeros(3,3,device="cuda",dtype=torch.float64)
        with ThreadPoolExecutor(4) as pool:
            # KNN 在 CPU 预取，严格按计划顺序消费，不使用随机数。
            jobs=pool.map(cpu_block,(blocks[i] for i in indices)) if dynamic else None
            for j in indices:
                b=blocks[j]
                data=b["labels_by_version"]["V7-B"]
                if dynamic:
                    from epoch_evaluation import inputs_cuda
                    inputs=inputs_cuda(next(jobs))
                    y,w=original.make_supervision(data,"E2","cuda")
                else:
                    inputs=cache.inputs(b["xyz"],"cuda")
                    y,w=cache.targets(data,"E2","cuda")
                if check:
                    rec=historical[len(trace)]
                    assert (rec["scene"],int(rec["block"]))==(b["scene"],b["block"])
                    assert cache.signature[id(b["xyz"])]==(rec["input_sha256"],rec["supervision_sha256"])
                loss,norm,stats=step(model,opt,inputs,y,w)
                total+=stats
                trace.append(dict(step=len(trace)+1,scene=b["scene"],block=b["block"],epoch=epoch,loss=loss,gradient_l2=norm))
                if check and loss!=float(rec["training_loss"]):
                    write_json(folder/"first_difference.json",dict(current=trace[-1],historical=rec))
                    raise RuntimeError(f"{seed}/{group} 第 {len(trace)} 步 Loss 与历史不同")
        torch.cuda.synchronize()
        secs=time.perf_counter()-t0
        mem=torch.cuda.max_memory_allocated()/2**20
        assert len(trace)==252*epoch
        bn_stats,_=bn_rows(model,before,seed,"M2",epoch)
        bn.extend([dict(r,group=group) for r in bn_stats])
        header=dict(seed=seed,group=group,epoch=epoch)
        for label,(n,ce,hits) in zip(("Background","Tower","Line"),total.cpu().numpy().T):
            classes.append(dict(**header,label=label,events=int(n),correct=int(hits),pseudo_accuracy=hits/n,mean_ce=ce/n))
        hashes=state_hashes(model)
        mean=float(np.mean([r["loss"] for r in trace[-252:]]))
        if check:
            old=weights[epoch]
            same_hash(Path(old["path"]),old["sha256"])
            state=torch.load(old["path"],map_location="cpu",weights_only=True)
            eq=dict(loss_exact=mean==float(history[epoch-1]["train_loss"]),
                    full_model_exact=hashes["state_sha256"]==tensor_sha256(state["model"].items()),
                    input_target_step_loss_exact=True,adam_exact=optimizer_hash(opt)==historical[len(trace)-1]["optimizer_sha256"])
            if group=="L1":
                paired=read_csv(out/f"seed_{seed}"/"L0"/"history.csv")[0]
                eq["pair_exact"]=hashes["state_sha256"]==paired["state_sha256"] and mean==float(paired["train_loss"])
            checks.append(dict(**header,**eq,reference=old["path"],reference_sha256=old["sha256"]))
            write_json(folder/"reproduction.json",checks)
            assert all(eq.values()),checks[-1]
        path=folder/f"epoch_{epoch:03}.pt"
        torch.save(dict(**header,model=model.state_dict(),optimizer=opt.state_dict(),optimizer_steps=len(trace),
                        label_variant="V7-B",config=cfg,momentum=.01),path)
        logs.append(dict(**header,optimizer_steps=len(trace),train_loss=mean,
            gradient_l2_mean=float(np.mean([r["gradient_l2"] for r in trace[-252:]])),
            gradient_l2_max=max(r["gradient_l2"] for r in trace[-252:]),train_seconds=secs,peak_mib=mem,
            checkpoint=str(path),sha256=sha(path),adam_sha256=optimizer_hash(opt),**hashes))
        for name,rows in (("history",logs),("classwise",classes),("bn",bn),("steps",trace)):
            csv_out(folder/(name+".csv"),rows)
        print("TRAIN",seed,group,epoch,mean,round(secs,2),"historical_exact" if check else "",flush=True)
    assert len(trace)==5040


def main(out,data):
    plan=read_json(out/"sampling_plan_audit.json")
    assert plan["status"]=="PASS" and len(plan["files"])==84
    for f,k in (("sampling_order","orders"),("config","config"),("baseline_run_reference","reference")):
        same_hash(out/(f+".json"),plan[k+"_sha256"])
    cfg=read_json(out/"config.json")
    assert cfg["experiment"]==CFG
    for name,h in cfg["code_sha256"].items():
        same_hash(HERE/name,h)
    for name,h in plan["files"].items():
        same_hash(data/name,h)
    base=read_json(out/"baseline_run_reference.json")
    ref=base["reference"]
    net=network_for(ref)
    ctx=ds.check_fixed_baseline()
    assert ctx["scenes"]==cfg["training_scenes"]
    fixed,=prepare(ctx,data,plan)
    cache=FixedInputs(fixed,"V7-B")
    old=read_json(Path(ref["initial"]))
    orders=read_json(out/"sampling_order.json")
    write_json(out/"training_config.json",dict(code_sha256=source_hashes(),command=[sys.executable,"-Bu",*sys.argv],
        plan_sha256=sha(out/"sampling_plan_audit.json"),historical_rng_reset_after_init=True,torch=str(torch.__version__),
        reused_sources={str(p.relative_to(PROJECT)):sha(p) for p in sorted(set(Path(m.__file__).resolve()
          for m in list(sys.modules.values()) if getattr(m,"__file__",None) and str(m.__file__).startswith(str(PROJECT/"code")) and str(m.__file__).endswith(".py")))}))
    for seed in SEEDS:
        indices,recipe=pair_schedule(fixed,dict(seed=seed,epochs=E))
        init=old[str(seed)]
        assert recipe["sample_index_sha256"]==init["sample_sha256"] and recipe["shuffled_order_sha256"][:5]==init["order_sha256"]
        assert [x.tolist() for x in indices]==orders[str(seed)]
        weights={int(x["epoch"]):x for x in base["F0"] if int(x["seed"])==seed}
        hist=Path(weights[1]["path"]).parent
        for g in GROUPS:
            rest=prepare(ctx,data,plan,seed) if g=="L1" else []
            train(out,ref,net,seed,g,fixed,cache,rest,indices,init,weights,hist)
            del rest
    for name,src in (("training_history","history"),("bn_statistics","bn"),("classwise_training_loss","classwise")):
        csv_out(out/f"{name}.csv",[r for s in SEEDS for g in GROUPS for r in read_csv(out/f"seed_{s}"/g/(src+".csv"))])
    write_json(out/"training_status.json",dict(status="PASS",training_runs=6,optimizer_steps_per_run=5040,checkpoints=120))


if __name__=="__main__":
    dest,large=resolve(sys.argv[1])
    assert not list(dest.glob("seed_*"))
    try:
        main(dest,large)
    except Exception:
        write_json(dest/"training_status.json",dict(status="FAIL",traceback=traceback.format_exc()))
        raise

