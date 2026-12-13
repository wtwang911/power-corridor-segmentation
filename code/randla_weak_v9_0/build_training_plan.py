"""模型初始化前固定两组20轮计划，并逐点对照V7.1的前5轮。"""
from pathlib import Path
from datetime import datetime
import sys
import traceback
import numpy as np
from runtime90 import (CFG, E, SEEDS, ROOT, DATA, PROJECT, ds, original, source_hashes, reference,
                       archived, read_json, write_json, sha, same_hash, resolve)
from exposure90 import scene_audit, sources, aggregate
from sampling import epoch_orders


def build(out,data):
    ctx=ds.check_fixed_baseline()
    ref,weights=reference()
    hist=PROJECT/CFG["v71"]
    prior=read_json(archived(hist/"config.json","randla-v7.1-dynamic-sampling"))
    old=Path(prior["sampling_data"])
    prev=read_json(same_path(old/"plan_hashes.json",prior["plan_hashes_sha256"]))["files"]
    assert all(Path(r["full_scene"]["path"]).parent==PROJECT/CFG["g2_dir"] or
               PROJECT/CFG["g2_dir"] in Path(r["full_scene"]["path"]).parents for r in ref["plans"].values())
    assert ds.CFG["center_pool"]["S1"]==CFG["dynamic_center_pool"]=="V7-A"
    assert ds.CFG["supervision"]==CFG["supervision"]=="V7-B"
    assert len(ctx["scenes"])==21 and sum(ctx["inputs"][s]["points"] for s in ctx["scenes"])==CFG["raw_training_points"]
    order={s:[x.tolist() for x in epoch_orders(252,E,s)] for s in SEEDS}
    historical=read_json(same_path(hist/"sampling_order.json",prior["order_sha256"]))["orders"]
    for seed,epochs in order.items():
        ids=[(sid,b) for sid in ctx["scenes"] for b in range(12)]
        assert [[list(ids[i]) for i in a] for a in epochs[:5]]==historical[str(seed)]
    write_json(out/"sampling_order.json",order)
    write_json(out/"baseline_run_reference.json",dict(reference=ref,F0=[x for x in weights if x["group"]=="F0"],
               S1=str(hist),R0=CFG["v81"],version=original.git(PROJECT,"rev-parse","HEAD")))
    write_json(out/"config.json",dict(experiment=CFG,protocol=ref["protocol"] | dict(epochs=E,bn_momentum=.01,
        dynamic_sampling="L1 epoch 2-20 only",selection=CFG["primary"]),historical_metadata_in_protocol=True,
        data=str(data),command=[sys.executable,"-Bu",*sys.argv],code_sha256=source_hashes(),training_scenes=ctx["scenes"],
        split_sha256=ctx["protocol"]["split_manifest_sha256"],uses_test=False,n2=False))
    files={}; inputs={}; rows=[]; uniq=[]; overlap=[]
    def save(plan,path,seed,mode):
        # 旧动态缓存仅用来核对，不依赖后续评价。
        old_path=ds.plan_path(old,seed,mode,sid)
        hist_plan=ds.load_plan(old_path,prev[str(old_path.relative_to(old))])
        assert all(np.array_equal(x if mode=="S0" else x[:4],hist_plan[k]) for k,x in plan.items())
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path,**plan)
        files[str(path.relative_to(data))]=sha(path)
    for sid in ctx["scenes"]:
        xyz,versions,h=ds.scene_inputs(ctx,sid)
        inputs[sid]=dict(**h,fixed=ctx["fixed_hashes"][sid])
        fixed=ds.fixed_scene(ctx,sid)
        save(fixed,ds.plan_path(data,42,"S0",sid),42,"S0")
        labels=versions["V7-B"]
        pool={k:np.flatnonzero(versions["V7-A"]["labels"]==j) for j,k in enumerate(("Tower","Line"),1)}
        tree=ds.cKDTree(xyz)
        for seed in SEEDS:
            dynamic=[ds.dynamic_scene(xyz,labels,tree,ds.schedule(pool,len(xyz),seed,e,sid),seed,e,sid) for e in range(2,E+1)]
            save({k:np.stack([x[k] for x in dynamic]) for k in fixed},ds.plan_path(data,seed,"S1",sid),seed,"S1")
            for group,plans in (("L0",[fixed]*E),("L1",[fixed,*dynamic])):
                s,u,o,_=scene_audit(seed,group,sid,plans,labels,sources(ctx["sources"]))
                rows.extend(s);uniq.extend(u);overlap.extend(o)
        print("PLAN",sid,flush=True)
        del tree,xyz
    aggregate(out,rows,uniq,overlap)
    assert len(files)==84
    write_json(out/"sampling_plan_audit.json",dict(status="PASS",inputs=inputs,files=files,S1_first5_exact=True,
        orders_sha256=sha(out/"sampling_order.json"),config_sha256=sha(out/"config.json"),
        reference_sha256=sha(out/"baseline_run_reference.json"),epochs=120,blocks=30240,empty_supervision=0))


def same_path(path,digest):
    same_hash(path,digest)
    return path


if __name__=="__main__":
    out,data=resolve(datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True)
    data.mkdir(parents=True)
    print("RUN",out,flush=True)
    try:
        build(out,data)
    except Exception:
        write_json(out/"sampling_plan_audit.json",dict(status="FAIL",traceback=traceback.format_exc()))
        raise
    print("PLAN_PASS",out)

