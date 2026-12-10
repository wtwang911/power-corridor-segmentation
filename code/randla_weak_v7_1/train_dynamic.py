"""用冻结索引运行原 V7 训练器，首轮核对历史固定采样。"""
import argparse
import hashlib
import json
import random
import resource
import shutil
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

from dynamic_sampling import CFG,DATA,GROUPS,HERE,OUTPUT,PROJECT,SEEDS,check_fixed_baseline,load_plan,original,plan_path,read_json,scene_inputs,sha

import numpy as np
import torch
from diagnostics import Observer
from reproducibility_check import tensor_sha256
from run import gpu_settings,read_csv
from sampling import epoch_orders


SCOPES=("ALL_VAL","TOPOLOGY_DEV","0923","1116","2428")


def matrices(scores):
    return dict(ALL_VAL=scores["confusion_matrix"],TOPOLOGY_DEV=scores["topology_dev"]["confusion_matrix"],
                **{sid:s["confusion_matrix"] for sid,s in scores["by_scene"].items()})


def collect_historical(out,ctx,seed,audit):
    folder=ctx["baseline"]/f"seed_{seed}"/"V7-B"
    target=out/f"seed_{seed}"/"S0"
    target.mkdir(parents=True)
    tag=CFG["fixed_tag"]
    file_hashes={}
    for f in folder.iterdir():
        if not f.is_file():
            continue
        if f.suffix!=".pt":
            assert original.git(PROJECT,"hash-object",str(f))==original.git(PROJECT,"rev-parse",f"{tag}:{f.relative_to(PROJECT)}")
        shutil.copy2(f,target/f.name)
        file_hashes[f.name]=sha(f)
        assert sha(target/f.name)==file_hashes[f.name]
    first=read_json(folder/"validation_epoch_001.json")
    hist=read_csv(folder/"history.csv")
    assert len(hist)==5 and [int(r["optimizer_steps"]) for r in hist]==[252,504,756,1008,1260]
    assert float(hist[0]["foreground_miou"])==first["foreground_miou"]
    saved=None
    for filename in ("best.pt","last.pt"):
        checkpoint=torch.load(folder/filename,map_location="cpu",weights_only=True)
        assert checkpoint["label_variant"]=="V7-B" and checkpoint["config"]["seed"]==seed
        for k,v in ctx["protocol"].items():
            if k not in ("seed","git_head","command","sampling_order_sha256"):
                assert checkpoint["config"][k]==v,(seed,k)
        if checkpoint["epoch"]==1:
            saved=dict(filename=filename,model_sha256=tensor_sha256(checkpoint["model"].items()))
    train_diag=folder/"diagnostics_epoch_001.json"
    bn_digest=read_json(train_diag)["batchnorm"]["buffer_sha256"] if train_diag.exists() else None
    train_blocks=folder/"block_diagnostics.csv"
    step_losses=[float(r["loss"]) for r in read_csv(train_blocks) if int(r["epoch"])==1] if train_blocks.exists() else None
    if step_losses is not None:
        assert len(step_losses)==252
    init=audit["seeds"][str(seed)]
    return dict(source=str(folder),files_sha256=file_hashes,initial_sha256=init["training_initial_states"]["V7-B"],
                sample_index_sha256=init["sample_index_sha256"],historical_order_sha256=init["sampling_order_sha256"],
                epoch1_loss=float(hist[0]["train_loss"]),epoch1_matrices=matrices(first),epoch1_state=saved,epoch1_bn_sha256=bn_digest,
                epoch1_step_losses=step_losses)


def prepare_blocks(ctx, data, seed, group, file_hashes, input_hashes):
    by_epoch=[[] for _ in range(CFG["epochs"])]
    for sid in ctx["scenes"]:
        xyz,labels,checked=scene_inputs(ctx,sid,with_pool=False)
        assert all(input_hashes[sid][key]==digest for key,digest in checked.items())
        base=plan_path(data,seed,group,sid,True)
        plan=plan_path(data,seed,group,sid)
        first=load_plan(base,file_hashes[str(base.relative_to(data))])
        rest=load_plan(plan,file_hashes[str(plan.relative_to(data))])
        arrays=[first["orig_idx"],*rest["orig_idx"]]
        data4a=labels[CFG["supervision"]]
        for epoch,rows in enumerate(arrays):
            for block,ids in enumerate(rows):
                coords=xyz[ids]
                payload={k:v[ids] for k,v in data4a.items()}
                by_epoch[epoch].append(dict(scene=sid,block=block,orig_idx=ids.copy(),
                    xyz=np.ascontiguousarray((coords-coords.mean(0)).astype(np.float32)),
                    labels_by_version={group:payload}))
    return by_epoch


def array_hash(blocks,field):
    return tensor_sha256((f'{b["scene"]}/{b["block"]}',torch.from_numpy(b[field])) for b in blocks)


def label_hash(blocks,group):
    return tensor_sha256((f'{b["scene"]}/{b["block"]}/{field}',torch.from_numpy(v)) for b in blocks
                         for field,v in b["labels_by_version"][group].items())


def audit_first(out,seed,group,obs,scores,model,historical,proof,comparisons):
    current_mean=float(np.mean([r["loss"] for r in obs.rows]))
    current_hash=tensor_sha256(model.state_dict().items())
    diag=read_json(obs.folder/"diagnostics_epoch_001.json")
    bn_sha=diag["batchnorm"]["buffer_sha256"]
    previous_state=historical["epoch1_state"]
    old_bn=historical["epoch1_bn_sha256"]
    old_loss=historical["epoch1_loss"]
    old_steps=historical["epoch1_step_losses"]
    exact=dict(loss_exact=current_mean==old_loss,confusion_exact={scope:matrices(scores)[scope]==historical["epoch1_matrices"][scope] for scope in SCOPES},
               full_state_exact=current_hash==previous_state["model_sha256"] if previous_state else None,
               archived_bn_exact=old_bn==bn_sha if old_bn else None,
               block_loss_exact=[r["loss"] for r in obs.rows]==old_steps if old_steps is not None else None)
    level="archived_full_state" if previous_state else "archived_bn_and_per_block_loss"
    pair=comparisons.get(f"{seed}/S1")
    pair_exact=(current_hash==pair["current_state_sha256"] and proof==pair["inputs"]) if group=="S2" and pair else None
    passed=exact["loss_exact"] and all(exact["confusion_exact"].values()) and all(value is not False for value in
             (exact["full_state_exact"],exact["archived_bn_exact"],exact["block_loss_exact"],pair_exact))
    comparisons[f"{seed}/{group}"]=dict(seed=seed,group=group,status="PASS" if passed else "FAIL",
        evidence_level=level,inputs=proof,current_loss=current_mean,historical_loss=old_loss,loss_delta=current_mean-old_loss,
        historical_state=previous_state,current_state_sha256=current_hash,archived_bn_sha256=old_bn,
        current_bn_sha256=bn_sha,dynamic_pair_state_and_inputs_exact=pair_exact,
        **exact,current_matrices=matrices(scores),historical_matrices=historical["epoch1_matrices"])
    original.write_json(out/"first_epoch_reproduction.json",dict(checks=comparisons))
    assert passed, f"{seed}/{group}: 首轮和历史证据存在差异，详见 first_epoch_reproduction.json"
    print(f"FIRST_PASS {seed}/{group} {level}",flush=True)


def sequence_state(optimizer):
    return hashlib.sha256(json.dumps(optimizer.state_dict(),sort_keys=True).encode()).hexdigest()


def run(out,progress):
    plan_status=read_json(out/"sampling_plan_result.json")
    frozen=read_json(out/"config.json")
    assert plan_status["status"]=="PASS"
    data=Path(frozen["sampling_data"])
    assert data.parent==DATA and out.name==data.name
    assert all(sha(HERE/name)==digest for name,digest in frozen["planning_code_sha256"].items())
    assert sha(HERE/"config.json")==frozen["config_source_sha256"]
    assert frozen["plan_hashes_sha256"]==sha(data/"plan_hashes.json") and frozen["input_hashes_sha256"]==sha(out/"input_hashes.json")
    assert frozen["order_sha256"]==sha(out/"sampling_order.json")
    hashes=read_json(data/"plan_hashes.json")["files"]
    assert len(hashes)==147 and all(sha(data/name)==sig for name,sig in hashes.items())
    input_hashes=read_json(out/"input_hashes.json")
    ctx=check_fixed_baseline()
    cfg=ctx["protocol"]
    assert cfg==frozen["fixed_protocol"] and ctx["baseline_commit"]==frozen["baseline_archive_commit"]
    gpu_settings(cfg)
    original.write_json(out/"training_config.json",dict(command=[sys.executable,"-B",*sys.argv],
            code_sha256={p.name:sha(p) for p in HERE.glob("*.py")},parent_commit=ctx["baseline_commit"],
            torch=cfg["torch"],cuda=cfg["cuda"],determinism=cfg["determinism"],test_data_used=False))
    progress["stage"]="fixed_reference"
    audit=read_json(ctx["baseline"]/"initial_state_audit.json")
    historical={seed:collect_historical(out,ctx,seed,audit) for seed in SEEDS}
    original.write_json(out/"baseline_run_reference.json",dict(tag=CFG["fixed_tag"],commit=ctx["baseline_commit"],reuse=True,
                          fixed_protocol_revalidated=True,settings_difference="sampling only from epoch 2",seeds=historical))
    for seed in SEEDS:
        progress["completed"].append(dict(seed=seed,group="S0",reused=True))
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    original.loss_check()
    original.eval_check()
    val_hashes=read_json(ctx["baseline"]/"validation_input_sha256.json")
    assert set(val_hashes)==set(SCOPES[2:])
    for sid,digests in val_hashes.items():
        for field,p in (("raw",original.PROJECT/"data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5"/f"{sid}.h5"),
                        ("fine",PROJECT/"data/processed/fine_labeled_v1"/f"{sid}.h5")):
            assert sha(p)==digests[field]
    validation=original.prepare_validation()
    canonical=[(sid,block) for sid in ctx["scenes"] for block in range(CFG["blocks_per_scene"])]
    order_data=read_json(out/"sampling_order.json")["orders"]
    entries={}; initials={}; comparisons={}
    for seed in SEEDS:
        per_cfg={**cfg,"seed":seed,"git_head":ctx["baseline_commit"],"dynamic_sampling":True,
                 "sampling_plan_sha256":frozen["plan_hashes_sha256"],"sampling_order_sha256":frozen["order_sha256"]}
        orders=epoch_orders(len(canonical),CFG["epochs"],seed)
        assert order_data[str(seed)]==[[list(canonical[i]) for i in order] for order in orders]
        for group in GROUPS[1:]:
            model,opt,initial=original.initialize(per_cfg,Network,"cpu")
            assert not opt.state_dict()["state"] and initial==historical[seed]["initial_sha256"]
            original_opt=audit["seeds"][str(seed)].get("optimizer_initial_sha256",{}).get("V7-B")
            new_opt=sequence_state(opt)
            assert original_opt is None or original_opt==new_opt
            entries[seed,group]=(model,initial,new_opt,per_cfg,orders)
            initials[f"{seed}/{group}"]=dict(seed=seed,group=group,model_sha256=initial,optimizer_initial_sha256=new_opt,
                 historical_model_sha256=historical[seed]["initial_sha256"],historical_optimizer_sha256=original_opt)
    original.write_json(out/"initial_state_audit.json",dict(status="PASS",checks=initials))
    exposure={(int(r["seed"]),r["group"],int(r["epoch"])):r for r in read_csv(out/"sampling_exposure_by_epoch.csv")}
    resource_rows=[]
    for group in GROUPS[1:]:
        for seed in SEEDS:
            progress["stage"]=f"{seed}/{group}"
            original.write_json(out/"result.json",dict(status="RUNNING",**progress,test_data_used=False))
            started=time.perf_counter()
            model,initial,opt_hash,per_cfg,orders=entries.pop((seed,group))
            model=model.cuda()
            assert tensor_sha256(model.state_dict().items())==initial
            optimizer=torch.optim.Adam(model.parameters(),lr=cfg["lr"])
            assert sequence_state(optimizer)==opt_hash
            by_epoch=prepare_blocks(ctx,data,seed,group,hashes,input_hashes)
            first=by_epoch[0]
            index_hash=array_hash(first,"orig_idx")
            assert index_hash==historical[seed]["sample_index_sha256"]
            proof=dict(sample_index_sha256=index_hash,supervision_sha256=label_hash(first,group),
                       centered_xyz_sha256=array_hash(first,"xyz"),
                       historical_order_sha256=historical[seed]["historical_order_sha256"])
            flattened=[b for e in by_epoch for b in e]
            flattened_order=[order+e*len(canonical) for e,order in enumerate(orders)]
            for reset in (random.seed,np.random.seed,torch.manual_seed,torch.cuda.manual_seed_all):
                reset(seed)
            folder=out/f"seed_{seed}"
            obs=Observer(folder/group,original.training_step,original.evaluate,len(canonical))
            def evaluate(model,scenes):
                first_epoch=obs.epoch==1
                scores=obs.evaluate(model,scenes)
                if first_epoch:
                    audit_first(out,seed,group,obs,scores,model,historical[seed],proof,comparisons)
                return scores

            # V7.0 入口原以固定点次推算累计暴露。动态版在记录层改用计划中的逐轮真实计数。
            exposure_dict={f"{k}_point_events":0 for k in ("new_tower","new_line","extra_b_line")}
            exposure_dict.update({f"{k}_unique_points":0 for k in ("new_tower","new_line","extra_b_line")})
            template=original.write_csv
            template_json=original.write_json
            coverage={(int(r["seed"]),r["group"],int(r["epoch"])):r for r in read_csv(out/"cumulative_unique_coverage.csv") if r["scope"]=="ALL_TRAIN"}

            def correct_record(row):
                e=row["epoch"]
                row={k:v for k,v in row.items() if "extra_b_line" not in k}
                for cls in ("tower","line"):
                    row[f"cumulative_new_{cls}_point_events"]=sum(int(exposure[seed,group,i][f"tasp_{cls}_point_events"]) for i in range(1,e+1))
                    row[f"new_{cls}_unique_points"]=int(coverage[seed,group,e][f"tasp_{cls}_cumulative_unique"])
                return row

            def persist_history(path, rows):
                return template(path,[correct_record(r) for r in rows] if path.name=="history.csv" else rows)

            def persist_json(path, value):
                if path.name=="best.json":
                    value=correct_record(value)
                if path==folder/group/"result.json":
                    value={**value,"final":correct_record(value["final"]),"best":correct_record(value["best"])}
                return template_json(path,value)

            sample_cfg={**per_cfg,"center_pool":CFG["center_pool"][group],"supervision":CFG["supervision"],"sampling_group":group}
            print(f"TRAIN {seed}/{group}",flush=True)
            with patch.object(original,"training_step",obs.step),patch.object(original,"evaluate",evaluate),patch.object(original,"write_csv",persist_history),patch.object(original,"write_json",persist_json):
                original.train_one(folder,group,sample_cfg,model,optimizer,flattened,flattened_order,validation,exposure_dict)
            assert obs.epoch==6 and len(obs.rows)==1260
            resource_rows.append(dict(seed=seed,group=group,wall_seconds=time.perf_counter()-started,
                                      process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
            original.write_json(out/"runtime_diagnostics.json",dict(memory_scope="cumulative process high-water RSS",
                                experiments=resource_rows))
            del obs,model,optimizer,by_epoch,flattened,first
            torch.cuda.empty_cache()
            progress["completed"].append(dict(seed=seed,group=group,optimizer_steps=1260,reused=False))
            print(f"TRAIN_PASS {seed}/{group}",flush=True)
    assert len(comparisons)==6 and all(r["status"]=="PASS" for r in comparisons.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    out=parser.parse_args().run_dir.resolve()
    assert out.parent==OUTPUT and (out/"sampling_plan_result.json").is_file() and not (out/"result.json").exists()
    progress=dict(stage="preflight",completed=[])
    start=time.perf_counter()
    try:
        run(out,progress)
    except BaseException as error:
        original.write_json(out/"result.json",dict(status="FAIL",**progress,error=str(error),traceback=traceback.format_exc()))
        raise
    progress["stage"]="training_complete"
    original.write_json(out/"result.json",dict(status="TRAINING_PASS",**progress, new_trainings=6,reused_trainings=3,
                        elapsed_seconds=time.perf_counter()-start,test_data_used=False))
    print("TRAINING_PASS RUN_DIR:",out,flush=True)


if __name__=="__main__":
    main()
