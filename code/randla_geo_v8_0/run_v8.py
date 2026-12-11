"""复用 V7.3 固定训练与检查点审计，新增特征通道及双协议评价。"""
import argparse
import sys
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from runtime import (CFG, ROOT, EXP, PROJECT, SCENES, archived, csv_out, original, read_coords, read_csv, read_json,
                     same_hash, sha, write_json)
from common import tensor_sha256, state_hashes
from evaluate_v8 import FrozenEvaluation
from extract_full_context_geometry import calculate, normalize
from feature_cache import Geometry, with_geometry
from model_adapter import initialize_groups, network_factory
from run import gpu_settings, pair_schedule
from sampling import load_blocks
import train_momentum_ablation as v73
from randla_weak_v6.losses import weighted_cross_entropy
from reproducibility_check import inputs_sha256

GROUPS=("F1","F2")
V=CFG["supervision"]


def feature_inputs(base,blocks,geometry,group):
    # 将已验收的 XYZ 关系张量原样交给上游，仅拼接对应点的输入列。
    obj=v73.FixedInputs.__new__(v73.FixedInputs)
    obj.items={}
    obj.signature={}
    obj.supervision=base.supervision
    for b in blocks:
        xyz=b["xyz"]
        key=id(xyz)
        inp=base.inputs(xyz,"cuda")
        geom=geometry.get(b["scene"],b["orig_idx"])
        net=with_geometry(inp,geom,group)
        assert all(net[k] is inp[k] for k in ("xyz","neigh_idx","sub_idx","interp_idx"))
        assert torch.equal(net["features"][:,:3],inp["features"])
        obj.items[key]=(xyz,net)
        obj.signature[key]=(inputs_sha256(net,b["orig_idx"]),base.signature[key][1])
    return obj


def audited_inputs(out,ref,geo,blocks,base,old_dir,g0,g2):
    old=read_csv(archived(old_dir/"training_steps.csv","randla-v7.3-bn-momentum"))[:252]
    lookup={(r["scene"],int(r["block"])):r for r in old}
    assert len(lookup)==252
    order=[]
    for b in blocks:
        keys=base.signature[id(b["xyz"])]
        want=lookup[(b["scene"],b["block"])]
        assert keys==(want["input_sha256"],want["supervision_sha256"])
        y,w=base.targets(b["labels_by_version"][V],"E2","cuda")
        assert np.array_equal(y.cpu().numpy().reshape(-1),b["labels_by_version"][V]["labels"])
        assert torch.equal(w!=0,y!=255)
        order.append(dict(scene=b["scene"],block=b["block"],points=len(b["orig_idx"]),
                          xyz_graph_sha256=keys[0],e2_supervision_sha256=keys[1]))
    csv_out(out/"training_block_fingerprints.csv",order)
    demo=blocks[0]
    sid=demo["scene"]
    cache=geo.records[sid]
    raw=read_coords(sid,[b["scene"] for b in blocks],cache["raw_sha256"])
    ids=np.sort(demo["orig_idx"][:32])
    actual,_=calculate(raw,ids)
    assert np.array_equal(normalize(actual,geo.normalization),geo.get(sid,ids))
    write_json(out/"feature_alignment_audit.json",dict(status="PASS",train_blocks=252,train_scene_unique_points=867140,
               training_xyz_and_e2_exact_against_v73=True, all_validation_points=6511249,
               validation_unique_scoring=[*g0.audit,*g2.audit], geometry_channels_only_from="H5 /coords",
               selection="frozen S0 orig_idx union for train; every orig_idx for val",
               recomputed=dict(scene=sid,points=len(ids),exact=True), finite=True,
               normalization_training_only=True, test_data_used=False))


def frozen_f0_probe(out,ref,g0,g2,network,cfg):
    from types import SimpleNamespace
    from common import configure
    item=ref["model_source"]["42"]
    path=Path(item["path"])
    same_hash(path,item["sha256"])
    model=network(SimpleNamespace(**cfg["model"])).cuda().eval()
    configure(model,CFG["bn_momentum"])
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
    state=state_hashes(model)
    preds=read_json(archived(Path(ref["diagnosis"])/"point_prediction_manifest.json",CFG["diagnosis_tag"]))
    check=[]
    with torch.inference_mode():
        for protocol in (g0,g2):
            for sid,(_,_,rows,masks,_) in protocol.scenes.items():
                record,=[r for r in preds if (r["scope"],r["method"],r["scene"],r["seed"])==
                         ("full_scene",protocol.method,sid,42)]
                same_hash(Path(record["path"]),record["sha256"])
                with np.load(record["path"],allow_pickle=False) as f:
                    assert np.array_equal(f["orig_idx"],np.arange(len(f["predicted"])))
                    y=f["predicted"]
                n=0
                for i in (0,len(rows)//2,len(rows)-1):
                    inp,_=protocol.block(sid,i)
                    p=model(dict(inp))["logits"].argmax(1).cpu().numpy()[0]
                    kept=rows[i][masks[i]]
                    assert np.array_equal(p[masks[i]],y[kept]),(protocol.method,sid,i)
                    n+=len(kept)
                check.append(dict(method=protocol.method,scene=sid,three_blocks=True,compared_points=n,exact=True))
    assert state_hashes(model)==state
    write_json(out/"f0_frozen_plan_probe.json",dict(status="PASS",seed=42,records=check,model_sha256=item["sha256"]))


def smoke(models,rows,inputs,first):
    control=models["F0"]
    control.eval()
    xyz=first["xyz"]
    with torch.inference_mode():
        ref=control(inputs["F0"].inputs(xyz,"cuda"))["logits"].clone()
    for group in GROUPS:
        model=models[group]
        model.eval()
        obj=inputs[group]
        x=obj.inputs(xyz,"cuda")
        with torch.inference_mode():
            logits=model(dict(x))["logits"]
            assert torch.isfinite(logits).all() and torch.allclose(logits,ref,atol=1e-5,rtol=1e-5)
            diff=(logits-ref).abs().max().item()
            equal=(logits.argmax(1)==ref.argmax(1)).float().mean().item()
        model.train()
        torch.cuda.reset_peak_memory_stats()
        target,weights=obj.targets(first["labels_by_version"][V],"E2","cuda")
        loss=weighted_cross_entropy(model(dict(x))["logits"],target,weights)
        loss.backward()
        grads=dict(model.named_parameters())[rows[group]["expanded_tensor"]].grad
        assert grads is not None and torch.isfinite(grads).all() and torch.isfinite(loss)
        each=grads[:,3:].flatten(2).abs().sum(dim=(0,2))
        assert (each>0).all()
        rows[group].update(logits_max_abs_delta=diff,logits_argmax_agreement=equal,smoke_loss=loss.item(),
                           extra_channel_gradient_l1=each.tolist(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           smoke_input_shape=list(x["features"].shape),optimizer_updates=0)
    return rows


def run_training(out,progress):
    cfg_log=read_json(out/"config.json")
    ref=read_json(out/"baseline_run_reference.json")
    proto=ref["protocol"]
    progress["phase"]="preflight"
    same_hash(ROOT/"extract_full_context_geometry.py",cfg_log["extraction_source_sha256"])
    assert cfg_log["frozen"]==CFG
    gpu_settings(proto)
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    version_cfg={**proto,"bn_momentum":CFG["bn_momentum"]}
    write_json(out/"training_configuration.json",dict(protocol=version_cfg,feature_groups=CFG["channels"],
               extraction_config_sha256=sha(out/"config.json"),normalization_sha256=sha(out/"normalization_parameters.json"),
               baseline_tag=CFG["baseline_tag"],test_data_used=False,main_validation="G0 every epoch; G2 epoch 5",
               code_sha256={p.name:sha(p) for p in sorted(ROOT.iterdir()) if p.suffix in (".py",".json",".md")},
               command=[sys.executable,"-B",*sys.argv],started_from=original.git(PROJECT,"rev-parse","HEAD")))
    geo=Geometry(out,cfg_log["training_scenes"]+SCENES)
    blocks,exposure,gates,_,_=load_blocks(proto,out)
    assert all(g["passed"] for g in gates)
    same_hash(out/"label_audit.csv",sha(Path(ref["labels"])))
    init=read_json(Path(ref["initial"]))
    raw_parent=Path(ref["model_source"]["42"]["path"]).parent
    base=v73.FixedInputs(blocks,V)
    inputs={"F0":base,**{g:feature_inputs(base,blocks,geo,g) for g in GROUPS}}
    g0=FrozenEvaluation(ref,geo,"G0",cache_cpu=True)
    g2=FrozenEvaluation(ref,geo,"G2")
    audited_inputs(out,ref,geo,blocks,base,raw_parent,g0,g2)
    frozen_f0_probe(out,ref,g0,g2,Network,proto)
    complexities,initials,schedules=[],{},{}
    for seed in CFG["seeds"]:
        c={**version_cfg,"seed":seed}
        orders,plan=pair_schedule(blocks,c)
        hist=init[str(seed)]
        assert hist["order_sha256"]==plan["shuffled_order_sha256"] and hist["sample_sha256"]==plan["sample_index_sha256"]
        models,rows=initialize_groups(Network,c,hist)
        block=blocks[orders[0][0]]
        smoke(models,rows,inputs,block)
        parameters=sum(p.numel() for p in models["F0"].parameters())
        complexities.append(dict(seed=seed,group="F0",input_channels=3,parameters=parameters,added_parameters=0))
        for g,r in rows.items():
            assert r["parameters"]-parameters==(CFG["channels"][g]-3)*8
            complexities.append(dict(seed=seed,group=g,input_channels=r["input_channels"],parameters=r["parameters"],
                                    added_parameters=r["parameters"]-parameters))
        initials[seed]=dict(groups=rows,order_sha256=plan["shuffled_order_sha256"],
                            fixed_point_order_sha256=plan["sample_index_sha256"])
        schedules[seed]=orders
        del models
    write_json(out/"initialization_audit.json",initials)
    csv_out(out/"model_complexity.csv",complexities)
    print("V8_PREFLIGHT_PASS",flush=True)
    weight_rows=[]
    for seed in CFG["seeds"]:
        c={**version_cfg,"seed":seed}
        for group in GROUPS:
            progress["phase"]=f"{seed}/{group}"
            width=CFG["channels"][group]
            cc={**c,"input_channels":width,"feature_group":group}
            factory=network_factory(Network,width)
            g0.group=group
            with patch.dict(v73.CFG,{"groups":{group:CFG["bn_momentum"]},"supervision":V}):
                v73.train_group(out,factory,cc,seed,group,blocks,schedules[seed],g0,exposure[V],
                                inputs[group],initials[seed]["groups"][group]["initial_state_sha256"])
            folder=out/f"seed_{seed}"/group
            w=read_csv(folder/"epoch_state_audit.csv")
            assert len(w)==5
            for epoch,row in enumerate(w,1):
                path=Path(row["checkpoint"])
                same_hash(path,row["checkpoint_sha256"])
                health=torch.load(path,map_location="cpu",weights_only=True)
                assert health["epoch"]==epoch and health["optimizer_steps"]==epoch*252 and health["config"]["input_channels"]==width
                assert health["optimizer"]["state"]
                weight_rows.append(dict(seed=seed,group=group,epoch=epoch,steps=epoch*252,path=str(path),
                                        sha256=row["checkpoint_sha256"],bn_sha256=row["bn_sha256"]))
            csv_out(out/"checkpoint_manifest.csv",weight_rows)
            progress["new_trainings"]+=1
            write_json(out/"result.json",dict(status="RUNNING",**progress))
    g0.cache.clear()
    del base, inputs, g0, blocks
    torch.cuda.empty_cache()
    progress["phase"]="G2"
    from types import SimpleNamespace
    from common import configure
    e5={}
    for row in weight_rows:
        if row["epoch"]!=5:
            continue
        seed,group=row["seed"],row["group"]
        model=network_factory(Network,CFG["channels"][group])(SimpleNamespace(**proto["model"])).cuda()
        configure(model,CFG["bn_momentum"])
        model.load_state_dict(torch.load(row["path"],map_location="cpu",weights_only=True)["model"])
        e5[seed,group]=model
    results,guard=g2.run_many(e5)
    write_json(out/"g2_evaluation_audit.json",dict(status=guard["status"],forward_blocks=guard["forward_blocks"],
               seconds=guard["seconds"],peak_allocated_mib=guard["peak_allocated_mib"],
               models=[dict(seed=s,group=g,state=guard["after"][s,g],forward_seconds=guard["forward_seconds"][s,g])
                       for s,g in sorted(e5)]))
    for (seed,group),scores in results.items():
        write_json(out/f"seed_{seed}"/group/"validation_g2_epoch_005.json",scores)
    write_json(out/"result.json",dict(status="EVALUATIONS_PASS",**progress))
    print("V8_EVALUATIONS_PASS",out,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run_id")
    a=p.parse_args()
    assert Path(a.run_id).name==a.run_id
    out=EXP/a.run_id
    assert read_json(out/"result.json")["status"]=="FEATURES_PASS"
    progress=dict(new_trainings=0,reused_trainings=3,phase="start")
    try:
        run_training(out,progress)
        from compare_results_v8 import summarize
        summarize(out)
    except Exception:
        write_json(out/"result.json",dict(status="FAIL",**progress,traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
