"""保持 V7.3 训练协议与 0.01 momentum，配对比较三版监督。"""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import shutil
import sys
import time
import traceback
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"randla_weak_v7_3"))
import train_momentum_ablation as previous

import torch
from configure_bn_momentum import PROJECT,original,read_json,sha
from calibrate_batchnorm import allowed_buffers,bn_hash,calibrate
from dataset import RAW
from evaluate_calibration import Evaluation
from evaluate_epoch_calibration import n2_inputs
from randla_weak_v6.evaluate import FINE
from reproducibility_check import tensor_sha256
from run import gpu_settings,pair_schedule,read_csv
from sampling import load_blocks,write_csv

CFG=read_json(HERE/"config.json")
OUTPUT=PROJECT/"experiments/randla_v7_4/stable_bn_label_ablation"
SOURCE=PROJECT/"experiments/randla_v7_3/bn_momentum_ablation"


def archived(path,tag=CFG["baseline_tag"]):
    return previous.archive_file(path,tag)


def baseline():
    run,=[p.parent for p in SOURCE.glob("*/result.json") if read_json(p)["status"]=="PASS"]
    summary=read_json(archived(run/"result.json"))
    config=read_json(archived(run/"config.json"))
    assert (summary["trainings"],summary["calibrations"],summary["optimizer_updates_per_run"])==(9,15,1260)
    assert config["experiment"]["groups"]["M2"]==CFG["momentum"]
    assert config["experiment"]["supervision"]==CFG["groups"]["P1"]
    assert config["experiment"]["seeds"]==CFG["seeds"]
    for name,digest in config["implementation_sha256"].items():
        assert sha(HERE.parent/"randla_weak_v7_3"/name)==digest
    trajectory=read_json(archived(run/"first_divergence_diagnosis.json"))
    assert all(x["status"]=="PASS" for x in trajectory.values())
    return run,config


def stored_checkpoints(out,run,protocol,network,initial):
    catalog=read_csv(archived(run/"checkpoint_manifest.csv"))
    records={}
    for seed in CFG["seeds"]:
        saved=run/f"seed_{seed}"
        _,fresh,digest=original.initialize({**protocol,"seed":seed},network,"cpu")
        assert digest==initial[str(seed)]["model_sha256"] and not fresh.state_dict()["state"]
        params=fresh.state_dict()["param_groups"]
        info=dict(seed=seed,raw_path=str(saved/"M2"),calibration_path=str(run/"N2"/f"seed_{seed}"),reused=True,
                  initial_model_sha256=digest,initial_adam_sha256=previous.optimizer_hash(fresh),
                  initial_adam_empty=True,protocol_matches=True,epochs=[])
        for e in range(1,6):
            rec={}
            for g in ("M0","M2"):
                row,=[x for x in catalog if (int(x["seed"]),x["mode"],int(x["epoch"]),x["kind"])==(seed,g,e,"epoch")]
                path=saved/g/f"epoch_{e:03}.pt"
                assert sha(path)==row["sha256"]
                obj=torch.load(path,map_location="cpu",weights_only=True)
                assert obj["epoch"]==e and obj["optimizer_steps"]==e*252 and obj["label_variant"]=="V7-B"
                moment=.99 if g=="M0" else CFG["momentum"]
                assert obj["config"]=={**protocol,"seed":seed,"bn_momentum":moment} and obj["momentum"]==moment
                assert obj["optimizer"]["param_groups"]==params
                assert {int(v["step"].item()) for v in obj["optimizer"]["state"].values()}=={252*e}
                rec[g]=obj
            packet=read_json(archived(run/"N2"/f"seed_{seed}"/f"evaluation_epoch_{e:03}.json"))
            weights=Path(packet["weight_path"])
            assert sha(weights)==packet["weight_sha256"] and sha(Path(packet["source"]))==packet["source_sha256"]
            obj=torch.load(weights,map_location="cpu",weights_only=True)
            expected={k for k in rec["M2"]["model"] if k.endswith((".running_mean",".running_var",".num_batches_tracked"))}
            assert len(expected)==108
            if not rec["M0"]["model"].keys()==rec["M2"]["model"].keys()==obj["model"].keys():
                raise ValueError(f"{seed}/{e} 的历史模型状态结构不同")
            fingerprints=[tensor_sha256((k,v) for k,v in state["model"].items() if k not in expected)
                          for state in (rec["M0"],rec["M2"],obj)]
            assert len(set(fingerprints))==1
            info["epochs"].append(dict(epoch=e,non_bn_sha256=fingerprints[0],n2_weight_sha256=packet["weight_sha256"],
                                        n2_source_exact=True,n2_plan_sha256=packet["plan_sha256"]))
            original_path=saved/"M2"/f"validation_epoch_{e:03}.json"
            assert archived(original_path).is_file()
        for name in ("best","last"):
            row,=[x for x in catalog if (int(x["seed"]),x["mode"],x["kind"])==(seed,"M2",name)]
            assert sha(saved/"M2"/f"{name}.pt")==row["sha256"]
        for name in ("training_steps.csv","epoch_state_audit.csv","history.csv","bn_statistics.csv","result.json","best.json"):
            archived(saved/"M2"/name)
        records[str(seed)]=info
    original.write_json(out/"baseline_run_reference.json",dict(status="PASS",source=str(run),tag=CFG["baseline_tag"],
                       archive_commit=original.git(PROJECT,"rev-parse",f'{CFG["baseline_tag"]}^{{}}'),
                       fixed_control_reused=True,extra_control_trainings=0,seeds=records))
    return records


def verify_trajectories(out,run,seed):
    ref=read_csv(run/f"seed_{seed}"/"M2"/"training_steps.csv")
    stages={}
    for g in ("P0","P2"):
        candidate=read_csv(out/f"seed_{seed}"/g/"training_steps.csv")
        assert len(candidate)==len(ref)==1260
        common=("step","scene","block","input_sha256")
        assert all(a[key]==b[key] for a,b in zip(candidate,ref) for key in common), (seed,g)
        stages[g]=dict(steps=1260,geometry_and_order_exact=True,
                       differing_supervision_steps=sum(a["supervision_sha256"]!=b["supervision_sha256"] for a,b in zip(candidate,ref)),
                       first_parameter_difference=next((i for i,(a,b) in enumerate(zip(candidate,ref),1)
                                                        if a["parameter_sha256"]!=b["parameter_sha256"]),None))
        assert stages[g]["differing_supervision_steps"]>0
    return stages


def calibrate_candidates(out,protocol,network,evaluate,progress):
    inputs,plan=n2_inputs()
    for seed in CFG["seeds"]:
        for group in ("P0","P2"):
            folder=out/f"seed_{seed}"/group
            target=folder/"N2"
            target.mkdir()
            for e in range(1,6):
                path=folder/f"epoch_{e:03}.pt"
                digest=sha(path)
                raw=torch.load(path,map_location="cpu",weights_only=True)
                assert raw["epoch"]==e and raw["optimizer_steps"]==e*252
                model=network(SimpleNamespace(**protocol["model"])).cuda()
                model.load_state_dict(raw["model"],strict=True)
                guard,layers=calibrate(model,inputs,"cuda")
                scores,validation=evaluate.run(model)
                assert validation["bn_sha256_after"]==guard["bn_sha256_after"]==bn_hash(model)
                dest=target/f"epoch_{e:03}_n2.pt"
                torch.save(dict(model=model.state_dict(),plan_sha256=plan,source=str(path),source_sha256=digest,
                                seed=seed,group=group,epoch=e),dest)
                saved=torch.load(dest,map_location="cpu",weights_only=True)
                protected=allowed_buffers(model)
                assert saved["model"].keys()==raw["model"].keys()
                assert tensor_sha256((k,v) for k,v in saved["model"].items() if k not in protected)==tensor_sha256(
                    (k,v) for k,v in raw["model"].items() if k not in protected)
                assert sha(path)==digest
                original.write_json(target/f"evaluation_epoch_{e:03}.json",dict(seed=seed,group=group,epoch=e,scores=scores,
                    calibration=guard,eval_audit=validation,layers=layers,plan_sha256=plan,
                    source=str(path),source_sha256=digest,weight_path=str(dest),weight_sha256=sha(dest)))
                progress["calibrations"]+=1
                print(f"N2_PASS {seed}/{group} epoch {e} {scores['foreground_miou']:.4%}",flush=True)


def run(out,progress):
    source,c=baseline()
    protocol=c["protocol"]
    gpu_settings(protocol)
    original.write_json(out/"config.json",dict(experiment=CFG,protocol=protocol,p1_reference=str(source),
                        implementation_sha256=sha(Path(__file__)),config_sha256=sha(HERE/"config.json"),
                        n2_plan_sha256=c["n2_plan_sha256"],source_tag=CFG["baseline_tag"],
                        command=[sys.executable,"-B",*sys.argv],test_data_used=False))
    initials=read_json(archived(source/"initial_state_audit.json"))
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    reused=stored_checkpoints(out,source,protocol,Network,initials)
    progress["reused_trainings"]=len(reused)
    blocks,exposure,gates,_,_=load_blocks(protocol,out)
    assert len(blocks)==252 and all(r["passed"] for r in gates)
    for name in ("label_audit.csv","sampling_exposure_audit.csv"):
        assert sha(out/name)==sha(archived(source/name))
    shutil.copyfile(out/"label_audit.csv",out/"label_integrity_audit.csv")
    history=Path(read_json(PROJECT/previous.CFG["history"]/"config.json")["baseline_path"])
    vals=read_json(archived(history/"validation_input_sha256.json",CFG["history_tag"]))
    assert set(vals)==set(CFG["scopes"][2:])
    for sid,hashes in vals.items():
        assert sha(RAW/f"{sid}.h5")==hashes["raw"] and sha(FINE/f"{sid}.h5")==hashes["fine"]
    evaluate=Evaluation(original.prepare_validation())
    states={}
    traces={}
    for seed in CFG["seeds"]:
        c={**protocol,"seed":seed,"bn_momentum":CFG["momentum"]}
        orders,plan=pair_schedule(blocks,c)
        old=initials[str(seed)]
        assert old["order_sha256"]==plan["shuffled_order_sha256"] and old["sample_sha256"]==plan["sample_index_sha256"]
        _,optimizer,init=original.initialize(c,Network,"cpu")
        assert init==old["model_sha256"]
        assert previous.optimizer_hash(optimizer)==reused[str(seed)]["initial_adam_sha256"]
        states[str(seed)]=dict(model_sha256=init,adam_initial_sha256=previous.optimizer_hash(optimizer),order_sha256=old["order_sha256"],
                               sample_sha256=old["sample_sha256"],groups=["P0","P1","P2"])
        original.write_json(out/"initial_state_audit.json",states)
        for group in ("P0","P2"):
            progress["stage"]=f"{seed}/{group}"
            version=CFG["groups"][group]
            cache=previous.FixedInputs(blocks,version)
            # 只映射本次标签分组，仍由同一个 V7.3 入口负责训练。
            with patch.dict(previous.CFG,{"groups":{group:CFG["momentum"]},"supervision":version}):
                previous.train_group(out,Network,c,seed,group,blocks,orders,evaluate,exposure[version],cache,init)
            del cache
            torch.cuda.empty_cache()
            progress["new_trainings"]+=1
        traces[str(seed)]=verify_trajectories(out,source,seed)
        original.write_json(out/"input_trajectory_audit.json",traces)
        print(f"LABEL_PAIR_PASS {seed}",flush=True)
    progress["stage"]="n2"
    calibrate_candidates(out,protocol,Network,evaluate,progress)


def main():
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    progress=dict(stage="setup",new_trainings=0,reused_trainings=0,calibrations=0)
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
