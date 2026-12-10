"""先精确复现全部原始模型，再执行两组 BN 校准及逆序诊断。"""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import traceback

from load_checkpoints import CFG,DATA,HERE,OUTPUT,PROJECT,load_checkpoint,load_source,manifest,original,read_json,sha

import torch
from dataset import RAW
from randla_weak_v6.evaluate import FINE
from run import gpu_settings
from sampling import write_csv
from build_calibration_plan import build
from calibrate_batchnorm import allowed_buffers,bn_hash,calibrate
from evaluate_calibration import Evaluation


def do_run(out,data,progress):
    source,source_cfg,hashes = load_source()
    protocol=source_cfg["fixed_protocol"]
    gpu_settings(protocol)
    code={p.name:sha(p) for p in HERE.glob("*.py") if p.name!="compare_results.py"}
    original.write_json(out/"config.json",dict(experiment=CFG,origin=str(source),source_commit=original.git(PROJECT,"rev-parse",f'{CFG["source_tag"]}^{{}}'),
                        calibration_indices=str(data),weights_directory=str(out/"weights"),source_protocol=protocol,implementation_sha256=code,
                        config_sha256=sha(HERE/"config.json"),command=[sys.executable,"-B",*sys.argv],optimizer_steps=0,test_data_used=False,
                        n2_morton_seed_rule="42 + scene ID",validation_input_cache="V6 make_inputs CPU tensors by centered XYZ SHA256"))
    progress["stage"]="manifest"
    rows,histories,unique=manifest(source,protocol,hashes)
    write_csv(out/"checkpoint_manifest.csv",rows)
    print(f"{len(rows)} 个逻辑检查点经完整状态哈希去重，共 {len(unique)} 个模型",flush=True)

    # 先冻结校准数据，随后才读取验证精标或计算评价。
    progress["stage"]="calibration_plan"
    inputs=build(out,data,source,protocol)
    progress["stage"]="original_evaluation"
    fixed_ref=Path(source_cfg["baseline_path"])/"validation_input_sha256.json"
    expected=read_json(fixed_ref)
    assert set(expected)==set(CFG["scopes"][2:])
    for sid,values in expected.items():
        assert sha(RAW/f"{sid}.h5")==values["raw"] and sha(FINE/f"{sid}.h5")==values["fine"]
    evaluate=Evaluation(original.prepare_validation())
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    score_dir=out/"scores"
    score_dir.mkdir()
    (out/"weights").mkdir()
    baseline={}

    def restore(row):
        checkpoint=load_checkpoint(Path(row["source"]),row["file_sha256"])
        model=Network(SimpleNamespace(**protocol["model"]))
        model.load_state_dict(checkpoint["model"],strict=True)
        return model.cuda().eval()

    for index,(key,row) in enumerate(unique.items(),1):
        print(f"N0 {index}/{len(unique)} {row['logical_id']}",flush=True)
        model=restore(row)
        scores, eval_audit=evaluate.run(model)
        checks=[]
        for alias in (x for x in rows if x["state_sha256"]==key):
            hist=histories[alias["logical_id"]]
            matches=hist==scores
            result=dict(logical_id=alias["logical_id"],state_sha256=key,exact=matches,
                        history=alias["history"],eval_audit=eval_audit)
            if not matches:
                result.update(historical=hist,observed=scores)
            checks.append(result)
            baseline[alias["logical_id"]]=result
        original.write_json(out/"baseline_reproduction.json",dict(status="FAIL" if any(not x["exact"] for x in baseline.values()) else
                            "PASS" if len(baseline)==18 else "RUNNING",logical_checks=baseline))
        assert all(x["exact"] for x in checks), f"N0 与历史结果不同：{row['logical_id']}"
        original.write_json(score_dir/f"{key}_N0.json",dict(scores=scores,evaluation=eval_audit))
        del model
        progress["original_unique_evaluated"]=index
        print(f"N0_PASS {index}/{len(unique)}",flush=True)
    assert len(baseline)==18

    progress["stage"]="recalibration"
    reverse_states={x["state_sha256"] for x in rows if (x["group"],x["checkpoint"])==("S0","last")}
    for key,row in unique.items():
        methods=["N1","N2"]+(["N1_reverse"] if key in reverse_states else [])
        for method in methods:
            aliases=[x["logical_id"] for x in rows if x["state_sha256"]==key]
            print(f"{method} {row['logical_id']}",flush=True)
            model=restore(row)
            block_inputs=inputs["N1"][::-1] if method=="N1_reverse" else inputs[method]
            audit,layers=calibrate(model,block_inputs,"cuda")
            state=model.state_dict()
            allowed=sorted(allowed_buffers(model))
            weight_path=out/"weights"/f"{key}_{method}.pt"
            torch.save(dict(model=state,source_state_sha256=key,method=method,model_config=protocol["model"],
                            original_epoch=row["epoch"],bn_keys=allowed),weight_path)
            saved=torch.load(weight_path,map_location="cpu",weights_only=True)
            assert {k:v.dtype for k,v in state.items()}=={k:v.dtype for k,v in saved["model"].items()}
            model.load_state_dict(saved["model"],strict=True)
            assert bn_hash(model)==audit["bn_sha256_after"]
            scores,eval_audit=evaluate.run(model)
            package=dict(scores=scores,evaluation=eval_audit,calibration=audit,layers=layers,weight_path=str(weight_path),
                         weight_sha256=sha(weight_path),state_sha256=key,method=method,logical_ids=aliases)
            original.write_json(score_dir/f"{key}_{method}.json",package)
            del model,state,saved
            progress["calibrated_evaluations"]+=1
            print(f"CAL_PASS {method} {row['logical_id']} ALL_VAL Fg={scores['foreground_miou']:.4%}",flush=True)
    assert all(sha(source/path)==item["sha256"] for path,item in hashes.items())
    progress["optimizer_steps"]=0
    progress["source_checkpoint_files_unchanged"]=True
    progress["logical_checkpoints"]=len(rows)


def main():
    suffix=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out,data=OUTPUT/suffix,DATA/suffix
    out.mkdir(parents=True,exist_ok=False)
    data.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    progress=dict(stage="setup",original_unique_evaluated=0,calibrated_evaluations=0)
    print("RUN_DIR",out,flush=True)
    try:
        do_run(out,data,progress)
    except BaseException as error:
        original.write_json(out/"result.json",dict(status="FAIL",**progress,error=str(error),traceback=traceback.format_exc()))
        raise
    progress["stage"]="evaluation_complete"
    original.write_json(out/"result.json",dict(status="EVALUATION_PASS",**progress,elapsed_seconds=time.perf_counter()-start,test_data_used=False))
    print("EVALUATION_PASS",out,flush=True)


if __name__=="__main__":
    main()
