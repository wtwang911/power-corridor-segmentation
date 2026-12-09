"""复用 V7.0 种子 42，顺序执行 43、44 各三组原训练。"""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
V7 = HERE.parent / "randla_weak_v7"
sys.path.insert(0, str(V7))
import train as original

import numpy as np
import torch
from dataset import PROJECT, SPLITS, VERSIONS, read_json, sha
from diagnostics import Observer
from reproducibility_check import tensor_sha256
from sampling import epoch_orders, load_blocks 

SEEDS = (42, 43, 44)
BASE = PROJECT / "experiments/randla_v7/label_version_ablation"
OUTPUT = PROJECT / "experiments/randla_v7/label_version_multiseed"
TAG = "randla-v7.0-label-ablation"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_baseline():
    # 从成功运行记录定位基线，并用带注释标签核对轻量归档文件。
    matches = [p.parent for p in BASE.glob("*/result.json")
               if (v:=read_json(p))["status"]=="PASS" and v["paired_seeds"]==[42]]
    source, = matches
    cfg = read_json(source/"config.json")
    for key, value in original.CONFIG.items():
        assert cfg[key] == value, (key, "原实验和现入口配置不一致")
    assert original.git(PROJECT,"merge-base","--is-ancestor",TAG,"HEAD") == ""
    archive_commit = original.git(PROJECT,"rev-parse",f"{TAG}^{{}}")
    for key, hashes_dir in (("source_sha256", V7), ("reused_v6_sha256", V7.parent/"randla_weak_v6")):
        for name, signature in cfg[key].items():
            assert sha(hashes_dir/name) == signature, name
    assert sha(SPLITS/"split_manifest.json")==cfg["split_manifest_sha256"]
    for name in ("config.json","result.json","sampling_order.json","initial_state_audit.json","reproducibility_check.json"):
        path = source/name
        assert original.git(PROJECT,"rev-parse",f'{TAG}:{path.relative_to(PROJECT)}') == original.git(PROJECT,"hash-object",str(path))
    audit = read_json(source/"initial_state_audit.json")
    probe = read_json(source/"reproducibility_check.json")
    assert cfg["seed"]==42 and audit["status"]==probe["status"]=="PASS" and probe["number_of_steps"]==20
    assert len(set(audit["training_initial_states"].values()))==1
    assert probe["selected_settings"]==cfg["determinism"]
    assert cfg["sampling_order_sha256"]==sha(source/"sampling_order.json")==audit["sampling_order_sha256"]
    return source,cfg,audit,archive_commit


def baseline_copy(out, source):
    preserved={}
    for version in VERSIONS:
        folder=source/version
        files=("best.pt","last.pt","best.json","history.csv","result.json",*(f"validation_epoch_{i:03}.json" for i in range(1,6)))
        target=out/"seed_42"/version
        target.mkdir(parents=True)
        preserved[version]={}
        for name in files:
            infile=folder/name
            if not name.endswith(".pt"):
                archived=original.git(PROJECT,"rev-parse",f'{TAG}:{infile.relative_to(PROJECT)}')
                assert archived==original.git(PROJECT,"hash-object",str(infile))
            shutil.copy2(infile,target/name)
            preserved[version][name]=sha(infile)
            assert sha(target/name)==preserved[version][name]
    return preserved


def gpu_settings(cfg):
    assert torch.cuda.is_available()
    assert (str(torch.__version__),torch.version.cuda,torch.backends.cudnn.version(),torch.cuda.get_device_name(0)) == (
        cfg["torch"],cfg["cuda"],cfg["cudnn_version"],cfg["gpu"])
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==cfg["cublas_workspace_config"]
    assert os.environ.get("PYTHONHASHSEED")==cfg["pythonhashseed"]
    assert original.git(original.UPSTREAM,"rev-parse","HEAD")==cfg["upstream_commit"]
    assert not original.git(original.UPSTREAM,"status","--porcelain")
    torch.set_num_threads(cfg["torch_num_threads"])
    torch.backends.cudnn.benchmark=cfg["cudnn_benchmark"]
    torch.backends.cudnn.deterministic=cfg["cudnn_deterministic"]
    torch.backends.cudnn.allow_tf32=cfg["tf32"]
    torch.backends.cuda.matmul.allow_tf32=cfg["tf32"]
    torch.use_deterministic_algorithms(cfg["determinism"]["deterministic_algorithms"],warn_only=cfg["determinism"]["warn_only"])


def pair_schedule(blocks, cfg):
    orders=epoch_orders(len(blocks),cfg["epochs"],cfg["seed"])
    data=dict(
        sample_index_sha256=tensor_sha256((f'{b["scene"]}/{b["block"]}', torch.from_numpy(b["orig_idx"])) for b in blocks),
        shuffled_block_ids=[[[blocks[j]["scene"],blocks[j]["block"]] for j in order] for order in orders],
        shuffled_order_sha256=[tensor_sha256([("order",torch.from_numpy(order))]) for order in orders])
    return orders,data


def run(out, progress):
    source,cfg,audit,archive_commit=check_baseline()
    original.write_json(out/"config.json",dict(reference_protocol=cfg, reference_archive_commit=archive_commit,
                        seeds=list(SEEDS), seeds_to_train=list(SEEDS[1:]), variants=list(VERSIONS),
                        command=[sys.executable,"-B",*sys.argv], code_sha256={p.name:sha(p) for p in HERE.glob("*.py")},
                        sampling_plan="same 252 fixed index arrays as seed 42",
                        timing="observer and serialization overhead included in original measurement windows",
                        test_data_used=False))
    progress["stage"]="reuse_seed_42"
    reused=baseline_copy(out,source)
    original.write_json(out/"baseline_run_reference.json",dict(source_path=str(source), archive_tag=TAG,
                        archive_commit=archive_commit, seed=42, reused=True, optimizer_steps_added=0, file_sha256=reused,
                        sampling_order_sha256=cfg["sampling_order_sha256"],
                        diagnostics_missing=["per-block loss","gradient norm","training prediction counts","live eval flag",
                                             "per-epoch BatchNorm beyond best and last checkpoints"],
                        reason="same training protocol, exact input, archived initial and schedule audit, complete 5-epoch training"))
    for version in VERSIONS:
        progress["completed"].append(dict(seed=42,version=version,reused=True))
    progress["stage"]="frozen_input_audit"
    gpu_settings(cfg)
    blocks,exposure,gates,_,_=load_blocks(cfg,out)
    assert len(blocks)==252 and all(r["passed"] for r in gates)
    assert all(not r["empty_supervision_blocks"] for r in exposure.values())
    assert sha(out/"label_audit.csv")==sha(source/"label_audit.csv")
    assert sha(out/"sampling_exposure_audit.csv")==sha(source/"sampling_exposure_audit.csv")
    assert pair_schedule(blocks,cfg)[1]==read_json(source/"sampling_order.json")
    initial={42:dict(training_initial_states=audit["training_initial_states"],sample_index_sha256=pair_schedule(blocks,cfg)[1]["sample_index_sha256"],
                     sampling_order_sha256=cfg["sampling_order_sha256"],reused=True)}
    original.write_json(out/"initial_state_audit.json",dict(status="BASELINE_PASS",seeds=initial))
    sys.path.insert(0,str(original.UPSTREAM))
    from network.RandLANet import Network
    original.loss_check()
    original.eval_check()
    validation=original.prepare_validation()
    validation_files={sid:{"raw":sha(original.PROJECT/"data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5"/f"{sid}.h5"),
                           "fine":sha(PROJECT/"data/processed/fine_labeled_v1"/f"{sid}.h5")} for sid, *_ in validation}
    original.write_json(out/"validation_input_sha256.json",validation_files)
    baseline_source_hash=initial[42]["sample_index_sha256"]
    per_seed=[]
    # 在任何新训练前保存两套排列、模型初始哈希及空 Adam 参数组。
    for seed in SEEDS[1:]:
        progress["stage"]=f"initialize_{seed}"
        folder=out/f"seed_{seed}"
        folder.mkdir()
        run_cfg={**cfg,"seed":seed,"git_head":archive_commit,"test_data_used":False}
        orders,data=pair_schedule(blocks,run_cfg)
        assert data["sample_index_sha256"]==baseline_source_hash
        original.write_json(folder/"sampling_order.json",data)
        run_cfg["sampling_order_sha256"]=sha(folder/"sampling_order.json")
        run_cfg["multiseed_code_sha256"]={p.name:sha(p) for p in HERE.glob("*.py")}
        run_cfg["command"]=[sys.executable,"-B",*sys.argv]
        original.write_json(folder/"config.json",run_cfg)
        entries={v:original.initialize(run_cfg,Network,"cpu") for v in VERSIONS}
        signatures={v:entry[2] for v,entry in entries.items()}
        assert len(set(signatures.values()))==1
        optimizers={}
        for v,(_,opt,_) in entries.items():
            state=opt.state_dict()
            assert not state["state"]
            optimizers[v]=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()
        assert len(set(optimizers.values()))==1
        initial[seed]=dict(training_initial_states=signatures, optimizer_initial_sha256=optimizers,
                           sample_index_sha256=data["sample_index_sha256"],
                           sampling_order_sha256=run_cfg["sampling_order_sha256"],reused=False)
        per_seed.append((seed,folder,run_cfg,orders,entries))
    original.write_json(out/"initial_state_audit.json",dict(status="PASS",seeds=initial))
    print("种子 42 已核对并复用；43、44 的配对初始化和固定采样哈希均通过。",flush=True)
    for seed,folder,run_cfg,orders,entries in per_seed:
        for version in VERSIONS:
            progress["stage"]=f"{seed}/{version}"
            original.write_json(out/"result.json",dict(status="RUNNING",**progress,test_data_used=False))
            print(f"SEED {seed} {version} start",flush=True)
            model,_,expected=entries.pop(version)
            model=model.cuda()
            assert tensor_sha256(model.state_dict().items())==expected
            optimizer=torch.optim.Adam(model.parameters(),lr=run_cfg["lr"])
            assert hashlib.sha256(json.dumps(optimizer.state_dict(),sort_keys=True).encode()).hexdigest()==initial[seed]["optimizer_initial_sha256"][version]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            obs=Observer(folder/version,original.training_step,original.evaluate,len(blocks))
            with patch.object(original,"training_step",obs.step), patch.object(original,"evaluate",obs.evaluate):
                original.train_one(folder,version,run_cfg,model,optimizer,blocks,orders,validation,exposure[version])
            assert obs.epoch==6 and len(obs.rows)==1260
            del model,optimizer,obs
            torch.cuda.empty_cache()
            progress["completed"].append(dict(seed=seed,version=version,reused=False,optimizer_steps=1260))
            print(f"SEED {seed} {version} PASS",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("RUN_DIR:",out,flush=True)
    progress=dict(stage="setup",completed=[])
    start=time.perf_counter()
    try:
        run(out,progress)
    except BaseException as error:
        original.write_json(out/"result.json",dict(status="FAIL",**progress,error=str(error),traceback=traceback.format_exc()))
        raise
    progress["stage"]="training_complete"
    original.write_json(out/"result.json",dict(status="TRAINING_PASS",**progress,test_data_used=False,
                        new_trainings=6,reused_trainings=3,elapsed_training_run_seconds=time.perf_counter()-start))
    print("TRAINING_PASS RUN_DIR:",out,flush=True)


if __name__=="__main__":
    main()
