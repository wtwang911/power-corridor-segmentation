"""重用 V7.2 冻结索引，为每个 M0 轮次副本实施统一 N2。"""
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from configure_bn_momentum import CFG,PROJECT,original,read_json,sha
from calibrate_batchnorm import bn_hash,calibrate
from dataset import RAW,SPLITS,make_inputs
from reproducibility_check import tensor_sha256


def n2_inputs():
    plan_path=PROJECT/CFG["calibration"]/"calibration_plan_audit.json"
    archived=original.git(PROJECT,"rev-parse",f'{CFG["calibration_tag"]}:{plan_path.relative_to(PROJECT)}')
    assert archived==original.git(PROJECT,"hash-object",str(plan_path))
    plan=read_json(plan_path)
    split=SPLITS/"split_manifest.json"
    split_info=read_json(split)["splits"]
    assert sha(split)==plan["split_sha256"] and plan["scenes"]==split_info["train"]
    assert not set(plan["scenes"])&(set(split_info["val"])|set(split_info["test"]))
    inputs=[]
    for row in plan["files"]:
        sid=row["scene"]
        assert sid in split_info["train"]
        raw=RAW/f"{sid}.h5"
        assert sha(raw)==row["raw_sha256"]
        path=Path(row["index_path"])
        assert sha(path)==row["index_sha256"]
        with np.load(path,allow_pickle=False) as data, h5py.File(raw,"r") as source:
            xyz=source["coords"][:]
            for idx in data["N2"]:
                points=xyz[idx]
                centered=np.ascontiguousarray((points-points.mean(0)).astype(np.float32))
                inputs.append(make_inputs(centered,"cpu"))
    assert len(inputs)==plan["blocks_per_method"]==252
    return inputs,sha(plan_path)


def run_epoch_calibration(out, network, protocol, evaluator, checks, progress):
    inputs,index_hash=n2_inputs()
    target=out/"N2"
    target.mkdir()
    for seed in CFG["seeds"]:
        folder=target/f"seed_{seed}"
        folder.mkdir()
        for epoch in range(1,CFG["epochs"]+1):
            source=out/f"seed_{seed}"/"M0"/f"epoch_{epoch:03}.pt"
            checkpoint=torch.load(source,map_location="cpu",weights_only=True)
            source_hash=sha(source)
            assert checkpoint["epoch"]==epoch and checkpoint["optimizer_steps"]==epoch*252
            model=network(SimpleNamespace(**protocol["model"])).cuda()
            model.load_state_dict(checkpoint["model"],strict=True)
            # 训练网络已退出，此处使用从磁盘恢复的独立模型副本。
            audit,layers=calibrate(model,inputs,"cuda")
            scores,eval_audit=evaluator.run(model)
            assert eval_audit["bn_sha256_before"]==audit["bn_sha256_after"]
            state=model.state_dict()
            dst=folder/f"epoch_{epoch:03}_n2.pt"
            torch.save(dict(model=state,epoch=epoch,seed=seed,source=str(source),source_sha256=source_hash,plan_sha256=index_hash,
                            model_config=protocol["model"],calibration="N2"),dst)
            reloaded=torch.load(dst,map_location="cpu",weights_only=True)
            assert tensor_sha256(reloaded["model"].items())==tensor_sha256(state.items())
            assert sha(source)==source_hash and bn_hash(model)==audit["bn_sha256_after"]
            reuse=checks[str(seed)]["status"]=="PASS"
            original.write_json(folder/f"evaluation_epoch_{epoch:03}.json",dict(seed=seed,epoch=epoch,scores=scores,
                             eval_audit=eval_audit,calibration=audit,source=str(source),source_sha256=source_hash,
                             weight_path=str(dst),weight_sha256=sha(dst),plan_sha256=index_hash,
                             compatible_modes=["M0","M1","M2"] if reuse else ["M0"],layers=layers))
            progress["calibrations"]+=1
            print(f'N2_PASS {seed} epoch {epoch} Fg={scores["foreground_miou"]:.4%}',flush=True)
