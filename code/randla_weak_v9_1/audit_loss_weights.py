"""按冻结的 252 个块重数有效监督点次，不从验证数据选择权重。"""
from pathlib import Path
import numpy as np
from runtime91 import (CFG, SAVED, DATA, SEEDS, E, CLASSES, base, old, read_csv, read_json,
                       write_json, same_hash, sha, tensor_sha256, frozen)
import torch


def audit(out,ref,plan,cfg):
    ctx=base.ds.check_fixed_baseline()
    assert ctx["scenes"]==cfg["training_scenes"] and len(ctx["scenes"])==21
    assert ctx["protocol"]["split_manifest_sha256"]==cfg["split_sha256"]
    blocks,=old.prepare(ctx,DATA,plan)
    labels=np.stack([b["labels_by_version"]["V7-B"]["labels"] for b in blocks])
    assert labels.shape==(252,4096) and (labels!=255).any(1).all()
    counts=[int((labels==k).sum()) for k in (0,1,2,255)]
    assert counts==CFG["expected_events"] and sum(counts)==labels.size,counts
    fp64=np.sqrt(counts[0]/np.asarray(counts[:3],dtype=np.float64))
    weights=torch.tensor(fp64,device="cuda",dtype=torch.float32)
    cache=old.FixedInputs(blocks,"V7-B")
    prior=read_json(Path(ref["initial"]))
    order=read_json(SAVED/"sampling_order.json")
    digests={}; orders={}
    for s in SEEDS:
        seq,proof=old.pair_schedule(blocks,dict(seed=s,epochs=E))
        assert [x.tolist() for x in seq]==order[str(s)]
        assert prior[str(s)]["sample_sha256"]==proof["sample_index_sha256"]
        hist=Path(ref["model_source"][str(s)]["path"]).parent
        steps=read_csv(base.archived(hist/"training_steps.csv","randla-v7.3-bn-momentum"))
        source={(r["scene"],int(r["block"])):(r["input_sha256"],r["supervision_sha256"]) for r in steps[:252]}
        assert len(source)==252 and all(cache.signature[id(b["xyz"])]==source[b["scene"],b["block"]] for b in blocks)
        old_steps=read_csv(frozen(f"seed_{s}/L0/steps.csv"))
        assert [(r["scene"],int(r["block"])) for r in old_steps]==[(blocks[j]["scene"],blocks[j]["block"]) for ep in seq for j in ep]
        digests[s]=dict(sample_sha256=proof["sample_index_sha256"],order_sha256=proof["shuffled_order_sha256"],
                        network_inputs_and_e2_targets_verified=252,step_order_verified=len(old_steps))
        orders[s]=seq
    # 逐份重读历史 L0 权重，确认配置、状态和 Adam 更新步数。
    w0=[r for r in read_csv(frozen("checkpoint_manifest.csv")) if r["group"]=="L0"]
    assert len(w0)==60
    for row in w0:
        path=Path(row["checkpoint"])
        same_hash(path,row["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        c=state["config"]
        assert c["class_weights"] is None and not c["dynamic_sampling"] and state["momentum"]==.01
        assert c["sampling_order_sha256"]==plan["orders_sha256"]
        assert state["group"]=="L0" and state["label_variant"]=="V7-B"
        assert state["epoch"]==int(row["epoch"]) and state["seed"]==int(row["seed"])
        assert all(int(st["step"])==252*state["epoch"] for st in state["optimizer"]["state"].values())
        assert tensor_sha256(state["model"].items())==row["state_sha256"]
        for key in ("model","input","mode","ignore","precision","batch_size","points_per_block","knn","optimizer",
                    "lr","scheduler","augmentation","determinism","epochs","cudnn_benchmark","cudnn_deterministic","tf32"):
            assert c[key]==cfg["protocol"][key],key
    info=dict(status="PASS",formula="sqrt(n_background / n_class)",classes=list(CLASSES)+["Ignore"],
              events=counts,valid=sum(counts[:3]),weights_fp64=fp64.tolist(),weights_fp32=weights.tolist(),
              training_only=True,split_sha256=cfg["split_sha256"],frozen_plan_dir=str(DATA),
              fixed_files={k:v for k,v in plan["files"].items() if k.startswith("fixed/")},
              input_hashes={s:{k:plan["inputs"][s][k] for k in ("raw_sha256","V7-B","fixed")} for s in ctx["scenes"]},
              order_file_sha256=plan["orders_sha256"],pairing=digests,verified_W0_weights=60,
              plan_audit_sha256=sha(SAVED/"sampling_plan_audit.json"))
    assert len(info["fixed_files"])==21
    write_json(out/"class_weight_audit.json",info)
    print("WEIGHTS",counts,fp64.tolist(),flush=True)
    return blocks,cache,orders,weights,w0
