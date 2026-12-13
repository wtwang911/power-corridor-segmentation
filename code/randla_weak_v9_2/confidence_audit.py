"""从生成脚本与冻结规则核对来源，再逐场景检查原始点序和真实 NPZ。"""
import ast
from pathlib import Path
import numpy as np
from runtime92 import (CFG, PROJECT, SAVED, DATA, SEEDS, E, CLASSES, base, old, read_csv, read_json,
                       write_json, same_hash, sha, tensor_sha256, frozen, csv_out)
from audit_block_confidence import audit_blocks
import torch


def rules(ctx):
    script = PROJECT/"scripts/pseudo_label/generate_pseudo_v5.py"
    cfg = {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(script.read_text()).body
           if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ("PROVENANCE","CONFIG")}
    tasp = read_json(PROJECT/CFG["tasp_rules"])
    names = dict(cfg["PROVENANCE"])
    names.update({int(k):v for k,v in tasp["new_provenance"].items()})
    keys = ["background","background","tower_seed","line","tower_expand"]
    mapping = {i:(k,cfg["CONFIG"][keys[i]+"_weight"]) for i,k in enumerate([0,0,1,2,1])}
    mapping.update({5:(1,tasp["new_confidence"]),6:(2,tasp["new_confidence"]),255:(255,cfg["CONFIG"]["ignore_weight"])})
    assert mapping==ctx["mapping"] and set(names)==set(mapping)
    files = [script,PROJECT/"scripts/pseudo_label/repair_pseudo_v5_1.py",
             PROJECT/"code/tasp_v4/joint_label_generation.py",PROJECT/CFG["tasp_rules"]]
    return names, {str(p.relative_to(PROJECT)):sha(p) for p in files}


def inventory(ctx,plan,names):
    rows = []
    def append(scope,counts):
        for j,name in names.items():
            k,c = ctx["mapping"][j]
            rows.append(dict(scope=scope,provenance=j,name=name,label="Ignore" if k==255 else CLASSES[k],
                             confidence=c,count=int(counts[j])))
    totals = np.zeros(256,np.int64)
    for sid in ctx["scenes"]:
        # 复用 V7 的逐点检查，包括 orig_idx、原始无效语义、来源和标签权重映射。
        xyz,versions,hashes = base.ds.scene_inputs(ctx,sid,with_pool=False)
        assert all(plan["inputs"][sid][k]==v for k,v in hashes.items())
        counts = np.bincount(versions["V7-B"]["provenance"],minlength=256)
        assert counts.sum()==len(xyz)
        append(sid,counts)
        totals += counts
    assert totals.sum()==47908813
    append("TRAIN",totals)
    return rows,append


def audit(out,ref,plan,cfg):
    ctx=base.ds.check_fixed_baseline()
    assert ctx["scenes"]==cfg["training_scenes"] and len(ctx["scenes"])==21
    assert ctx["protocol"]["split_manifest_sha256"]==cfg["split_sha256"]
    names,proof_files=rules(ctx)
    rows,append=inventory(ctx,plan,names)
    blocks,=old.prepare(ctx,DATA,plan)
    labels=np.stack([b["labels_by_version"]["V7-B"]["labels"] for b in blocks])
    assert labels.shape==(252,4096) and (labels!=255).any(1).all()
    counts=[int((labels==k).sum()) for k in (0,1,2,255)]
    assert counts==CFG["expected_events"] and sum(counts)==labels.size,counts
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
    c0=[r for r in read_csv(frozen("checkpoint_manifest.csv")) if r["group"]=="L0"]
    assert len(c0)==60
    for row in c0:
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
    matrix,detail=audit_blocks(out,blocks,names)
    append("S0",detail.pop("events_by_source"))
    csv_out(out/"confidence_provenance_statistics.csv",rows)
    info=dict(status="PASS",events=counts,provenance=names,source_sha256=proof_files,block_audit=detail,
              orig_idx_identity_and_weight_mapping_checked=ctx["scenes"],confidence_is_probability=False,
              training_only=True,split_sha256=cfg["split_sha256"],frozen_plan_dir=str(DATA),
              fixed_files={k:v for k,v in plan["files"].items() if k.startswith("fixed/")},
              input_hashes={s:{k:plan["inputs"][s][k] for k in ("raw_sha256","V7-B","fixed")} for s in ctx["scenes"]},
              order_file_sha256=plan["orders_sha256"],pairing=digests,verified_C0_weights=60,
              plan_audit_sha256=sha(SAVED/"sampling_plan_audit.json"))
    assert len(info["fixed_files"])==21
    write_json(out/"confidence_audit.json",info)
    print("AUDIT_PASS",detail,flush=True)
    return blocks,cache,orders,matrix,c0,names
