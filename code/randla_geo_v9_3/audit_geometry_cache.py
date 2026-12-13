"""检查既有全场景 XYZ 几何特征。仅使用已有归一化参数，不重算 PCA。"""
from pathlib import Path
import numpy as np
from runtime93 import (CFG, PROJECT, V80, V80_TAG, RECHECK, HERE, SEEDS, SCENES, SAVED, DATA, E,
                       original, base, old, frozen, reference, v80_file, past_scores, read_csv, csv_out,
                       read_json, write_json, read_coords, sha, same_hash, archived, FrozenBlocks,
                       geometry, feature_inputs)
from extract_full_context_geometry import feature_source


def references(out):
    ref,plan,c = reference()
    assert V80.name==CFG["v80_run"] and SAVED.name==CFG["baseline_run"]
    assert all(CFG[k]==base.CFG[k] for k in ("epochs","epochs_g0","epochs_g2","seeds","primary","supervision"))
    assert read_json(v80_file("baseline_run_reference.json"))==ref
    assert read_json(v80_file("result.json"))["status"]=="PASS"
    assert read_json(archived(RECHECK/"result.json",CFG["v80r_tag"]))["status"]=="PASS"
    files = [frozen(f) for f in ("config.json","result.json","training_history.csv","classwise_training_loss.csv",
             "bn_statistics.csv","checkpoint_manifest.csv","sampling_order.json","sampling_plan_audit.json",
             "epoch_metrics_g0.csv","epoch_metrics_g2.csv","inference_resources.csv","baseline_run_reference.json")]
    files += [v80_file(f) for f in ("config.json","normalization_parameters.json","geometry_feature_audit.csv",
              "training_configuration.json","feature_alignment_audit.json","training_block_fingerprints.csv",
              "initialization_audit.json","model_complexity.csv","checkpoint_manifest_all.csv")]
    for s in SEEDS:
        files += [v80_file(f"seed_{s}/F2/"+k) for k in ("training_steps.csv","epoch_state_audit.csv","history.csv")]
        files += [frozen(f"seed_{s}/L0/"+k) for k in ("initial.json","steps.csv")]
    files += [past_scores(p) for p in ("G0","G2")]
    m0 = [r for r in read_csv(SAVED/"checkpoint_manifest.csv") if r["group"]=="L0"]
    prior = [r for r in read_csv(V80/"checkpoint_manifest_all.csv") if r["group"]=="F2"]
    assert len(m0)==60 and len(prior)==15
    for r in m0+prior:
        same_hash(Path(r.get("path",r.get("checkpoint"))),r["sha256"])
    tags = [CFG["baseline_tag"],V80_TAG,CFG["v80r_tag"]]
    write_json(out/"baseline_run_reference.json",dict(reference=ref,M0=str(SAVED),F2=str(V80),reassessment=str(RECHECK),
               tags={k:original.git(PROJECT,"rev-parse",k+"^{}") for k in tags},
               files={str(p.relative_to(PROJECT)):sha(p) for p in files},M0_weights=m0,F2_weights=prior))
    return ref,plan,c


def audit(out,ref,plan,c):
    proto = read_json(V80/"training_configuration.json")
    for f,digest in proto["code_sha256"].items():
        same_hash(HERE.parent/"randla_geo_v8_0"/f,digest)
    same_hash(V80/"normalization_parameters.json",proto["normalization_sha256"])
    cfg = read_json(V80/"config.json")
    assert cfg["source"]==feature_source() and cfg["source"]["h5_fields"]==["coords"]
    assert cfg["source"]["feature_names"]==CFG["features"] and cfg["source"]["scales"]==CFG["scales"]
    ctx = base.ds.check_fixed_baseline()
    scenes = ctx["scenes"]
    assert len(scenes)==21 and scenes==cfg["training_scenes"]==c["training_scenes"]
    assert cfg["validation_scenes"]==SCENES and set(SCENES)=={"0923","1116","2428"}
    assert cfg["split_sha256"]==c["split_sha256"]==ctx["protocol"]["split_manifest_sha256"]
    geo = geometry()
    norm = geo.normalization
    assert norm["fitted_split"].startswith("train only") and norm["scales"]==CFG["scales"] and norm["channels"]==CFG["features"][4:]
    blocks, = old.prepare(ctx,DATA,plan)
    counts = {"train":0,"val":0}
    records = []
    for sid in scenes+SCENES:
        item = geo.records[sid]
        idx,values = geo.values[sid]
        split = "train" if sid in scenes else "val"
        assert item["split"]==split and np.isfinite(values).all()
        if split=="train":
            assert item["raw_sha256"]==plan["inputs"][sid]["raw_sha256"]
            assert item["sampling_sha256"]==plan["inputs"][sid]["fixed"]
            subset = [b for b in blocks if b["scene"]==sid]
            assert len(subset)==12 and np.array_equal(idx,np.unique(np.concatenate([b["orig_idx"] for b in subset])))
            # 原点坐标重新按 S0 索引取出，核对训练器双精度中心化后的坐标。
            xyz = read_coords(sid,scenes,item["raw_sha256"])
            assert len(xyz)==int(item["raw_points"])
            for b in subset:
                pts = xyz[b["orig_idx"]]
                assert np.array_equal((pts-pts.mean(0)).astype(np.float32),b["xyz"])
        else:
            assert item["raw_sha256"]==ref["validation_inputs"][sid]["raw"]
        counts[split] += len(idx)
        degen = [int(item[f"degenerate_k{k}"]) for k in CFG["scales"]]
        assert all(int(item[f"nonfinite_k{k}"])==0 for k in CFG["scales"])
        records.append(dict(item,finite=True,degenerate_counts=degen))
    assert counts==dict(train=867140,val=6511249)
    write_json(out/"geometry_cache_audit.json",dict(status="PASS",scenes=records,counts=counts,
        normalization=norm,normalization_sha256=proto["normalization_sha256"],feature_source=cfg["source"],
        split_sha256=c["split_sha256"],inputs={sid:{k:plan["inputs"][sid][k] for k in ("V7-B","raw_sha256","fixed")} for sid in scenes},
        fixed_files={k:v for k,v in plan["files"].items() if k.startswith("fixed/")},test_data_used=False))
    plans = {}
    for p in ("G0","G2"):
        val = FrozenBlocks(ref,p)
        assert val.audit==read_json(frozen("baseline_reproduction.json"))["plans"][p]["scenes"]
        for sid,(xyz,rows,mask,_,_) in val.scenes.items():
            idx = geo.values[sid][0]
            assert rows.min()>=0 and rows.max()<len(idx)==len(xyz)
            assert np.array_equal(idx,np.arange(len(xyz))) and mask.sum()==len(xyz)
        plans[p] = val.audit
        del val
    xyz_cache = old.FixedInputs(blocks,"V7-B")
    full = feature_inputs(xyz_cache,blocks,geo,"F2")
    fingerprints = read_csv(V80/"training_block_fingerprints.csv")
    assert len(fingerprints)==len(blocks)==252
    for b,r in zip(blocks,fingerprints):
        assert (b["scene"],b["block"])==(r["scene"],int(r["block"]))
        assert xyz_cache.signature[id(b["xyz"])]==(r["xyz_graph_sha256"],r["e2_supervision_sha256"])
        r["F2_input_sha256"] = full.signature[id(b["xyz"])][0]
    csv_out(out/"training_block_fingerprints.csv",fingerprints)
    frozen_order = read_json(SAVED/"sampling_order.json")
    orders,proofs = {},{}
    for s in SEEDS:
        seq,proof = old.pair_schedule(blocks,dict(seed=s,epochs=E))
        assert [t.tolist() for t in seq]==frozen_order[str(s)]
        orders[s] = seq
        order = [blocks[j] for epoch in seq for j in epoch]
        m0 = read_csv(SAVED/f"seed_{s}/L0/steps.csv")
        f2 = read_csv(V80/f"seed_{s}/F2/training_steps.csv")
        assert len(m0)==len(order)==5040 and len(f2)==1260
        for i,b in enumerate(order):
            assert (m0[i]["scene"],int(m0[i]["block"]))==(b["scene"],b["block"])
            if i<len(f2):
                r = f2[i]
                assert (r["scene"],int(r["block"]))==(b["scene"],b["block"])
                assert full.signature[id(b["xyz"])]==(r["input_sha256"],r["supervision_sha256"])
        proofs[s] = dict(index_sha256=proof["sample_index_sha256"],order_sha256=proof["shuffled_order_sha256"],
                         F2_input_and_target_steps=1260,M0_order_steps=5040)
    write_json(out/"feature_alignment_audit.json",dict(status="PASS",train_xyz_e2_graph_exact=252,plans=plans,
                historical_signatures=proofs,orig_idx_coverage=counts,raw_coordinate_hashes_checked=True))
    print("CACHE_PASS",counts,flush=True)
    return blocks,full,orders
