"""重读冻结监督和历史记录，核验配对条件，单列新增监督暴露量。"""
import numpy as np
from runtime10 import (SEEDS, CFG, CLASSES, C1, F2, SAVED, HIST, TAG74, PROJECT, Path, base, old, past,
                       prior_rows, verify_weight, archived, original, read_csv, read_json, sha, same_hash, write_json, csv_out)
from audit_geometry_cache import audit
from confidence_weighted_loss import weights


def verify_prior(out,ref,plan):
    refs = {}
    for g,(folder,role,tag) in HIST.items():
        assert read_json(past(g,"result.json"))["status"]==read_json(past(g,"verification_audit.json"))["status"]=="PASS"
        names = ["config.json","result.json","training_history.csv","classwise_training_loss.csv",
                 "epoch_metrics_g2.csv","epoch_metrics_g0.csv","verification_audit.json"]
        cfg = read_json(past(g,"config.json"))
        for k in ("seeds","epochs","epochs_g2","epochs_g0","primary"):
            assert cfg["experiment"][k]==CFG[k]
        if g!="A1":
            for rel,digest in cfg["imports"].items():
                same_hash(PROJECT/rel,digest)
        refs[g] = dict(path=str(folder),role=role,tag=tag,commit=original.git(PROJECT,"rev-parse",tag+"^{}"),
                       hashes={k:sha(past(g,k)) for k in names})
    for g in ("A2","A3"):
        assert read_json(past(g,"baseline_run_reference.json"))["reference"]==ref
    history = prior_rows("training_history")
    assert len({(x["group"],x["seed"],x["epoch"]) for x in history})==len(history)==180
    for row in history:
        verify_weight(row,ref["protocol"],plan["orders_sha256"])
    write_json(out/"baseline_run_reference.json",dict(reference=ref,groups=refs,weights=180,
               order_sha256=plan["orders_sha256"],P0_tag=TAG74,sampling_plan_sha256=sha(SAVED/"sampling_plan_audit.json")))
    print("HISTORY_PASS",len(history),flush=True)


def prepare(out,ref,plan,protocol):
    blocks,full,orders = audit(out,ref,plan,protocol)
    assert read_csv(out/"training_block_fingerprints.csv")==read_csv(past("A3","training_block_fingerprints.csv"))
    ctx = base.ds.check_fixed_baseline()
    prior = {(r["scene"],r["version"]):r for r in read_csv(archived(Path(ref["baseline"])/"label_integrity_audit.csv",TAG74))}
    records = {}
    counts = np.zeros((2,4),dtype=np.int64)
    unique = np.zeros(2,dtype=np.int64)
    for sid in ctx["scenes"]:
        xyz,versions,h = base.ds.scene_inputs(ctx,sid)
        for v in ("V7-A","V7-B"):
            r = prior[sid,v]
            assert r["labels_sha256"]==h[v] and r["raw_sha256"]==h["raw_sha256"] and r["status"]=="PASS"
        x,y = versions["V7-A"],versions["V7-B"]
        diff = x["labels"]!=y["labels"]
        assert (x["labels"][diff]==255).all() and np.isin(y["provenance"][diff],[5,6]).all()
        assert all(np.array_equal(x[k][~diff],y[k][~diff]) for k in x)
        sub = [b for b in blocks if b["scene"]==sid]
        ids = np.unique(np.concatenate([b["orig_idx"] for b in sub]))
        for b in sub:
            idx = b["orig_idx"]
            assert all(np.array_equal(y[k][idx],b["labels_by_version"]["V7-B"][k]) for k in y)
            b["labels_by_version"]["V7-A"] = {k:a[idx] for k,a in x.items()}
        unique += [(y["provenance"][ids]==i).sum() for i in (5,6)]
        counts += [[(v["labels"]==k).sum() for k in (0,1,2,255)] for v in (x,y)]
        records[sid] = dict(h,points=len(xyz),new=int(diff.sum()),sampled_new=int(diff[ids].sum()))
    assert counts.tolist()==[[47172844,54670,56368,624931],[47172844,62028,65939,608002]]
    assert unique.tolist()==[3565,2871]
    plain = old.FixedInputs(blocks,"V7-A")
    # 对每个块核对 XYZ 图、V5.1 监督与历史 P0，C1 仅取原 confidence。
    arr = {}
    for v in ("V7-A","V7-B"):
        y = np.stack([b["labels_by_version"][v]["labels"] for b in blocks])
        assert (y!=255).any(1).all()
        arr[v] = y
    conf = np.stack([b["labels_by_version"]["V7-B"]["confidence"] for b in blocks])
    mat = {k:np.stack([weights(y,c,k) for y,c in zip(arr["V7-B"],conf)]) for k in ("C0","C1")}
    assert np.array_equal(mat["C1"],conf)
    for j,r in enumerate(read_csv(past("A2","block_confidence_audit.csv"))):
        for i,name in enumerate(CLASSES):
            assert float(r[name+"_C1_mass"])==conf[j][arr["V7-B"][j]==i].sum()
    for s in SEEDS:
        order = [(blocks[j]["scene"],blocks[j]["block"]) for seq in orders[s] for j in seq]
        for g in ("A2","A3"):
            trace = read_csv(past(g,f"seed_{s}/{HIST[g][1]}/steps.csv"))
            assert order==[(r["scene"],int(r["block"])) for r in trace]
        history = read_csv(archived(Path(ref["baseline"])/f"seed_{s}/P0/training_steps.csv",TAG74))
        assert len(history)==1260
        for (sid,i),r in zip(order,history):
            assert (sid,i)==(r["scene"],int(r["block"]))
        for j,r in zip(orders[s][0],history):
            assert plain.signature[id(blocks[j]["xyz"])]==(r["input_sha256"],r["supervision_sha256"])
    a,b = arr.values()
    events = {v:[int((y==k).sum()) for k in (0,1,2,255)] for v,y in arr.items()}
    info = dict(status="PASS",classes=[*CLASSES,"Ignore"],scene_sha256=records,inventory=counts.tolist(),
                per_epoch=events,valid={v:int((y!=255).sum()) for v,y in arr.items()},
                new_events=[int(((a==255)&(b==k)).sum()) for k in (1,2)],new_distinct=unique.tolist(),
                ignore_mask_changes=int((a!=b).sum()),changed_blocks=int((a!=b).any(1).sum()),
                non_ignore_changes=0,confidence_sum=float(conf.sum()),order_verified_steps=5040,
                V51_order_basis="V7.4 raw + V5.1 SHA256; V5.1 has no orig_idx field",training_only=True)
    write_json(out/"label_integrity_audit.json",info)
    print("INPUT_PASS",events,info["new_events"],flush=True)
    return blocks,plain,full,mat,orders,events
