"""收尾核验。独立复核逐步顺序、参数、验证矩阵、配对结果和归档清单。"""
import sys
import json
from statistics import mean
from pathlib import Path
import numpy as np
from runtime93 import (CFG, GROUPS, PROJECT, HERE, DATA, V80, SEEDS, CLASSES, SCOPES, frozen, read_csv, read_json,
                       csv_out, write_json, same_hash, sha, sources, run_dir)
from compare_geometry_long import scores


def trajectory(out,s):
    folder = out/f"seed_{s}/M1"
    trace = read_csv(folder/"steps.csv")
    ref = read_csv(frozen(f"seed_{s}/L0/steps.csv"))
    f2 = read_csv(V80/f"seed_{s}/F2/training_steps.csv")
    earlier = read_csv(V80/f"seed_{s}/F2/history.csv")
    assert len(ref)==len(trace)==5040 and len(f2)==1260
    fp = {(x["scene"],x["block"]):x for x in read_csv(out/"training_block_fingerprints.csv")}
    assert len(fp)==252
    for i,(r,h) in enumerate(zip(trace,ref)):
        assert all(r[k]==h[k] for k in ("scene","block","step","epoch"))
        b = fp[r["scene"],r["block"]]
        assert b["F2_input_sha256"]==r["input_sha256"] and b["e2_supervision_sha256"]==r["supervision_sha256"]
        assert np.isfinite([float(r[k]) for k in ("loss","gradient_l2")]).all()
        if i<1260:
            assert r["F2_checked"]=="True" and float(r["loss"])==float(f2[i]["training_loss"])
            assert all(r[k]==f2[i][k] for k in ("scene","block","gradient_l2","input_sha256","supervision_sha256"))
    history = read_csv(folder/"history.csv")
    assert len(history)==20
    for i,r in enumerate(history):
        assert int(r["optimizer_steps"])==(i+1)*252
        assert float(r["train_loss"])==np.mean([float(x["loss"]) for x in trace[i*252:(i+1)*252]])
        if i<5:
            assert float(earlier[i]["train_loss"])==float(r["train_loss"])
    init = read_json(out/"initialization_audit.json")[str(s)]
    assert init["parameters"]==[1236539,1236683] and init["extra_zero"] and init["xyz_exact"] and init["F2_exact"]
    return dict(seed=s,order_matches=5040,inputs_and_supervision=5040,first_F2_losses_exact=1260,
                same_shape_tensors=init["shared_identical"])


def validate(out):
    for name in ("config","projection_audit","comparison_audit","baseline_reproduction"):
        r = read_json(out/(name+".json"))
        for f,h in r["code_sha256"].items():
            same_hash(HERE/f,h)
    for f,h in read_json(out/"config.json")["imports"].items():
        same_hash(PROJECT/f,h)
    ref = read_json(out/"baseline_run_reference.json")
    for f,h in ref["files"].items():
        same_hash(PROJECT/f,h)
    for name in ("geometry_cache_audit","feature_alignment_audit","training_status","baseline_reproduction",
                 "projection_audit","comparison_audit"):
        assert read_json(out/(name+".json"))["status"]=="PASS"
    caches = read_json(out/"geometry_cache_audit.json")
    assert len(caches["scenes"])==24
    for x in caches["scenes"]:
        same_hash(Path(x["path"]),x["cache_sha256"])
        same_hash(Path(x["raw_path"]),x["raw_sha256"])
    labels = PROJECT/ref["reference"]["protocol"]["label_versions"]["V7-B"]
    for sid,record in caches["inputs"].items():
        same_hash(labels/(sid+"_pseudo.npz"),record["V7-B"])
    for f,h in caches["fixed_files"].items():
        same_hash(DATA/f,h)
    for item in ref["reference"]["plans"].values():
        for spec in item.values():
            same_hash(Path(spec["path"]),spec["sha256"])
    training = [trajectory(out,s) for s in SEEDS]
    bn = read_csv(out/"bn_statistics.csv")
    assert len(bn)==4320 and all(int(r["tracked_batches"])==int(r["epoch"])*252 and r["finite"]=="True"
                    and r["nonnegative_variance"]=="True" and float(r["momentum"])==.01 for r in bn)
    classes = read_csv(out/"classwise_training_loss.csv")
    assert len(classes)==360
    for r in classes:
        assert int(r["events"])==dict(zip(CLASSES,[925670,46903,26267]))[r["label"]]
        assert float(r["pseudo_accuracy"])==int(r["correct"])/int(r["events"]) and np.isfinite(float(r["mean_ce"]))
    assert len(read_csv(out/"geometry_channel_statistics.csv"))==240
    assert len(read_csv(out/"projection_contribution.csv"))==300
    repeat = read_json(out/"baseline_reproduction.json")
    assert len(repeat["evaluation"])==150 and all(x["current"]==x["historical"] for x in repeat["evaluation"])
    assert len(repeat["training"])==15 and all(all(x["exact"].values()) for x in repeat["training"])
    rows = scores(out)
    db = {(r["protocol"],r["seed"],r["group"],r["epoch"],r["scope"]):r for r in rows}
    for r in rows:
        if r["scope"]!="ALL_VAL":
            continue
        cm = {sc:np.asarray(json.loads(db[r["protocol"],r["seed"],r["group"],r["epoch"],sc]["confusion_matrix"])) for sc in SCOPES}
        assert np.array_equal(cm["1116"]+cm["2428"],cm["TOPOLOGY_DEV"])
        assert np.array_equal(cm["TOPOLOGY_DEV"]+cm["0923"],cm["ALL_VAL"])
        mat = cm["ALL_VAL"]
        assert mat.sum(1).tolist()==[6428083,24287,58636]
        assert mat.tolist()==read_json(Path(r["source"]))["metrics"]["confusion_matrix"]
        iou = mat.diagonal()/(mat.sum(0)+mat.sum(1)-mat.diagonal())
        assert abs(iou[1:].mean()-r["foreground_miou"])<1e-14
    pairs = read_csv(out/"paired_improvement.csv")
    assert len(pairs)==7140
    for t in pairs:
        values = []
        for g in GROUPS:
            epochs = map(int,t[g+"_epochs"].split("/"))
            raw = [db[t["protocol"],int(t["seed"]),g,e,t["scope"]][t["metric"]] for e in epochs]
            values.append(None if None in raw else mean(raw))
        if None in values:
            assert t["delta"]==""
        else:
            assert abs(float(t["delta"])-(values[1]-values[0]))<1e-12
    logs = read_csv(out/"checkpoint_manifest.csv")
    assert len(logs)==120 and sum(x["group"]=="M1" for x in logs)==60
    for r in logs:
        same_hash(Path(r["checkpoint"]),r["sha256"])
    for r in ref["F2_weights"]:
        same_hash(Path(r["path"]),r["sha256"])
    write_json(out/"verification_audit.json",dict(status="PASS",trajectories=training,models=120,
               historical_F2=15,cache_files=24,exact_reproduction_scopes=150,paired_rows=len(pairs),
               scoped_metrics=len(rows),BN_records=len(bn),test_data_used=False))
    write_json(out/"result.json",dict(status="PASS",run_id=out.name,primary=CFG["primary"],new_runs=3,reused=3,
            epochs=20,optimizer_updates_per_run=5040,training_updates=15120,new_checkpoints=60,reused_checkpoints=60,
            new_g2=24,new_g0=15,historical_F2_G0_replays=9,uses_test=False,n2=False,code_sha256=sources(),
            command=[sys.executable,"-Bu",*sys.argv],primary_stats=read_json(out/"comparison_audit.json")["primary"],
            hashes={k:sha(out/k) for k in ("config.json","baseline_run_reference.json","baseline_reproduction.json",
              "verification_audit.json","geometry_cache_audit.json","feature_alignment_audit.json","checkpoint_manifest.csv")}))
    manifest = []
    for kind,files in (("code",HERE.iterdir()),("experiment",out.rglob("*")),
                       ("M0_reference",[Path(h["checkpoint"]) for h in logs if h["group"]=="M0"]),
                       ("F2_reference",[Path(h["path"]) for h in ref["F2_weights"]])):
        for p in sorted(files):
            if p.is_file() and p.name!="artifact_manifest.csv":
                manifest.append(dict(kind=kind,path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    csv_out(out/"artifact_manifest.csv",manifest)
    print("VERIFIED",len(manifest),"files",out,flush=True)


if __name__=="__main__":
    validate(run_dir(sys.argv[1]))
