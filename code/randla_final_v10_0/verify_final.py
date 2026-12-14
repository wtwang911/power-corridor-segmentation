"""从逐步记录、逐点预测与逐景矩阵独立验证组间控制和统计结果。"""
from pathlib import Path
import json
import sys
import numpy as np
from statistics import mean,stdev
from runtime10 import (CFG, SEEDS, GROUPS, HIST, SAVED, F2, C1, SCOPES, HERE, PROJECT, CLASSES,
                       read_csv, read_json, write_json, csv_out, sha, same_hash, sources, run_dir)
from compare_final import read_scores, METRICS, select
from summary_final import summary
from common import read_coords, read_truth, confusion


def check_trajectories(out):
    audit = read_json(out/"label_integrity_audit.json")
    assert (audit["new_distinct"],audit["new_events"],audit["ignore_mask_changes"],audit["non_ignore_changes"])==(
            [3565,2871],[6028,5004],11032,0)
    history = read_csv(out/"training_history.csv")
    index = {(r["group"],int(r["seed"]),int(r["epoch"])):r for r in history}
    assert len(index)==len(history)==300 and history==read_csv(out/"checkpoint_manifest.csv")
    init = read_json(out/"initialization_audit.json")
    for s in SEEDS:
        original = read_json(SAVED/f"seed_{s}/L0/initial.json")
        assert init[f"{s}_A0"]==original==read_json(C1/"initial_state_audit.json")[f"{s}_C1"]["C0"]
        expanded = init[f"{s}_A4"]
        assert expanded==read_json(F2/"initialization_audit.json")[str(s)]
        assert expanded["xyz_exact"] and expanded["extra_zero"] and expanded["M0"]==original["model"]
        fixed = read_csv(SAVED/f"seed_{s}/L0/steps.csv")
        assert len(fixed)==5040
        for g in GROUPS:
            root,role = HIST[g][:2] if g in HIST else (out,g)
            steps = read_csv(root/f"seed_{s}"/role/"steps.csv")
            assert len(steps)==5040 and all((r["scene"],r["block"])==(b["scene"],b["block"]) for r,b in zip(steps,fixed))
            numbers = np.asarray([[float(t["loss"]),float(t["gradient_l2"])] for t in steps])
            assert np.isfinite(numbers).all()
            for e in range(1,21):
                r = index[g,s,e]
                assert int(r["optimizer_steps"])==e*252
                same_hash(Path(r["checkpoint"]),r["sha256"])
                assert abs(float(r["train_loss"])-numbers[(e-1)*252:e*252,0].mean())<1e-12
            if g not in HIST:
                bn = read_csv(root/f"seed_{s}"/role/"bn.csv")
                assert len(bn)==720 and all(float(x["momentum"])==.01 and x["finite"]==x["nonnegative_variance"]=="True"
                    and int(x["tracked_batches"])==252*int(x["epoch"]) for x in bn)
    counts = read_csv(out/"classwise_training_loss.csv")
    assert len(counts)==900
    for r in counts:
        expected = audit["per_epoch"]["V7-A" if r["group"]=="A0" else "V7-B"]
        assert int(r["events"])==expected[CLASSES.index(r["label"])]
        assert float(r["pseudo_accuracy"])==int(r["correct"])/int(r["events"])
    return history


def check_stats(out,db):
    for name in ("paired_improvement","factorial_interaction"):
        rows = read_csv(out/(name+".csv"))
        n = 17*7 if name=="paired_improvement" else 13
        assert len(rows)==n*len(SCOPES)*len(METRICS)
        for r in rows:
            sc,p,k,e = r["scope"],r["protocol"],r["metric"],r["period"]
            term = [(g,w) for g,w in zip(r["comparison"].split("-"),(1,-1))] if "comparison" in r else [
                    ("A1",1),("A2",-1),("A3",-1),("A4",1)]
            if name=="factorial_interaction":
                assert e.isdigit()
            ds = []
            for s in SEEDS:
                vs = [w*db[p,s,g,i,sc][k]/len(es) if db[p,s,g,i,sc][k] is not None else None
                      for g,w in term for es in [select(db,p,s,g,e)] for i in es]
                actual = r[f"seed{s}"]
                if None in vs:
                    assert actual==""
                else:
                    assert abs(float(actual)-sum(vs))<1e-8
                    ds.append(float(actual))
            assert int(r["n"])==len(ds)
            if ds:
                assert abs(mean(ds)-float(r["mean"]))<1e-10
            if len(ds)>1:
                assert abs(stdev(ds)-float(r["sample_std"]))<1e-10


def check_points(out,db):
    files = read_csv(out/"g2_point_manifest.csv")
    assert len(files)==144
    ref = read_json(out/"baseline_run_reference.json")["reference"]
    for sid,spec in ref["validation_inputs"].items():
        xyz = read_coords(sid,list(ref["validation_inputs"]),spec["raw"])
        y = read_truth(sid,xyz,spec["fine"])
        for r in (row for row in files if row["scene"]==sid):
            same_hash(Path(r["path"]),r["sha256"])
            pred = np.load(r["path"],allow_pickle=False)
            assert pred.shape==y.shape and pred.max()<3
            cm = db["G2",int(r["seed"]),r["group"],int(r["epoch"]),sid]["confusion_matrix"]
            assert confusion(y,pred).tolist()==json.loads(cm)
    return files


def verify(out):
    for name in ("config","comparison_audit","baseline_reproduction"):
        data = read_json(out/(name+".json"))
        for n,h in data["code_sha256"].items():
            same_hash(HERE/n,h)
    for n,h in read_json(out/"config.json")["imports"].items():
        same_hash(PROJECT/n,h)
    for n in ("loss_unit_test","training_status","label_integrity_audit","geometry_cache_audit",
              "feature_alignment_audit","baseline_reproduction","comparison_audit"):
        assert read_json(out/(n+".json"))["status"]=="PASS"
    proof = read_json(out/"baseline_reproduction.json")
    assert len(proof["validation"])==30 and all(r["exact"] for r in proof["validation"])
    assert len(proof["training"])==15 and all(all(r["exact"].values()) for r in proof["training"])
    history = check_trajectories(out)
    db = read_scores(out)
    check_stats(out,db)
    files = check_points(out,db)
    write_json(out/"verification_audit.json",dict(status="PASS",checkpoints_verified=300,new_weights=120,
        steps_per_run=5040,paired_groups=5,paired_seeds=3,paired_slots_per_seed=5040,P0_exact_steps=3780,
        P0_exact_epoch_states=15,P0_common_G0_scope_checks=30,evaluation_rows=len(db),
        new_G2_scene_predictions_verified=len(files),fixed_epoch_interaction=True,uses_test=False))
    summary(out)
    metrics = [r for r in read_csv(out/"mean_std_comparison.csv") if r["protocol"]=="G2" and r["scope"]=="ALL_VAL"
               and r["metric"]=="foreground_miou" and r["period"] in ("20","late_mean","scheduled_best")]
    assert len(metrics)==15
    write_json(out/"result.json",dict(status="PASS",run_id=out.name,new_training_runs=6,reused_training_runs=9,
          new_updates=30240,optimizer_updates_per_run=5040,new_G2=48,reused_G2=72,new_G0=30,reused_G0=45,
          primary=CFG["primary"],results=metrics,uses_test=False,N2=False,code_sha256=sources(),
          command=[sys.executable,"-Bu",*sys.argv]))
    inventory = []
    for kind,paths in (("code",HERE.iterdir()),("experiment",out.rglob("*")),
              ("reused_weight",[Path(r["checkpoint"]) for r in history if r["group"] in HIST]),
              ("G2_points",[Path(r["path"]) for r in files])):
        for path in sorted(paths):
            if path.is_file() and path.name!="artifact_manifest.csv":
                inventory.append(dict(kind=kind,path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    csv_out(out/"artifact_manifest.csv",inventory)
    print("V10.0_PASS",out,len(inventory),flush=True)


if __name__=="__main__":
    verify(run_dir(sys.argv[1]))
