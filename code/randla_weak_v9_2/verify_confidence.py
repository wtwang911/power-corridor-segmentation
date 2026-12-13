"""独立核对逐步控制条件、损失分解、整景复算和各文件摘要。"""
import sys
import json
from pathlib import Path
from statistics import mean
import numpy as np
from runtime92 import (CFG, ROOT, E, DATA, HERE, PROJECT, GROUPS, SEEDS, frozen, read_json, read_csv,
                       write_json, same_hash, sha, csv_out, source_hashes)
from compare_confidence import prepare_scores


def verify_run(out,s,g):
    hist = read_csv(frozen(f"seed_{s}/L0/steps.csv"))
    directory = out/f"seed_{s}"/g
    steps = read_csv(directory/"steps.csv")
    assert len(steps)==len(hist)==5040
    for x,y in zip(hist,steps):
        assert all(x[k]==y[k] for k in ("epoch","step","scene","block"))
    logs = read_csv(directory/"history.csv")
    assert len(logs)==E
    strata = [read_csv(directory/(k+".csv")) for k in ("classwise","confidence","provenance")]
    for i,h in enumerate(logs):
        same_hash(Path(h["checkpoint"]),h["sha256"])
        assert int(h["optimizer_steps"])==252*(i+1)
        epoch = steps[i*252:(i+1)*252]
        assert float(h["train_loss"])==np.mean([float(r["loss"]) for r in epoch])
        assert np.isfinite([float(r["gradient_l2"]) for r in epoch]).all()
        sums = []
        for rows,n in zip(strata,[3,2,7]):
            subset = [r for r in rows if int(r["epoch"])==i+1]
            assert len(subset)==n
            assert sum(int(r["events"]) for r in subset)==998840
            assert abs(sum(float(r["normalized_block_contribution"]) for r in subset)-float(h["train_loss"]))<1e-6
            sums.append([sum(float(r[k]) for r in subset) for k in ("weight_mass","numerator","correct")])
            if n==3:
                masses = [float(r["weight_mass"]) for r in subset]
                np.testing.assert_allclose(masses, [925670,30467,23765] if g=="C1" else CFG["expected_events"][:3],rtol=1e-7)
        np.testing.assert_allclose(sums[1:],np.array([sums[0]]*2),rtol=1e-9)
    init = read_json(out/"initial_state_audit.json")[f"{s}_{g}"]
    assert all(init[k]==init["C0"][k] for k in ("model","adam"))
    return dict(seed=s,group=g,model=init["model"],steps=5040,order_exact=True,weights=20)


def main(out):
    for name in ("training_status","loss_unit_test","evaluation_audit","fit_probe_audit","result","confidence_audit"):
        assert read_json(out/(name+".json"))["status"]=="PASS"
    for name in ("config","evaluation_audit","fit_probe_audit","result"):
        for f,h in read_json(out/(name+".json"))["code_sha256"].items():
            same_hash(HERE/f,h)
    for f,h in read_json(out/"config.json")["imports"].items():
        same_hash(PROJECT/f,h)
    for f,h in read_json(out/"baseline_run_reference.json")["files"].items():
        same_hash(frozen(f),h)
    audit = read_json(out/"confidence_audit.json")
    for f,h in audit["fixed_files"].items():
        same_hash(DATA/f,h)
    for f,h in audit["source_sha256"].items():
        same_hash(PROJECT/f,h)
    trajectories = [verify_run(out,s,g) for s in SEEDS for g in GROUPS[1:]]
    bn = read_csv(out/"bn_statistics.csv")
    assert len(bn)==6480 and all(int(r["tracked_batches"])==252*int(r["epoch"]) and r["finite"]=="True"
                                  and r["nonnegative_variance"]=="True" and float(r["momentum"])==.01 for r in bn)
    rows = prepare_scores(out)
    table = {(r["protocol"],r["seed"],r["group"],r["epoch"],r["scope"]):r for r in rows}
    for r in rows:
        if r["scope"]!="ALL_VAL":
            continue
        src = read_json(Path(r["source"]))
        cm = np.asarray(json.loads(r["confusion_matrix"]))
        assert src["metrics"]["confusion_matrix"]==cm.tolist()
        iou = cm.diagonal()/(cm.sum(0)+cm.sum(1)-cm.diagonal())
        assert abs(r["foreground_miou"]-iou[1:].mean())<1e-14
    pairs = read_csv(out/"paired_improvement.csv")
    for x in pairs:
        values = []
        for side in ("reference","alternative"):
            es = x[side+"_epochs"].split("/")
            raw = [table[x["protocol"],int(x["seed"]),x[side+"_group"],int(e),x["scope"]][x["metric"]] for e in es]
            values.append(mean(raw) if None not in raw else None)
        if None in values:
            assert x["delta"]==""
        else:
            assert abs(float(x["delta"])-(values[1]-values[0]))<1e-12
    logs = read_csv(out/"checkpoint_manifest.csv")
    assert len(logs)==180
    for h in logs:
        same_hash(Path(h["checkpoint"]),h["sha256"])
    write_json(out/"verification_audit.json",dict(status="PASS",pairing=trajectories,shared_blocks=252,
         verified_new_steps=30240,all_weight_files=len(logs),planned_full_scene_evaluations=len(rows)//5,
         scoped_records=len(rows),pair_rows=len(pairs),bn_rows=len(bn),code_sha256=source_hashes()))
    manifest = []
    for kind,files in (("code",HERE.iterdir()),("experiment",out.rglob("*")),
                       ("C0_reference",[Path(h["checkpoint"]) for h in logs if h["group"]=="C0"])):
        for p in sorted(files):
            if p.is_file() and p.name!="artifact_manifest.csv":
                manifest.append(dict(kind=kind,path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
    csv_out(out/"artifact_manifest.csv",manifest)
    print("VERIFIED",len(manifest),"files",len(pairs),"pairs",out)


if __name__=="__main__":
    main(ROOT/sys.argv[1])
