"""复核权重、优化器步数、监督点次、配对顺序及验证混淆矩阵。"""
import sys
import json
from pathlib import Path
from runtime91 import (CFG, ROOT, SAVED, DATA, HERE, PROJECT, SEEDS, E, frozen, read_json,
                       read_csv, write_json, same_hash, sha, csv_out, source_hashes)
from compare_weighted import prepare_scores
import numpy as np


def check_trajectory(out,seed):
    w0=SAVED/f"seed_{seed}"/"L0"
    w1=out/f"seed_{seed}"/"W1"
    original=read_csv(w0/"steps.csv")
    current=read_csv(w1/"steps.csv")
    assert len(current)==len(original)==5040
    for x,y in zip(original,current):
        assert all(x[k]==y[k] for k in ("epoch","step","scene","block"))
    hist=read_csv(w1/"history.csv")
    assert len(hist)==E
    for i,h in enumerate(hist):
        same_hash(Path(h["checkpoint"]),h["sha256"])
        assert int(h["optimizer_steps"])==252*(i+1)
        a=current[i*252:(i+1)*252]
        assert float(h["train_loss"])==np.mean([float(r["loss"]) for r in a])
        assert np.isfinite([float(r["gradient_l2"]) for r in a]).all()
    init=read_json(out/"initial_state_audit.json")[str(seed)]
    assert all(init[k]==init["W0"][k] for k in ("model","adam"))
    return dict(seed=seed,model=init["model"],steps=5040,order_exact=True,weights=20)


def main(out):
    cfg=read_json(out/"config.json")
    assert read_json(out/"result.json")["status"]==read_json(out/"loss_unit_test.json")["status"]=="PASS"
    for name,h in cfg["imports"].items():
        same_hash(PROJECT/name,h)
    for name in ("config","evaluation_audit","result"):
        for f,h in read_json(out/(name+".json"))["code_sha256"].items():
            same_hash(HERE/f,h)
    for name,h in read_json(out/"baseline_run_reference.json")["files"].items():
        same_hash(frozen(name),h)
    audit=read_json(out/"class_weight_audit.json")
    for name,h in audit["fixed_files"].items():
        same_hash(DATA/name,h)
    assert np.array_equal(np.sqrt(audit["events"][0]/np.asarray(audit["events"][:3])),audit["weights_fp64"])
    pairing=[check_trajectory(out,s) for s in SEEDS]
    bn=read_csv(out/"bn_statistics.csv")
    assert len(bn)==4320 and all(int(r["tracked_batches"])==252*int(r["epoch"]) and r["finite"]=="True"
                                 and r["nonnegative_variance"]=="True" and float(r["momentum"])==.01 for r in bn)
    evals=prepare_scores(out)
    values={(x["protocol"],x["seed"],x["group"],x["epoch"],x["scope"]):x for x in evals}
    for r in evals:
        if r["scope"]!="ALL_VAL":
            continue
        src=read_json(Path(r["source"]))
        cm=np.asarray(json.loads(r["confusion_matrix"]))
        assert src["metrics"]["confusion_matrix"]==cm.tolist()
        iou=cm.diagonal()/(cm.sum(0)+cm.sum(1)-cm.diagonal())
        assert np.isclose(r["foreground_miou"],iou[1:].mean(),rtol=0,atol=1e-14)
    fixed=[x for x in read_csv(out/"paired_improvement.csv") if x["epoch"].isdigit()]
    for x in fixed:
        a,b=[values[x["protocol"],int(x["seed"]),g,int(x["epoch"]),x["scope"]][x["metric"]] for g in ["W0","W1"]]
        assert (x["delta"]=="" if None in (a,b) else float(x["delta"])==b-a)
    write_json(out/"verification_audit.json",dict(status="PASS",pairing=pairing,shared_blocks=252,
        verified_raw_steps=15120,all_weight_files=120,planned_full_scene_evaluations=78,scoped_records=len(evals),
        paired_fixed_rows=len(fixed),bn_rows=len(bn),source_sha256=source_hashes()))
    files=[]
    dest=out/"artifact_manifest.csv"
    for root,kind in ((HERE,"code"),(out,"experiment")):
        for f in sorted(root.rglob("*")):
            if f.is_file() and f!=dest and "__pycache__" not in f.parts:
                files.append(dict(kind=kind,path=str(f),bytes=f.stat().st_size,sha256=sha(f)))
    for row in read_json(out/"baseline_run_reference.json")["weights"]:
        f=Path(row["checkpoint"])
        same_hash(f,row["sha256"])
        files.append(dict(kind="W0_reference",path=str(f),bytes=f.stat().st_size,sha256=row["sha256"]))
    csv_out(dest,files)
    print("AUDIT_PASS",len(files))


if __name__=="__main__":
    main(ROOT/sys.argv[1])
