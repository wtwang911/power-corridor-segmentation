"""只读复核实际训练顺序、点次和评价归属，并索引已完成的实验文件。"""
import json
import sys
from pathlib import Path
import numpy as np
from runtime90 import (HERE, SEEDS, GROUPS, E, CFG, SCENES, read_csv, read_json,
                       write_json, same_hash, sha, csv_out, resolve)


def check_training(out,seed,group):
    root=out/f"seed_{seed}"/group
    order=read_json(out/"sampling_order.json")[str(seed)]
    slots=[(sid,j) for sid in read_json(out/"config.json")["training_scenes"] for j in range(12)]
    steps=read_csv(root/"steps.csv")
    hist=read_csv(root/"history.csv")
    assert len(hist)==E and len(steps)==5040
    for i,h in enumerate(hist):
        rows=steps[i*252:(i+1)*252]
        assert [(x["scene"],int(x["block"])) for x in rows]==[slots[j] for j in order[i]]
        assert sorted(order[i])==list(range(252))
        assert float(h["train_loss"])==np.mean([float(r["loss"]) for r in rows])
        assert np.isfinite([float(r["gradient_l2"]) for r in rows]).all()
        same_hash(Path(h["checkpoint"]),h["sha256"])
    return read_json(root/"initial.json")


def verify(out,data):
    assert read_json(out/"result.json")["status"]=="PASS"
    plan=read_json(out/"sampling_plan_audit.json")
    for seed in SEEDS:
        a,b=[check_training(out,seed,g) for g in GROUPS]
        assert all(a[k]==b[k] for k in ("seed","model","order","adam"))
    events=read_csv(out/"sampling_exposure_by_epoch.csv")
    counts=read_csv(out/"cumulative_unique_coverage.csv")
    for seed in SEEDS:
        for g in GROUPS:
            samples=0
            for e in range(1,E+1):
                matches=lambda r:(int(r["seed"]),r["group"],int(r["epoch"]))==(seed,g,e)
                t,=filter(matches,events)
                u,=filter(matches,counts)
                samples+=sum(int(t[c+"_point_events"]) for c in ("background","tower","line","ignore"))
                n=sum(int(u[c+"_cumulative_unique"]) for c in ("background","tower","line","ignore"))
                assert n==int(u["cumulative_unique_points"])<=samples==int(u["cumulative_point_events"])==e*252*4096
    for p in ("G0","G2"):
        rows=read_csv(out/f"epoch_metrics_{p.lower()}.csv")
        for seed in SEEDS:
            for g in GROUPS:
                for e in CFG["epochs_"+p.lower()]:
                    cms={r["scope"]:np.array(json.loads(r["confusion_matrix"])) for r in rows
                         if (int(r["seed"]),r["group"],int(r["epoch"]))==(seed,g,e)}
                    assert np.array_equal(cms["1116"]+cms["2428"],cms["TOPOLOGY_DEV"])
                    assert np.array_equal(cms["0923"]+cms["TOPOLOGY_DEV"],cms["ALL_VAL"])
                    assert cms["ALL_VAL"].sum()==6511006
    for path,h in plan["files"].items():
        same_hash(data/path,h)
    write_json(out/"verification_audit.json",dict(status="PASS",seed_pairs=3,optimizer_steps=30240,
             verified_checkpoint_sha256=120,plans_verified=84,supervision_event_totals_verified=120,
             full_scene_confusions_verified=78,ordered_slots_verified=30240,
             source_sha256=sha(Path(__file__)),scenes=SCENES))
    # 清单列出代码、采样计划和运行产物，只排除清单本身。
    files=[]
    manifest=out/"artifact_manifest.csv"
    for base,kind in ((HERE,"source"),(out,"experiment"),(data,"plan")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path!=manifest and "__pycache__" not in path.parts:
                files.append(dict(kind=kind,path=str(path),bytes=path.stat().st_size,sha256=sha(path)))
    csv_out(manifest,files)
    print("AUDIT_PASS",len(files),flush=True)


if __name__=="__main__":
    verify(*resolve(sys.argv[1]))

