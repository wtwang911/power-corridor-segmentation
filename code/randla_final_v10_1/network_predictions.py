"""G2 评价的原始点序输出。复用 A0、A4 本地文件，仅回放其余三组的已选模型。"""
from pathlib import Path
import sys
import gc

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"randla_final_v10_0"))
from runtime10 import (CFG, SEEDS, GROUPS, PROJECT, HIST, SCENES, read_json, write_json, read_csv, csv_out, sha,
                       same_hash, geometry, network_for, run_dir, torch)
from evaluate_final import make_plan, load_models, predict

ROOT = PROJECT/"experiments/randla_final_v10_1/geometry_network_comparison"
DATA = PROJECT/"data/processed/inference_v10_1"


def chosen(out):
    rows = read_csv(out/"epoch_metrics_g2.csv")
    result = []
    for g in GROUPS:
        for s in SEEDS:
            by_epoch = {int(r["epoch"]):float(r["foreground_miou"]) for r in rows
                        if r["group"]==g and int(r["seed"])==s and r["scope"]=="ALL_VAL"}
            assert sorted(by_epoch)==CFG["epochs_g2"]
            for label,e in (("epoch20",20),("scheduled_best",max(sorted(by_epoch),key=by_epoch.get))):
                result.append(dict(selection=label,group=g,seed=s,epoch=e,foreground_miou=by_epoch[e]))
    return result


def freeze_networks(out,dest,selection):
    ref = read_json(out/"baseline_run_reference.json")["reference"]
    factory = network_for(ref)
    wanted = {(r["group"],r["seed"],r["epoch"]) for r in selection}
    index = {(r["group"],int(r["seed"]),int(r["epoch"])):r for r in read_csv(out/"checkpoint_manifest.csv")}
    for key in wanted:
        r = index[key]
        same_hash(Path(r["checkpoint"]),r["sha256"])
    records = []
    for r in read_csv(out/"g2_point_manifest.csv"):
        key = (r["group"],int(r["seed"]),int(r["epoch"]))
        if key in wanted:
            assert key[0] not in HIST
            same_hash(Path(r["path"]),r["sha256"])
            records.append(dict(r,source="V10.0 G2",checkpoint_sha256=index[key]["sha256"]))
    path = DATA/dest.name
    path.mkdir(parents=True)
    plan = make_plan(ref,"G2",out)
    geo = geometry()
    replays = []
    for s in SEEDS:
        keys = sorted(k for k in wanted if k[0] in HIST and k[1]==s)
        models = load_models(factory,ref,index,keys)
        scores,health,files = predict(plan,models,geo,path)
        hashes = health.pop("state_hashes")
        for key,score in scores.items():
            r = index[key]
            assert all(r[k]==v for k,v in hashes[key].items())
            g,_,e = key
            prior = Path(r["checkpoint"]).parent/f"G2_epoch_{e:03}.json"
            before = read_json(prior)
            assert before["sha256"]==r["sha256"] and before["metrics"]==score
        for r in files:
            key = r["group"],s,r["epoch"]
            records.append(dict(r,source="historical G2 replay",checkpoint_sha256=index[key]["sha256"]))
        replays.append(dict(seed=s,keys=keys,exact=True,**health))
        print("G2_READ_ONLY",s,len(keys),health["seconds"],flush=True)
        del models
        gc.collect()
        torch.cuda.empty_cache()
    assert len(records)==3*len(wanted)
    assert {(r["group"],int(r["seed"]),int(r["epoch"]),r["scene"]) for r in records}=={
            (*key,sid) for key in wanted for sid in SCENES}
    csv_out(dest/"point_manifest.csv",records)
    write_json(dest/"network_reproduction.json",dict(status="PASS",unique_models=len(wanted),
               selections=selection,replays=replays,plan=plan.audit,model_and_bn_unchanged=True,local_replays=str(path)))
