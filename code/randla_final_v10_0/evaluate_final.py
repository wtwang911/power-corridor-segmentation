"""复用历史单块预测与整景唯一归属，额外旁路保存 G2 原始点序结果供公平性审计。"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import gc
import json
import sys
import time
import numpy as np
from runtime10 import (CFG, PROJECT, HERE, SEEDS, SCENES, SCOPES, TAG74, Path, archived, prior_rows, verify_weight,
                       network_for, network_factory, geometry, FrozenBlocks, sources, read_csv, csv_out,
                       write_json, read_json, same_hash, sha, torch, run_dir)
from evaluate_geometry_long import load_net
from evaluate_checkpoints import flat, scopes
import epoch_evaluation as engine


def verify(out,ref):
    assert read_json(out/"training_status.json")["status"]=="PASS"
    c = read_json(out/"config.json")
    assert c["experiment"]==CFG
    for root,files in ((HERE,c["code_sha256"]),(PROJECT,c["imports"])):
        for name,h in files.items():
            same_hash(root/name,h)
    rows = read_csv(out/"training_history.csv")
    order = read_json(out/"baseline_run_reference.json")["order_sha256"]
    table = {}
    for r in rows:
        key = r["group"],int(r["seed"]),int(r["epoch"])
        verify_weight(r,ref["protocol"],order)
        table[key] = r
    assert len(rows)==len(table)==300
    csv_out(out/"checkpoint_manifest.csv",rows)
    return table


def make_plan(ref,p,out):
    plan = FrozenBlocks(ref,p,cache_cpu=True)
    assert plan.audit==read_json(out/"feature_alignment_audit.json")["plans"][p]
    with ThreadPoolExecutor(4) as pool:
        for sid,(_,rows,*_) in plan.scenes.items():
            for _ in pool.map(lambda i:plan.inputs(sid,i),range(len(rows))):
                pass
    assert len(plan.cache)==plan.expected
    return plan


def predict(plan,models,geo,folder):
    # 只读截取已按原索引回写的点级输出。混淆矩阵仍由原函数计算，不改变输入或类别。
    records = []
    original = engine.confusion
    keys = list(models)
    def record(y,pred):
        cm = original(y,pred)
        sid = SCENES[len(records)//len(keys)]
        g,s,e = keys[len(records)%len(keys)]
        assert len(pred)==len(plan.scenes[sid][0]) and pred.dtype==np.uint8
        path = folder/f"{g}_{s}_{e:03}_{sid}.npy"
        with path.open("xb") as stream:
            np.save(stream,pred,allow_pickle=False)
        records.append(dict(group=g,seed=s,epoch=e,scene=sid,path=str(path),sha256=sha(path),points=len(pred)))
        return cm
    if folder is None:
        results,health = engine.evaluate(plan,models,geometry=geo,use_graph=True)
    else:
        with patch.object(engine,"confusion",record):
            results,health = engine.evaluate(plan,models,geometry=geo,use_graph=True)
        assert len(records)==len(SCENES)*len(keys)
    return results,health,records


def load_models(factory,ref,index,keys):
    result = {}
    expanded = network_factory(factory,21)
    for key in keys:
        row = index[key]
        same_hash(Path(row["checkpoint"]),row["sha256"])
        f2 = key[0] in ("A3","A4")
        result[key] = ("F2" if f2 else "F0",load_net(expanded if f2 else factory,ref,row["checkpoint"]))
    return result


def reuse_scores(p,index):
    rows = []
    for r in prior_rows("epoch_metrics_"+p.lower()):
        s,g,e = int(r["seed"]),r["group"],int(r["epoch"])
        sc = r["scope"]
        assert sc in SCOPES and r["protocol"]==p and e in CFG["epochs_"+p.lower()]
        h = index[g,s,e]
        src = read_json(Path(r["source"]))
        assert src["sha256"]==h["sha256"] and src["weight"]==h["checkpoint"]
        cm = scopes(src["metrics"])[sc]["confusion_matrix"]
        assert cm==json.loads(r["confusion_matrix"])
        fresh = flat(p,e,s,g,sc,cm,r["source"])
        for k,v in fresh.items():
            if k not in ("protocol","group","scope","source","confusion_matrix"):
                assert r[k]=="" if v is None else float(r[k])==v
        rows.append(fresh)
    assert len(rows)==len(CFG["epochs_"+p.lower()])*45
    return rows


def run(out):
    ref = read_json(out/"baseline_run_reference.json")["reference"]
    factory = network_for(ref)
    index = verify(out,ref)
    checks = read_json(out/"training_reproduction.json")
    assert len(checks)==15 and all(all(t["exact"].values()) for t in checks)
    report = dict(status="RUNNING",training=checks,validation=[],plans={},weights=300,
                  P0_note="前五轮核对全部模型与逐步轨迹。V7.4 RAW 只在 G0 公共评价轮 1、5 复核矩阵。")
    print("CHECKPOINTS_PASS",len(index),flush=True)
    geo = geometry()
    timings,points = [],[]
    for p in ("G0","G2"):
        epochs = CFG["epochs_"+p.lower()]
        dest = out/("epoch_metrics_"+p.lower()+".csv")
        directory = None
        if p=="G2":
            directory = PROJECT/"data/processed/inference_v10_0"/out.name
            directory.mkdir(parents=True)
        rows = reuse_scores(p,index)
        start = time.perf_counter()
        plan = make_plan(ref,p,out)
        report["plans"][p] = dict(scenes=plan.audit,blocks=plan.expected,seconds=time.perf_counter()-start)
        print("PLAN_READY",p,plan.expected,flush=True)
        for s in SEEDS:
            keys = [(g,s,e) for g in ("A0","A4") for e in epochs]
            nets = load_models(factory,ref,index,keys)
            results,health,files = predict(plan,nets,geo,directory)
            points.extend(files)
            hashes = health.pop("state_hashes")
            timings.append(dict(protocol=p,seed=s,models=len(nets),**health))
            for key,metrics in results.items():
                g,_,e = key
                h = index[key]
                assert all(h[k]==v for k,v in hashes[key].items())
                path = out/f"seed_{s}"/g/f"{p}_epoch_{e:03}.json"
                write_json(path,dict(metrics=metrics,weight=h["checkpoint"],sha256=h["sha256"],state=hashes[key]))
                for sc,t in scopes(metrics).items():
                    cm = t["confusion_matrix"]
                    if g=="A0" and p=="G0" and e<=5:
                        prev = Path(ref["baseline"])/f"seed_{s}/P0/validation_epoch_{e:03}.json"
                        old = scopes(read_json(archived(prev,TAG74)))[sc]["confusion_matrix"]
                        report["validation"].append(dict(seed=s,epoch=e,scope=sc,current=cm,historical=old,exact=cm==old))
                        if cm!=old:
                            report["status"]="FAIL"
                            write_json(out/"baseline_reproduction.json",report)
                            raise RuntimeError(f"历史 G0 不一致 {s} {e} {sc}")
                    rows.append(flat(p,e,s,g,sc,cm,str(path)))
            assert len(rows)==len({(r["seed"],r["group"],r["epoch"],r["scope"]) for r in rows})
            csv_out(dest,rows)
            csv_out(out/"inference_resources.csv",timings)
            if points:
                csv_out(out/"g2_point_manifest.csv",points)
            write_json(out/"baseline_reproduction.json",report)
            print("EVAL_PASS",p,s,round(health["seconds"],2),flush=True)
            del nets
            gc.collect()
            torch.cuda.empty_cache()
        assert len(rows)==75*len(epochs)
        plan.cache.clear()
        del plan
        gc.collect()
    assert len(points)==144 and len(report["validation"])==30
    report.update(status="PASS",model_and_bn_unchanged=True,new_g2=48,new_g0=30,reused_g2=72,reused_g0=45,
                  command=[sys.executable,"-Bu",*sys.argv],code_sha256=sources())
    write_json(out/"baseline_reproduction.json",report)
    print("EVALUATION_PASS",out,flush=True)


if __name__=="__main__":
    run(run_dir(sys.argv[1]))
