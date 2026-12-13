"""在冻结 G2/G0 上评价 M1。历史 G0 的额外回放不进入正式比较。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import gc
import json
import sys
import time
from runtime93 import (CFG, PROJECT, SEEDS, SCOPES, HERE, V80, old, network_for, network_factory,
                       geometry, FrozenBlocks, sources, past_scores, frozen, read_csv, csv_out,
                       write_json, read_json, same_hash, sha, tensor_sha256, run_dir)
from evaluate_checkpoints import evaluate, configure, flat, scopes
import torch


def verify_models(out):
    assert read_json(out/"training_status.json")["status"]=="PASS"
    c = read_json(out/"config.json")
    assert c["experiment"]==CFG
    for root,files in ((HERE,c["code_sha256"]),(PROJECT,c["imports"]),(out,c["audit_hashes"])):
        for name,h in files.items():
            same_hash(root/name,h)
    rows = read_csv(out/"training_history.csv")
    table = {}
    for r in rows:
        g,s,e = r["group"],int(r["seed"]),int(r["epoch"])
        path = Path(r["checkpoint"])
        same_hash(path,r["sha256"])
        # Adam 摘要含设备信息，恢复文件中原有设备后进行只读比对。
        ck = torch.load(path,weights_only=True)
        assert (ck["epoch"],ck["seed"],ck["group"])==(e,s,"M1" if g=="M1" else "L0")
        assert ck["label_variant"]=="V7-B" and ck["momentum"]==.01
        assert ck["optimizer_steps"]==e*252==int(r["optimizer_steps"])
        assert ck["config"]["class_weights"] is None and not ck["config"]["dynamic_sampling"]
        if g=="M1":
            assert ck["config"]==dict(c["protocol_M1"],seed=s)
        assert tensor_sha256(ck["model"].items())==r["state_sha256"]
        opt = ck["optimizer"]
        assert len(opt["state"])==len(opt["param_groups"][0]["params"])>0
        assert all(int(v["step"])==252*e for v in opt["state"].values())
        assert all(torch.isfinite(t).all() for v in opt["state"].values() for t in v.values())
        assert old.optimizer_hash(SimpleNamespace(state_dict=lambda:opt))==r["adam_sha256"]
        table[g,s,e] = r
    assert len(table)==len(rows)==120
    csv_out(out/"checkpoint_manifest.csv",rows)
    return table


def load_net(factory,ref,path):
    state = torch.load(path,map_location="cpu",weights_only=True)
    net = factory(SimpleNamespace(**ref["protocol"]["model"])).cuda()
    configure(net,.01)
    net.load_state_dict(state["model"],strict=True)
    return net


def run(out):
    stored = read_json(out/"baseline_run_reference.json")
    ref = stored["reference"]
    factory = network_factory(network_for(ref),21)
    index = verify_models(out)
    print("CHECKPOINTS_PASS",flush=True)
    checks = read_json(out/"training_reproduction.json")
    assert len(checks)==15 and all(all(t["exact"].values()) for t in checks)
    report = dict(status="RUNNING",training=checks,evaluation=[],plans={},M0_reused=True,
                  G0_note="第 2 至 4 轮仅回放与 M1 同状态的历史 F2。正式 M1 只按预设轮比较。")
    geo = geometry()
    timings = []
    for p in ("G2","G0"):
        start = time.perf_counter()
        epochs = CFG["epochs_"+p.lower()]
        fname = "epoch_metrics_"+p.lower()+".csv"
        plan = FrozenBlocks(ref,p,cache_cpu=True)
        assert plan.audit==read_json(out/"feature_alignment_audit.json")["plans"][p]
        with ThreadPoolExecutor(4) as pool:
            for sid,(_,rows,*_) in plan.scenes.items():
                for _ in pool.map(lambda i:plan.inputs(sid,i),range(len(rows))):
                    pass
        assert len(plan.cache)==plan.expected
        report["plans"][p] = dict(scenes=plan.audit,blocks=plan.expected,seconds=time.perf_counter()-start)
        print("PLAN_READY",p,plan.expected,flush=True)
        scores = []
        for r in read_csv(frozen(fname)):
            if r["group"]!="L0":
                continue
            s,e = int(r["seed"]),int(r["epoch"])
            row = flat(p,e,s,"M0",r["scope"],json.loads(r["confusion_matrix"]),r["source"])
            for k,v in row.items():
                if k not in ("source","protocol","scope","group","confusion_matrix"):
                    assert r[k]=="" if v is None else float(r[k])==v
            scores.append(row)
        assert len(scores)==len(epochs)*15
        history = {(int(r["seed"]),int(r["epoch"]),r["scope"]):json.loads(r["confusion_matrix"])
                   for r in read_csv(past_scores(p)) if r["group"]=="F2"}
        assert len(history)==75
        for s in SEEDS:
            for role,selection in (("M1",epochs),("F2_audit_only",[2,3,4] if p=="G0" else [])):
                if not selection:
                    continue
                models = {}
                for e in selection:
                    path = index["M1",s,e]["checkpoint"]
                    if role!="M1":
                        record, = [x for x in checks if x["seed"]==s and x["epoch"]==e]
                        path = record["reference"]
                        same_hash(Path(path),record["sha256"])
                    models[e] = ("F2",load_net(factory,ref,path))
                results,health = evaluate(plan,models,geometry=geo,use_graph=True)
                hashes = health.pop("state_hashes")
                timings.append(dict(protocol=p,seed=s,role=role,models=len(models),**health))
                for e,metrics in results.items():
                    h = index["M1",s,e]
                    assert all(h[k]==v for k,v in hashes[e].items())
                    dest = out/f"seed_{s}/M1"/f"{p}_epoch_{e:03}.json"
                    if role=="M1":
                        write_json(dest,dict(metrics=metrics,weight=h["checkpoint"],sha256=h["sha256"],state=hashes[e]))
                    for scope,r in scopes(metrics).items():
                        cm = r["confusion_matrix"]
                        if e<=5:
                            prior = history[s,e,scope]
                            report["evaluation"].append(dict(protocol=p,seed=s,epoch=e,scope=scope,role=role,
                                current=cm,historical=prior,identical=cm==prior,model_sha256=hashes[e]["state_sha256"]))
                            if cm!=prior:
                                report["status"]="FAIL"
                                write_json(out/"baseline_reproduction.json",report)
                                raise RuntimeError(f"历史矩阵差异 {p} {s} {e} {scope}")
                        if role=="M1":
                            scores.append(flat(p,e,s,"M1",scope,cm,str(dest)))
                csv_out(out/fname,scores)
                csv_out(out/"inference_resources.csv",timings)
                write_json(out/"baseline_reproduction.json",report)
                print("VALIDATION_PASS",p,s,role,round(health["seconds"],2),flush=True)
                del models
                gc.collect()
                torch.cuda.empty_cache()
        assert len(scores)==30*len(epochs)
        plan.cache.clear()
        del plan
        gc.collect()
    assert len(report["evaluation"])==150
    report.update(status="PASS",model_and_bn_unchanged=True,new_g2=24,new_g0=15,F2_G0_replay=9,
                  code_sha256=sources(),command=[sys.executable,"-Bu",*sys.argv])
    write_json(out/"baseline_reproduction.json",report)
    print("EVAL_PASS",out,flush=True)


if __name__=="__main__":
    run(run_dir(sys.argv[1]))
