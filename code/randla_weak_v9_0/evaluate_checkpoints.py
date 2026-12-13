"""核实每份权重及 Adam 步数，再按预先登记的 G2、G0 轮次评价。"""
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from runtime90 import (CFG, E, SEEDS, GROUPS, OLD, TAG, SCOPES, PROJECT, archived, read_json, read_csv,
                       write_json, csv_out, sha, same_hash, resolve, network_for, tensor_sha256, source_hashes)
import torch
from common import configure
from epoch_evaluation import FrozenBlocks, evaluate
from compare_results_v8 import flat, scopes


def verify(out):
    assert read_json(out/"training_status.json")["status"]=="PASS"
    training=read_json(out/"training_config.json")
    same_hash(out/"sampling_plan_audit.json",training["plan_sha256"])
    for name,digest in training["reused_sources"].items():
        same_hash(PROJECT/name,digest)
    audit=read_json(out/"sampling_plan_audit.json")
    same_hash(out/"baseline_run_reference.json",audit["reference_sha256"])
    same_hash(out/"config.json",audit["config_sha256"])
    assert read_json(out/"config.json")["experiment"]==CFG
    logs=read_csv(out/"training_history.csv")
    info={}
    for r in logs:
        s,g,e=int(r["seed"]),r["group"],int(r["epoch"])
        f=Path(r["checkpoint"])
        assert f==out/f"seed_{s}"/g/f"epoch_{e:03}.pt"
        same_hash(f,r["sha256"])
        ck=torch.load(f,map_location="cpu",weights_only=True)
        assert ck["epoch"]==e and ck["seed"]==s and ck["group"]==g and ck["momentum"]==.01
        assert ck["label_variant"]=="V7-B" and ck["optimizer_steps"]==252*e
        assert ck["config"]["dynamic_sampling"]==(g=="L1")
        assert tensor_sha256(ck["model"].items())==r["state_sha256"]
        opt=ck["optimizer"]
        assert len(opt["state"])==len(opt["param_groups"][0]["params"])>0
        assert all(int(x["step"])==e*252 for x in opt["state"].values())
        assert all(torch.isfinite(t).all() for v in opt["state"].values() for t in v.values())
        info[s,g,e]=r
    assert len(logs)==len(info)==120
    checks=[]
    for seed in SEEDS:
        for group in GROUPS:
            checks.extend(read_json(out/f"seed_{seed}"/group/"reproduction.json"))
    assert len(checks)==18 and all(x["loss_exact"] and x["full_model_exact"] and x["adam_exact"] for x in checks)
    csv_out(out/"checkpoint_manifest.csv",logs)
    return info,dict(status="CHECKPOINTS_PASS",verified_weights=120,training=checks,validation=[])


def run(out):
    ref=read_json(out/"baseline_run_reference.json")["reference"]
    network=network_for(ref)
    info,proof=verify(out)
    write_json(out/"baseline_reproduction.json",proof)
    print("WEIGHTS_PASS",flush=True)
    timings=[]; all_plans={}
    for protocol in ("G2","G0"):
        start=time.perf_counter()
        epochs=CFG["epochs_"+protocol.lower()]
        previous=archived(OLD/("epoch_metrics_"+protocol.lower()+".csv"),TAG)
        old={(int(x["seed"]),int(x["epoch"]),x["scope"]):x for x in read_csv(previous) if x["group"]=="R0"}
        plan=FrozenBlocks(ref,protocol,cache_cpu=True)
        # 只缓存已有确定性分块的网络输入，同一时刻仅驻留一个协议。
        with ThreadPoolExecutor(4) as pool:
            for sid,(_,indices,*_) in plan.scenes.items():
                for _ in pool.map(lambda i:plan.inputs(sid,i),range(len(indices))):
                    pass
        assert len(plan.cache)==plan.expected
        all_plans[protocol]=dict(scenes=plan.audit,seconds=time.perf_counter()-start,reference=str(previous),sha256=sha(previous))
        print("PLAN_READY",protocol,plan.expected,flush=True)
        rows=[]
        for seed in SEEDS:
            models={}
            for g in GROUPS:
                for e in epochs:
                    path=info[seed,g,e]["checkpoint"]
                    ck=torch.load(path,map_location="cpu",weights_only=True)
                    net=network(SimpleNamespace(**ref["protocol"]["model"])).cuda()
                    configure(net,.01)
                    net.load_state_dict(ck["model"],strict=True)
                    models[g,e]=("XYZ",net)
            # 单块前向，不跨模型投票或混合；共用输入以减少重复 KNN 计算。
            result,audit=evaluate(plan,models,use_graph=True)
            hashes=audit.pop("state_hashes")
            timings.append(dict(protocol=protocol,seed=seed,models=len(models),**audit))
            for (g,e),record in result.items():
                h=info[seed,g,e]
                assert all(h[k]==v for k,v in hashes[g,e].items())
                path=out/f"seed_{seed}"/g/f"{protocol}_epoch_{e:03}.json"
                write_json(path,dict(metrics=record,weight=h["checkpoint"],sha256=h["sha256"],state=hashes[g,e]))
                for scope,score in scopes(record).items():
                    cm=score["confusion_matrix"]
                    row=flat(protocol,e,seed,g,scope,cm,str(path))
                    rows.append(row)
                    if e==1 or (g=="L0" and e<=5):
                        prior=old[seed,e,scope]
                        exact=cm==json.loads(prior["confusion_matrix"])
                        fields=[k for k in row if k not in ("source","group","protocol","scope","confusion_matrix")]
                        same=all((prior[k]=="" if row[k] is None else float(prior[k])==row[k]) for k in fields)
                        pair=(cm==scopes(result["L0",e])[scope]["confusion_matrix"]) if g=="L1" else None
                        proof["validation"].append(dict(protocol=protocol,seed=seed,group=g,epoch=e,scope=scope,
                                          historical_matrix_exact=exact,metrics_exact=same,l1_matches_l0=pair))
                        if not (exact and same and pair is not False):
                            proof.update(status="FAIL",actual=cm,historical=json.loads(prior["confusion_matrix"]))
                            write_json(out/"baseline_reproduction.json",proof)
                            raise ValueError(proof["validation"][-1])
            csv_out(out/("epoch_metrics_"+protocol.lower()+".csv"),rows)
            write_json(out/"baseline_reproduction.json",proof)
            csv_out(out/"inference_resources.csv",timings)
            print("VALIDATION_PASS",protocol,seed,round(audit["seconds"],1),flush=True)
            del models,net,ck
            gc.collect()
            torch.cuda.empty_cache()
        assert len(rows)==6*len(epochs)*len(SCOPES)
        plan.cache.clear()
        del plan
        gc.collect()
    assert len(proof["validation"])==135
    proof.update(status="PASS",plans=all_plans,source_sha256=source_hashes(),
                 command=[sys.executable,"-Bu",*sys.argv])
    write_json(out/"baseline_reproduction.json",proof)
    print("EVAL_PASS",out,flush=True)


if __name__=="__main__":
    run(resolve(sys.argv[1])[0])

