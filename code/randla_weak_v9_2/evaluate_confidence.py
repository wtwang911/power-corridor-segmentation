"""使用 V9.0 的冻结整景推理接口，只对新权重执行前向。"""
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from runtime92 import (ROOT, old, CFG, SEEDS, PROJECT, frozen, read_json, read_csv, write_json, csv_out,
                       network_for, same_hash, sha, tensor_sha256, source_hashes)
import torch
from evaluate_checkpoints import FrozenBlocks, evaluate, configure, flat, scopes


def validate_weights(out):
    logs=read_csv(out/"training_history.csv")
    index={}
    for h in logs:
        s,g,e=int(h["seed"]),h["group"],int(h["epoch"])
        path=Path(h["checkpoint"])
        same_hash(path,h["sha256"])
        assert int(h["optimizer_steps"])==e*252
        if g in ("C1","C2"):
            # 历史 Adam 摘要含张量设备，加载原始 CPU step 和 CUDA 动量以复核。
            ck=torch.load(path,weights_only=True)
            assert ck["group"]==g and ck["seed"]==s and ck["epoch"]==e and ck["optimizer_steps"]==e*252
            assert ck["label_variant"]=="V7-B" and ck["momentum"]==.01
            assert ck["config"]["class_weights"] is None and ck["config"]["weight_policy"]==g
            assert tensor_sha256(ck["model"].items())==h["state_sha256"]
            opt=ck["optimizer"]
            assert old.optimizer_hash(SimpleNamespace(state_dict=lambda:opt))==h["adam_sha256"]
            assert len(opt["state"])==len(opt["param_groups"][0]["params"])>0
            assert all(int(x["step"])==252*e for x in opt["state"].values())
            assert all(torch.isfinite(t).all() for x in opt["state"].values() for t in x.values())
        index[s,g,e]=h
    assert len(logs)==len(index)==180
    csv_out(out/"checkpoint_manifest.csv",logs)
    return index


def run(out):
    assert read_json(out/"training_status.json")["status"]=="PASS"
    cfg=read_json(out/"config.json")
    assert cfg["experiment"]==CFG
    same_hash(out/"confidence_audit.json",cfg["confidence_audit_sha256"])
    for name,digest in cfg["imports"].items():
        same_hash(PROJECT/name,digest)
    same_hash(out/"baseline_run_reference.json",cfg["baseline_sha256"])
    source=read_json(out/"baseline_run_reference.json")
    ref=source["reference"]
    network=network_for(ref)
    index=validate_weights(out)
    print("CHECKPOINTS_PASS",flush=True)
    timings=[]; plans={}
    for p in ("G2","G0"):
        epochs=CFG["epochs_"+p.lower()]
        name="epoch_metrics_"+p.lower()+".csv"
        same_hash(frozen(name),source["files"][name])
        rows=[]
        # 历史 C0 只读取冻结的验证结果，保留原文件路径并从混淆矩阵重算。
        for r in read_csv(frozen(name)):
            if r["group"]!="L0":
                continue
            s,e=int(r["seed"]),int(r["epoch"])
            assert s in SEEDS and e in epochs
            row=flat(p,e,s,"C0",r["scope"],json.loads(r["confusion_matrix"]),r["source"])
            for k,v in row.items():
                if k not in ("source","protocol","scope","group","confusion_matrix"):
                    assert r[k]=="" if v is None else float(r[k])==v
            rows.append(row)
        assert len(rows)==3*len(epochs)*5
        start=time.perf_counter()
        plan=FrozenBlocks(ref,p,cache_cpu=True)
        historical=read_json(frozen("baseline_reproduction.json"))["plans"][p]["scenes"]
        assert plan.audit==historical
        with ThreadPoolExecutor(4) as pool:
            for sid,(_,idx,*_) in plan.scenes.items():
                for _ in pool.map(lambda i:plan.inputs(sid,i),range(len(idx))):
                    pass
        assert len(plan.cache)==plan.expected
        plans[p]=dict(scenes=plan.audit,blocks=plan.expected,seconds=time.perf_counter()-start)
        print("PLAN_READY",p,plan.expected,flush=True)
        for s in SEEDS:
            models={}
            for g in ("C1","C2"):
                for e in epochs:
                    h=index[s,g,e]
                    ck=torch.load(h["checkpoint"],map_location="cpu",weights_only=True)
                    net=network(SimpleNamespace(**ref["protocol"]["model"])).cuda()
                    configure(net,.01)
                    net.load_state_dict(ck["model"],strict=True)
                    models[g,e]=("XYZ",net)
            scores,audit=evaluate(plan,models,use_graph=True)
            hashes=audit.pop("state_hashes")
            timings.append(dict(protocol=p,seed=s,models=len(models),**audit))
            for (g,e),metrics in scores.items():
                h=index[s,g,e]
                assert all(h[k]==v for k,v in hashes[g,e].items())
                dest=out/f"seed_{s}"/g/f"{p}_epoch_{e:03}.json"
                write_json(dest,dict(metrics=metrics,weight=h["checkpoint"],sha256=h["sha256"],state=hashes[g,e]))
                for scope,r in scopes(metrics).items():
                    rows.append(flat(p,e,s,g,scope,r["confusion_matrix"],str(dest)))
            csv_out(out/name,rows)
            csv_out(out/"inference_resources.csv",timings)
            print("VALIDATION_PASS",p,s,round(audit["seconds"],1),flush=True)
            del models,net,ck
            gc.collect()
            torch.cuda.empty_cache()
        assert len(rows)==9*len(epochs)*5
        plan.cache.clear()
        del plan
        gc.collect()
    write_json(out/"evaluation_audit.json",dict(status="PASS",new_g2=48,new_g0=30,reused_g2=24,reused_g0=15,
        C0_metrics_recomputed=True,model_and_bn_unchanged=True,plans=plans,code_sha256=source_hashes(),
        graph_vs_eager_probes=sum(t["graph_replay_vs_eager_probes"] for t in timings),
        command=[sys.executable,"-Bu",*sys.argv]))
    print("EVAL_PASS",out,flush=True)


if __name__=="__main__":
    run(ROOT/sys.argv[1])
