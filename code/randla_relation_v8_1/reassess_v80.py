"""补评 V8.0 的 G2 第 1 至 4 轮，复用原末轮。"""
import argparse
import sys
import time
import traceback
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch

from runtime81 import CFG81, R_OUT, V80, SCENES, SCOPES, SEEDS, read_json, read_csv, csv_out, reference, write_json
from runtime81 import network_for, same_hash, sha, sources
from epoch_evaluation import FrozenBlocks, evaluate
from feature_cache import Geometry
from model_adapter import network_factory
from compare_results_v8 import flat, scopes
from common import configure


def run(out,ref,weights,graph):
    proto=ref["protocol"]
    net=network_for(ref)
    geometry=Geometry(V80,read_json(V80/"config.json")["training_scenes"]+SCENES)
    plan=FrozenBlocks(ref,"G2",cache_cpu=False)
    write_json(out/"config.json",dict(protocol=proto,baseline=str(V80),actual_command=[sys.executable,"-B",*sys.argv],
             plan=plan.audit,checkpoints=weights,code_sha256=sources(),new_epochs=[1,2,3,4],reused_epochs=[5],
             optimizer_updates=0,uses_n2=False,uses_test=False,normalization_sha256=sha(V80/"normalization_parameters.json")))
    rows=[]
    resources=[]
    for epochs in ((1,2),(3,4)):
        models={}
        files={}
        for r in weights:
            e=int(r["epoch"])
            if e not in epochs:
                continue
            g=r["group"]
            seed=int(r["seed"])
            path=V80/r["path"] if not r["path"].startswith("/") else __import__("pathlib").Path(r["path"])
            same_hash(path,r["sha256"])
            width={"F0":3,"F1":9,"F2":21}[g]
            model=network_factory(net,width)(SimpleNamespace(**proto["model"])).cuda()
            configure(model,CFG81["bn_momentum"])
            w=torch.load(path,map_location="cpu",weights_only=True)
            assert w["epoch"]==e and w["optimizer_steps"]==252*e
            model.load_state_dict(w["model"],strict=True)
            models[(seed,g,e)]=(g,model)
            files[(seed,g,e)]=(path,r["sha256"])
        assert len(models)==18
        result,audit=evaluate(plan,models,geometry,use_graph=graph)
        hashes=audit.pop("state_hashes")
        resources.append(dict(epochs=list(epochs),models=len(models),**audit))
        for (seed,g,e),record in sorted(result.items()):
            path,digest=files[(seed,g,e)]
            same_hash(path,digest)
            dest=out/f"seed_{seed}_{g}_epoch_{e:03}.json"
            write_json(dest,dict(metrics=record,state=hashes[(seed,g,e)],weight=str(path),weight_sha256=digest))
            for scope,sc in scopes(record).items():
                rows.append(flat("G2",e,seed,g,scope,sc["confusion_matrix"],str(dest)))
        write_json(out/"resource_statistics.json",resources)
        write_json(out/"progress.json",dict(new_evaluations=len(rows)//5,resources=resources,status="RUNNING"))
        del models
        torch.cuda.empty_cache()
        print("V80_R_EPOCHS_PASS",epochs,flush=True)
    for q in read_csv(V80/"final_metrics_g2.csv"):
        assert int(q["epoch"])==5
        import json
        rows.append(flat("G2",5,int(q["seed"]),q["group"],q["scope"],json.loads(q["confusion_matrix"]),q["source"]))
    assert len(rows)==225 and all(r["valid_points"]==6511006 for r in rows if r["scope"]=="ALL_VAL")
    csv_out(out/"epoch_metrics_g2.csv",rows)
    from comparison81 import comparisons
    comparisons(out,rows,("F0","F1","F2"),"V8.0-R · G2 逐轮补评",
                "新增第 1–4 轮 36 次评价，复用第 5 轮九次结果。主预算固定为第 5 轮，最佳轮仅为补充。")
    write_json(out/"result.json",dict(status="PASS",new_evaluations=36,reused_evaluations=9,epoch_metrics=len(rows),
               optimizer_updates=0,uses_n2=False,uses_test=False,code_sha256=sources(),seconds=sum(r["seconds"] for r in resources)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eager",action="store_true",help="仅在 GPU 不支持 CUDA Graph 时回退")
    args=p.parse_args()
    ref,weights=reference()
    out=R_OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("V80_R_RUN",out,flush=True)
    try:
        run(out,ref,weights,not args.eager)
        print("V80_R_PASS",out,flush=True)
    except Exception:
        write_json(out/"result.json",dict(status="FAIL",traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
