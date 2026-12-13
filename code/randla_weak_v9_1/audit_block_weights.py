"""按冻结块内的有效监督计数计算实际归一化权重占比，与预测结果无关。"""
import sys
import numpy as np
from runtime91 import (CLASSES, DATA, PROJECT, ROOT, read_json, write_json, csv_out, same_hash)


def run(out):
    config=read_json(out/"config.json")
    weights=read_json(out/"class_weight_audit.json")
    folder=PROJECT/config["protocol_W1"]["label_versions"]["V7-B"]
    stats=[]
    for sid,source in weights["input_hashes"].items():
        file=folder/f"{sid}_pseudo.npz"
        plan=DATA/"fixed"/f"{sid}.npz"
        same_hash(file,source["V7-B"])
        same_hash(plan,weights["fixed_files"][f"fixed/{sid}.npz"])
        with np.load(file,allow_pickle=False) as labels,np.load(plan,allow_pickle=False) as blocks:
            sampled=labels["pseudo_labels"][blocks["orig_idx"]]
        for i,y in enumerate(sampled):
            n=np.bincount(y,minlength=256)[:3]
            assert n.sum()>0
            mass=n*np.asarray(weights["weights_fp32"])
            stats.append(dict(scene=sid,block=i,classes=int(np.count_nonzero(n)),ignore=int((y==255).sum()),
              **{k:int(t) for k,t in zip(CLASSES,n)},
              **{f"W0_{k}":v for k,v in zip(CLASSES,n/n.sum())},
              **{f"W1_{k}":v for k,v in zip(CLASSES,mass/mass.sum())}))
    assert len(stats)==252 and [sum(r[k] for r in stats) for k in (*CLASSES,"ignore")]==weights["events"]
    csv_out(out/"block_weights.csv",stats)
    summary=dict(blocks=len(stats),single_class=sum(x["classes"]==1 for x in stats),
                 mixed=sum(x["classes"]>1 for x in stats),
                 description="各类别在块内归一化后占总监督权重的比例，再对 252 块等权平均。仅衡量权重分配，不衡量实际梯度。",
                 shares={g:{k:float(np.mean([x[f"{g}_{k}"] for x in stats])) for k in CLASSES} for g in ("W0","W1")})
    write_json(out/"block_weight_audit.json",summary)
    print(summary)


if __name__=="__main__":
    run(ROOT/sys.argv[1])
