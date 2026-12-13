"""统计 S0 每个块的置信度组成和三种损失的实际系数。"""
import numpy as np
from runtime92 import GROUPS, CLASSES, csv_out
from confidence_weighted_loss import weights


def audit_blocks(out, blocks, sources):
    data = [b["labels_by_version"]["V7-B"] for b in blocks]
    labels, conf, source = (np.stack([d[k] for d in data]) for k in ("labels","confidence","provenance"))
    matrix = {g:np.stack([weights(y,c,g) for y,c in zip(labels,conf)]) for g in GROUPS}
    rows, stats = [], []
    for i,b in enumerate(blocks):
        y,c = labels[i],conf[i]
        r = dict(scene=b["scene"],block=b["block"],valid=int((y!=255).sum()),positive=int((c>0).sum()),
                 ignore=int((y==255).sum()))
        for k,name in enumerate(CLASSES):
            r[name+"_half"] = int(((y==k)&(c==.5)).sum())
            r[name+"_one"] = int(((y==k)&(c==1)).sum())
            r[name+"_mixed"] = int(np.unique(c[y==k]).size>1)
            for g in GROUPS:
                r[name+"_"+g+"_mass"] = float(matrix[g][i,y==k].sum(dtype=np.float64))
        for j in sources:
            r[f"source_{j}"] = int((source[i]==j).sum())
        for g in GROUPS:
            w = matrix[g][i,y!=255]
            r[g+"_changes_loss_weights"] = int(np.ptp(w)>0)
        rows.append(r)
    csv_out(out/"block_confidence_audit.csv",rows)
    masks = [(str(j),name,source==j) for j,name in sources.items() if j!=255]
    masks.extend(("class",name,labels==k) for k,name in enumerate(CLASSES))
    for g,mat in matrix.items():
        block_total = mat.sum(1,dtype=np.float64)
        for key,name,mask in masks:
            w = mat[mask].astype(np.float64)
            if not len(w):
                continue
            stats.append(dict(group=g,source=key,name=name,events=len(w),minimum=w.min(),mean=w.mean(),
                              maximum=w.max(),total=w.sum(),changed_vs_one=int((w!=1).sum()),
                              mean_block_share=((mat*mask).sum(1,dtype=np.float64)/block_total).mean()))
    csv_out(out/"weight_distribution.csv",stats)
    errors = [abs(r[name+"_C2_mass"]-r[name+"_C0_mass"]) for r in rows for name in CLASSES]
    assert max(errors)<.0003
    info = dict(blocks=len(rows),mixed={name:sum(r[name+"_mixed"] for r in rows) for name in CLASSES},
                no_supervision=sum(not r["valid"] for r in rows),no_positive=sum(not r["positive"] for r in rows),
                active={g:sum(r[g+"_changes_loss_weights"] for r in rows) for g in GROUPS},
                max_fp32_mass_error=max(errors),events_by_source=np.bincount(source.ravel(),minlength=256))
    return matrix, info
