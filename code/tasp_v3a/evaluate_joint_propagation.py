"""用完整预测核对三分类及 Ignore，分开计算新增标签和未赋标签的贡献。"""
import numpy as np
from evaluate_propagation import ratio,scores

LABELS=("background","tower","line","ignore")
CODES=(0,1,2,255)


def matrix(gt,pred):
    # 保留精标 Ignore 行和预测 Ignore 列，分类指标只取有效精标前三行。
    assert np.isin(gt,CODES).all() and np.isin(pred,CODES).all()
    pair=4*np.minimum(gt,3).astype(np.int32)+np.minimum(pred,3)
    return np.bincount(pair,minlength=16).reshape(4,4)


def scene_eval(gt,data):
    q=data["orig_idx"]
    base=data["v5_prediction"]
    assert np.all(base[q]==255)
    baseline=matrix(gt,base)
    truth=gt[q]
    mc={}
    for name,y in zip(data["case_names"],data["eligible_predictions"]):
        yhat=base.copy()
        yhat[q]=y
        fixed=base!=255
        assert np.array_equal(base[fixed],yhat[fixed])
        actual=matrix(gt,yhat)
        moves=matrix(truth,y)
        expected=baseline.copy()
        expected[:,:3]+=moves[:,:3]
        expected[:,3]-=moves[:,:3].sum(axis=1)
        assert np.array_equal(actual,expected)
        mc[name]=(actual,moves[:,:3])
    return dict(data=data,truth=truth,cases=mc,baseline=baseline)


def scoped_summary(items,name,case):
    cm=sum(s["cases"][case][0] for s in items)
    base=sum(s["baseline"] for s in items)
    add=sum(s["cases"][case][1] for s in items)
    valid=cm[:3]
    s=dict(scope=name,group=case,points=int(cm.sum()),
           complete_confusion=cm.tolist(),baseline_ignore=int(base[:,3].sum()),
           remaining_ignore=int(cm[:,3].sum()),ignore_reduction=int(base[:,3].sum()-cm[:,3].sum()),
           eligible_points=sum(len(v["truth"]) for v in items),old_labels_preserved=True,duplicate_assignment=0)
    for k,lab in enumerate(LABELS):
        s[f"baseline_predicted_{lab}"]=int(base[:,k].sum())
        s[f"predicted_{lab}"]=int(cm[:,k].sum())
        if k<3:
            s.update(scores(valid,k,lab))
    fg=[s[k] for k in ("tower_iou","line_iou") if s[k] is not None]
    s["foreground_miou"]=float(np.mean(fg)) if fg else None
    s.update(supervision_coverage=ratio(int(cm[:,:3].sum()),int(cm.sum())),
             valid_supervision_coverage=ratio(int(valid[:,:3].sum()),int(valid.sum())),
             assigned_valid_accuracy=ratio(int(np.trace(valid[:,:3])),int(valid[:,:3].sum())))
    counts=dict(scope=name,group=case,new_total=int(add.sum()),new_valid_total=int(add[:3].sum()),
                new_human_ignore=int(add[3].sum()),new_correct=int(np.trace(add[:3,:3])),
                new_accuracy=ratio(int(np.trace(add[:3,:3])),int(add[:3].sum())))
    for k in (1,2):
        lab=LABELS[k]
        total=int(add[:,k].sum())
        denom=int(add[:3,k].sum())
        counts.update({f"new_{lab}_total":total,f"new_{lab}_valid":denom,
                       f"new_{lab}_accuracy":ratio(int(add[k,k]),denom)})
        for j,l in enumerate(LABELS):
            counts[f"new_{lab}_truth_{l}"]=int(add[j,k])
    assert counts["new_total"]==s["ignore_reduction"]
    return s,counts


def scope_arrays(items):
    keys=("D","L0","F4","loose_pass","tower_seed_distance_m","tower_vertical_zone","tower_component",
          "tower_component_height_m","tower_axis_distance_m","line_seed_distance_m")
    answers={k:np.concatenate([s["data"][k] for s in items]) for k in keys}
    answers["truth"]=np.concatenate([s["truth"] for s in items])
    cases=items[0]["data"]["case_names"]
    answers["pred"]={k:np.concatenate([s["data"]["eligible_predictions"][i] for s in items]) for i,k in enumerate(cases)}
    answers["distance_limit"]=np.concatenate([np.full(len(s["truth"]),s["data"]["tower_threshold_m"]) for s in items])
    return answers


def categories(gt,mask):
    return {"points":int(mask.sum()),**{f"truth_{name}":int((mask&(gt==k)).sum()) for name,k in zip(LABELS,CODES)}}


def regions_and_conflicts(scope,item):
    t,truth=item["D"],item["truth"]
    regions,conflict,breakdown=[],[],[]
    for src in ("L0","F4"):
        l=item[src]
        both=t&l
        solo_l=l&~t
        for name,mask in (("tower_exclusive",t&~l),("line_exclusive",solo_l),("both_conflict",both),
                          ("neither",~(t|l))):
            regions.append(dict(scope=scope,line_source=src,region=name,**categories(truth,mask)))
        for g,y in item["pred"].items():
            if g.startswith("s") or (g=="J6")!=(src=="F4"):
                continue
            for lab,k in (("tower",1),("line",2),("ignore",255)):
                select=both&(y==k)
                valid=select&(truth!=255)
                conflict.append(dict(scope=scope,group=g,line_source=src,assignment=lab,
                                     correct=int((valid&(truth==k)).sum()) if k!=255 else 0,
                                     wrong=int((valid&(truth!=k)).sum()) if k!=255 else 0,
                                     unresolved_valid=int(valid.sum()) if k==255 else 0,**categories(truth,select)))
        if src!="L0":
            continue
        code=item["loose_pass"]@np.array([1,2,4])
        dd=item["tower_seed_distance_m"]
        limit=item["distance_limit"]
        dz=item["tower_vertical_zone"]
        hh=item["tower_component_height_m"]
        dimensions={"loose_scales":{"+".join(str(k) for j,k in enumerate((16,32,64)) if b&(1<<j)):code==b
                                      for b in range(1,8)},
                    "tower_seed_distance":{"missing":~np.isfinite(dd),"within_D_scale":dd<=limit,
                                           "beyond_D_up_to_twice_scale":(dd>limit)&(dd<=2*limit),
                                           "beyond_twice_D_scale":dd>2*limit},
                    "tower_height_zone":{"below":dz==-1,"within":dz==0,"above":dz==1,"unknown":dz==3},
                    "tower_component_height":{"shorter_than_1m":hh<1.,"at_least_1m":hh>=1.,"unknown":~np.isfinite(hh)}}
        if scope in ("1116","2428","0923"):
            dimensions["tower_component_id"]={str(int(i)):item["tower_component"]==i for i in np.unique(item["tower_component"][solo_l])}
        for key,options in dimensions.items():
            assert sum(int((mask&solo_l).sum()) for mask in options.values())==int(solo_l.sum())
            for label,mask in options.items():
                selected=mask&solo_l
                breakdown.append(dict(scope=scope,line_source=src,region="line_exclusive",dimension=key,bin=label,
                                      **categories(truth,selected)))
    return regions,conflict,breakdown


def figures(folder,metrics,sensitivity):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    folder.mkdir(exist_ok=False)
    rs=[r for r in metrics if r["scope"]=="ALL_VAL"]
    fig,ax=plt.subplots(figsize=(8.5,4.6),layout="constrained")
    x=np.arange(len(rs))
    for i,(m,l) in enumerate((("tower_iou","Tower"),("line_iou","Line"),("foreground_miou","Foreground"))):
        ax.bar(x+(i-1)*.22,[r[m] for r in rs],.21,label=l)
    ax.set(xticks=x,xticklabels=[r["group"] for r in rs],ylabel="IoU",ylim=(0,1))
    ax.legend(frameon=False)
    fig.savefig(folder/"joint_iou.png",dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.25),layout="constrained")
    for group in ("J2","J3","J4","J5"):
        r=[a for a in sensitivity if a["scope"]=="ALL_VAL" and a["group"]==group]
        x=[a["line_keep_fraction"] for a in r]
        axes[0].plot(x,[a["foreground_miou"] for a in r],marker="o",label=group)
        axes[1].plot(x,[a["new_accuracy"] for a in r],marker="o",label=group)
    for ax,label in zip(axes,("Foreground mIoU","Added valid-label accuracy")):
        ax.set(xlabel="Actual retained L0 candidate fraction",ylabel=label,xlim=(0,1.02))
        ax.legend(frameon=False)
    fig.savefig(folder/"line_coverage_sensitivity.png",dpi=155)
    plt.close(fig)
