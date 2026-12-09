"""精标读取后的新增质量、共同工作点和塔线冲突评价。"""
import numpy as np

from evaluate_propagation import counts,ratio,scores

METHODS=("L0","L1","L2-D","L2-DA","L3-F1","L3-F4")
DISTANCE_METHODS=("L1","L2-D","L2-DA")
LABELS=("background","tower","line","human_ignore")
SCALE_NONE="fixed"


def measures(item, added):
    old=item["baseline"]
    cm=old.copy()
    cm[:,2]+=added[:3]
    cm[:,3]-=added[:3]
    assert (cm>=0).all() and np.array_equal(cm[:,:2],old[:,:2])
    bg,tower,line,ignore=map(int,added)
    ltot=int((item["truth"]==2).sum())
    raw=item["raw_counts"]
    return dict(new_total=int(added.sum()),new_line=line,new_tower=tower,new_background=bg,new_human_ignore=ignore,
                added_precision=ratio(line,bg+tower+line),eligible_true_line=ltot,eligible_line_recovery=ratio(line,ltot),
                original_line_tp=int(old[2,2]),original_line_fp=int(old[:,2].sum()-old[2,2]),original_line_fn=int(old[2].sum()-old[2,2]),
                tower_predictions_protected=True,background_predictions_protected=True,existing_line_predictions_protected=True,
                supervision_coverage=ratio(int(raw[:3].sum()+added.sum()),int(raw.sum())),
                valid_truth_supervision_coverage=ratio(int(cm[:,:3].sum()),int(cm.sum())),
                **scores(cm,2,"line"),**scores(cm,1,"tower"),**scores(cm,0,"background"))


def concatenate(items):
    return dict(truth=np.concatenate([i["truth"] for i in items]),baseline=sum(i["baseline"] for i in items),
                raw_counts=sum(i["raw_counts"] for i in items),scale_masks={k:np.concatenate([i["scale_masks"][k] for i in items],axis=1)
                for k in METHODS},score={k:np.concatenate([i["score"][k] for i in items]) for k in METHODS},
                tower=np.concatenate([i["tower"] for i in items]),tower_score=np.concatenate([i["tower_score"] for i in items]))


def distribution(v):
    v=v[np.isfinite(v)]
    return dict(count=len(v),mean=float(np.mean(v)) if len(v) else None,
                **{f"q{q}":float(np.quantile(v,q/100)) if len(v) else None for q in (10,25,50,75,90)})


def fixed_results(item,scope,cfg):
    truth=item["truth"]
    tower=item["tower"]
    settings=[(k,cfg["multipliers"][j] if k in DISTANCE_METHODS else SCALE_NONE,mask)
              for k in METHODS for j,mask in enumerate(item["scale_masks"][k])]
    settings.insert(0,("V5",SCALE_NONE,np.zeros(len(truth),bool)))
    metrics,conflicts,dist=[],[],[]
    for group,m,mask in settings:
        key=dict(scope=scope,group=group,multiplier=m)
        metrics.append(dict(**key,**measures(item,counts(truth[mask]))))
        joint=tower&mask
        cnt=int(joint.sum())
        selection={"tower_only":tower&~mask,"line_only":mask&~tower,"both":joint}
        for name,pick in selection.items():
            n=counts(truth[pick])
            conflicts.append(dict(**key,support=name,points=int(pick.sum()),tower_proposals=int(tower.sum()),
                                  line_proposals=int(mask.sum()),joint_points=cnt,
                                  conflict_fraction_of_line=ratio(cnt,int(mask.sum())),
                                  conflict_fraction_of_tower=ratio(cnt,int(tower.sum())),
                                  conflict_fraction_of_union=ratio(cnt,int((tower|mask).sum())),
                                  **{f"truth_{k}":int(v) for k,v in zip(LABELS,n)}))
        if group=="V5":
            continue
        for name,mask2 in selection.items():
            for direction,v,available in (("tower",item["tower_score"],tower),("line",item["score"][group],mask)):
                dist.append(dict(**key,support=name,score_type=direction,**distribution(v[mask2&available])))
    return metrics,conflicts,dist


def ranked(item,method):
    # 排序仅在固定方法的最大许可集合内进行，同分保持场景、原始行顺序。
    q=np.flatnonzero(item["scale_masks"][method][-1])
    s=item["score"][method][q]
    assert np.isfinite(s).all()
    order=np.argsort(-s,kind="stable")
    s=s[order]
    truth=item["truth"][q[order]]
    take=np.column_stack([truth==k for k in (0,1,2,255)])
    cum=np.vstack((np.zeros((1,4),dtype=np.int64),np.cumsum(take,axis=0,dtype=np.int64)))
    return cum,s


def match_and_targets(item,scope,cfg):
    rank={group:ranked(item,group) for group in METHODS}
    comparison={"all":METHODS,"seed_methods":DISTANCE_METHODS,
                "distance_vs_fragments":("L1","L3-F1","L3-F4")}
    match_count,match_tp,targets=[],[],[]
    for family,methods in comparison.items():
        count=min(len(rank[k][0])-1 for k in methods)
        tp=min(int(rank[k][0][-1,2]) for k in methods)
        for f in cfg["match_fractions"]:
            nc=int(np.ceil(f*count))
            nt=int(np.ceil(f*tp))
            for k in methods:
                seq,_=rank[k]
                key=dict(scope=scope,family=family,group=k,fraction=f,common_max_count=count,common_max_tp=tp)
                match_count.append(dict(**key,target_added_count=nc,defined=nc>0,**measures(item,seq[nc])))
                pos=int(np.searchsorted(seq[:,2],nt))
                match_tp.append(dict(**key,target_added_tp=nt,defined=nt>0,**measures(item,seq[pos])))
    for group,(seq,s) in rank.items():
        # 精确率工作点只在完整同分组边界上事后报告，不写回算法阈值。
        ends=np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,len(s)] if len(s) else np.empty(0,dtype=int)
        for target in cfg["precision_targets"]:
            tested=seq[ends]
            valid=tested[:,:3].sum(axis=1)
            ok=ends[(valid>0)&(tested[:,2]>=target*valid)]
            if len(ok):
                top=int(ok[np.argmax(seq[ok,2])])
                row=measures(item,seq[top])
                threshold=float(s[top-1])
            else:
                row=measures(item,seq[0])
                threshold=None
            targets.append(dict(scope=scope,group=group,target_precision=target,reachable=bool(len(ok)),
                                diagnostic_score_boundary=threshold,**row))
    return match_count,match_tp,targets,rank


def plots(path,rankings,metrics):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    path.mkdir(exist_ok=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    for ax,scope in zip(axes,("TOPOLOGY_DEV","ALL_VAL")):
        n=next(r["eligible_true_line"] for r in metrics if r["scope"]==scope)
        for k,(seq,_) in rankings[scope].items():
            valid=seq[:,:3].sum(axis=1)
            good=valid>0
            ax.plot(seq[good,2]/n,seq[good,2]/valid[good],label=k)
        ax.axhline(.9,color=".5",linestyle="--",linewidth=.7)
        ax.axhline(.95,color=".5",linestyle=":",linewidth=.7)
        ax.set(title=scope,xlabel="Recall of eligible Line",ylabel="Precision of added labels",xlim=(0,1),ylim=(0,1.02))
        ax.legend(frameon=False,fontsize=8)
    fig.savefig(path/"added_line_precision_recall.png",dpi=155)
    plt.close(fig)
    r=[r for r in metrics if r["scope"]=="TOPOLOGY_DEV" and r["group"]!="V5"
       and (r["group"] not in DISTANCE_METHODS or r["multiplier"]==2.)]
    fig,ax=plt.subplots(figsize=(8,4.3),layout="constrained")
    for off,k,label,color in ((-.16,"new_line","True Line","#277c70"),(.16,"new_tower","True Tower","#ad4939")):
        ax.bar(np.arange(len(r))+off,[x[k] for x in r],.30,label=label,color=color)
    ax.set(xticks=range(len(r)),xticklabels=[x["group"] for x in r],ylabel="Added points at fixed maximum support")
    ax.legend(frameon=False)
    fig.savefig(path/"line_tower_tradeoff.png",dpi=155)
    plt.close(fig)
