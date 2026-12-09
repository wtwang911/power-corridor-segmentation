"""在冻结后评价纠错、受损、等量及共同新增真阳性。"""
import numpy as np

from evaluate_joint_propagation import categories,scope_arrays,scoped_summary
from evaluate_propagation import ratio

GROUPS=("B0","B1","B2","B3","B4")
WORK=(75,50)


def case_name(work,group):
    return f"{work}_{group}"


def change_stats(scope,work,items):
    t=np.concatenate([r["truth"] for r in items])
    mask=lambda k:np.concatenate([i["data"][k] for i in items])
    prior=np.concatenate([r["data"]["j3_"+str(work)] for r in items])
    l,d=mask("L0"),mask("D")
    kept=mask("l0_keep_"+str(work))
    assert not np.any(kept&~l)
    conflict=d&l
    orig_exclusive=l&~d&(t==1)
    regions={"full_eligible":np.ones(len(t),bool),"full_original_conflict":conflict,
             "working_point_conflict":d&kept,"full_l0_only_true_tower":orig_exclusive,
             "working_point_l0_only_true_tower":orig_exclusive&kept,
             "outside_d_local_tower":~d&mask("local_tower"),
             "no_directional_support":~(mask("support_line")|mask("support_tower"))}
    base_truth=t!=255
    changes,conflicts=[],[]
    tables=scope_arrays(items)
    for group in GROUPS:
        pred=tables["pred"][case_name(work,group)]
        delta=prior!=pred
        for name,area in regions.items():
            valid=area&base_truth
            before=pred==t
            after_prior=prior==t
            corrected=valid&delta&before&~after_prior
            corrupted=valid&delta&~before&after_prior
            confusion=((prior==1)&(t==2))|((prior==2)&(t==1))
            common=dict(scope=scope,workpoint=work,group=group,region=name,**categories(t,area),
                       eligible_for_scoring=int(valid.sum()),baseline_assigned=int((area&(prior!=255)).sum()))
            changes.append(dict(**common,changes=int((area&delta).sum()),
              corrected=int(corrected.sum()),corrupted=int(corrupted.sum()),net_correct=int(corrected.sum()-corrupted.sum()),
              corrected_tower_line_confusion=int((corrected&confusion).sum()),
              fixed_line_to_tower=int((corrected&(prior==2)&(pred==1)).sum()),
              fixed_tower_to_line=int((corrected&(prior==1)&(pred==2)).sum()),
              damaged_true_tower=int((corrupted&(t==1)).sum()),damaged_true_line=int((corrupted&(t==2)).sum()),
              repaired_previously_unassigned=int((corrected&(prior==255)).sum()),
              changed_ignore_truth=int((area&delta&(t==255)).sum())))
            if name in ("full_original_conflict","working_point_conflict"):
                for k,label in ((1,"tower"),(2,"line"),(255,"ignore")):
                    assigned=area&(pred==k)
                    conflicts.append(dict(scope=scope,workpoint=work,group=group,region=name,original_pool_size=int(area.sum()),
                        assignment=label,correct=int((assigned&(t==k)&base_truth).sum()) if k!=255 else 0,
                        wrong=int((assigned&(t!=k)&base_truth).sum()) if k!=255 else 0,
                        **categories(t,assigned)))
    cover=[]
    for name,area in regions.items():
        for label,subset in (("all",area),("true_tower",area&(t==1)),("true_line",area&(t==2)),
                             ("true_background",area&(t==0)),("true_ignore",area&(t==255))):
            tt,ll=mask("support_tower"),mask("support_line")
            both=int((subset&tt&ll).sum())
            any_support=int((subset&(tt|ll)).sum())
            stage=np.concatenate([i["data"]["j3_"+str(work)] for i in items])
            cover.append(dict(scope=scope,workpoint=work,region=name,truth_group=label,points=int(subset.sum()),
                             j3_already_assigned=int((subset&(stage!=255)).sum()),
                             plain_tower=int((subset&mask("plain_tower")).sum()),plain_line=int((subset&mask("plain_line")).sum()),
                             line_to_tower=int((subset&tt).sum()),tower_to_line=int((subset&ll).sum()),
                             both=both,any_structural_support=any_support,no_structural_support=int(subset.sum())-any_support,
                             any_support_rate=ratio(any_support,int(subset.sum())),both_support_rate=ratio(both,int(subset.sum()))))
    return changes,conflicts,cover


def match(scope,work,items,cfg):
    t=np.concatenate([r["truth"] for r in items])
    rows=[]
    for cls,name in ((1,"tower"),(2,"line")):
        ranked={}
        for g in GROUPS:
            key=case_name(work,g)
            p=np.concatenate([r["data"]["eligible_predictions"][r["case_index"][key]] for r in items])
            scores=np.concatenate([r["data"]["ranking"][r["case_index"][key]] for r in items])
            use=np.flatnonzero(p==cls)
            order=use[np.argsort(-scores[use],kind="stable")]
            ranked[g]=np.r_[0,np.cumsum(t[order]==cls)],np.r_[0,np.cumsum(t[order]!=255)]
        cap_count=min(len(v[0])-1 for v in ranked.values())
        cap_tp=min(int(v[0][-1]) for v in ranked.values())
        for mode,cap in (("equal_count",cap_count),("equal_new_tp",cap_tp)):
            for f in cfg["match_fractions"]:
                k=int(np.ceil(cap*f))
                for g,(cum,valid) in ranked.items():
                    n=int(np.searchsorted(cum,k)) if mode=="equal_new_tp" else k
                    rows.append(dict(scope=scope,workpoint=work,method=mode,class_name=name,group=g,fraction=f,
                                     common_cap=cap,target=k,defined=bool(k),selected=n,valid=int(valid[n]),
                                     correct=int(cum[n]),incorrect=int(valid[n]-cum[n]),
                                     precision=ratio(int(cum[n]),int(valid[n])),
                                     eligible_recall=ratio(int(cum[n]),int((t==cls).sum()))))
    return rows


def run_eval(items,cfg):
    baseline,ablation,quality,corrections,conflicts,coverage,matched=[],[],[],[],[],[],[]
    for scope,ids in cfg["scopes"].items():
        subset=[items[s] for s in ids]
        for key in ("J0","J3-50","J3-75","J3-100"):
            m,q=scoped_summary(subset,scope,key)
            baseline.append(m|q)
        for work in WORK:
            for g in GROUPS:
                m,q=scoped_summary(subset,scope,case_name(work,g))
                # 已分配准确率与计入未分配 FN 的 IoU 分列。
                ablation.append(dict(m,group=g,workpoint=work))
                quality.append(dict(q,group=g,workpoint=work))
            c,f,v=change_stats(scope,work,subset)
            corrections.extend(c)
            conflicts.extend(f)
            coverage.extend(v)
            matched.extend(match(scope,work,subset,cfg))
    return baseline,ablation,quality,corrections,conflicts,coverage,matched


def figures(folder,ab,corrections,coverage):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    folder.mkdir(exist_ok=False)
    selected=[r for r in ab if r["scope"]=="ALL_VAL" and r["workpoint"]==75]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for ax,key,caption in zip(axes,("foreground_miou","valid_supervision_coverage"),("Foreground mIoU","Valid supervision coverage")):
        ax.bar([r["group"] for r in selected],[r[key] for r in selected],color="#287f72")
        ax.set(ylabel=caption)
    fig.savefig(folder/"ablation_metrics.png",dpi=155)
    plt.close(fig)
    rr=[r for r in corrections if r["scope"]=="ALL_VAL" and r["workpoint"]==75 and r["region"]=="full_eligible"]
    fig,ax=plt.subplots(figsize=(7.4,4.2),layout="constrained")
    x=np.arange(len(rr))
    ax.bar(x-.16,[r["corrected"] for r in rr],.30,label="Corrected",color="#287f72")
    ax.bar(x+.16,[r["corrupted"] for r in rr],.30,label="Corrupted",color="#b04a4a")
    ax.set(xticks=x,xticklabels=[r["group"] for r in rr],ylabel="Effective point count")
    ax.legend(frameon=False)
    fig.savefig(folder/"corrected_vs_corrupted.png",dpi=155)
    plt.close(fig)
