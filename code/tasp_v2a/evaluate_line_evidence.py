"""精标只在结构和关联落盘后进入候选、分量与证据对照。"""
import numpy as np

from evaluate_relation_features import rank_row
from evaluate_propagation import counts,ratio

GN=("G0","G1","G2","G3")
EVIDENCE=("G1","G2","G3","G3_independent")


def quality(t, full_line, v5_missed):
    bg,tower,line,ignore=map(int,counts(t))
    return dict(points=len(t),true_background=bg,true_tower=tower,true_line=line,truth_ignore=ignore,
                precision=ratio(line,bg+tower+line),scene_line_recall=ratio(line,full_line),
                recovery_of_v5_missed_line=ratio(line,v5_missed))


def scene_statistics(sid, truth, coarse, c, g, component_rows, cfg):
    idx=c["orig_idx"]
    semantic,gt=coarse[idx],truth[idx]
    full=int(np.sum(truth==2))
    missed=int(np.sum((truth==2)&(c["v5_prediction"]!=2)))
    scopes={"all":np.ones(len(idx),bool),**{k:semantic==v for k,v in cfg["source_codes"].items()},
            "cross_raw":semantic!=cfg["source_codes"]["A1"]}
    a0=c["old_seed"]
    gen=[dict(scene=sid,source="A0",rule="strict_K64",v5_background=0,v5_tower=0,
              **quality(gt[a0],full,missed),newly_covered_missed_line=0)]
    for name,code in cfg["source_codes"].items():
        idx0=c["cache_idx"]
        mask=coarse[idx0]==code
        opts=[(f"loose_K{k}",c["cache_loose"][:,i]) for i,k in enumerate(cfg["scales"])]
        opts.extend((f"strict_K{k}_diagnostic",c["cache_strict"][:,i]) for i,k in enumerate(cfg["scales"]))
        opts.append(("loose_union",c["cache_loose"].sum(axis=1)>=cfg["loose"]["min_passed_scales"]))
        for rule,ok in opts:
            pts=idx0[mask & ok]
            pred=c["v5_prediction"][pts]
            rec=quality(truth[pts],full,missed)
            rec["source_line_recall"]=ratio(rec["true_line"],int(np.sum((truth==2)&(coarse==code))))
            gen.append(dict(scene=sid,source=name,rule=rule,v5_background=int(np.sum(pred==0)),
                            v5_tower=int(np.sum(pred==1)),newly_covered_missed_line=int(np.sum((truth[pts]==2)&(pred!=2))),**rec))
    summaries,components,new=[],[],[]
    for q,group in enumerate(GN):
        labels=g["labels"][q]
        mask=labels>=0
        rows=[r for r in component_rows if r["group"]==group]
        cm=np.zeros((len(rows),4),dtype=np.int64)
        if mask.any():
            classes=np.minimum(gt[mask],3)
            for lab in range(4):
                cm[:,lab]=np.bincount(labels[mask],weights=classes==lab,minlength=len(rows))
        for r in rows:
            bg,tow,lin,ign=map(int,cm[r["component"]])
            components.append(dict(**r,true_background=bg,true_tower=tow,true_line=lin,truth_ignore=ign,
                                   line_precision=ratio(lin,bg+tow+lin)))
        for scope,source in scopes.items():
            used=mask & source
            ids=np.unique(labels[used])
            rows_here=[rows[j] for j in ids]
            qualified=g["qualified"][q] & source
            independent=g["independent"][q] & source
            edge={}
            if q:
                pairs=g["pair"][g["edge_masks"][q-1]]
                l,r=pairs.T
                touches=source[l]&source[r]
                count_gt=touches & (gt[l]!=255) & (gt[r]!=255)
                edge=dict(edges=int(touches.sum()),cross_semantic_edges=int((touches&(semantic[l]!=semantic[r])).sum()),
                          edges_with_precise_classes=int(count_gt.sum()),
                          line_non_line_edges=int(np.sum(count_gt&((gt[l]==2)!=(gt[r]==2)))))
            summaries.append(dict(scene=sid,group=group,source_scope=scope,**edge,components=len(ids),
                old_seed_components=sum(x["contains_old_seed"] for x in rows_here),
                seed_free_components=sum(not x["contains_old_seed"] for x in rows_here),
                at_most_3_points=sum(x["points"]<=3 for x in rows_here),
                qualified_components=sum(x["qualified"] for x in rows_here),
                independent_qualified_components=sum(x["qualified"] and not x["contains_old_seed"] for x in rows_here),
                broad_components=sum(x["possible_parallel_or_broad"] for x in rows_here),
                spanning_components=sum(x["scene_spanning"] for x in rows_here),
                mixed_line_non_line_components=int(np.sum((cm[ids,2]>0)&((cm[ids,0]+cm[ids,1])>0))),
                largest_span_xy_m=max((x["span_xy_m"] for x in rows_here),default=0.),
                qualified_line=int(np.sum(qualified&(gt==2))),
                independent_line=int(np.sum(independent&(gt==2))),
                **quality(gt[used],full,missed)))
            selections=(
                ("G0_old_seeds",used),
            ) if q==0 else (
                ("loose_nonseed_nodes",used & ~a0),
                ("qualified_all_new",qualified & ~a0),
                ("qualified_seed_free",independent & ~a0),
            )
            for name,pick in selections:
                n=quality(gt[pick],full,missed)
                recovered=int(np.sum(pick & (gt==2) & (c["previous_label"]!=2)))
                n["recovery_of_v5_missed_line"]=ratio(recovered,missed)
                new.append(dict(scene=sid,group=group,source_scope=scope,selection=name,
                                missed_line_recovered=recovered,v5_line_count=full-missed,v5_missed_line=missed,**n))
    return gen,summaries,components,new


def evidence_eval(items):
    coverage, discriminability=[],[]
    for d in items:
        t=d["truth"]
        old=d["line_evidence"]
        old_distance=d["line_distance_normalized"]
        old_score=d["line_score_effective"]
        pos=t==1
        neg=t==2
        for group in EVIDENCE:
            fresh=d[f"{group}_valid"]
            sd=d[f"{group}_normalized_distance"]
            effectiveness=np.nan_to_num(d[f"{group}_line_score"],nan=0.)
            masks=[("all_fixed",np.ones(len(t),bool)),("true_line",neg),("true_tower",pos),
                   ("true_background",t==0),("truth_ignore",t==255),("downward_d_line_errors",d["downline"])]
            for name,mask in masks:
                n=int(mask.sum())
                o,y=int(np.sum(mask&old)),int(np.sum(mask&fresh))
                coverage.append(dict(scene=d["scene"],group=group,scope=name,candidates=n,old_evidence=o,new_evidence=y,
                    both=int(np.sum(mask&old&fresh)),gained=int(np.sum(mask&~old&fresh)),lost=int(np.sum(mask&old&~fresh)),
                    old_coverage=ratio(o,n),new_coverage=ratio(y,n),old_or_new_coverage=ratio(int(np.sum(mask&(old|fresh))),n)))
            union_score=np.maximum(old_score,effectiveness)
            for sample,view,features in (
                ("all_fixed",np.ones(len(t),bool),
                 [("old_nearest_normalized",old_distance,"higher"),("new_nearest_normalized",sd,"higher"),
                  ("old_operational_line_score",old_score,"lower"),("new_operational_line_score",effectiveness,"lower"),
                  ("old_or_new_operational_line_score",union_score,"lower")]),
                ("paired_same_valid",old & fresh,
                 [("old_distance",old_distance,"higher"),("new_distance",sd,"higher"),
                  ("old_score",old_score,"lower"),("new_score",effectiveness,"lower")])):
                for f,values,direction in features:
                    pr,nr=pos&view,neg&view
                    discriminability.append(dict(group=group,**rank_row(d["scene"],sample,f,int(pr.sum()),int(nr.sum()),
                        values[pr],values[nr],direction,"Tower_vs_Line")))
    return coverage,discriminability


def figures(out, summaries, discovery, coverage):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    out.mkdir(exist_ok=False)
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    rows=[r for r in discovery if r["selection"]=="qualified_seed_free" and r["source_scope"]=="all"]
    scenes=("0923","1116","2428")
    x=np.arange(len(scenes))
    for i,group in enumerate(GN[1:]):
        selected=[next(r for r in rows if r["scene"]==s and r["group"]==group) for s in scenes]
        ax.bar(x+(i-1)*.23,[r["missed_line_recovered"] for r in selected],.22,label=group)
    ax.set(xticks=x,xticklabels=scenes,ylabel="V5 missed Line in qualified seed-free fragments")
    ax.legend(frameon=False)
    fig.savefig(out/"seed_free_discovery.png",dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout="constrained")
    for i,group in enumerate(GN):
        rows=[next(r for r in summaries if r["scene"]==s and r["group"]==group and r["source_scope"]=="all") for s in scenes]
        for ax,k in zip(axes,("components","qualified_components")):
            ax.bar(x+(i-1.5)*.19,[r[k] for r in rows],.18,label=group)
    for ax,lab in zip(axes,("Candidate components","Qualified components")):
        ax.set(xticks=x,xticklabels=scenes,ylabel=lab)
        ax.legend(frameon=False)
    fig.savefig(out/"fragment_ablation.png",dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.5,4.6),layout="constrained")
    scopes=("all_fixed","true_line","true_tower","downward_d_line_errors")
    xx=np.arange(len(scopes))
    for i,k in enumerate(("old_coverage","new_coverage","old_or_new_coverage")):
        seq=[next(r for r in coverage if r["scene"]=="ALL_DEV" and r["scope"]==s and r["group"]=="G3") for s in scopes]
        ax.bar(xx+(i-1)*.24,[r[k] for r in seq],.23,label=("Old","G3","Old or G3")[i])
    ax.set(xticks=xx,xticklabels=("All fixed","True Line","True Tower","D downward Line errors"),
           ylabel="Valid Line evidence share",ylim=(0,1))
    ax.legend(frameon=False)
    fig.savefig(out/"line_evidence_coverage.png",dpi=150)
    plt.close(fig)
