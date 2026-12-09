"""冻结片段及关联后，按五个范围比较几何、混淆、证据和自证。"""
import numpy as np

from evaluate_propagation import ratio
from evaluate_relation_features import rank_row

GROUPS=("F0","F1","F2","F3","F4")
MODES=("inclusive","leave_one_out","reference")


def truth_counts(labels):
    return {k:int(np.sum(labels==v)) for k,v in (("background",0),("tower",1),("line",2),("ignore",255))}


def fragment_rows(sid,modes,truth,v5_pred):
    rows=[]
    for construction,groups in modes.items():
        for group,nodes in groups.items():
            for n in nodes:
                idx=np.asarray(n["members"])
                gt=truth[idx]
                cnt=truth_counts(gt)
                rows.append(dict(scene=sid,construction=construction,group=group,node=n["node"],source=n["source"],path=n["path"],
                                 first_orig_idx=int(idx.min()),parents=n.get("parents",[]),**n["fit"],**cnt,
                                 valid_points=len(gt)-cnt["ignore"],v5_missed_line=int(np.sum((gt==2)&(v5_pred[idx]!=2)))))
    return rows


def edge_rows(sid,construction,edges,truth):
    records=[]
    for r in edges:
        left,right=(int(truth[r[k]]) for k in ("left_orig_idx","right_orig_idx"))
        valid=left!=255 and right!=255
        records.append(dict(scene=sid,construction=construction,**r,left_truth=left,right_truth=right,
                            truth_valid=valid,heterogeneous_line_edge=valid and ((left==2)!=(right==2))))
    return records


def ablation(frags,edges,cfg):
    entries=[]
    spec=(("anchored","A"),("independent","B"),("combined",None))
    for scope,scenes in cfg["scopes"].items():
        for phase in ("full","reference"):
            for code in cfg["codes"]:
                for name,path in spec:
                    take=[r for r in frags if r["scene"] in scenes and r["source"]==code and r["construction"]==phase
                          and (path is None or r["path"]==path)]
                    base_edges=[r for r in edges if r["scene"] in scenes and r["source"]==code and r["construction"]==phase
                                and (path is None or r["path"]==path)]
                    for group in GROUPS:
                        rows=[r for r in take if r["group"]==group]
                        valid=[r for r in rows if r["status"]=="valid"]
                        selected=[r for r in base_edges if r.get(group,False)]
                        ntrue=sum(r["line"] for r in valid)
                        nvalid=sum(r["valid_points"] for r in valid)
                        good_edge=sum(r["truth_valid"] for r in selected)
                        wrong_edge=sum(r["heterogeneous_line_edge"] for r in selected)
                        shapes={}
                        for key in ("points","length_m","width_m","rms_m"):
                            v=[r[key] for r in rows if key in r]
                            shapes.update({f"{key}_{q}":float(np.quantile(v,x)) if v else None
                                           for q,x in (("q25",.25),("q50",.5),("q75",.75))})
                        shorts=sum(r.get("length_m",r["horizontal_span_m"])<cfg["fit"]["min_length_m"] or
                                   r["points"]<cfg["fit"]["min_points"] for r in rows)
                        entries.append(dict(scope=scope,construction=phase,source=code,path=name,group=group,
                            fragments=len(rows),qualified_fragments=len(valid),short_fragments=shorts,
                            short_fraction=ratio(shorts,len(rows)),missing_evidence=sum(r["status"]=="missing_evidence" for r in rows),
                            fit_failed=sum(r["status"]=="fit_failed" for r in rows),
                            unreasonable_structure=sum(r["status"]=="unreasonable_structure" for r in rows),
                            accepted_connections=len(selected),parallel_risk_connections=sum(r["parallel_risk"] for r in selected),
                            evaluable_edges=good_edge,heterogeneous_edges=wrong_edge,heterogeneous_rate=ratio(wrong_edge,good_edge),
                            qualified_points=sum(r["points"] for r in valid),qualified_line=ntrue,
                            qualified_missed_line=sum(r["v5_missed_line"] for r in valid),
                            qualified_tower=sum(r["tower"] for r in valid),qualified_background=sum(r["background"] for r in valid),
                            qualified_precision=ratio(ntrue,nvalid),**shapes))
    return entries


def query_evaluation(items,cfg):
    cover,scores,audit,recovery=[],[],[],[]
    for scope,sids in cfg["scopes"].items():
        chosen=[items[s] for s in sids]
        def pool(key):
            return np.concatenate([d["fixed"][key] for d in chosen])
        truth=np.concatenate([d["truth_fixed"] for d in chosen])
        old=pool("old_valid")
        old_score=pool("old_score")
        anchors_2a=pool("v2a_g3_valid")
        score_2a=np.nan_to_num(pool("v2a_g3_score"),nan=0.)
        scopes=(("all_fixed",np.ones(len(truth),bool)),("true_line",truth==2),("true_tower",truth==1),
                ("true_background",truth==0),("truth_ignore",truth==255),
                ("downward_d_line_errors",pool("down_d")&(truth==2)))
        for group in GROUPS:
            for path in ("A","B","combined"):
                cached={}
                for mode in MODES:
                    keys=[f"{group}_{p}_{mode}" for p in ("A","B") if path in (p,"combined")]
                    val=np.logical_or.reduce([pool(p+"_valid") for p in keys])
                    field=np.maximum.reduce([np.nan_to_num(pool(p+"_score"),nan=0.) for p in keys])
                    same=np.logical_or.reduce([pool(p+"_same_fragment") for p in keys])
                    self_nearest=np.logical_or.reduce([pool(p+"_self_nearest") for p in keys])
                    overlap=np.logical_or.reduce([pool(p+"_construction_overlap") for p in keys])
                    cached[mode]=val
                    for name,mask in scopes:
                        n=int(mask.sum())
                        added=int(np.sum(mask&val))
                        cover.append(dict(scope=scope,group=group,path=path,mode=mode,truth_scope=name,total=n,
                            old=int(np.sum(mask&old)),g3=int(np.sum(mask&anchors_2a)),new=added,
                            new_fraction=ratio(added,n),retained_old=int(np.sum(mask&old&val)),
                            gained_vs_old=int(np.sum(mask&val&~old)),gained_vs_g3=int(np.sum(mask&val&~anchors_2a)),
                            lost_vs_g3=int(np.sum(mask&~val&anchors_2a))))
                        audit.append(dict(scope=scope,group=group,path=path,mode=mode,truth_scope=name,total=n,
                             same_fragment=int(np.sum(mask&same)),self_nearest=int(np.sum(mask&self_nearest)),
                             participated_in_fragment_construction=int(np.sum(mask&overlap)),
                             confirmed_self_anchor=int(np.sum(mask&val&self_nearest)) if mode=="inclusive" else 0,
                             eligible_support=int(np.sum(mask&val)),eligible_same_fragment=int(np.sum(mask&same&val))))
                    for sample,compare,where,prior in (
                        ("all_fixed","V1C",np.ones(len(truth),bool),old_score),
                        ("paired","V1C",old&val,old_score),
                        ("all_fixed","V2A_G3",np.ones(len(truth),bool),score_2a),
                        ("paired","V2A_G3",anchors_2a&val,score_2a)):
                        p=where&(truth==1)
                        n=where&(truth==2)
                        for label,values in (("old",prior),("new",field)):
                            key=dict(scope=scope,group=group,path=path,mode=mode,benchmark=compare,score=label)
                            rank=rank_row(scope,sample,"line_score",int(p.sum()),int(n.sum()),values[p],values[n],
                                          "lower","Tower_vs_Line")
                            scores.append(dict(rank,sample=sample,**key))
                for name,mask in scopes:
                    loss=cached["inclusive"]&~cached["leave_one_out"]
                    independent=cached["reference"]
                    audit.append(dict(scope=scope,group=group,path=path,mode="paired_audit",truth_scope=name,total=int(mask.sum()),
                         lost_when_excluding_self=int(np.sum(mask&loss)),gained_when_excluding_self=int(np.sum(mask&~cached["inclusive"]&cached["leave_one_out"])),
                         leave_one_out_support=int(np.sum(mask&cached["leave_one_out"])),
                         strict_reference_support=int(np.sum(mask&independent)),
                         both_leave_out_and_reference=int(np.sum(mask&independent&cached["leave_one_out"]))))
        for group in ("F1","F4"):
            for path in ("A","B"):
                for code in cfg["codes"]:
                    rec=[d["eligible"][f"{group}_{path}_{code}_valid"] for d in chosen]
                    mask=np.concatenate([d["eligible"]["raw_code"]==code for d in chosen])
                    take=np.concatenate([d["truth_eligible"] for d in chosen])
                    ok=np.concatenate(rec)&mask
                    counts=truth_counts(take[ok])
                    full=int(np.sum(mask&(take==2)))
                    recovery.append(dict(scope=scope,group=group,path=path,raw_semantic=code,
                                         candidate_count=int(mask.sum()),candidate_line_count=full,suggested_points=int(ok.sum()),
                                         recovered_fraction=ratio(counts["line"],full),
                                         precision=ratio(counts["line"],int(ok.sum())-counts["ignore"]),**counts))
    return cover,scores,audit,recovery


def figures(folder,ab,coverage):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    folder.mkdir(exist_ok=False)
    rows=[r for r in ab if r["scope"]=="TOPOLOGY_DEV" and r["path"]=="combined" and r["source"]==200700 and r["construction"]=="full"]
    fig,ax=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for a,key,label in zip(ax,("qualified_precision","accepted_connections"),("Line precision of valid fragments","Accepted connections")):
        a.bar([r["group"] for r in rows],[r[key] or 0. for r in rows],color="#428379")
        a.set(ylabel=label)
    fig.savefig(folder/"fragment_ablation.png",dpi=145)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    choices=("true_line","true_tower","downward_d_line_errors")
    x=np.arange(len(choices))
    for j,mode in enumerate(MODES):
        rows=[next(r for r in coverage if r["scope"]=="ALL_VAL" and r["group"]=="F4" and r["path"]=="combined"
                   and r["mode"]==mode and r["truth_scope"]==k) for k in choices]
        ax.bar(x+(j-1)*.22,[r["new_fraction"] or 0. for r in rows],.21,label=mode)
    ax.set(xticks=x,xticklabels=("True Line","True Tower","D downward Line errors"),ylabel="Association coverage",ylim=(0,1))
    ax.legend(frameon=False)
    fig.savefig(folder/"self_vs_reference.png",dpi=145)
    plt.close(fig)
