"""点级决定冻结后的塔线可区分性、消融与匹配评估。"""
import numpy as np

from competitive_propagation import variants
from evaluate_propagation import CLASSES, counts, metric_fields, ratio, reconstruct
from evaluate_relation_features import rank_row, value_summary
from tower_distance_propagation import BG, IGNORE, LINE, TOWER


def feature_views(d, lambdas):
    features = {
        "tower_distance_m": (d["tower_distance_m"], "lower"),
        "line_distance_m": (d["line_distance_m"], "higher"),
        "tower_distance_normalized": (d["tower_distance_normalized"], "lower"),
        "line_distance_normalized": (d["line_distance_normalized"], "higher"),
        "tower_score": (d["tower_score"], "higher"),
        "line_score_raw": (d["line_score_raw"], "lower"),
        "line_score_effective": (d["line_score_effective"], "lower"),
        "line_score_valid_only": (np.where(d["line_evidence"], d["line_score_raw"], np.nan), "lower"),
        "line_orthogonal_m": (d["line_orthogonal_m"], "higher"),
        "line_angle_deg": (d["line_angle_deg"], "higher"),
        "line_local_rms_m": (d["line_local_rms_m"], "higher"),
        "line_continuity_indicator": (d["line_continuity"].astype(float), "lower"),
        "vertical_gap_m": (d["vertical_gap_m"], "lower"),
    }
    for j, w in enumerate(lambdas):
        features[f"competition_lambda_{w:g}"] = (d["competition"][j], "higher")
    return features


def feature_analysis(items, cfg):
    stats, discriminability, coverage = [], [], []
    for item in items:
        s, d, truth = (item[k] for k in ("scene", "fields", "truth"))
        groups = {name: truth == k for name,k in (("Tower", TOWER), ("Line", LINE), ("Background", BG), ("Ignore", IGNORE))}
        has_line = d["line_evidence"]
        for name, mask in [("all_candidates", np.ones(len(truth),dtype=bool)), *groups.items()]:
            coverage.append(dict(scene=s, truth_group=name, candidates=int(mask.sum()),
                tower_evidence=int(np.sum(mask & np.isfinite(d["tower_distance_m"]))),
                line_nearest_computable=int(np.sum(mask & np.isfinite(d["line_distance_m"]))),
                line_distance_in_cache=int(np.sum(mask & d["line_distance_observed"])),
                line_proximity=int(np.sum(mask & d["line_proximity"])),
                line_local_fit=int(np.sum(mask & d["line_fit_available"])),
                line_continuity=int(np.sum(mask & d["line_continuity"])),
                line_angle_available=int(np.sum(mask & np.isfinite(d["line_angle_deg"]))),
                both_evidence=int(np.sum(mask & has_line)),
                line_unknown=int(np.sum(mask & ~has_line)),
                line_evidence_coverage=ratio(int(np.sum(mask & has_line)),int(mask.sum()))))
        for name, (values, direction) in feature_views(d, cfg["lambdas"]).items():
            for label, mask in groups.items():
                stats.append(dict(scene=s,feature=name,truth_group=label,**value_summary(values[mask])))
            for scope, possible in (("all_eligible", np.ones(len(truth),bool)), ("line_evidence_only",has_line)):
                p=groups["Tower"] & possible
                for typ, neg in (("Tower_vs_Line", groups["Line"]), ("Tower_vs_nonTower",groups["Line"] | groups["Background"])):
                    n=neg & possible
                    discriminability.append(rank_row(s,scope,name,int(p.sum()),int(n.sum()),
                                                     values[p],values[n],direction,typ))
    return stats, discriminability, coverage


def combine(items):
    result = dict(scene="ALL_DEV", baseline=sum(i["baseline"] for i in items), raw=sum(i["raw"] for i in items))
    result["truth"] = np.concatenate([i["truth"] for i in items])
    result["fields"] = {k:np.concatenate([x["fields"][k] for x in items], axis=-1) for k in items[0]["fields"]}
    return result


def metric(item, n):
    return metric_fields(reconstruct(item["baseline"], n), item["baseline"], item["raw"], n,
                         int(np.sum(item["truth"] == TOWER)))


def fixed_evaluation(items, cfg):
    metrics, rejection, vertical, comp = [], [], [], []
    keys=variants(cfg["lambdas"])
    for item in items:
        s, d, truth = (item[k] for k in ("scene", "fields", "truth"))
        metrics.append(dict(scene=s,group="V5",lambda_value=0.,multiplier=0.,**metric(item,np.zeros(4,dtype=int))))
        evidence=d["line_evidence"]
        for g,w,i,j in keys:
            for k, mult in enumerate(cfg["distance_multipliers"]):
                base=d["base_masks"][i,k]
                sel=d["selection_masks"][i,j,k]
                no=base & ~sel
                key=dict(scene=s,group=g,lambda_value=w,multiplier=mult)
                old,new=counts(truth[base]),counts(truth[sel])
                metrics.append(dict(**key, corresponding_baseline=("D","DH")[i],
                    corresponding_baseline_total=int(old.sum()), coverage_delta=int(new.sum()-old.sum()),
                    selected_with_line_evidence=int(np.sum(sel & evidence)), selected_unknown=int(np.sum(sel & ~evidence)),
                    **metric(item,new)))
                for direction, m in (("all",np.ones(len(truth),bool)), ("below",d["vertical"] < 0),
                                      ("within",d["vertical"] == 0), ("above",d["vertical"] > 0)):
                    for scope, a in (("all",np.ones(len(truth),bool)),("known",evidence),("unknown",~evidence)):
                        pick=m & a
                        keys_here=dict(**key,vertical_position=direction,line_evidence_scope=scope)
                        kept=counts(truth[sel & pick])
                        missed=counts(truth[no & pick])
                        original=counts(truth[base & pick])
                        total=counts(truth[pick])
                        vertical.append(dict(**keys_here, eligible_points=int(total.sum()), eligible_true_tower=int(total[TOWER]),
                                             original_true_tower=int(original[TOWER]),original_true_line=int(original[LINE]),
                                             added_tower=int(kept[TOWER]),added_line=int(kept[LINE]),added_background=int(kept[BG]),
                                             added_ignore=int(kept[-1]),added_total=int(kept.sum()),
                                             added_precision=ratio(int(kept[TOWER]),int(kept[:3].sum())),
                                             tower_recovery=ratio(int(kept[TOWER]),int(total[TOWER])),
                                             fraction_of_baseline_tower_kept=ratio(int(kept[TOWER]),int(original[TOWER]))))
                        if g in ("DC","DHC"):
                            rejection.append(dict(**keys_here, former_candidates=int(original.sum()),
                                                  kept_total=int(kept.sum()), rejected_total=int(missed.sum()),
                                                  rejected_true_line=int(missed[LINE]), rejected_true_tower=int(missed[TOWER]),
                                                  rejected_true_background=int(missed[BG]), rejected_human_ignore=int(missed[-1]),
                                                  true_line_rejection_fraction=ratio(int(missed[LINE]),int(original[LINE])),
                                                  true_tower_rejection_fraction=ratio(int(missed[TOWER]),int(original[TOWER]))))
                if s == "1116" and mult == cfg["distance_multipliers"][-1]:
                    for cid in np.unique(d["tower_component"][base]):
                        c=d["tower_component"] == cid
                        old_comp=counts(truth[base & c])
                        new_comp=counts(truth[sel & c])
                        below=counts(truth[sel & c & (d["vertical"] < 0)])
                        comp.append(dict(**key,tower_component=int(cid), base_total=int(old_comp.sum()),
                                         base_true_tower=int(old_comp[TOWER]),base_true_line=int(old_comp[LINE]),
                                         kept_true_tower=int(new_comp[TOWER]),kept_true_line=int(new_comp[LINE]),
                                         kept_background=int(new_comp[BG]),kept_below_true_line=int(below[LINE]),
                                         rejected_true_line=int(old_comp[LINE]-new_comp[LINE]),
                                         rejected_true_tower=int(old_comp[TOWER]-new_comp[TOWER])))
    return metrics, rejection, vertical, comp


def ranked(item, i, j):
    fields, truth = item["fields"], item["truth"]
    keep = np.flatnonzero(fields["selection_masks"][i,j,-1])
    # 分数相同按固定场景及原始点行号顺序。
    order = keep[np.argsort(-fields["ranking_scores"][i,j,keep],kind="stable")]
    labs=truth[order]
    run=np.cumsum(np.column_stack([labs == k for k in CLASSES]),axis=0,dtype=np.int64)
    return np.vstack([np.zeros((1,4),dtype=int),run])


def matching(items, cfg):
    by_count, by_tp = [], []
    variants_all=variants(cfg["lambdas"])
    for item in items:
        curves={(g,w):ranked(item,i,j) for g,w,i,j in variants_all}
        for kind, chosen in (("all", variants_all), ("distance_family",[v for v in variants_all if v[2]==0]),
                             ("height_family",[v for v in variants_all if v[2]==1])):
            cap_count=min(len(curves[g,w])-1 for g,w,_,_ in chosen)
            cap_tp=min(int(curves[g,w][-1,TOWER]) for g,w,_,_ in chosen)
            for fraction in cfg["matching_fractions"]:
                nc=int(np.ceil(fraction*cap_count))
                nt=int(np.ceil(fraction*cap_tp))
                for g,w,_,_ in chosen:
                    curve=curves[g,w]
                    key=dict(scene=item["scene"],match_family=kind,group=g,lambda_value=w,fraction=fraction,
                             common_max_count=cap_count,common_max_tp=cap_tp)
                    by_count.append(dict(**key,target_added_count=nc,defined=bool(nc),**metric(item,curve[nc])))
                    idx=np.searchsorted(curve[:,TOWER],nt) if nt else 0
                    by_tp.append(dict(**key,target_added_tp=nt,defined=bool(nt),**metric(item,curve[idx])))
    return by_tp,by_count


def plots(out, data, vertical, cfg):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out.mkdir(exist_ok=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    n=int(np.sum(data["truth"]==TOWER))
    for i,ax in enumerate(axes):
        for j,(w,c) in enumerate(zip(cfg["lambdas"],("#4f5c73","#2c927c","#e3972e","#aa5048"))):
            curve=ranked(data,i,j)
            valid=curve[:,:3].sum(axis=1)
            yes=valid>0
            ax.plot(curve[yes,TOWER]/n,curve[yes,TOWER]/valid[yes],label=f"λ={w:g}",color=c)
        ax.set(title=("Distance family","Distance + height family")[i],xlabel="Recall of eligible missed Tower",
               ylabel="Precision of new valid labels",ylim=(0,1.025), xlim=(0,1))
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
    fig.savefig(out/"competition_precision_recall.png",dpi=150)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained",sharey=True)
    for group,ax in zip(("DC","DHC"),axes):
        seq=[r for r in vertical if r["scene"]=="ALL_DEV" and r["group"]==group and
             r["multiplier"]==cfg["distance_multipliers"][-1] and r["vertical_position"]=="below" and r["line_evidence_scope"]=="all"]
        xx=np.arange(len(seq))
        for delta,key,color,caption in ((-.16,"added_tower","#257b64","True Tower"),(.16,"added_line","#b14b43","True Line")):
            ax.bar(xx+delta,[r[key] for r in seq],.31,color=color,label=caption)
        ax.set(title=group,xlabel="λ",ylabel="Added points below seed component",xticks=xx,
               xticklabels=[f'{r["lambda_value"]:g}' for r in seq])
        ax.legend(frameon=False)
    fig.savefig(out/"below_seed_propagation.png",dpi=150)
    plt.close(fig)
