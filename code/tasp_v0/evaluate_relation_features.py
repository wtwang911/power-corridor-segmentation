"""精标仅用于落盘后的评价，报告各场景与合并样本的有效覆盖和区分度。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from build_seed_components import quantiles
from extract_relation_features import DIRECTION, TARGET
from inspect_data import SCENES, SOURCE, load_points, read_truth, write_csv


def divide(a,b):
    return float(a/b) if b else None


def value_summary(v):
    finite = v[np.isfinite(v)]
    return dict(samples=len(v), valid=len(finite), coverage=divide(len(finite),len(v)),
                mean=float(np.mean(finite,dtype=np.float64)) if len(finite) else None,
                **dict(zip(("q10","q25","median","q75","q90"),quantiles(finite))))


def score_values(v,direction):
    if direction == "higher":
        return v
    if direction == "abs_lower":
        return -np.abs(v)
    return -v


def rank_row(scene, scope, name, positive, negative, pvalues, nvalues, direction, comparison):
    p, n = pvalues[np.isfinite(pvalues)], nvalues[np.isfinite(nvalues)]
    auc = ap = None
    if len(p) and len(n):
        scores = score_values(np.r_[p,n],direction)
        truth = np.repeat([1,0],[len(p),len(n)])
        auc = float(roc_auc_score(truth,scores))
        ap = float(average_precision_score(truth,scores))
    return dict(scene=scene,scope=scope,feature=name,comparison=comparison,score_direction=direction,
                positives=positive,negatives=negative,positive_prevalence=divide(positive,positive+negative),
                valid_positive=len(p),valid_negative=len(n),positive_coverage=divide(len(p),positive),
                negative_coverage=divide(len(n),negative),valid_prevalence=divide(len(p),len(p)+len(n)),
                roc_auc=auc,average_precision=ap)


def scene_evaluation(sid, folder, relations):
    # 输出已生成并固定，按完整 H5 原始行读取标签，核对输出未错位。
    xyz, coarse, a_idx, pred, source = load_points(sid)
    with np.load(folder / f"{sid}_relations.npz",allow_pickle=False) as f:
        data = {name:f[name] for name in f.files}
    idx, scope = data["orig_idx"],data["scope"]
    assert len(idx)>0 and np.all(np.diff(idx)>0) and idx[0]>=0 and idx[-1]<len(xyz)
    assert np.array_equal(idx[scope==0],a_idx) and np.isin(scope,[0,1]).all()
    truth = read_truth(sid,xyz,coarse)
    with np.load(folder / f"{sid}_seed_components.npz",allow_pickle=False) as f:
        seeds, kind, component = f["orig_idx"], f["provenance"],f["component"]
        assert np.array_equal(kind,source[seeds])
    purity = {}
    for provenance,target in ((SOURCE["Tower_seed"],1),(SOURCE["Line_seed"],2)):
        mask = kind==provenance
        ids, gt = component[mask],truth[seeds[mask]]
        if not len(ids):
            continue
        labels = np.bincount(ids,weights=(gt!=255),minlength=int(ids.max())+1)
        correct = np.bincount(ids,weights=(gt==target),minlength=len(labels))
        purity[target] = np.divide(correct,labels,out=np.full(len(labels),np.nan),where=labels>0)
    for row in relations:
        t = purity[1][row["tower_component"]]
        l = purity[2][row["line_component"]]
        row.update(tower_seed_truth_purity=float(t) if np.isfinite(t) else None,
                   line_seed_truth_purity=float(l) if np.isfinite(l) else None,
                   both_component_majorities_correct=bool(t>.5 and l>.5) if np.isfinite(t) and np.isfinite(l) else None)
    features = {k:data[k] for k in DIRECTION}
    take, guess, src = truth[idx],pred[idx],source[idx]
    coverage = []
    for target,name in ((1,"Tower"),(2,"Line")):
        missed_full = int(np.sum((truth==target)&(pred!=target)))
        missed = (take==target)&(guess!=target)
        evidence = np.isfinite(features["tt_nearest_3d_m" if target==1 else "ll_nearest_3d_m"])
        fitted = np.isfinite(features["tt_axis_distance_m" if target==1 else "ll_orthogonal_m"])
        linked = np.isfinite(features[f"tl_{name.lower()}_min_3d_m"])
        for label,sub in (("A",scope==0),("B",scope==1),("A+B",np.ones(len(idx),bool))):
            selected = missed & sub
            coverage.append(dict(scene=sid,target=name,scope=label,full_scene_missed=missed_full,
                                 candidate_points=int(sub.sum()),candidate_background=int(np.sum(sub & (take==0))),
                                 candidate_ignore=int(np.sum(sub & (take==255))),missed_in_candidates=int(selected.sum()),
                                 missed_not_covered=missed_full-int(selected.sum()),
                                 missed_with_seed_evidence=int(np.sum(selected & evidence)),
                                 missed_with_fitted_structure=int(np.sum(selected & fitted)),
                                 missed_with_tl_evidence=int(np.sum(selected & linked)),
                                 full_missed_without_seed_evidence=missed_full-int(np.sum(selected & evidence))))
    return dict(scene=sid,features=features,scope=scope,truth=take,pred=guess,source=src),coverage,relations


def concatenate(items):
    d = dict(scene="ALL_VAL",features={k:np.concatenate([x["features"][k] for x in items]) for k in DIRECTION})
    d.update({k:np.concatenate([x[k] for x in items]) for k in ("scope","truth","pred","source")})
    return d


def subset(container,scope):
    return np.ones(len(container["truth"]),bool) if scope=="A+B" else container["scope"]==int(scope=="B")


def rank_points(items):
    stats, ranks = [], []
    for data in items:
        t,p,s = (data[key] for key in ("truth","pred","source"))
        groups = dict(
            correct_tower_seed=(s==SOURCE["Tower_seed"])&(t==1),
            wrong_tower_seed=(s==SOURCE["Tower_seed"])&(t!=1)&(t!=255),
            missed_tower=(t==1)&(p!=1),
            correct_line_seed=(s==SOURCE["Line_seed"])&(t==2),
            wrong_line_seed=(s==SOURCE["Line_seed"])&(t!=2)&(t!=255),
            missed_line=(t==2)&(p!=2),
            background=t==0,
        )
        for scope in ("A","B","A+B"):
            here = subset(data,scope)
            background = here & groups["background"]
            for name, values in data["features"].items():
                for group, mask in groups.items():
                    stats.append(dict(scene=data["scene"],scope=scope,feature=name,group=group,
                                      **value_summary(values[here&mask])))
                missed = here & groups["missed_tower" if TARGET[name]==1 else "missed_line"]
                ranks.append(rank_row(data["scene"],scope,name,int(missed.sum()),int(background.sum()),
                                     values[missed],values[background],DIRECTION[name],"missed_target_vs_background"))
            # 用同一个有限值交集比较方向与距离，避免覆盖率差异扭曲比较。
            angle, dist = (data["features"][key] for key in ("ll_angle_deg","ll_nearest_3d_m"))
            common = np.isfinite(angle) & np.isfinite(dist)
            missed = here & groups["missed_line"]
            for name,values in (("ll_angle_deg",angle),("ll_nearest_3d_m",dist)):
                ranks.append(rank_row(data["scene"],scope,name,int(missed.sum()),int(background.sum()),
                                     values[missed&common],values[background&common],"lower","ll_paired_common_valid"))
    return stats,ranks


def rank_pairs(pairs):
    stats, rows = [], []
    measures = dict(dist_3d_m="lower",dist_xy_m="lower",endpoint_minus_tower_upper_z_m="abs_lower",
                    direction_cosine="higher",extension_radial_m="lower",
                    tower_nearby_line_components="higher",line_nearby_tower_components="higher")
    for scene in (*SCENES,"ALL_VAL"):
        selected = [r for r in pairs if scene=="ALL_VAL" or r["scene"]==scene]
        populations = {
            "all_pairs": selected,
            "both_component_majorities_correct": [r for r in selected if r["both_component_majorities_correct"] is True],
            "other_evaluable_pairs": [r for r in selected if r["both_component_majorities_correct"] is False],
            "truth_unknown": [r for r in selected if r["both_component_majorities_correct"] is None],
        }
        for name,direction in measures.items():
            values = {label:np.array([r[name] if r[name] is not None else np.nan for r in sample],dtype=float)
                      for label,sample in populations.items()}
            stats.extend(dict(scene=scene,scope="object_pairs",feature=name,group=label,**value_summary(v))
                         for label,v in values.items())
            pos,neg = (values[label] for label in ("both_component_majorities_correct","other_evaluable_pairs"))
            rows.append(rank_row(scene,"object_pairs",name,len(pos),len(neg),pos,neg,direction,"co_correct_component_proxy"))
    return stats,rows


def plot_figures(folder, combined, coverage, ranks):
    folder.mkdir(exist_ok=False)
    chosen = ("tt_axis_distance_m", "ll_orthogonal_m", "ll_angle_deg", "tl_line_min_3d_m")
    labels = ("TT axis distance (m)","LL orthogonal distance (m)","LL angle (degrees)","TL line-to-tower (m)")
    fig,axes = plt.subplots(2,2,figsize=(9.5,6.5),layout="constrained")
    for ax,name,label in zip(axes.flat,chosen,labels):
        values = combined["features"][name]
        pos = (combined["truth"]==TARGET[name]) & (combined["pred"]!=TARGET[name])
        neg = combined["truth"]==0
        v = [values[m & np.isfinite(values)] for m in (pos,neg)]
        available = np.concatenate(v)
        if len(available):
            lo,hi = float(available.min()),float(available.max())
            bins = np.linspace(lo,hi if hi>lo else lo+1,32)
            for name2, vals, color in zip(("Missed target","Background"), v, ("#ac491e","#186878")):
                if len(vals):
                    counts,_ = np.histogram(vals,bins)
                    ax.stairs(counts/len(vals),bins,color=color,label=f"{name2} (n={len(vals):,})")
            ax.legend(fontsize=8,frameon=False)
        ax.set(title=label,ylabel="Share per bin")
        ax.grid(axis="y",alpha=.2)
    fig.savefig(folder/"feature_distributions.png",dpi=155)
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for ax,cls,names in zip(axes,(1,2),(("tt_nearest_3d_m","tt_axis_distance_m","tt_section_gap_m","tl_tower_min_3d_m"),
                                      ("ll_nearest_3d_m","ll_orthogonal_m","ll_angle_deg","tl_line_min_3d_m"))):
        pos = (combined["truth"]==cls)&(combined["pred"]!=cls)
        neg = combined["truth"]==0
        for name in names:
            scores = combined["features"][name]
            valid = (pos|neg)&np.isfinite(scores)
            group = pos[valid]
            if not group.any() or group.all():
                continue
            p,r,_ = precision_recall_curve(group,score_values(scores[valid],DIRECTION[name]))
            row = next(x for x in ranks if x["scene"]=="ALL_VAL" and x["scope"]=="A+B" and
                       x["feature"]==name and x["comparison"]=="missed_target_vs_background")
            ax.plot(r,p,label=f'{name} · AP {row["average_precision"]:.3f}')
        ax.set(title=("Tower" if cls==1 else "Line"),xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1))
        if ax.lines:
            ax.legend(fontsize=7,frameon=False)
    fig.savefig(folder/"precision_recall.png",dpi=155)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(9,4.0),layout="constrained")
    names, values = [], []
    for row in coverage:
        if row["scope"]!="A+B" or row["scene"]=="ALL_VAL" or not row["full_scene_missed"]:
            continue
        names.append(row["scene"]+" "+row["target"])
        total = row["full_scene_missed"]
        values.append([row[k]/total for k in ("missed_in_candidates","missed_with_seed_evidence","missed_with_fitted_structure")])
    x = np.arange(len(names))
    if len(x):
        for i,(label,color) in enumerate(zip(("In search","Seed in range","Fitted structure"),("#496685","#21847b","#c3632d"))):
            ax.bar(x+(i-1)*.25,np.asarray(values)[:,i],.23,label=label,color=color)
        ax.legend(frameon=False,ncol=3)
    ax.set(xticks=x,xticklabels=names,ylim=(0,1.03),ylabel="Share of all V5 misses")
    fig.savefig(folder/"candidate_coverage.png",dpi=155)
    plt.close(fig)


def evaluate_run(out, folder, packages):
    items, coverage, pairs = [], [], []
    for sid in SCENES:
        data, coverage_rows, relations = scene_evaluation(sid,folder,packages[sid]["relations"])
        items.append(data)
        coverage.extend(coverage_rows)
        pairs.extend(relations)
    for target in ("Tower","Line"):
        for scope in ("A","B","A+B"):
            rows = [r for r in coverage if r["scene"]!="ALL_VAL" and r["target"]==target and r["scope"]==scope]
            coverage.append(dict(scene="ALL_VAL",target=target,scope=scope,
                                 **{k:sum(r[k] for r in rows) for k in rows[0] if k not in ("scene","target","scope")}))
    combined = concatenate(items)
    stats,ranks = rank_points([*items,combined])
    pair_stats,pair_ranks = rank_pairs(pairs)
    ranks.extend(pair_ranks)
    write_csv(out/"tt_feature_statistics.csv",[r for r in stats if r["feature"].startswith("tt_")])
    write_csv(out/"ll_feature_statistics.csv",[r for r in stats if r["feature"].startswith("ll_")])
    write_csv(out/"tl_feature_statistics.csv",[r for r in stats if r["feature"].startswith("tl_")] + pair_stats)
    write_csv(out/"tl_relation_statistics.csv",pairs,("scene","tower_component","line_component","endpoint",
                                                   "line_endpoint_orig_idx","nearest_tower_orig_idx"))
    write_csv(out/"feature_discriminability.csv",ranks)
    write_csv(out/"candidate_coverage.csv",coverage)
    scene_rows = []
    for sid,pkg in packages.items():
        g = {r["kind"]:r for r in pkg["seed_stats"] if r["kind"]!="expansion"}
        a = next(r for r in coverage if r["scene"]==sid and r["scope"]=="A+B")
        pp=[r for r in pairs if r["scene"]==sid]
        scene_rows.append(dict(scene=sid,tower_seed=g["tower"]["points"],line_seed=g["line"]["points"],
                               expansion=pkg["expansion"],tower_components=g["tower"]["components"],
                               line_components=g["line"]["components"],candidate_points=a["candidate_points"],
                               candidate_background=a["candidate_background"],tl_pairs=len(pp),
                               directional_pairs=sum(r["directional_support"] for r in pp),
                               both_component_majorities_correct=sum(r["both_component_majorities_correct"] is True for r in pp)))
    write_csv(out/"scene_summary.csv",scene_rows)
    plot_figures(out/"figures",combined,coverage,ranks)
    return coverage,ranks,scene_rows,pairs
