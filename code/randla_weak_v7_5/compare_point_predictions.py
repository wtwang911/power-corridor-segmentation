"""同 orig_idx 匹配评分、错对翻转、区域和多种子配对统计。"""
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from common import CFG, CLASSES, SCENES, SCOPES, SEEDS, confusion, metrics, read_coords, read_truth, same_hash

ERRORS = ((0,1,"background_to_tower"), (0,2,"background_to_line"), (1,2,"tower_to_line"), (2,1,"line_to_tower"))
PAIRS = (("G0","G1"), ("G0","G2"), ("G2","G3"), ("G0","G3"))


def load_prediction(row):
    path = Path(row["path"])
    same_hash(path, row["sha256"])
    with np.load(path, allow_pickle=False) as f:
        idx, labels, prob = f["orig_idx"], f["predicted"], f["probabilities"]
    assert len(idx)==row["points"]==len(labels)==len(prob)
    assert (np.diff(idx)>0).all()
    return idx, labels, prob


def score_columns(cm):
    result = metrics(cm)
    main = {k:result[k] for k in ("valid_points","foreground_miou","miou","oa")}
    classes = {f"{c.lower()}_{metric}":value for c,values in result["classes"].items() for metric,value in values.items()}
    errors = {key:int(cm[i,j]) for i,j,key in ERRORS}
    counts = {f"predicted_{class_name.lower()}":int(cm[:,i].sum()) for i,class_name in enumerate(CLASSES)}
    truth = {f"true_{class_name.lower()}":int(cm[i].sum()) for i,class_name in enumerate(CLASSES)}
    return dict(**main, **classes, **errors, **counts, **truth, confusion_matrix=str(cm.tolist()))


def area_masks(path, ids, truth):
    with np.load(path,allow_pickle=False) as data:
        indices=data["orig_idx"]
        assert np.array_equal(np.sort(indices),np.arange(len(indices)))
        order = np.empty(len(indices),dtype=np.int32)
        order[indices] = np.arange(len(indices),dtype=np.int32)
        pos = order[ids]
        radius = data["full_k16_m"][pos]
        edge = data["morton_rank_edge"][pos].astype(bool)
        complete = data["knn_overlap"][pos] == 1
    # 塔杆和导线区域仅用于分析，使用冻结的几何代理和冻结后精标。
    return {"ALL":np.ones(len(ids),dtype=bool),
            "Morton_edge":edge, "Morton_interior":~edge, "G0_KNN_complete":complete,
            "G0_KNN_incomplete":~complete, "Line_interior":(truth==2)&~edge&complete,
            "Tower_sparse_proxy":(truth==1)&(radius>=CFG["sparse_tower_k16_m"]),
            "Tower_dense_proxy":(truth==1)&(radius<=CFG["dense_tower_k16_m"]),
            **{f"true_{c}":truth==i for i,c in enumerate(CLASSES)}}


def transitions(y, a, b, pa, pb):
    cm_a, cm_b = confusion(y,a), confusion(y,b)
    counts = dict(points=len(a), same=int((a==b).sum()), corrected=int(((a!=y)&(b==y)).sum()),
                  corrupted=int(((a==y)&(b!=y)).sum()),
                  predicted_Tower_to_Line=int(((a==1)&(b==2)).sum()),
                  predicted_Line_to_Tower=int(((a==2)&(b==1)).sum()))
    for i,j,key in ERRORS:
        counts[f"before_{key}"] = int(cm_a[i,j])
        counts[f"after_{key}"] = int(cm_b[i,j])
    for name, p in (("before",pa),("after",pb)):
        totals = p.sum(axis=0,dtype=np.float64)
        for i,c in enumerate(CLASSES):
            counts[f"{name}_sum_p_{c}"] = float(totals[i])
        counts[f"{name}_sum_max_p"] = float(p.max(axis=1).sum(dtype=np.float64))
    return counts


def aggregate_transitions(entries):
    count = {k:sum(e[k] for e in entries) for k in entries[0]}
    points = count["points"]
    result = dict(points=points, same=count["same"], agreement=count["same"]/points if points else None)
    result.update({k:v for k,v in count.items() if k not in result and "_sum_" not in k})
    for _,_,error in ERRORS:
        result[f"delta_{error}"] = count[f"after_{error}"]-count[f"before_{error}"]
    for key in ("p_Background","p_Tower","p_Line","max_p"):
        x, y = (count[f"{side}_sum_{key}"] for side in ("before","after"))
        result.update({f"before_mean_{key}":x/points if points else None,
                       f"after_mean_{key}":y/points if points else None,
                       f"delta_mean_{key}":(y-x)/points if points else None})
    return result


def evaluate_predictions(rows, ref, local, scope_type, details=False):
    lookup = {(r["scope"],r["method"],r["scene"],r["seed"]):r for r in rows}
    matrix, changes, coverage = {}, {}, {}
    for sid in SCENES:
        raw = ref["validation_inputs"][sid]
        xyz = read_coords(sid,SCENES,raw["raw"])
        fine = read_truth(sid,xyz,raw["fine"])
        del xyz
        for seed in SEEDS:
            selected = {m:lookup[(scope_type,m,sid,seed)] for m in ("G0","G1","G2","G3")
                        if (scope_type,m,sid,seed) in lookup}
            for m in ("G0","G1"):
                selected.setdefault(m,lookup[("full_scene",m,sid,seed)])
            pred = {m:load_prediction(r) for m,r in selected.items()}
            target = pred["G2" if scope_type=="matched_subset" else "G0"][0]
            y = fine[target]
            valid = y!=255
            compare_idx = target[valid]
            values = {}
            for m,(idx,labels,prob) in pred.items():
                pos = np.searchsorted(idx,compare_idx)
                assert np.array_equal(idx[pos],compare_idx), (m,sid,seed)
                values[m]=(labels[pos],prob[pos])
                matrix[(m,sid,seed)]=confusion(y[valid],values[m][0])
            coverage[sid] = dict(raw_points=len(fine), total_valid=int((fine!=255).sum()), geometry_covered=len(target),
                                 evaluated=int(valid.sum()), ignored_in_coverage=int((~valid).sum()),
                                 index_sha256=selected["G2" if scope_type=="matched_subset" else "G0"]["sha256"])
            if not details:
                continue
            y = y[valid]
            areas = area_masks(local/f"region_features_{sid}.npz",compare_idx,y)
            for a,b in PAIRS:
                if a not in values or b not in values:
                    continue
                pa, pb = values[a], values[b]
                for area, mask in areas.items():
                    changes[(a,b,area,sid,seed)] = transitions(y[mask],pa[0][mask],pb[0][mask],pa[1][mask],pb[1][mask])
    metrics_rows, comparison_rows = [], []
    methods = sorted({m for m,_,_ in matrix})
    for scope, sites in SCOPES.items():
        for seed in SEEDS:
            for method in methods:
                cm = sum(matrix[(method,sid,seed)] for sid in sites)
                metrics_rows.append(dict(scope_type=scope_type, scope=scope, seed=seed, method=method, **score_columns(cm)))
            combinations = {(a,b,area) for a,b,area,_,_ in changes}
            for a,b,area in sorted(combinations):
                stats = aggregate_transitions([changes[(a,b,area,sid,seed)] for sid in sites])
                comparison_rows.append(dict(scope_type=scope_type, scope=scope, seed=seed,
                                            reference=a, method=b, region=area, **stats))
    return metrics_rows, comparison_rows, coverage


def paired(rows, comparisons):
    keyed = defaultdict(dict)
    full = {(r["scope_type"],r["scope"],r["seed"],r["method"]):r for r in rows}
    metrics_keys = ["foreground_miou","tower_iou","line_iou","line_recall","tower_recall",
                    "background_to_tower","background_to_line","tower_to_line","line_to_tower"]
    for stage, scope, seed, method in sorted(full):
        after = full[(stage,scope,seed,method)]
        for reference, target in PAIRS:
            key = (stage,scope,seed,reference)
            if method != target or key not in full:
                continue
            before = full[key]
            for metric in metrics_keys:
                a,b = before[metric],after[metric]
                if a is not None and b is not None:
                    keyed[(stage,scope,reference,target,metric)][seed]=float(b-a)
    for row in comparisons:
        if row["region"]=="ALL":
            k = (row["scope_type"],row["scope"],row["reference"],row["method"],"prediction_agreement")
            keyed[k][row["seed"]] = row["agreement"]
    return [dict(scope_type=stage, scope=scope, reference=ref, method=m, metric=metric, seed=seed, delta=value,
                 paired_mean=mean(values.values()), sample_std=stdev(values.values()) if len(values)>1 else None,
                 seed_count=len(values), positive_count=sum(v>0 for v in values.values()))
            for (stage,scope,ref,m,metric),values in sorted(keyed.items()) for seed,value in sorted(values.items())]


def full_scene_gate(local_rows):
    k = {(r["method"],r["seed"]):r for r in local_rows if r["scope"]=="ALL_VAL"}
    support = {c:k[("G0",SEEDS[0])][f"true_{c}"] for c in ("tower","line")}
    threshold = CFG["local_gate_min_absolute_foreground_miou_change"]
    min_seeds = CFG["local_gate_min_agreeing_seeds"]
    effects = {m:[k[(m,s)]["foreground_miou"]-k[("G0",s)]["foreground_miou"] for s in SEEDS] for m in ("G2","G3")}
    effect_pass = any(max(sum(x>=threshold for x in values),sum(x<=-threshold for x in values))>=min_seeds
                      for values in effects.values())
    support_pass = min(support.values()) >= CFG["local_gate_min_points_per_foreground_class"]
    return dict(passed=support_pass and effect_pass, support=support, support_pass=support_pass,
                effects=effects, effect_pass=effect_pass, minimum_abs_delta=threshold,
                minimum_agreeing_seeds=min_seeds)

