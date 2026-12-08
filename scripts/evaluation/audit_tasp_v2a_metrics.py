"""对 TASP-2A 冻结点级结果复算指标，单独落盘更正版。"""
import argparse
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"code/tasp_v0"))
from inspect_data import SCENES,load_points,read_csv,read_json,read_truth,sha,v5,write_csv,write_json

SOURCES={"A1":200700,"A2":200900,"A3":200601}
GN=("G0","G1","G2","G3")


def equal(raw,numerator,denominator):
    assert raw=="" if not denominator else np.isclose(float(raw),numerator/denominator,rtol=1e-12,atol=1e-12)


def point_stats(row, truth, misses, idx, full, missed_count):
    take=truth[idx]
    labels=(0,1,2,255)
    names=("true_background","true_tower","true_line","truth_ignore")
    by=[int((take==k).sum()) for k in labels]
    assert int(row["points"])==len(take)
    assert by==[int(row[k]) for k in names]
    ok=sum(by[:3])
    equal(row["precision"],by[2],ok)
    equal(row["scene_line_recall"],by[2],full)
    num=int(misses[idx].sum())
    assert num<=missed_count
    return num,num/missed_count if missed_count else None


def audit(run):
    data=ROOT/"data/processed/tasp_v2a"/run
    parent=ROOT/"experiments/tasp_v2a"
    source=parent/"line_seed_discovery"/run
    read=read_json(source/"prediction_freeze.json")
    assert read["geometry_and_evidence_frozen"] and not read["precise_labels_opened"]
    assert all(sha(Path(p))==d for r in read["scenes"] for p,d in r["geometry_outputs_sha256"].items())
    files=("candidate_generation_statistics","graph_ablation_metrics","new_seed_precision_recall",
           "line_component_statistics","candidate_by_v5_label","line_evidence_coverage_comparison",
           "tower_vs_line_discriminability")
    originals={k:read_csv(source/f"{k}.csv") for k in files}
    corrections={}
    changes={}
    for sid in SCENES:
        xyz,coarse,_,base,_=load_points(sid)
        truth=read_truth(sid,xyz,coarse)
        full=int((truth==2).sum())
        misses=(truth==2)&(base!=2)
        nmiss=int(misses.sum())
        with np.load(data/f"{sid}_candidates.npz",allow_pickle=False) as nc,np.load(data/f"{sid}_graphs.npz",allow_pickle=False) as ng:
            c={k:nc[k] for k in ("orig_idx","cache_idx","cache_loose","cache_strict","old_seed")}
            g={k:ng[k] for k in ("labels","qualified","independent")}
        idx=c["orig_idx"]
        semantic=coarse[idx]
        scopes={"all":np.ones(len(idx),bool),**{k:semantic==v for k,v in SOURCES.items()},"cross_raw":semantic!=200700}
        for name in files[:3]:
            for r in (r for r in originals[name] if r["scene"]==sid):
                if name==files[0]:
                    group,rule=r["source"],r["rule"]
                    if group=="A0":
                        used=idx[c["old_seed"]]
                    else:
                        cache=c["cache_idx"]
                        mode="cache_loose" if rule.startswith("loose") else "cache_strict"
                        valid=c[mode].any(axis=1) if rule=="loose_union" else c[mode][:,[16,32,64].index(int(rule.split("K")[1].split("_")[0]))]
                        code=SOURCES[group]
                        used=cache[(coarse[cache]==code)&valid]
                        equal(r["source_line_recall"],int((truth[used]==2).sum()),int(np.sum((truth==2)&(coarse==code))))
                    assert int(r["v5_background"])==int((base[used]==0).sum())
                    assert int(r["v5_tower"])==int((base[used]==1).sum())
                else:
                    j=GN.index(r["group"])
                    within=scopes[r["source_scope"]]
                    table=g["labels"][j]>=0
                    if name==files[2] and j:
                        table={"loose_nonseed_nodes":table,"qualified_all_new":g["qualified"][j],
                               "qualified_seed_free":g["independent"][j]}[r["selection"]]&~c["old_seed"]
                    used=idx[within&table]
                num,rate=point_stats(r,truth,misses,used,full,nmiss)
                if name==files[2]:
                    assert int(r["missed_line_recovered"])==num and int(r["v5_missed_line"])==nmiss
                    equal(r["recovery_of_v5_missed_line"],num,nmiss)
                    continue
                if name==files[0]:
                    assert int(r["newly_covered_missed_line"])==num
                old=float(r["recovery_of_v5_missed_line"]) if r["recovery_of_v5_missed_line"] else None
                changes[name]=changes.get(name,0)+int(old!=rate)
                corrected=dict(r,recovery_of_v5_missed_line=rate,v5_missed_line_denominator=nmiss,
                               newly_covered_missed_line=num)
                corrections.setdefault(name,[]).append(corrected)
        for r in (r for r in originals["line_component_statistics"] if r["scene"]==sid):
            valid=sum(int(r[k]) for k in ("true_line","true_tower","true_background"))
            assert valid+int(r["truth_ignore"])==int(r["points"])
            equal(r["line_precision"],int(r["true_line"]),valid)
    for r in originals["line_evidence_coverage_comparison"]:
        counts=[int(r[k]) for k in ("candidates","old_evidence","new_evidence","both","gained","lost")]
        n,old,new,both,gained,lost=counts
        assert new==both+gained and old==both+lost and old+gained<=n
        for k,num in (("old_coverage",old),("new_coverage",new),("old_or_new_coverage",old+gained)):
            equal(r[k],num,n)
    for r in originals["tower_vs_line_discriminability"]:
        n,p=int(r["valid_negative"]),int(r["valid_positive"])
        equal(r["valid_prevalence"],p,p+n)
        assert all(r[k]=="" for k in ("roc_auc","average_precision")) if not p or not n else all(
            0<=float(r[k])<=1 for k in ("roc_auc","average_precision"))
    assert all(changes.values())
    rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    output=parent/"metric_audit"/rid
    output.mkdir(parents=True,exist_ok=False)
    for name,rs in corrections.items():
        write_csv(output/f"{name}_corrected.csv",rs)
    example=next(r for r in corrections[files[0]] if (r["scene"],r["source"],r["rule"])==("1116","A1","loose_union"))
    write_json(output/"audit.json",dict(status="PASS",source_run=run,changes=changes,example=example,
        source_artifact_sha256={str((source/f"{k}.csv").relative_to(ROOT)):sha(source/f"{k}.csv") for k in files},
        source_point_outputs_unchanged=True,script_sha256=sha(Path(__file__)),
        denominator="场景所有精标 Line 且 V5 预测非 Line",numerator="当前范围中新覆盖的精标 Line 且 V5 预测非 Line",
        human_ignore_excluded_from_precision_and_miss_denominators=True))
    print(output,changes,example,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    args=p.parse_args()
    assert args.run_id==Path(args.run_id).name
    audit(args.run_id)
