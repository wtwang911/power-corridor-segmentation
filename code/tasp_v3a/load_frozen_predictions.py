"""核验 TASP-1、TASP-2C 和局部诊断的冻结输入。"""
from pathlib import Path
import numpy as np

from inspect_data import ROOT,SCENES,load_points,read_csv,read_json,sha,v5
from run_diagnosis import read_npz


def references(cfg):
    l=ROOT/"experiments/tasp_v2c/line_propagation"/cfg["line_run"]
    t=ROOT/"experiments/tasp_v1/tower_propagation"/cfg["tower_run"]
    lc,tc=read_json(l/"config.json"),read_json(t/"config.json")
    assert read_json(l/"result.json")["status"]==read_json(t/"result.json")["status"]=="PASS"
    assert lc["baseline_tower"]==cfg["tower_run"]
    split=read_json(v5.SPLITS/"split_manifest.json")
    assert cfg["data_version"]==lc["dataset_version"]==tc["dataset_version"]==split["version"]
    assert set(cfg["scenes"])==set(SCENES)==set(split["splits"]["val"])
    assert set(cfg["scenes"]).isdisjoint((*split["splits"]["train"],*split["splits"]["test"]))
    lf=read_json(l/"prediction_freeze.json")
    assert lf["status"]=="PASS" and not lf["precise_labels_opened"]
    line={r["scene"]:r for r in lf["scenes"]}
    assert read_json(t/"baseline_reproduction.json")["predictions_frozen_before_precise_labels"]
    tower={r["scene"]:r for r in read_csv(t/"scene_execution.csv")}
    assert set(line)==set(tower)==set(cfg["scenes"])
    gid=tc["tasp0_run"]
    pools=dict(tower=t,line=l,tasp0=ROOT/"data/processed/tasp_v0"/gid,
               tasp0_run=gid,fragments=ROOT/"data/processed/tasp_v2b"/lc["baseline_2b"],line_data=Path(lc["local_data"]))
    h={str(x.relative_to(ROOT)):sha(x) for x in (l/"prediction_freeze.json",l/"config.json",
       l/"baseline_reproduction.json",l/"connection_review_manifest.csv",t/"config.json",t/"scene_execution.csv",
       t/"baseline_reproduction.json")}
    for s in cfg["scenes"]:
        a,b=line[s],tower[s]
        h[str(Path(a["predictions"]).relative_to(ROOT))]=a["sha256"]
        tower_file=ROOT/"data/processed/tasp_v1"/cfg["tower_run"]/f"{s}_predictions.npz"
        # TASP-1 冻结清单的记录即该场景点级文件摘要。
        assert str(tower_file)==b["prediction_file"]
        h[str(tower_file.relative_to(ROOT))]=b["sha256"]
        for path in (pools["tasp0"]/f"{s}_geometry.json",pools["tasp0"]/f"{s}_relations.npz"):
            key=str(path.relative_to(ROOT))
            h[key]=tc["inputs_sha256"][key]
        if s in ("1116","2428"):
            for name in ("fragments","edges"):
                key=str((pools["fragments"]/f"{s}_{name}.json").relative_to(ROOT))
                h[key]=lc["input_sha256"][key]
        for name,dig in a["ply_sha256"].items():
            h[str((pools["line_data"]/name).relative_to(ROOT))]=dig
    # 复现使用的原始 H5、几何缓存、种子规则及数据集清单。
    for key,dig in lc["input_sha256"].items():
        if key.startswith(("data/raw/","data/processed/geometry_pilot_v1/","data/processed/splits_v1/",
                           "scripts/pseudo_label/generate_pseudo_v5.py")):
            h[key]=dig
    for key in ("tasp_v1","tasp_v2c"):
        config=tc if key=="tasp_v1" else lc
        scripts=config["code_sha256"] if key=="tasp_v1" else {
            f"code/tasp_v2c/{f}":v for f,v in config["script_sha256"].items()}
        h.update(scripts)
    assert all(not k.startswith("data/processed/fine_labeled_v1/") for k in h)
    assert all(sha(ROOT/k)==digest for k,digest in h.items())
    return pools,line,tower,h


def read_scene(s, cfg, pools, line, tower):
    xyz,coarse,_,base,prov=load_points(s)
    old=read_npz(Path(line[s]["predictions"]),("orig_idx","v5_prediction","v5_provenance","mask_L0","mask_L3-F4",
           "score_L0","score_L3-F4","tower_d2_mask","tower_d2_score","loose_pass","seed_orig_idx","nearest_m"))
    fixed=read_npz(Path(tower[s]["prediction_file"]),("orig_idx","groups","multipliers","added_masks","d",
                   "v5_prediction","v5_provenance"))
    q=old["orig_idx"]
    assert np.array_equal(q,np.flatnonzero((coarse==cfg["raw_semantic"])&(base==255)))
    assert np.all(np.diff(q)>0)
    for part in (old,fixed):
        assert np.array_equal(base,part["v5_prediction"]) and np.array_equal(prov,part["v5_provenance"])
    use=fixed["added_masks"][fixed["groups"].tolist().index("D"),fixed["multipliers"].tolist().index(2.)]
    picked=fixed["orig_idx"][use]
    t=np.isin(q,picked,assume_unique=True)
    assert t.sum()==len(picked) and np.array_equal(t,old["tower_d2_mask"])
    assert np.array_equal(np.exp(-.5*fixed["d"][use]**2),old["tower_d2_score"][np.searchsorted(q,picked)])
    l,f=old["mask_L0"][0],old["mask_L3-F4"][0]
    assert np.array_equal(l,old["loose_pass"].any(axis=1))
    assert all(np.isfinite(score[mask]).all() for score,mask in (
        (old["score_L0"],l),(old["score_L3-F4"],f),(old["tower_d2_score"],t)))
    return xyz,dict(orig_idx=q,v5_prediction=base,v5_provenance=prov,v5_candidate_provenance=prov[q],
                    D=t,L0=l,F4=f,D_score=old["tower_d2_score"],L0_score=old["score_L0"],F4_score=old["score_L3-F4"],
                    loose_pass=old["loose_pass"],line_seed_distance_m=old["nearest_m"],line_seed_orig_idx=old["seed_orig_idx"])
