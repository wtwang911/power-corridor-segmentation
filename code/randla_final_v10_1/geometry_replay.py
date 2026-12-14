"""按 TASP-4 冻结规则重新预测验证场景，完成三景掩码核对后才接触精标。"""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for name in ("tasp_v0","tasp_v1","tasp_v2a","tasp_v2c","tasp_v3a","tasp_v4"):
    sys.path.insert(0,str(CODE/name))
from inspect_data import ROOT, SCENES, read_csv, read_json, read_truth, sha, v5
from load_frozen_rules import load, cache, raw_scene
from validate_reproduction import v5_replay
from joint_label_generation import decision, proposals
from evaluate_joint_propagation import matrix

V4 = ROOT/"experiments/tasp_v4/label_generation/20261209_182616_714975"
V5 = ROOT/"experiments/pseudo_label_v5/val/20261205_201524_815250"
MASKS = {"all_candidates":[200700,200601,200900],"electric_only":[200700]}
METHODS = ("V5","TASP-4A")


def replay(ref):
    cfg = read_json(CODE/"tasp_v4/config.json")
    for name,h in read_json(V4/"config.json")["script_sha256"].items():
        assert sha(CODE/"tasp_v4"/name)==h
    frozen = load(cfg)
    assert frozen["rules"]["gates"]==read_json(V4/"frozen_rules.json")["gates"]
    assert set(SCENES)==set(ref["validation_inputs"])=={"0923","1116","2428"}
    assert MASKS["all_candidates"]==v5.CONFIG["candidate_labels"]
    assert MASKS["electric_only"]==[v5.CONFIG["electric_label"]]
    assert all(read_json(V5/"config.json")[k]==val for k,val in v5.CONFIG.items())
    prior = {r["scene"]:r for r in read_json(V4/"validation_prediction_freeze.json")["scenes"]}
    old_matrices = {r["scope"]:r["complete_confusion"] for r in read_json(V4/"baseline_reproduction.json")["scopes"]
                    if r["version"]=="TASP-4A"}
    legacy = read_csv(V5/"validation_metrics.csv")
    report = dict(gates=frozen["rules"]["gates"]["TASP-4A"],masks=MASKS,scenes={},test_read=False)
    items = {}
    for sid in SCENES:
        xyz,coarse = raw_scene(sid,SCENES)
        assert not (coarse<0).any() and sha(v5.RAW/f"{sid}.h5")==ref["validation_inputs"][sid]["raw"]
        idx,feat = cache(sid,coarse)
        source = v5_replay(coarse,idx,feat)
        v,prov = source["pseudo_labels"],source["provenance"]
        q,t,line,scores,_ = proposals(sid,xyz,coarse,v,prov,idx,feat,frozen)
        a = v.copy()
        a[q] = decision(q,t,line["TASP-4A"],prov)
        prev = Path(prior[sid]["file"])
        assert sha(prev)==prior[sid]["sha256"]
        with np.load(prev,allow_pickle=False) as rec:
            assert np.array_equal(rec["orig_idx"],q) and np.array_equal(rec["TASP-4A"],a[q])
        with np.load(frozen["historical_files"][sid]["file"],allow_pickle=False) as rec:
            assert np.array_equal(v,rec["v5_prediction"]) and np.array_equal(prov,rec["v5_provenance"])
            assert np.array_equal(q,rec["orig_idx"]) and np.array_equal(t,rec["D"])
            assert np.array_equal(scores["line_score"],rec["L0_score"])
            assert np.array_equal(a[q],rec["eligible_predictions"][rec["case_names"].tolist().index("s0.5_J3")])
        masks = {k:np.isin(coarse,codes) for k,codes in MASKS.items()}
        for pred in (a,v):
            assert (pred[~masks["all_candidates"]]==0).all()
            assert not (np.isin(pred,[1,2])&~masks["electric_only"]).any()
        assert np.array_equal(a[v!=255],v[v!=255])
        items[sid] = dict(masks=masks,V5=v,**{"TASP-4A":a})
        report["scenes"][sid] = dict(points=len(v),raw=ref["validation_inputs"][sid]["raw"],
            historical_J3=frozen["historical_files"][sid]["sha256"],historical_4A=prior[sid]["sha256"],
            cache_sha256=sha(v5.FEATURE_DIR/f"{sid}_features.npz"),pointwise_exact=True,added=int((v!=a).sum()))
    # 精标仅用于对齐验证、计算混淆和误差分析。保留历史 4×4 矩阵只作复现凭证。
    for sid,item in items.items():
        xyz,coarse = raw_scene(sid,SCENES)
        assert sha(v5.FINE/f"{sid}.h5")==ref["validation_inputs"][sid]["fine"]
        y = item["truth"] = read_truth(sid,xyz,coarse).astype(np.uint8)
        assert matrix(y,item["TASP-4A"]).tolist()==old_matrices[sid]
        for key,mask in {"full_scene":np.ones(len(y),bool),**item["masks"]}.items():
            cm = matrix(y[mask],item["V5"][mask])[:3]
            for i,cl in enumerate(("Background","Tower","Line")):
                row, = [r for r in legacy if (r["scene"],r["scope"],r["class"])==(sid,key,cl)]
                tp = cm[i,i]
                assert (tp,cm[:,i].sum()-tp,cm[i].sum()-tp,cm.sum(),cm[:,:3].sum())==tuple(
                    int(row[k]) for k in ("tp","fp","fn","valid_points","assigned_points"))
        report["scenes"][sid].update(valid=int((y!=255).sum()),fine_sha256=ref["validation_inputs"][sid]["fine"],
                        V5_counts_exact=True,TASP_4A_matrix_exact=True)
    assert sum(r["added"] for r in report["scenes"].values())==6481
    assert sum(r["valid"] for r in report["scenes"].values())==6511006
    report.update(status="PASS",all_masks_frozen_before_fine=True)
    return items,report
