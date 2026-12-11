"""加载已冻结的 V7.4/V7.5 协议。"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"randla_weak_v7_5"))
from common import (PROJECT, RAW, FINE, SPLITS, SCENES, SCOPES, N_POINTS, array_hash, csv_out, read_csv,
                    read_coords, read_truth, read_json, same_hash, sha, write_json, original)

CFG = read_json(ROOT/"config.json")
EXP = PROJECT/"experiments/randla_geo_v8_0/geometry_feature_ablation"
DATA = PROJECT/"data/processed/geometry_network_v8_0"


def archived(path,tag):
    blob = original.git(PROJECT,"rev-parse",f"{tag}:{path.relative_to(PROJECT)}")
    assert blob == original.git(PROJECT,"hash-object",str(path)),path
    return path


def references():
    diag = PROJECT/CFG["diagnosis"]
    tag = CFG["diagnosis_tag"]
    def diag_json(name):
        return read_json(archived(diag/name,tag))
    conf = diag_json("config.json")
    result = diag_json("result.json")
    assert result["status"]=="PASS" and result["g0_exact_scopes"]==15 and not result["test_data_used"]
    assert result["full_knn"]["actual_proposed_blocks"]==3860
    assert conf["frozen"]["momentum"]==CFG["bn_momentum"] and conf["frozen"]["seeds"]==CFG["seeds"]
    ref = conf["reference"]
    base = Path(ref["archive"])
    base_tag = CFG["baseline_tag"]
    frozen = read_json(archived(base/"config.json",base_tag))
    assert frozen["protocol"]==ref["protocol"] and frozen["experiment"]["groups"]["P1"]==CFG["supervision"]
    ini = archived(base/"initial_state_audit.json",base_tag)
    labels = archived(base/"label_integrity_audit.csv",base_tag)
    proof = archived(base/"checkpoint_manifest.csv",base_tag)
    rep = archived(diag/"full_scene_metrics.csv",tag)
    plans = diag_json("inference_plan_audit.json")["scenes"]
    files = {sid:{k:plans[sid]["files"][k] for k in ("G0_G1","full_scene")} for sid in SCENES}
    return dict(baseline=str(base),diagnosis=str(diag),baseline_commit=original.git(PROJECT,"rev-parse",base_tag+"^{}"),
                diagnosis_commit=original.git(PROJECT,"rev-parse",tag+"^{}"),protocol=ref["protocol"],
                initial=str(ini),labels=str(labels),weight_manifest=str(proof),historical_g2=str(rep),
                model_source=ref["weights"],validation_inputs=ref["validation_inputs"],plans=files)
