"""完成冻结 G0 之后的输入次序、局部上下文与有条件的整景推理。"""
from pathlib import Path
import time
import traceback

import numpy as np

from analyze_neighborhood_distribution import analyze
from build_inference_plan import freeze_plan, knn_plan
from common import (CFG, HERE, PROJECT, SCENES, SCOPES, SEEDS, csv_out, prepare_models, read_coords, read_json,
                    same_hash, sha, state_hashes, write_json)
from compare_point_predictions import evaluate_predictions, full_scene_gate, paired
from evaluate_context_ablation import host_memory, variants
EXP = PROJECT / "experiments/randla_v7_5/neighborhood_consistency"
DATA = PROJECT / "data/processed/inference_v7_5"


def load_plan(record):
    same_hash(Path(record["path"]), record["sha256"])
    with np.load(record["path"],allow_pickle=False) as f:
        return dict(f)


def full_plans(out, local, ref, plans):
    started = time.perf_counter()
    total = 0
    for sid in SCENES:
        xyz=read_coords(sid,SCENES,ref["validation_inputs"][sid]["raw"])
        base=load_plan(plans[sid]["files"]["G0_G1"])
        start=time.perf_counter()
        plan=knn_plan(xyz,sid,base,full=True)
        path=local/f"plan_{sid}_full_scene.npz"
        file=dict(path=str(path), indices_sha256=freeze_plan(path,plan), sha256=sha(path))
        plans[sid]["files"]["full_scene"]=file
        total+=len(plan["anchors"])
        plans[sid].update(full_knn_blocks=len(plan["anchors"]),full_knn_uncovered=int((plan["owner"]<0).sum()),
                          full_knn_plan_seconds=time.perf_counter()-start)
    complete=all(r["full_knn_uncovered"]==0 for r in plans.values())
    cap=CFG["full_scene_block_cap"]
    return dict(status="PASS" if complete and total<=cap else "RESOURCE_LIMIT", all_original_points_covered=complete,
                actual_proposed_blocks=total, max_blocks=cap, planning_seconds=time.perf_counter()-started)


def coverage_rows(plans, coverage_by_scope, full_decision):
    for mode,cov in coverage_by_scope.items():
        for method in ("G0","G1","G2","G3"):
            if method in ("G2","G3") and mode=="full_scene" and full_decision!="PASS":
                continue
            for scope,sites in SCOPES.items():
                points, valid, reached, evaluated, ignored=(sum(cov[s][k] for s in sites)
                                for k in ("raw_points","total_valid","geometry_covered","evaluated","ignored_in_coverage"))
                block_key="full_knn_blocks" if mode=="full_scene" else "matched_anchors"
                blocks=sum(plans[s]["g0_blocks" if method in ("G0","G1") else block_key] for s in sites)
                yield dict(scope_type=mode,method=method,scope=scope,blocks=blocks,total_original=points,total_valid=valid,
                           covered_original=reached,uncovered_original=points-reached,coverage=reached/points,
                           evaluated_once=evaluated,uncovered_valid=valid-evaluated,valid_coverage=evaluated/valid,
                           ignored_in_coverage=ignored)
    if full_decision=="RESOURCE_LIMIT":
        for scope, sites in SCOPES.items():
            points=sum(plans[s]["raw_points"] for s in sites)
            uncovered=sum(plans[s]["full_knn_uncovered"] for s in sites)
            yield dict(scope_type="proposed_only",method="G2_G3",scope=scope,
                       blocks=sum(plans[s]["full_knn_blocks"] for s in sites),total_original=points,total_valid=None,
                       covered_original=points-uncovered,uncovered_original=uncovered,coverage=(points-uncovered)/points,
                       evaluated_once=0,uncovered_valid=None,valid_coverage=None,ignored_in_coverage=None)


def finish(run_id):
    assert run_id and Path(run_id).name==run_id
    out, local = EXP/run_id, DATA/run_id
    s=read_json(out/"result.json")
    assert s["status"]=="G0_PASS"
    config=read_json(out/"config.json")
    assert config["frozen"]==CFG
    for file, digest in config["source_sha256"].items():
        same_hash(HERE/file,digest)
    ref=config["reference"]
    original_weights={int(k):v for k,v in ref["weights"].items()}
    manifests=read_json(out/"point_prediction_manifest.json")
    resources=read_json(out/"g0_resources.json")
    plans=read_json(out/"inference_plan_audit.json")["scenes"]
    try:
        models,frozen=prepare_models(ref["protocol"],original_weights)
        check=read_json(out/"baseline_reproduction.json")["seeds"]
        assert all(frozen[s]==check[str(s)]["state"] for s in SEEDS)
        for sid in SCENES:
            xyz=read_coords(sid,SCENES,ref["validation_inputs"][sid]["raw"])
            for method, key, phase in ((["G1"],"G0_G1","full_scene"), (["G2","G3"],"matched_subset","matched_subset")):
                variants(local, models, frozen, sid, xyz, load_plan(plans[sid]["files"][key]),
                         method, phase, manifests, resources)
        write_json(out/"point_prediction_manifest.json",manifests)
        snap, _, _=evaluate_predictions(manifests,ref,local,"matched_subset")
        gate=full_scene_gate(snap)
        write_json(out/"matched_gate.json",gate)
        print(f"MATCHED_GATE {gate}",flush=True)
        full=full_plans(out,local,ref,plans) if gate["passed"] else dict(status="MATCHED_EFFECT_OR_SUPPORT_BELOW_GATE")
        write_json(out/"inference_plan_audit.json",dict(status="FROZEN",scenes=plans,matched_gate=gate,full_scene=full))
        print(f"FULL_PLAN {full}",flush=True)
        if full["status"]=="PASS":
            for sid in SCENES:
                xyz=read_coords(sid,SCENES,ref["validation_inputs"][sid]["raw"])
                variants(local,models,frozen,sid,xyz,load_plan(plans[sid]["files"]["full_scene"]),["G2","G3"],
                         "full_scene",manifests,resources)
        write_json(out/"point_prediction_manifest.json",manifests)
        write_json(out/"checkpoint_protection.json",dict(status="PASS",models=frozen,eval=True,
                   final_states={seed:state_hashes(model) for seed,model in models.items()}, model_files=original_weights,
                   optimizer_updates=0, bn_recalibrations=0))
        for row in original_weights.values():
            same_hash(Path(row["path"]),row["sha256"])
        del models
        start=time.perf_counter()
        analyze(out, local, ref, plans)
        stats_seconds=time.perf_counter()-start
        resources.append(dict(scope="analysis",method="neighborhood_stats",scene="ALL",seed=None,
                              blocks=252+sum(v["g0_blocks"] for v in plans.values()),seconds=stats_seconds,
                              forward_seconds=None,cuda_peak_allocated_mib=None,cuda_peak_reserved_mib=None,**host_memory(),
                              timing_note="CPU geometry and stratification wall clock; process peak includes earlier inference"))
        csv_out(out/"resource_statistics.csv",resources)
        metric_rows, changes, coverage = [], [], {}
        for mode in ("matched_subset","full_scene"):
            values, pairs, values_cover=evaluate_predictions(manifests,ref,local,mode,details=True)
            csv_out(out/f"{mode}_metrics.csv",values)
            metric_rows.extend(values)
            changes.extend(pairs)
            coverage[mode]=values_cover
        csv_out(out/"coverage_statistics.csv",list(coverage_rows(plans,coverage,full["status"])))
        csv_out(out/"point_prediction_consistency.csv",changes)
        correction = [{k:v for k,v in r.items() if "mean_" not in k and k not in ("same","agreement")} for r in changes]
        csv_out(out/"corrected_vs_corrupted.csv",correction)
        csv_out(out/"paired_improvement.csv",paired(metric_rows,changes))
        from report_results import summarize
        summarize(out,local,gate,full,metric_rows,changes,manifests,resources)
    except Exception:
        write_json(out/"result.json",dict(status="FAIL",stage="after_g0",traceback=traceback.format_exc()))
        raise

