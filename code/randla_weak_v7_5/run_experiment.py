"""新编号启动 V7.5。首先冻结并验证原始 G0，再执行邻域对照。"""
import argparse
from datetime import datetime
import sys
import time
import traceback

import numpy as np

from audit_train_eval_pipeline import source_audit
from build_inference_plan import freeze_plan, knn_plan, original_plan
from common import (CFG, HERE, PROJECT, SCENES, SCOPES, SEEDS, SPLITS, confusion, metrics, original,
                    prepare_models, read_coords, read_csv, read_json, read_truth, same_hash, sha, write_json)
from evaluate_context_ablation import g0

EXP = PROJECT / "experiments/randla_v7_5/neighborhood_consistency"
DATA = PROJECT / "data/processed/inference_v7_5"


def check_archived(path, tag):
    blob = original.git(PROJECT, "rev-parse", f"{tag}:{path.relative_to(PROJECT)}")
    assert blob == original.git(PROJECT, "hash-object", str(path)), path
    return path


def references():
    tag = CFG["archive_tag"]
    runs = [p.parent for p in (PROJECT / "experiments/randla_v7_4/stable_bn_label_ablation").glob("*/result.json")
            if read_json(p)["status"] == "PASS"]
    assert len(runs) == 1, runs
    run, = runs
    read = lambda name: read_json(check_archived(run / name, tag))
    config = read("config.json")
    assert config["experiment"]["momentum"] == CFG["momentum"]
    protocol = config["protocol"]
    ref = read("baseline_run_reference.json")
    assert ref["status"] == "PASS"
    weights = {int(r["seed"]): r for r in read_csv(check_archived(run / "checkpoint_manifest.csv", tag))
               if (r["group"], r["stage"], r["kind"], int(r["epoch"])) == ("P1", "RAW", "epoch", CFG["epoch"])}
    assert sorted(weights) == SEEDS
    expected = {}
    for seed in SEEDS:
        w = weights[seed]
        assert w["reused"] == "True"
        parent = original.Path(ref["seeds"][str(seed)]["raw_path"])
        assert original.Path(w["path"]).parent == parent
        expected[seed] = str(check_archived(parent / "validation_epoch_005.json", ref["tag"]))
    histories = list((PROJECT / "experiments/randla_v7/label_version_multiseed").glob("*/validation_input_sha256.json"))
    assert len(histories) == 1
    fingerprint = check_archived(histories[0], config["experiment"]["history_tag"])
    data = read_json(fingerprint)
    assert sorted(data) == SCENES
    manifest = SPLITS / "split_manifest.json"
    same_hash(manifest, protocol["split_manifest_sha256"])
    splits = read_json(manifest)["splits"]
    assert sorted(splits["val"]) == SCENES and len(splits["train"]) == 21
    assert not ((set(splits["train"]) | set(splits["val"])) & set(splits["test"]))
    return dict(archive=str(run), commit=original.git(PROJECT, "rev-parse", tag + "^{}"),
                protocol=protocol, weights=weights, validation_history=expected, validation_inputs=data)


def validate_baseline(out, paths, reference, frozen):
    results = {}
    for seed in SEEDS:
        history = read_json(original.Path(reference["validation_history"][seed]))
        cms = {}
        for sid in SCENES:
            xyz = read_coords(sid, SCENES, reference["validation_inputs"][sid]["raw"])
            truth = read_truth(sid, xyz, reference["validation_inputs"][sid]["fine"])
            row = next(r for r in paths if r["seed"] == seed and r["scene"] == sid)
            path = original.Path(row["path"])
            same_hash(path, row["sha256"])
            with np.load(path, allow_pickle=False) as data:
                assert np.array_equal(data["orig_idx"], np.arange(len(truth)))
                cms[sid] = confusion(truth, data["predicted"])
        cms.update({scope: sum(cms[s] for s in scenes) for scope, scenes in SCOPES.items() if scope not in SCENES})
        wants = {**history["by_scene"], "TOPOLOGY_DEV": history["topology_dev"], "ALL_VAL": history}
        scores = {}
        for scope, cm in cms.items():
            delta = cm - np.asarray(wants[scope]["confusion_matrix"])
            score = metrics(cm)
            exact = all(score[k] == wants[scope][k] for k in score)
            scores[scope] = dict(confusion_delta=delta.tolist(), exact=exact, **score)
        results[seed] = dict(scores=scores, state=frozen[seed], eval=True)
    passed = all(r["exact"] for seed in results.values() for r in seed["scores"].values())
    write_json(out / "baseline_reproduction.json", dict(status="PASS" if passed else "FAIL", seeds=results,
               ground_truth_policy="G0 all seeds and scenes frozen before independent baseline scoring; other variants never consume fine labels"))
    assert passed, "G0 与冻结历史不一致，停止后续对照"


def prepare():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out, local = EXP / run_id, DATA / run_id
    out.mkdir(parents=True)
    local.mkdir(parents=True)
    print(f"RUN {run_id}", flush=True)
    try:
        source_audit(out)
        ref = references()
        write_json(out / "config.json", dict(frozen=CFG, reference=ref, command=[sys.executable, "-B", *sys.argv],
                    git_head=original.git(PROJECT, "rev-parse", "HEAD"), indices_and_predictions=str(local),
                    source_sha256={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py", ".json")},
                    g1="fixed first eligible Morton point as anchor; float64 center in G0 order",
                    g2="complete scene KNN input ordered by Morton rank before shared deterministic permutation",
                    g3="complete scene KNN input in query order before the same deterministic permutation",
                    g2_g3_center="same float64 mean in canonical query order; G0 uses its own input set",
                    owner="nearest among containing KNN contexts; lower frozen anchor ordinal on exact ties",
                    eval_fine_policy="First score frozen G0 for exact legacy gate. Freeze the entire stage's predictions before its comparisons.",
                    val_scene_roles=dict(ALL_VAL=SCENES, TOPOLOGY_DEV=["1116", "2428"]),
                    test_data_used=False))
        models, states = prepare_models(ref["protocol"], ref["weights"])
        paths, resources, plans = [], [], {}
        for sid in SCENES:
            xyz = read_coords(sid, SCENES, ref["validation_inputs"][sid]["raw"])
            base = original_plan(xyz, sid)
            start = time.perf_counter()
            local_plan = knn_plan(xyz, sid, base)
            files = {}
            for name, plan in (("G0_G1", base), ("matched_subset", local_plan)):
                path = local / f"plan_{sid}_{name}.npz"
                files[name] = dict(path=str(path), indices_sha256=freeze_plan(path, plan), sha256=sha(path))
            plans[sid] = dict(files=files, raw_points=len(xyz), g0_blocks=len(base["rows"]),
                              tail_valid=int(base["mask"][-1].sum()), matched_anchors=len(local_plan["anchors"]),
                              covered=int((local_plan["owner"] >= 0).sum()), planning_seconds=time.perf_counter()-start)
        write_json(out / "inference_plan_audit.json", dict(status="FROZEN", scenes=plans))
        for sid in SCENES:
            xyz = read_coords(sid, SCENES, ref["validation_inputs"][sid]["raw"])
            base_file = plans[sid]["files"]["G0_G1"]
            path = original.Path(base_file["path"])
            same_hash(path, base_file["sha256"])
            with np.load(path, allow_pickle=False) as f:
                base = dict(f)
            g0(local, models, states, sid, xyz, base, paths, resources)
            print(f"G0_FROZEN {sid}", flush=True)
        write_json(out / "point_prediction_manifest.json", paths)
        write_json(out / "g0_resources.json", resources)
        validate_baseline(out, paths, ref, states)
        write_json(out / "result.json", dict(status="G0_PASS", run=run_id, seeds=SEEDS, scene_count=len(SCENES)))
        print(f"G0_PASS {run_id}", flush=True)
    except Exception:
        write_json(out / "result.json", dict(status="FAIL", stage="G0", traceback=traceback.format_exc()))
        raise
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--g0-only", action="store_true")
    modes.add_argument("--resume", metavar="G0_PASS_RUN_ID")
    args = parser.parse_args()
    run_id = args.resume or prepare()
    if not args.g0_only:
        from finish_experiment import finish
        finish(run_id)


if __name__ == "__main__":
    main()

