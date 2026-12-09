"""校验历史参数、完整精度分界和冻结索引来源。"""
from pathlib import Path

import h5py
import numpy as np

from inspect_data import ROOT, SCENES, FEATURE_NAMES, read_csv, read_json, sha, v5


def load(cfg):
    paths={k:ROOT/cfg[k] for k in ("v5_1_audit","v0_reference","tower_reference","line_reference","joint_reference")}
    dc=read_json(paths["tower_reference"]/"config.json")
    vc=read_json(paths["v0_reference"]/"config.json")
    lc=read_json(paths["line_reference"]/"config.json")
    jc=read_json(paths["joint_reference"]/"config.json")
    repair=read_json(paths["v5_1_audit"]/"config.json")
    assert all(read_json(paths[k]/"result.json")["status"]=="PASS" for k in ("line_reference","joint_reference","tower_reference"))
    assert repair["status"]=="PASS" and repair["output_directory"]==str(ROOT/cfg["v5_1_root"])
    assert dc["tasp0_run"]==paths["v0_reference"].name and lc["baseline_tower"]==paths["tower_reference"].name
    assert jc["line_run"]==paths["line_reference"].name and jc["tower_run"]==paths["tower_reference"].name
    assert 2. in dc["distance_multipliers"] and dc["candidate_raw_semantic"]==200700
    split_path=v5.SPLITS/"split_manifest.json"
    assert sha(split_path)==repair["split_manifest_sha256"]
    split=read_json(split_path)
    tr,va,te=(split["splits"][k] for k in ("train","val","test"))
    assert tuple(va)==SCENES and len(set(tr))==21 and len(set(te))==7 and not set(tr)&(set(va)|set(te))
    assert not set(va)&set(te) and split["version"]==cfg["data_version"]==dc["dataset_version"]==vc["dataset_version"]
    assert split["statistics"]["train"]["point_count"]==repair["statistics"]["total"]==47908813
    a_path=ROOT/"experiments/tasp_v2a/line_seed_discovery"/lc["baseline_2a"]/"config.json"
    ac=read_json(a_path)
    assert ac["scales"]==[16,32,64] and ac["loose"]["min_passed_scales"]==1
    assert "同分" in jc["method"]["sensitivity"] and "全部场景" in jc["method"]["sensitivity"]
    frozen=read_json(paths["joint_reference"]/"prediction_freeze.json")
    assert frozen["status"]=="PASS" and not frozen["precise_labels_opened"]
    cuts={r["fraction"]:r for r in frozen["sensitivity_gates"]}
    gates={k:cuts[v["fraction"]].copy() for k,v in cfg["versions"].items()}
    assert gates["TASP-4A"]["minimum_score"]>gates["TASP-4B"]["minimum_score"]
    for g in gates.values():
        assert isinstance(g["minimum_score"],float)
        g["minimum_score_hex"]=g["minimum_score"].hex()
    wanted={
        "code/tasp_v0/build_seed_components.py":vc["scripts_sha256"]["build_seed_components.py"],
        "code/tasp_v0/extract_relation_features.py":vc["scripts_sha256"]["extract_relation_features.py"],
        "code/tasp_v0/config.json":vc["preset_sha256"],
        "code/tasp_v1/tower_distance_propagation.py":dc["code_sha256"]["code/tasp_v1/tower_distance_propagation.py"],
        "code/tasp_v2a/extract_line_candidates.py":ac["script_sha256"]["extract_line_candidates.py"],
        "code/tasp_v2c/propagate.py":lc["script_sha256"]["propagate.py"],
        "code/tasp_v3a/resolve_conflicts.py":jc["script_sha256"]["resolve_conflicts.py"],
        "scripts/pseudo_label/generate_pseudo_v5.py":jc["input_sha256"]["scripts/pseudo_label/generate_pseudo_v5.py"],
        str(split_path.relative_to(ROOT)):repair["split_manifest_sha256"],
    }
    assert sha(a_path)==lc["input_sha256"][str(a_path.relative_to(ROOT))]
    wanted[str(a_path.relative_to(ROOT))]=sha(a_path)
    assert all(sha(ROOT/p)==want for p,want in wanted.items())
    for dr in paths.values():
        for p in sorted(dr.glob("*.json")):
            wanted[str(p.relative_to(ROOT))]=sha(p)
    for p in (paths["joint_reference"]/"confidence_sensitivity.csv",paths["v5_1_audit"]/"scene_statistics.csv"):
        wanted[str(p.relative_to(ROOT))]=sha(p)
    # 只读冻结清单文本，实际 H5 访问限定在 train 和 val。
    checksum_file=ROOT/"data/manifests/frozen_inputs_v1.sha256"
    hashes=dict(line.split(maxsplit=1)[::-1] for line in checksum_file.read_text().splitlines())
    files={r["scene"]:r for r in frozen["scene_records"]}
    assert set(files)==set(va)
    for sid in va:
        for p in (v5.RAW/f"{sid}.h5",v5.FEATURE_DIR/f"{sid}_features.npz"):
            key=str(p.relative_to(ROOT))
            want=jc["input_sha256"][key]
            assert sha(p)==want
            wanted[key]=want
        p=Path(files[sid]["file"])
        assert sha(p)==files[sid]["sha256"]
        wanted[str(p.relative_to(ROOT))]=files[sid]["sha256"]
    table={r["scene"]:r for r in read_csv(paths["v5_1_audit"]/"scene_statistics.csv")}
    assert set(table)==set(tr)
    return dict(split=split,rules=dict(version=cfg["data_version"],gates=gates,tower_multiplier=2.,
                tower_radius_rule=vc["component_radius"],tower_search_m=vc["search_m"]["tower"],
                tower_workers=vc["neighbors_workers"],line_loose=ac["loose"],line_scales=ac["scales"],
                line_score_formula="loose pass count + 0.25 × mean finite linearity across K16/K32/K64 (nonfinite replaced by zero)",
                order="跨场景复用完整精度阈值并用 >= 保留整个同分组",conflict="tower_first",new_confidence=cfg["new_confidence"],
                new_provenance={"5":"TASP_Tower_propagation","6":"TASP_Line_propagation"},
                source_sha256=wanted),historical_files=files,paths=paths,tower_config=vc,line_config=ac,
                raw_expected=hashes,base_statistics=repair["statistics"],table=table)


def raw_scene(sid,allowed,with_coords=True):
    assert sid in allowed
    with h5py.File(v5.RAW/f"{sid}.h5","r") as f:
        sem=f["semantics"][:].reshape(-1)
        xyz=f["coords"][:] if with_coords else None
    if xyz is not None:
        assert xyz.shape==(len(sem),3) and np.isfinite(xyz).all()
    return xyz,sem


def cache(sid,sem):
    with np.load(v5.FEATURE_DIR/f"{sid}_features.npz",allow_pickle=False) as f:
        q,g=f["orig_idx"],f["features"]
        assert f["scales"].tolist()==[16,32,64] and tuple(f["feature_names"])==FEATURE_NAMES
        assert np.array_equal(q,np.flatnonzero(np.isin(sem,v5.CONFIG["candidate_labels"])))
        assert np.array_equal(f["semantic"],sem[q])
    assert g.shape==(len(q),3,6) and g.dtype==np.float32
    return q,g
