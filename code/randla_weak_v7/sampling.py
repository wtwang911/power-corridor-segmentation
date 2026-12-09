"""按 V6 冻结索引建共享训练块，逐块和逐景审计新监督暴露。"""
import csv
import hashlib

import numpy as np
from dataset import CLASSES, N_POINTS, PROJECT, RAW, SPLITS, VERSIONS, load_labels, make_supervision
from dataset import read_json, read_raw, read_sources, sha

CLASS_NAMES = ("background", "tower", "line", "ignore")
EXPOSURE_KEYS = ("new_tower", "new_line", "extra_b_line")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def tally(version, scope, block, labels, masks, indices):
    row = dict(version=version, scope=scope, block=block, sampled_point_events=int(labels.size),
               distinct_original_points=len(np.unique(indices)))
    for name, value in zip(CLASS_NAMES, CLASSES):
        row[name] = int((labels == value).sum())
    for key, mask in zip(EXPOSURE_KEYS, masks):
        row[f"{key}_point_events"] = int(mask.sum())
        row[f"{key}_unique_points"] = len(np.unique(indices[mask]))
        row[f"{key}_blocks"] = int(mask.any(axis=-1).sum())
    row.update(empty_supervision_blocks=int((labels == 255).all(axis=-1).sum()),
               supervised_weight_1=int((labels != 255).sum()), ignored_weight_0=int((labels == 255).sum()))
    return row


def load_blocks(cfg, out):
    reference_path = PROJECT / cfg["v6_reference"]
    pilot_path = PROJECT / cfg["sampling_pilot_config"]
    reference, pilot = read_json(reference_path), read_json(pilot_path)
    split = SPLITS / "split_manifest.json"
    splits = read_json(split)["splits"]
    scenes = splits["train"]
    assert len(scenes) == len(set(scenes)) == 21 and len(splits["test"]) == 7
    assert tuple(sorted(splits["val"])) == ("0923", "1116", "2428")
    assert not (set(scenes) & (set(splits["val"]) | set(splits["test"])))
    assert sha(split) == reference["split_manifest_sha256"] == pilot["split_manifest_sha256"]
    assert sha(pilot_path) == reference["pilot_config_sha256"] and pilot["train_scenes"] == scenes
    sample_dir = PROJECT / cfg["sampling_dir"]
    assert str(sample_dir) == reference["sample_directory"]
    assert str(sample_dir) == pilot["sample_directory"]
    archive = PROJECT / cfg["tasp4_archive"]
    state = read_json(archive / "result.json")
    index = read_json(archive / "output_hashes.json")["files"]
    assert state["status"] == "PASS" and sha(archive / "output_hashes.json") == state["output_hashes_sha256"]
    inputs_path, rules_path = archive / "training_input_manifest.json", archive / "frozen_rules.json"
    for p in (inputs_path, rules_path):
        assert sha(p) == index[str(p.relative_to(PROJECT))]
    inputs, rules = read_json(inputs_path)["scenes"], read_json(rules_path)
    mapping, sources = read_sources(rules)
    assert set(inputs) == set(scenes) == set(reference["sample_sha256"])
    blocks, label_audit, exposure = [], [], []
    for sid in scenes:
        raw_path = RAW / f"{sid}.h5"
        recorded = inputs[sid]["input_sha256"]
        xyz, sem = read_raw(sid, scenes, recorded[str(raw_path.relative_to(PROJECT))])
        n = len(sem)
        invalid_points = int((sem < 0).sum())
        assert n == inputs[sid]["points"] and invalid_points == (69581 if sid == "2408" else 0)
        sample = sample_dir / f"{sid}_samples.npz"
        digest = sha(sample)
        assert digest == reference["sample_sha256"][sid], (sid, "采样内容不同")
        with np.load(sample, allow_pickle=False) as f:
            rows = f["orig_idx"]
        assert rows.shape == (12, N_POINTS) and np.issubdtype(rows.dtype, np.integer)
        assert rows.min() >= 0 and rows.max() < n
        assert all(len(np.unique(r)) == N_POINTS for r in rows)
        by_version = {}
        expected = {"V7-A": recorded, "V7-B": index, "V7-C": index}
        for version in VERSIONS:
            path = PROJECT / cfg["label_versions"][version] / f"{sid}_pseudo.npz"
            data, label_hash = load_labels(path, sem, version, mapping, sources, expected[version][str(path.relative_to(PROJECT))])
            by_version[version] = data
            values = [int((data["labels"] == c).sum()) for c in CLASSES]
            label_audit.append(dict(scene=sid, version=version, status="PASS", total=n,
                                    **dict(zip(CLASS_NAMES, values)), invalid_points=invalid_points,
                                    provenance_tasp_tower=int((data["provenance"] == sources["tower"]).sum()),
                                    provenance_tasp_line=int((data["provenance"] == sources["line"]).sum()),
                                    labels_sha256=label_hash, raw_sha256=recorded[str(raw_path.relative_to(PROJECT))],
                                    sample_sha256=digest, orig_idx_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
                                    point_order="archived V5.1 exact SHA256 with raw fingerprint" if version == "V7-A" else "embedded orig_idx"))
        a, b, c = (by_version[v] for v in VERSIONS)
        bt, ct = (x["provenance"] == sources["tower"] for x in (b, c))
        bl, cl = (x["provenance"] == sources["line"] for x in (b, c))
        assert np.array_equal(bt, ct) and not (bl & ~cl).any()
        extra = cl & ~bl
        for version, data in by_version.items():
            added = np.isin(data["provenance"], list(sources.values()))
            assert np.array_equal(added, data["labels"] != a["labels"])
            assert (a["labels"][added] == 255).all()
            assert all(np.array_equal(value[~added], a[k][~added]) for k, value in data.items())
            selected = data["labels"][rows]
            masks = (data["provenance"][rows] == sources["tower"],
                     data["provenance"][rows] == sources["line"],
                     extra[rows] if version == "V7-C" else np.zeros_like(selected, dtype=bool))
            exposure.append(tally(version, sid, "SCENE", selected, masks, rows))
            for i, indices in enumerate(rows):
                exposure.append(tally(version, sid, i, selected[i], [mask[i] for mask in masks], indices))
        for i, indices in enumerate(rows):
            coords = xyz[indices]
            block = dict(scene=sid, block=i, orig_idx=indices.copy(),
                         xyz=np.ascontiguousarray((coords - coords.mean(0)).astype(np.float32)))
            block["labels_by_version"] = {v: {key: value[indices] for key, value in data.items()}
                                          for v, data in by_version.items()}
            for data in block["labels_by_version"].values():
                target, weight = make_supervision(data, "E2", "cpu")
                assert np.array_equal(weight.numpy(), (target.numpy() != 255).astype(np.float32))
            blocks.append(block)
    assert len(blocks) == 252
    scene_rows = [r for r in exposure if r["block"] == "SCENE"]
    totals = {}
    for v in VERSIONS:
        selected = [r for r in scene_rows if r["version"] == v]
        count_fields = list(selected[0])[3:]
        totals[v] = dict(version=v, scope="ALL_TRAIN", block="SCENE",
                         **{k: sum(r[k] for r in selected) for k in count_fields})
    assert [totals["V7-A"][k] for k in CLASS_NAMES] == [925670, 40875, 21263, 44384]
    assert sum(r["provenance_tasp_line"] for r in label_audit if r["version"] == "V7-C") - sum(
        r["provenance_tasp_line"] for r in label_audit if r["version"] == "V7-B") == 6000
    write_csv(out / "label_audit.csv", label_audit)
    write_csv(out / "sampling_exposure_audit.csv", exposure + list(totals.values()))
    gates = []
    for version, key in (("V7-B", "new_tower"), ("V7-B", "new_line"), ("V7-C", "new_line"), ("V7-C", "extra_b_line")):
        source = 6000 if key == "extra_b_line" else sum(r[f"provenance_tasp_{key[4:]}"] for r in label_audit if r["version"] == version)
        unique, reached = (totals[version][f"{key}_{field}"] for field in ("unique_points", "blocks"))
        fraction = unique / source
        floor = cfg["exposure_floor"]
        gates.append(dict(version=version, group=key, point_count=source, unique_sampled=unique,
                          fraction=fraction, blocks=reached,
                          passed=fraction >= floor["minimum_distinct_fraction"] and reached >= floor["minimum_blocks"]))
    return blocks, totals, gates, sources, reference


def epoch_orders(count, epochs, seed):
    # 与原 V6 完全相同，并让三组直接消费同一份顺序。
    return [np.random.default_rng(np.random.SeedSequence([seed, e])).permutation(count)
            for e in range(1, epochs + 1)]
