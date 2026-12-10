"""从 V7.1 归档核对文件指纹，并按完整模型状态去重。"""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "randla_weak_v7"))
sys.path.insert(1, str(HERE.parent / "randla_weak_v7_multiseed"))
import train as original

import torch
from dataset import PROJECT, read_json, sha
from reproducibility_check import tensor_sha256

CFG = read_json(HERE / "config.json")
OUTPUT = PROJECT / "experiments/randla_v7_2/bn_calibration"
DATA = PROJECT / "data/processed/bn_calibration_v7_2"
SOURCE = PROJECT / "experiments/randla_v7_1/dynamic_sampling_ablation"


def archive_file(path):
    name = f'{CFG["source_tag"]}:{path.relative_to(PROJECT)}'
    actual = original.git(PROJECT, "hash-object", str(path))
    assert actual == original.git(PROJECT, "rev-parse", name), path
    return path


def load_source():
    run, = [p.parent for p in SOURCE.glob("*/result.json") if read_json(p)["status"] == "PASS"]
    config = read_json(archive_file(run / "config.json"))
    result = read_json(archive_file(run / "result.json"))
    assert result["verified_checkpoints"] == 18 and result["verified_validation_epochs"] == 45 and not result["test_data_used"]
    protocol = config["fixed_protocol"]
    assert protocol["model"] == {"num_layers":4,"d_out":[16,64,128,256],"num_classes":3}
    assert protocol["batch_size"] == 1 and protocol["input"] == "centered XYZ"
    v7 = HERE.parent / "randla_weak_v7"
    for folder, manifest in ((v7, protocol["source_sha256"]), (HERE.parent/"randla_weak_v6",protocol["reused_v6_sha256"])):
        for file, digest in manifest.items():
            assert sha(folder / file) == digest, file
    hashes = read_json(archive_file(run / "checkpoint_file_hashes.json"))
    assert len(hashes) == 18
    return run, config, hashes


def load_checkpoint(path, expected):
    assert sha(path) == expected, path
    return torch.load(path, map_location="cpu", weights_only=True)


def manifest(run, protocol, hashes):
    records, histories, unique = [], {}, {}
    for rel, metadata in sorted(hashes.items()):
        path = run / rel
        seed, group, epoch = (metadata[k] for k in ("seed","group","epoch"))
        kind = path.stem
        best = read_json(archive_file(path.with_name("best.json")))
        assert kind in CFG["checkpoints"] and epoch == (best["epoch"] if kind == "best" else 5)
        checkpoint = load_checkpoint(path, metadata["sha256"])
        config = checkpoint["config"]
        assert checkpoint["epoch"] == epoch and config["seed"] == seed and config["model"] == protocol["model"]
        assert config["label_versions"]["V7-B"] == protocol["label_versions"]["V7-B"]
        assert config["dynamic_sampling"] == (group != "S0")
        if group == "S0":
            assert checkpoint["label_variant"] == "V7-B"
            assert config["sampling_dir"] == protocol["sampling_dir"]
        else:
            assert checkpoint["label_variant"] == group and config["sampling_group"] == group and config["supervision"] == "V7-B"
            assert config["center_pool"] == {"S1":"V7-A","S2":"V7-B"}[group]
            assert config["sampling_plan_sha256"] == read_json(run/"config.json")["plan_hashes_sha256"]
        key = f"{seed}/{group}/{kind}"
        state_sha = tensor_sha256(checkpoint["model"].items())
        history_file = archive_file(path.with_name(f"validation_epoch_{epoch:03}.json"))
        histories[key] = read_json(history_file)
        row = dict(logical_id=key,seed=seed,group=group,checkpoint=kind,epoch=epoch,source=str(path),
                   file_sha256=metadata["sha256"],state_sha256=state_sha,label_version="TASP-4A",
                   sampling_mode="fixed" if group=="S0" else "dynamic after epoch 1",network="RandLA-Net",history=str(history_file))
        records.append(row)
        unique.setdefault(state_sha,row)
    assert len(records) == 18 and set(histories) == {r["logical_id"] for r in records}
    return records,histories,unique
