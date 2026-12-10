"""按场景生成动态索引，监督标签始终采用 4A。"""
import csv
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"randla_weak_v7"))
sys.path.insert(1,str(HERE.parent/"randla_weak_v7_multiseed"))
import train as original

import numpy as np
from scipy.spatial import cKDTree

from dataset import PROJECT, RAW, SPLITS, N_POINTS, load_labels, read_json, read_raw, read_sources, sha
from randla_weak_v6.dataset import sample_block
from run import OUTPUT as BASELINE_ROOT, check_baseline

CFG=read_json(HERE/"config.json")
OUTPUT=PROJECT/"experiments/randla_v7_1/dynamic_sampling_ablation"
DATA=PROJECT/"data/processed/sampling_v7_1"
SEEDS=tuple(CFG["seeds"])
GROUPS=("S0","S1","S2")
SLOTS=tuple((mode,idx) for mode,count in CFG["center_slots"].items() for idx in range(count))
PLAN_FIELDS=("orig_idx","center_idx","requested_mode","actual_mode","initial_center_idx","empty_block_retries")


def check_fixed_baseline():
    source42, protocol, _, _=check_baseline()
    baseline,=[p.parent for p in BASELINE_ROOT.glob("*/result.json") if read_json(p)["status"]=="PASS"]
    final=read_json(baseline/"result.json")
    cfg=read_json(baseline/"config.json")
    reference=read_json(baseline/"baseline_run_reference.json")
    tag=CFG["fixed_tag"]
    commit=original.git(PROJECT,"rev-parse",f"{tag}^{{}}")
    assert Path(reference["source_path"])==source42
    assert cfg["seeds"]==list(SEEDS) and final["new_trainings"]==6 and cfg["reference_protocol"]==protocol
    for name in ("config.json","baseline_run_reference.json","initial_state_audit.json","validation_input_sha256.json","result.json"):
        p=baseline/name
        assert original.git(PROJECT,"hash-object",str(p))==original.git(PROJECT,"rev-parse",f"{tag}:{p.relative_to(PROJECT)}")
    assert protocol["epochs"]==CFG["epochs"] and not protocol["dynamic_sampling"]
    assert protocol["mode"]=="E2" and protocol["ignore"]==255 and protocol["batch_size"]==1 and protocol["points_per_block"]==N_POINTS
    assert protocol["knn"]==16 and protocol["optimizer"]=="Adam" and protocol["lr"]==.001 and protocol["class_weights"] is None
    assert protocol["precision"]=="FP32" and protocol["input"]=="centered XYZ" and not protocol["augmentation"] and protocol["scheduler"] is None
    assert protocol["determinism"]=={"deterministic_algorithms":True,"warn_only":False}
    reference_v6=read_json(PROJECT/protocol["v6_reference"])
    assert protocol["split_manifest_sha256"]==sha(SPLITS/"split_manifest.json")==reference_v6["split_manifest_sha256"]
    train,val,test=(read_json(SPLITS/"split_manifest.json")["splits"][name] for name in ("train","val","test"))
    assert len(train)==len(set(train))==21 and sorted(val)==["0923","1116","2428"] and len(test)==7 and not set(train)&(set(val)|set(test))
    assert len(train)*len(SLOTS)==CFG["blocks_per_epoch"] and len(SLOTS)==CFG["blocks_per_scene"]
    stat=PROJECT/protocol["sampling_pilot_config"]
    pilot=read_json(stat)
    assert sha(stat)==reference_v6["pilot_config_sha256"] and pilot["train_scenes"]==train
    archive=PROJECT/protocol["tasp4_archive"]
    index=read_json(archive/"output_hashes.json")["files"]
    assert sha(archive/"output_hashes.json")==read_json(archive/"result.json")["output_hashes_sha256"]
    mapping,sources=read_sources(read_json(archive/"frozen_rules.json"))
    audits=read_json(archive/"training_input_manifest.json")["scenes"]
    with stat.with_name("block_statistics.csv").open(encoding="utf-8-sig",newline="") as f:
        fixed_rows={(r["scene"],int(r["block"])):r for r in csv.DictReader(f)}
    assert len(fixed_rows)==CFG["blocks_per_epoch"]
    return dict(baseline=baseline,baseline_commit=commit,source42=source42,protocol=protocol,scenes=train,
                mapping=mapping,sources=sources,inputs=audits,frozen_index=index,
                fixed_hashes=reference_v6["sample_sha256"],fixed_rows=fixed_rows)


def scene_inputs(ctx,sid,with_pool=True):
    # 点序与来源沿用已有 V7 审计，训练期间仅重读 4A 监督。
    raw_hashes=ctx["inputs"][sid]["input_sha256"]
    raw_path=RAW/f"{sid}.h5"
    raw_hash=raw_hashes[str(raw_path.relative_to(PROJECT))]
    xyz,sem=read_raw(sid,ctx["scenes"],raw_hash)
    assert len(xyz)==ctx["inputs"][sid]["points"]
    by_version={}
    hashes={"raw_sha256":raw_hash}
    for version in ("V7-A","V7-B") if with_pool else ("V7-B",):
        p=PROJECT/ctx["protocol"]["label_versions"][version]/f"{sid}_pseudo.npz"
        manifest=raw_hashes if version=="V7-A" else ctx["frozen_index"]
        by_version[version],hashes[version]=load_labels(p,sem,version,ctx["mapping"],ctx["sources"],manifest[str(p.relative_to(PROJECT))])
    return xyz,by_version,hashes


def fixed_scene(ctx,sid):
    path=PROJECT/ctx["protocol"]["sampling_dir"]/f"{sid}_samples.npz"
    assert sha(path)==ctx["fixed_hashes"][sid]
    with np.load(path,allow_pickle=False) as f:
        out={k:f[k] for k in ("orig_idx","center_idx","actual_mode")}
    table=[ctx["fixed_rows"][sid,i] for i in range(len(SLOTS))]
    assert [int(x["center_idx"]) for x in table]==out["center_idx"].tolist()
    assert [x["actual_mode"] for x in table]==out["actual_mode"].tolist()
    out["requested_mode"]=np.array([x["requested_mode"] for x in table])
    out["initial_center_idx"]=out["center_idx"].copy()
    out["empty_block_retries"]=np.zeros(len(SLOTS),dtype=np.uint16)
    return out


def streams(seed,epoch,sid,lane):
    return np.random.default_rng(np.random.SeedSequence([seed,epoch,int(sid),lane]))


def schedule(pools,n,seed,epoch,sid):
    # 每个用途单独播种，改变目标池大小不会移动 Uniform、回退或点内排序的随机流。
    lanes=CFG["stream_lanes"]
    amounts=CFG["center_slots"]
    centers={"Uniform":streams(seed,epoch,sid,lanes["uniform"]).integers(n,size=amounts["Uniform"])}
    fallback={}
    for name in ("Tower","Line"):
        pool=pools[name]
        kind=name.lower()
        count=min(len(pool),amounts[name])
        centers[name]=streams(seed,epoch,sid,lanes[kind]).choice(pool,size=count,replace=False)
        fallback[name]=streams(seed,epoch,sid,lanes[f"{kind}_fallback"]).integers(n,size=amounts[name])
    result=[]
    for slot,(mode,idx) in enumerate(SLOTS):
        actual=mode if idx<len(centers[mode]) else "UniformFallback"
        center=centers[mode][idx] if actual==mode else fallback[mode][idx]
        result.append((slot,mode,actual,int(center)))
    return [result[i] for i in streams(seed,epoch,sid,lanes["schedule"]).permutation(len(SLOTS))]


def dynamic_scene(xyz,supervision,tree,choices,seed,epoch,sid):
    scene=dict(xyz=xyz,**supervision)
    rows=[]
    center,actual,requested,initial,retries=[],[],[],[],[]
    for slot,req,mode,index in choices:
        initial.append(index)
        replacement=streams(seed,epoch,sid,CFG["stream_lanes"]["empty_retry_base"]+slot)
        attempts=0
        while True:
            rng=streams(seed,epoch,sid,CFG["stream_lanes"]["point_order_base"]+slot)
            block=sample_block(scene,tree,index,rng)
            if (block["labels"]!=255).any():
                break
            # E2 拒绝全 Ignore。当前槽位用独立均匀流补抽，其余槽位与点内顺序不受影响。
            assert mode in ("Uniform","UniformFallback") and attempts<128,(sid,seed,epoch,req)
            mode="UniformFallback"
            attempts+=1
            index=int(replacement.integers(len(xyz)))
        rows.append(block["orig_idx"])
        center.append(index)
        actual.append(mode)
        requested.append(req)
        retries.append(attempts)
    return dict(orig_idx=np.asarray(rows),center_idx=np.asarray(center),requested_mode=np.asarray(requested),
                actual_mode=np.asarray(actual),initial_center_idx=np.asarray(initial),empty_block_retries=np.asarray(retries,dtype=np.uint16))


def plan_path(data,seed,group,sid,fixed=False):
    return (data/"fixed" if fixed or group=="S0" else data/f"seed_{seed}"/group)/f"{sid}.npz"


def load_plan(path,sha256):
    assert sha(path)==sha256,path
    with np.load(path,allow_pickle=False) as f:
        return {key:f[key] for key in PLAN_FIELDS}
