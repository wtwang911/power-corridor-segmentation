"""按完整原始 XYZ 邻域调用原始 PCA 定义。"""
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
import traceback

import numpy as np
from scipy.spatial import cKDTree

from runtime import (CFG, ROOT, EXP, DATA, PROJECT, RAW, SPLITS, SCENES, array_hash, csv_out,
                     original, read_csv, read_coords, read_json, references, same_hash, sha, write_json)

SOURCE = PROJECT/"scripts/geometry/extract_features.py"
spec = importlib.util.spec_from_file_location("geometry_pilot_definitions",SOURCE)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)
NAMES = tuple(pilot.FEATURE_NAMES)
SCALES = tuple(pilot.SCALES)
assert list(SCALES)==CFG["scales"]


def feature_source():
    return dict(geometry_source=str(SOURCE.relative_to(PROJECT)),geometry_source_sha256=sha(SOURCE),
                helper="compute_features", neighbors="full XYZ cKDTree query K64; prefix K16/K32; self not excluded",
                covariance="neighbor mean centered; denominator K-1; float64 eigendecomposition",
                eps=1e-12,degenerate="largest eigenvalue at most 1e-12 gives NaN in first four channels",
                batch_size=CFG["query_batch_size"],workers=CFG["knn_workers"],dtype="float32",
                h5_fields=["coords"],scales=list(SCALES),feature_names=list(NAMES))


def calculate(xyz,ids):
    tree = cKDTree(xyz)
    features = np.empty((len(ids),len(SCALES),len(NAMES)),dtype=np.float32)
    self_counts = np.zeros(len(SCALES),dtype=np.int64)
    size = CFG["query_batch_size"]
    for start in range(0,len(ids),size):
        batch = ids[start:start+size]
        distance,index = tree.query(xyz[batch],k=max(SCALES),workers=CFG["knn_workers"])
        for j,k in enumerate(SCALES):
            features[start:start+len(batch),j] = pilot.compute_features(xyz[index[:,:k]],distance[:,:k])
            self_counts[j] += np.count_nonzero((index[:,:k]==batch[:,None]).any(axis=1))
    return features,self_counts.tolist()


def describe(values,split,sid,stage):
    for j,k in enumerate(SCALES):
        for n,name in enumerate(NAMES):
            x = values[:,j,n]
            valid = x[np.isfinite(x)]
            qs = np.quantile(valid,[0,.01,.25,.5,.75,.99,1]).tolist() if len(valid) else [None]*7
            yield dict(split=split,scene=sid,stage=stage,scale=k,feature=name,points=len(x),
                       nonfinite=len(x)-len(valid),mean=float(valid.mean(dtype=np.float64)) if len(valid) else None,
                       std=float(valid.std(dtype=np.float64)) if len(valid) else None,
                       **dict(zip(("min","q01","q25","q50","q75","q99","max"),qs)))


def normalization(values):
    mu,std = [],[]
    for j in range(len(SCALES)):
        log = np.log1p(values[:,j,4:].astype(np.float64))
        mu.append(log.mean(0).tolist())
        std.append(log.std(0).tolist())
    assert (np.asarray(std)>0).all()
    return dict(mean=mu,std=std,fitted_points=len(values),scales=list(SCALES),channels=list(NAMES[4:]),
                fitted_split="train only; unique orig_idx within each S0 scene",
                standardization="log1p(H,R), population training mean/std; L/P/S/V unchanged")


def normalize(values,params):
    f = values.copy()
    f[:,:,4:] = (np.log1p(values[:,:,4:].astype(np.float64))-np.asarray(params["mean"]))/np.asarray(params["std"])
    assert np.isfinite(f).all()
    return f


def prep():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out,local = EXP/stamp,DATA/stamp
    out.mkdir(parents=True)
    local.mkdir(parents=True)
    print(f"V8_RUN {stamp}",flush=True)
    try:
        ref = references()
        protocol = ref["protocol"]
        split = SPLITS/"split_manifest.json"
        same_hash(split,protocol["split_manifest_sha256"])
        manifest = read_json(split)["splits"]
        train = manifest["train"]
        assert len(train)==len(set(train))==21 and sorted(manifest["val"])==SCENES
        assert not set(train+SCENES)&set(manifest["test"])
        audit = {r["scene"]:r for r in read_csv(Path(ref["labels"])) if r["version"]==CFG["supervision"]}
        assert set(audit)==set(train)
        source = feature_source()
        write_json(out/"config.json",dict(frozen=CFG,source=source,protocol=protocol,cache=str(local),
                    training_scenes=train,validation_scenes=SCENES,split_sha256=sha(split),
                    initial_command=[sys.executable,"-B",*sys.argv],git_head=original.git(PROJECT,"rev-parse","HEAD"),
                    extraction_source_sha256=sha(Path(__file__)),test_data_used=False))
        write_json(out/"baseline_run_reference.json",ref)
        stats,manifest_rows,by_split = [],[],{"train":[],"val":[]}
        for sid in train+SCENES:
            clock=time.perf_counter()
            role="train" if sid in train else "val"
            expected=audit[sid]["raw_sha256"] if role=="train" else ref["validation_inputs"][sid]["raw"]
            xyz=read_coords(sid,train+SCENES,expected)
            sample_hash=None
            if role=="train":
                sample=PROJECT/protocol["sampling_dir"]/f"{sid}_samples.npz"
                sample_hash=same_hash(sample,audit[sid]["sample_sha256"])
                with np.load(sample,allow_pickle=False) as f:
                    orig=f["orig_idx"]
                assert orig.shape==(12,4096) and 0<=orig.min()<=orig.max()<len(xyz)
                ids=np.unique(orig).astype(np.int32)
            else:
                ids=np.arange(len(xyz),dtype=np.int32)
            features,self_counts=calculate(xyz,ids)
            nonfinite=(~np.isfinite(features)).sum(axis=(0,2))
            degenerate=np.count_nonzero(~np.isfinite(features[:,:,:4]).all(axis=2),axis=0)
            target=local/f"{sid}.npz"
            assert not target.exists()
            np.savez(target,orig_idx=ids,features=features,scales=np.array(SCALES),feature_names=np.array(NAMES),
                     config_json=json.dumps(source,ensure_ascii=False,sort_keys=True))
            row=dict(scene=sid,split=role,raw_points=len(xyz),queries=len(ids),path=str(target),cache_sha256=sha(target),
                     index_sha256=array_hash(ids),raw_path=str(RAW/f"{sid}.h5"),raw_sha256=expected,
                     sampling_sha256=sample_hash,cache_bytes=target.stat().st_size,
                     nonfinite_k16=int(nonfinite[0]),nonfinite_k32=int(nonfinite[1]),nonfinite_k64=int(nonfinite[2]),
                     degenerate_k16=int(degenerate[0]),degenerate_k32=int(degenerate[1]),degenerate_k64=int(degenerate[2]),
                     self_k16=self_counts[0],self_k32=self_counts[1],self_k64=self_counts[2],
                     seconds=time.perf_counter()-clock)
            manifest_rows.append(row)
            csv_out(out/"geometry_feature_audit.csv",manifest_rows)
            assert not nonfinite.any(),(sid,dict(enumerate(nonfinite.tolist())),str(target))
            stats.extend(describe(features,role,sid,"raw"))
            by_split[role].append(features)
            print(f"GEO {sid} {role} {len(ids)} queries in {row['seconds']:.1f}s",flush=True)
        train_values=np.concatenate(by_split["train"])
        assert len(train_values)==867140 and sum(len(x) for x in by_split["val"])==6511249
        params=normalization(train_values)
        for role,arrays in by_split.items():
            subset=np.concatenate(arrays)
            stats.extend(describe(subset,role,"ALL","raw"))
            stats.extend(describe(normalize(subset,params),role,"ALL","normalized"))
        csv_out(out/"geometry_feature_statistics.csv",stats)
        write_json(out/"normalization_parameters.json",params)
        write_json(out/"result.json",dict(status="FEATURES_PASS",run=stamp,validation_points=6511249,training_queries=len(train_values)))
        print(f"FEATURES_PASS {stamp}",flush=True)
    except Exception:
        write_json(out/"result.json",dict(status="FAIL",phase="geometry_cache",traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    prep()
