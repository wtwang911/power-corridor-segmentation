"""使用排序后的原始索引定位全场景几何缓存。"""
import json
from pathlib import Path
import numpy as np
import torch

from extract_full_context_geometry import NAMES, SCALES, normalize
from runtime import CFG, array_hash, read_csv, read_json, same_hash


class Geometry:
    def __init__(self,out,allowed):
        self.records={r["scene"]:r for r in read_csv(out/"geometry_feature_audit.csv")}
        assert set(self.records)==set(allowed) and len(self.records)==24
        self.normalization=read_json(out/"normalization_parameters.json")
        assert self.normalization["fitted_points"]==867140
        self.values={}
        cfg=read_json(out/"config.json")["source"]
        for sid in allowed:
            item=self.records[sid]
            file=Path(item["path"])
            same_hash(file,item["cache_sha256"])
            with np.load(file,allow_pickle=False) as f:
                idx,feat=f["orig_idx"],f["features"]
                assert tuple(f["scales"])==SCALES and tuple(f["feature_names"])==NAMES
                assert json.loads(f["config_json"].item())==cfg
            assert feat.dtype==np.float32 and idx.dtype==np.int32
            assert feat.shape==(len(idx),3,6) and len(idx)==int(item["queries"])
            assert (np.diff(idx)>0).all() and np.isfinite(feat).all()
            assert array_hash(idx)==item["index_sha256"]
            if item["split"]=="val":
                assert np.array_equal(idx,np.arange(int(item["raw_points"]),dtype=np.int32))
            self.values[sid]=(idx,normalize(feat,self.normalization))

    def get(self,sid,ids):
        idx,features=self.values[sid]
        if self.records[sid]["split"]=="val":
            assert ids.min()>=0 and ids.max()<len(idx)
            return features[ids]
        pos=np.searchsorted(idx,ids)
        assert pos.max()<len(idx) and np.array_equal(idx[pos],ids),sid
        return features[pos]


def with_geometry(inputs,geo,group):
    if group=="F0":
        return dict(inputs)
    # 尺度优先排列 K16→K32→K64。F1 取最后一个尺度。
    use=geo[:,-1:] if group=="F1" else geo
    xyz=inputs["features"]
    extra=torch.from_numpy(np.ascontiguousarray(use.reshape(len(geo),-1).T[None])).to(xyz.device)
    result=dict(inputs,features=torch.cat((xyz,extra),dim=1))
    assert result["features"].shape==(1,CFG["channels"][group],4096)
    return result
