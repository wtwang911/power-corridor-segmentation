"""同源候选与塔优先单轮传播。"""
import numpy as np
from resolve_conflicts import resolve
from generate_tower_candidates import tower
from generate_line_candidates import line


def proposals(sid,xyz,sem,base,src,cache_idx,geometry,frozen):
    q=np.flatnonzero((sem==200700)&(sem>=0)&(base==255))
    pos=np.searchsorted(cache_idx,q)
    assert np.array_equal(cache_idx[pos],q)
    t,dist,relative,meta=tower(sid,xyz,q,src,frozen["tower_config"],frozen["rules"]["tower_multiplier"])
    ls,pass_scales,score=line(geometry[pos],frozen["line_config"],frozen["rules"]["gates"])
    assert np.all(~ls["TASP-4A"]|ls["TASP-4B"])
    return q,t,ls,dict(tower_distance_m=dist,tower_relative_distance=relative,
                       line_score=score,loose_scales_pass=pass_scales),meta


def decision(q,t,l,base_source):
    labels,_=resolve(t,l,base_source[q],"tower_first","L0")
    assert np.array_equal(labels==1,t) and np.array_equal(labels==2,l&~t)
    return labels


def training_update(q,t,l,original,weight):
    result={k:v.copy() for k,v in original.items()}
    d=decision(q,t,l,original["provenance"])
    added=d!=255
    idx=q[added]
    assert np.all(original["pseudo_labels"][idx]==255)
    result["pseudo_labels"][idx]=d[added]
    result["confidence"][idx]=np.float32(weight)
    result["provenance"][idx]=np.where(d[added]==1,5,6)
    result["orig_idx"]=np.arange(len(original["pseudo_labels"]),dtype=np.uint32)
    return result,idx
