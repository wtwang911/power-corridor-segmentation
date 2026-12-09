"""核对 V5.1 输入、逐景持久化输出与训练分布。"""
import numpy as np

LABEL_FIELDS=("pseudo_labels","confidence","provenance")
LABELS={0:"background",1:"tower",2:"line",255:"ignore"}
SOURCES={0:"V5.1_default_background",1:"V5.1_geometry_background",2:"V5.1_tower_seed",3:"V5.1_line_seed",
         4:"V5.1_tower_expansion",5:"TASP_tower",6:"TASP_line",255:"ignore"}


def read_arrays(path,with_index=False):
    wanted=LABEL_FIELDS+("orig_idx",) if with_index else LABEL_FIELDS
    with np.load(path,allow_pickle=False) as data:
        assert set(data.files)==set(wanted),path
        return {key:data[key] for key in wanted}


def validate(arr,sem,new_allowed):
    n=len(sem)
    labels,weights,src=(arr[k] for k in LABEL_FIELDS)
    for a,d in ((labels,np.uint8),(weights,np.float32),(src,np.uint8)):
        assert a.shape==(n,) and a.dtype==d
    assert np.isin(labels,list(LABELS)).all()
    allowed=list(SOURCES) if new_allowed else [0,1,2,3,4,255]
    assert np.isin(src,allowed).all()
    mapping=np.full(256,254,np.uint8)
    weights_lookup=np.zeros(256,np.float32)
    for k,label in {0:0,1:0,2:1,3:2,4:1,5:1,6:2,255:255}.items():
        mapping[k]=label
        weights_lookup[k]=0 if k==255 else .5 if k in (4,5,6) else 1
    assert np.array_equal(labels,mapping[src]) and np.array_equal(weights,weights_lookup[src])
    assert not (np.isin(labels,[1,2])&(sem!=200700)).any()
    bad=sem<0
    assert np.all(labels[bad]==255) and np.all(weights[bad]==0) and np.all(src[bad]==255)
    if new_allowed:
        assert arr["orig_idx"].dtype==np.uint32 and np.array_equal(arr["orig_idx"],np.arange(n,dtype=np.uint32))
    return int(bad.sum())


def totals(labels):
    h=np.bincount(labels,minlength=256)
    return {s:int(h[i]) for i,s in LABELS.items()}


def readback(written,original,sem,expected,idx,weight):
    result=read_arrays(written,True)
    invalid=validate(result,sem,True)
    assert all(np.array_equal(result[k],v) for k,v in expected.items())
    old_q=original["pseudo_labels"]
    new_q=result["pseudo_labels"]
    changed=np.flatnonzero(new_q!=old_q)
    assert np.array_equal(changed,idx)
    kept=np.ones(len(old_q),bool)
    kept[idx]=False
    assert np.all(old_q[idx]==255) and np.all(sem[idx]==200700)
    assert np.all(result["confidence"][idx]==np.float32(weight))
    assert all(np.array_equal(result[k][kept],original[k][kept]) for k in LABEL_FIELDS)
    return result,invalid


def distribution(data):
    return dict(score_count=len(data),score_mean=float(np.mean(data)) if len(data) else None,
                **{f"score_p{k}":float(np.quantile(data,k/100)) if len(data) else None for k in (0,25,50,75,90,100)})


def foreground_share(c):
    return (c["tower"]+c["line"])/sum(c.values())


def shares(rows,flag_share):
    report=[]
    for v in sorted({r["version"] for r in rows}):
        candidates=[r for r in rows if r["version"]==v]
        for k in ("updated_background","updated_tower","updated_line","updated_ignore","new_tower","new_line","new_total"):
            values=sorted(((r["scene"],r[k]) for r in candidates),key=lambda p:(-p[1],p[0]))
            total=sum(n for _,n in values)
            for pos,(s,n) in enumerate(values,1):
                share=n/total if total else 0.
                report.append(dict(version=v,quantity=k,scene=s,count=n,rank=pos,share=share,total_across_scenes=total,
                    top1_share=values[0][1]/total if total else 0.,
                    top3_share=sum(n for _,n in values[:3])/total if total else 0.,
                    zero_scene_count=sum(n==0 for _,n in values),
                    concentration_flag=share>=flag_share if k.startswith("new_") else False))
    return report
