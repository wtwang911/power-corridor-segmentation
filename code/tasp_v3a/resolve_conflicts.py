"""执行单轮冲突规则，保留旧来源及新增来源。"""
import numpy as np

SPECS={"J0":("none","none"),"J1":("none","tower_only"),"J2":("L0","line_only"),
       "J3":("L0","tower_first"),"J4":("L0","line_first"),"J5":("L0","abstain"),"J6":("F4","tower_first")}
PROVENANCE={32:"new_tower",33:"new_line_l0",34:"new_line_f4",35:"conflict_to_tower",
            36:"conflict_to_line",37:"conflict_retained_ignore"}


def resolve(tower,line,prior,rule,source):
    both=tower&line
    if rule=="none":
        t=l=np.zeros(len(prior),bool)
    elif rule=="tower_only":
        t,l=tower,np.zeros(len(prior),bool)
    elif rule=="line_only":
        t,l=np.zeros(len(prior),bool),line
    elif rule=="tower_first":
        t,l=tower,line&~tower
    elif rule=="line_first":
        t,l=tower&~line,line
    elif rule=="abstain":
        t,l=tower&~line,line&~tower
    else:
        raise ValueError(rule)
    assert not (t&l).any()
    labels=np.full(len(prior),255,dtype=np.uint8)
    labels[t],labels[l]=1,2
    prov=prior.copy()
    prov[t],prov[l]=32,34 if source=="F4" else 33
    if rule in ("tower_first","line_first","abstain"):
        prov[both]=dict(tower_first=35,line_first=36,abstain=37)[rule]
    return labels,prov


def cases(payload,gates):
    tower,l0,f4,prov=(payload[k] for k in ("D","L0","F4","v5_candidate_provenance"))
    main={}
    sources={"none":np.zeros(len(tower),bool),"L0":l0,"F4":f4}
    for g,(src,rule) in SPECS.items():
        main[g]=resolve(tower,sources[src],prov,rule,src)
    other={}
    for gate in gates:
        f=gate["fraction"]
        chosen=l0 if f==1 else (np.zeros(len(l0),bool) if gate["minimum_score"] is None
                                 else l0&(payload["L0_score"]>=gate["minimum_score"]))
        for g in ("J2","J3","J4","J5"):
            other[f"s{f:g}_{g}"]=resolve(tower,chosen,prov,SPECS[g][1],"L0")
            if f==1:
                assert all(np.array_equal(a,b) for a,b in zip(main[g],other[f"s1_{g}"]))
    return main|other


def gates_for(scores,fractions):
    """不拆同分组。分界只使用拓扑范围内的冻结分数。"""
    assert np.isfinite(scores).all()
    values,n=np.unique(scores,return_counts=True)
    values=values[::-1]
    cumulative=np.cumsum(n[::-1])
    out=[]
    for f in fractions:
        goal=int(np.floor(len(scores)*f))
        pos=np.searchsorted(cumulative,goal,side="right")-1
        out.append(dict(fraction=f,topology_target_count=goal,
                        topology_cut_count=int(cumulative[pos]) if pos>=0 else 0,
                        minimum_score=float(values[pos]) if pos>=0 else None))
    return out


def simulate():
    t=np.array([1,0,1,0],bool)
    l=np.array([1,1,0,0],bool)
    p=np.array([255]*4,np.uint8)
    for rule,expected,source in (("tower_first",[1,2,1,255],35),("line_first",[2,2,1,255],36),
                                 ("abstain",[255,2,1,255],37)):
        y,r=resolve(t,l,p,rule,"L0")
        assert y.tolist()==expected and r[0]==source
    g=gates_for(np.array([5,5,3,1]),[.25,.5,.75,1.])
    assert [a["topology_cut_count"] for a in g]==[0,2,3,4]
