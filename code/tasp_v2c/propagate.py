"""一次传播，固定 V5 导线种子提供独立的拟合参考。"""
import numpy as np
from scipy.spatial import cKDTree

from extract_line_candidates import passes
from extract_local_directions import local_directions


def loose_features(g, params):
    mask=passes(g,params)
    take=mask.sum(axis=1)>=params["min_passed_scales"]
    rank=mask.sum(axis=1)+np.where(np.isfinite(g[:,:,0]),g[:,:,0],0).mean(axis=1)*.25
    return mask,take,rank


def seed_fit(xyz, seed_idx, query_idx, sigma, cfg):
    assert not np.isin(query_idx,seed_idx).any()
    n=len(query_idx)
    features={key:np.full(n,np.nan) for key in ("nearest_m","orthogonal_m","rms_m","width_m","span_m","span_low_m","span_high_m","project_m","linearity")}
    features.update(count=np.zeros(n,dtype=np.int32),axis=np.full((n,3),np.nan),center=np.full((n,3),np.nan),
                    nearest_orig_idx=np.full(n,-1,dtype=np.int64),reference_orig_idx=np.full((n,cfg["neighbors"]),-1,dtype=np.int64),
                    parallel_risk=np.zeros(n,bool),fit_valid=np.zeros(n,bool),in_span=np.zeros(n,bool))
    if not len(seed_idx) or not n:
        return features
    r=float(np.clip(sigma*cfg["radius_sigma_factor"],*cfg["radius_bounds_m"]))
    seed_xyz=xyz[seed_idx].astype(float)
    tree=cKDTree(seed_xyz)
    dd,anchor=tree.query(xyz[query_idx])
    features["nearest_m"]=dd
    features["nearest_orig_idx"]=seed_idx[anchor]
    # 同一最近种子只拟合一次。所有局部拟合成员都来自固定种子。
    near=np.flatnonzero(dd<=2.0*sigma)
    keys=anchor[near]
    ordered=near[np.argsort(keys,kind="stable")]
    keys=anchor[ordered]
    unique,starts=np.unique(keys,return_index=True)
    support_d,support=tree.query(seed_xyz[unique],k=list(range(1,cfg["neighbors"]+1)),distance_upper_bound=r)
    for j, rows in enumerate(np.split(ordered,starts[1:])):
        if not len(rows):
            continue
        take=support[j][np.isfinite(support_d[j])]
        ids=seed_idx[take]
        features["reference_orig_idx"][rows,:len(ids)]=ids
        features["count"][rows]=len(ids)
        if len(ids)<cfg["min_points"]:
            continue
        p=seed_xyz[take]
        center=p.mean(axis=0)
        offset=p-center
        e,u=np.linalg.eigh(offset.T@offset/len(p))
        e=np.maximum(e,0)
        if e[-1]<=1e-12:
            continue
        axis=u[:,-1]
        z=offset@axis
        lo,hi=float(z.min()),float(z.max())
        width=2*np.quantile(np.linalg.norm(offset-z[:,None]*axis,axis=1),.9)
        rms=np.sqrt(e[0]+e[1])
        linearity=(e[-1]-e[-2])/e[-1]
        # 横截面最大偏差方向中检查两条分离且纵向重叠的带。
        side=offset@u[:,1]
        order=np.argsort(side,kind="stable")
        gaps=np.diff(side[order])
        minimum=cfg["parallel_min_side_points"]
        parallel=False
        if len(side)>=2*minimum:
            for cut in np.flatnonzero(gaps>=cfg["parallel_gap_m"])+1:
                if cut<minimum or len(side)-cut<minimum:
                    continue
                a,b=z[order[:cut]],z[order[cut:]]
                span=min(np.ptp(a),np.ptp(b))
                overlap=min(a.max(),b.max())-max(a.min(),b.min())
                if span>=.25 and overlap>=cfg["parallel_min_overlap"]*span:
                    parallel=True
                    break
        delta=xyz[query_idx[rows]]-center
        proj=delta@axis
        orth=np.linalg.norm(delta-proj[:,None]*axis,axis=1)
        values=dict(axis=axis,center=center,orthogonal_m=orth,rms_m=rms,width_m=width,span_m=hi-lo,
                    span_low_m=lo,span_high_m=hi,project_m=proj,linearity=linearity,parallel_risk=parallel,
                    in_span=(proj>=lo-cfg["extension_m"])&(proj<=hi+cfg["extension_m"]),
                    fit_valid=(hi-lo)*np.linalg.norm(axis[:2])>=cfg["min_horizontal_extent_m"] and
                    linearity>=cfg["min_linearity"] and rms<=cfg["max_rms_m"] and width<=cfg["max_width_m"] and not parallel)
        for key,value in values.items():
            features[key][rows]=value
    assert not np.isin(features["reference_orig_idx"],query_idx).any()
    return features


def masks_for(xyz,q,seed,sigma,params,a_cfg,geometry,previous):
    scale,take,rank=loose_features(geometry,a_cfg["loose"])
    ft=seed_fit(xyz,seed,q,sigma,params["reference"])
    d=local_directions(xyz,q,a_cfg["scales"],a_cfg["pca"])
    cos=np.abs(np.einsum("ni,ni->n",ft["axis"],d["primary_direction"]))
    cos=np.clip(cos,0.,1.)
    angle=np.degrees(np.arccos(cos))
    r=ft["nearest_m"]/sigma
    s=ft["orthogonal_m"]/params["reference"]["max_orthogonal_m"]
    distance_score=np.exp(-.5*r**2)
    structure=ft["fit_valid"]&ft["in_span"]&(s<=1)
    direction=d["reliable"]&(cos>=params["reference"]["min_direction_cos"])
    scores={"L0":rank,"L1":distance_score,"L2-D":distance_score*np.exp(-.5*s**2),
            "L2-DA":distance_score*np.exp(-.5*s**2)*cos,"L3-F1":previous["F1_score"],"L3-F4":previous["F4_score"]}
    masks={"L0":[take],"L1":[],"L2-D":[],"L2-DA":[],"L3-F1":[previous["F1_valid"]],"L3-F4":[previous["F4_valid"]]}
    for m in params["multipliers"]:
        near=r<=m
        masks["L1"].append(near)
        masks["L2-D"].append(near&structure)
        masks["L2-DA"].append(near&structure&direction)
    ft.update(loose_pass=scale,candidate_direction=d["primary_direction"],candidate_reliable_direction=d["reliable"],
              alignment_cos=cos,angle_deg=angle,distance_normalized=r)
    assert all(np.isfinite(scores[k][mask]).all() for k, seq in masks.items() for mask in seq)
    return ft,scores,masks


def simulate(cfg):
    p=cfg["reference"]
    t=np.linspace(-.95,.95,23)
    straight=np.c_[t,np.zeros((len(t),2))]
    two=np.r_[straight,straight+[0,.27,0],[[0.,.12,.03]]]
    fit=seed_fit(two,np.arange(len(two)-1),np.array([len(two)-1]),.6,p)
    assert fit["parallel_risk"][0] and not fit["fit_valid"][0]
    curve=np.c_[t,np.zeros(len(t)),.10*t**2]
    single=np.r_[curve,[[0,.08,.00],[0,.44,.0]]]
    q=np.array([len(t),len(t)+1])
    fit=seed_fit(single,np.arange(len(t)),q,.6,p)
    assert fit["fit_valid"].all() and fit["orthogonal_m"][0]<.30<fit["orthogonal_m"][1]
    # 斜向塔邻点可距离很近，候选方向仍可拒绝横向结构。
    direction=np.array([0.,0.,1.])
    assert abs(fit["axis"][0]@direction)<p["min_direction_cos"]
    empty=seed_fit(single,np.empty(0,dtype=int),q,.6,p)
    assert not empty["fit_valid"].any() and np.isnan(empty["nearest_m"]).all()
    assert not np.isin(fit["reference_orig_idx"],q).any()
    print("模拟验收通过：平行双线、曲线、塔线相邻、无种子、参考排除查询",flush=True)
