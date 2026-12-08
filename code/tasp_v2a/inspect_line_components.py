"""分量形态诊断与留一局部关联，不把几何片段视作物理导线。"""
import numpy as np
from scipy.spatial import cKDTree

from build_seed_components import line_fits,pca


def memberships(labels):
    use=np.flatnonzero(labels>=0)
    byid=use[np.argsort(labels[use],kind="stable")]
    return {int(labels[p[0]]):p for p in np.split(byid,np.flatnonzero(np.diff(labels[byid]))+1) if len(p)}


def fit_settings(cfg,radius):
    return dict(neighbors=cfg["local_neighbors"],radius_m=cfg["local_search_radius_multiplier"]*radius,
                min_points=cfg["min_points"],min_extent_m=cfg["local_extent_m"],
                min_linearity=cfg["local_min_linearity"],max_rms_m=cfg["local_max_rms_m"])


def inspect(sid,group,xyz,idx,semantic,dirs,reliable,labels,old,old_labels,towers,scene_diag,radius,cfg):
    byid=memberships(labels)
    tree=cKDTree(towers) if len(towers) else None
    near=tree.query(xyz,distance_upper_bound=cfg["tower_near_m"])[0] if tree is not None else np.full(len(xyz),np.inf)
    anchors=np.zeros(len(idx),bool)
    qualified=np.zeros(len(idx),bool)
    independent=np.zeros(len(idx),bool)
    rows=[]
    fit_cfg=fit_settings(cfg,radius)
    for cid,members in byid.items():
        points=xyz[members].astype(float)
        center,e,axis=pca(points)
        rel=points-center
        proj=rel@axis
        trans=np.linalg.norm(rel-proj[:,None]*axis,axis=1)
        width=float(2*np.quantile(trans,.9))
        dims=np.ptp(points,axis=0)
        length=float(np.ptp(proj)*np.linalg.norm(axis[:2]))
        bin_id=np.floor((proj-proj.min())/max(.35,.75*radius)).astype(int)
        occupancy=float(np.unique(bin_id).size/(1+bin_id.max()))
        known=reliable[members]
        agreement=float(np.median(np.abs(dirs[members][known]@axis))) if known.any() else None
        has_old=bool(old[members].any())
        broad=bool(width>cfg["max_transverse_width_m"])
        direction_incoherent=bool(agreement is not None and agreement<cfg["min_direction_agreement"])
        spans=bool(float(np.linalg.norm(dims[:2]))>=scene_diag*cfg["scene_span_warning"])
        enough=len(points)>=cfg["min_points"] and length>=cfg["min_horizontal_length_m"]
        # 只为具备拟合尺度的片段计算局部模型；集合大小和分支风险独立记录。
        fits=line_fits(points,fit_cfg,1) if enough else None
        valid=np.zeros(len(points),bool) if fits is None else fits["valid"] & known
        share=float(valid.mean())
        pass_shape=bool(enough and occupancy>=cfg["min_longitudinal_occupancy"] and not broad
                        and not direction_incoherent and not spans and agreement is not None
                        and share>=cfg["anchor_valid_share_min"])
        if pass_shape:
            anchors[members[valid]]=True
            qualified[members]=True
            independent[members]=not has_old
        rows.append(dict(scene=sid,group=group,component=cid,first_orig_idx=int(idx[members[0]]),
                         points=len(points),span_3d_m=float(np.linalg.norm(dims)),
                         span_xy_m=float(np.linalg.norm(dims[:2])),height_span_m=float(dims[2]),
                         horizontal_axis_length_m=length,longitudinal_occupancy=occupancy,
                         transverse_width_q90_diameter_m=width,global_fit_rms_m=float(np.sqrt(e[0]+e[1])),
                         direction_agreement=agreement,reliable_direction_share=float(known.mean()),
                         local_valid_anchor_count=int(valid.sum()),local_valid_anchor_share=share,
                         local_fit_residual_median_m=float(np.median(fits["rms"][valid])) if valid.any() else None,
                         center_x=float(center[0]),center_y=float(center[1]),center_z=float(center[2]),
                         direction_x=float(axis[0]) if e[-1]>0 else None,direction_y=float(axis[1]) if e[-1]>0 else None,
                         direction_z=float(axis[2]) if e[-1]>0 else None,
                         raw_200700=int(np.sum(semantic[members]==200700)),raw_200900=int(np.sum(semantic[members]==200900)),
                         raw_200601=int(np.sum(semantic[members]==200601)),
                         old_seed_points=int(np.sum(old[members])),contains_old_seed=has_old,
                         original_line_components=int(np.unique(old_labels[members][old[members]]).size),
                         near_tower_seed=bool(np.isfinite(near[members]).any()),
                         too_short=not enough,possible_parallel_or_broad=broad,
                         direction_disagreement_or_branch=direction_incoherent,
                         scene_spanning=spans,qualified=pass_shape))
    return dict(anchors=anchors,qualified=qualified,independent=independent,rows=rows,members=byid)


def evidence(xyz,idx,labels,anchor_mask,byid,q_idx,radius,sigma,component_cfg,cfg):
    """排除查询点本身和自身拟合贡献，使用最近有效锚点的局部片段。"""
    fields={name:np.full(len(q_idx),np.nan) for name in ("distance_m","orthogonal_m","normalized_distance","fit_rms_m","line_score")}
    fields.update(valid=np.zeros(len(q_idx),bool), anchor_orig_idx=np.full(len(q_idx),-1,dtype=np.int64),
                  component=np.full(len(q_idx),-1,dtype=np.int64))
    anchors=np.flatnonzero(anchor_mask)
    if not len(anchors):
        return fields
    tree=cKDTree(xyz[idx[anchors]])
    dd,nn=tree.query(xyz[q_idx],k=[1,2])
    first=nn[:,0]
    choice=(idx[anchors[first]]==q_idx).astype(int)
    ar=np.arange(len(q_idx))
    found=nn[ar,choice]
    ok=found<len(anchors)
    chosen=np.full(len(q_idx),-1,dtype=np.int64)
    chosen[ok]=anchors[found[ok]]
    dd=dd[ar,choice]
    fields["distance_m"][ok]=dd[ok]
    fields["normalized_distance"][ok]=dd[ok]/sigma
    fields["anchor_orig_idx"][ok]=idx[chosen[ok]]
    fields["component"][ok]=labels[chosen[ok]]
    near=np.flatnonzero(ok & (dd<=sigma*cfg["near_sigma_multiplier"]))
    comp=fields["component"]
    ranked=near[np.argsort(comp[near],kind="stable")]
    r=fit_settings(component_cfg,radius)
    for block in np.split(ranked,np.flatnonzero(np.diff(comp[ranked]))+1):
        if not len(block):
            continue
        members=byid[comp[block[0]]]
        p=xyz[idx[members]].astype(float)
        k=min(r["neighbors"]+1,len(members))
        gap,nn=cKDTree(p).query(xyz[idx[chosen[block]]],k=k)
        use=(idx[members[nn]]!=q_idx[block,None]) & (gap<=r["radius_m"])
        use &= np.cumsum(use,axis=1)<=r["neighbors"]
        n=use.sum(axis=1)
        center=(p[nn]*use[...,None]).sum(axis=1)/np.maximum(n,1)[:,None]
        shifted=(p[nn]-center[:,None,:])*use[...,None]
        e,u=np.linalg.eigh(np.swapaxes(shifted,1,2)@shifted/np.maximum(n,1)[:,None,None])
        e=np.maximum(e,0)
        axis=u[:,:,2]
        lin=(e[:,2]-e[:,1])/np.maximum(e[:,2],1e-12)
        rms=np.sqrt(e[:,0]+e[:,1])
        along=np.einsum("nki,ni->nk",shifted,axis)
        lo=np.min(np.where(use,along,np.inf),axis=1)
        hi=np.max(np.where(use,along,-np.inf),axis=1)
        ds=xyz[q_idx[block]]-center
        projection=np.einsum("ni,ni->n",ds,axis)
        orth=np.linalg.norm(ds-projection[:,None]*axis,axis=1)
        fit=((n>=r["min_points"]) & (lin>=r["min_linearity"]) & (rms<=r["max_rms_m"]) &
             ((hi-lo)*np.linalg.norm(axis[:,:2],axis=1)>=r["min_extent_m"]))
        accept=fit & (orth<=sigma*cfg["orthogonal_sigma_multiplier"]) & (projection>=lo-cfg["extension_m"]) & (projection<=hi+cfg["extension_m"])
        fields["orthogonal_m"][block[fit]]=orth[fit]
        fields["fit_rms_m"][block[fit]]=rms[fit]
        fields["valid"][block[accept]]=True
        take=block[accept]
        fields["line_score"][take]=np.exp(-.5*(dd[take]/sigma)**2)
    assert not np.any(fields["anchor_orig_idx"]==q_idx)
    return fields
