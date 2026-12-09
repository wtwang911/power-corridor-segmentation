"""导线短片段拟合与可审计的三种查询支持。"""
import numpy as np
from scipy.spatial import cKDTree
from build_seed_components import pca


def model(xyz, ids, reliable, seed, cfg):
    p=xyz[ids].astype(float)
    dims=np.ptp(p,axis=0)
    row=dict(points=len(p), horizontal_span_m=float(np.linalg.norm(dims[:2])), height_span_m=float(dims[2]),
             reliable_share=float(np.mean(reliable[ids])), old_seed_count=int(seed[ids].sum()),
             old_seed_fraction=float(seed[ids].mean()), status="missing_evidence", reason="points_or_direction")
    if len(p)<cfg["min_points"] or row["reliable_share"]<cfg["min_reliable_share"]:
        return row
    center,e,axis=pca(p)
    if e[-1]<=1e-12:
        return dict(row,status="fit_failed",reason="degenerate_pca")
    shifted=p-center
    proj=shifted@axis
    length=float(np.ptp(proj)*np.linalg.norm(axis[:2]))
    cross=np.linalg.norm(shifted-proj[:,None]*axis,axis=1)
    width=float(2*np.quantile(cross,.9))
    rms=float(np.sqrt(e[0]+e[1]))
    bins=np.floor((proj-proj.min())/.50).astype(int)
    occupancy=float(np.unique(bins).size/(1+bins.max()))
    row.update(length_m=length,width_m=width,rms_m=rms,occupancy=occupancy,axis=axis.tolist(),center=center.tolist())
    if length<cfg["min_length_m"]:
        return dict(row,reason="too_short")
    order=np.argsort(proj,kind="stable")
    tips=np.array([order[0],order[-1]])
    tangents=[]
    local_rms=[]
    for side,ix in enumerate((order[:cfg["endpoint_points"]],order[-cfg["endpoint_points"]:])):
        if len(ix)<cfg["min_tangent_points"]:
            return dict(row,status="fit_failed",reason="endpoint_support")
        _,z,u=pca(p[ix])
        if z[-1]<=1e-12 or (z[-1]-z[1])/z[-1]<.50:
            return dict(row,status="fit_failed",reason="unstable_endpoint_tangent")
        if np.dot(u,axis)*(-1 if side==0 else 1)<0:
            u=-u
        tangents.append(u.tolist())
        local_rms.append(float(np.sqrt(z[0]+z[1])))
    row.update(endpoints=p[tips].tolist(),endpoint_orig_idx=ids[tips].tolist(),tangents=tangents,endpoint_rms_m=local_rms)
    if length>=cfg["quadratic_min_length_m"] and len(p)>=cfg["quadratic_min_points"] and occupancy>=cfg["min_occupancy"]:
        t=(proj-proj.mean())/(.5*np.ptp(proj))
        X=np.column_stack((np.ones(len(t)),t,t**2))
        if np.linalg.cond(X)<20:
            target=shifted-proj[:,None]*axis
            est=X@np.linalg.lstsq(X,target,rcond=None)[0]
            row["quadratic_diagnostic_rms_m"]=float(np.sqrt(np.mean(np.sum((target-est)**2,axis=1))))
    bad=width>cfg["fit_width_max_m"] or rms>cfg["fit_rms_max_m"] or occupancy<cfg["min_occupancy"]
    return dict(row,status="unreasonable_structure" if bad else "valid", reason="shape" if bad else "passed")


def associate(xyz,nodes,idx,sigma,cfg,exclude_self):
    fields={k:np.full(len(idx),np.nan,np.float32) for k in ("distance_m","orthogonal_m","score")}
    fields.update(valid=np.zeros(len(idx),bool),same_fragment=np.zeros(len(idx),bool),
                  self_nearest=np.zeros(len(idx),bool), support_orig_idx=np.full(len(idx),-1,dtype=np.int64),
                  support_node=np.full(len(idx),-1,dtype=np.int32))
    member_ids=np.asarray([i for n in nodes for i in n["members"]],dtype=np.int64)
    fields["construction_overlap"]=np.isin(idx,member_ids)
    good={n["node"]:np.asarray(n["members"],dtype=np.int64) for n in nodes if n["fit"]["status"]=="valid"}
    if not good:
        return fields
    origin=np.concatenate(list(good.values()))
    owners=np.concatenate([np.full(len(v),k,dtype=np.int32) for k,v in good.items()])
    assert np.unique(origin).size==len(origin)
    tree=cKDTree(xyz[origin])
    # 同一查询点在原片段内也保留自证审计标记；真实支持走独立索引。
    dd,nn=tree.query(xyz[idx],k=[1,2])
    first=origin[nn[:,0]]==idx
    side=(first & exclude_self).astype(int)
    rr=np.arange(len(idx))
    chosen=nn[rr,side]
    found=chosen<len(origin)
    near=np.flatnonzero(found&(dd[rr,side]<=sigma*cfg["distance_sigma_factor"]))
    fields["distance_m"][found]=dd[rr[found],side[found]]
    fields["support_orig_idx"][found]=origin[chosen[found]]
    fields["support_node"][found]=owners[chosen[found]]
    fields["self_nearest"]=first
    position=np.argsort(fields["support_node"][near],kind="stable")
    near=near[position]
    bins=fields["support_node"][near]
    for rows in np.split(near,np.flatnonzero(np.diff(bins))+1):
        if not len(rows):
            continue
        ids=good[int(fields["support_node"][rows[0]])]
        p=xyz[ids].astype(float)
        fields["same_fragment"][rows]=np.isin(idx[rows],ids)
        diff,ix=cKDTree(p).query(xyz[origin[chosen[rows]]],k=min(len(ids),cfg["point_neighbors"]+int(exclude_self)))
        active=(diff<=cfg["local_search_m"])
        if exclude_self:
            active &= ids[ix]!=idx[rows,None]
        active &= np.cumsum(active,axis=1)<=cfg["point_neighbors"]
        ct=active.sum(axis=1)
        center=(p[ix]*active[...,None]).sum(axis=1)/np.maximum(ct,1)[:,None]
        r=(p[ix]-center[:,None])*active[...,None]
        e,u=np.linalg.eigh(np.swapaxes(r,1,2)@r/np.maximum(ct,1)[:,None,None])
        e=np.maximum(e,0.)
        axis=u[:,:,2]
        proj=np.einsum("nki,ni->nk",r,axis)
        lo=np.min(np.where(active,proj,np.inf),axis=1)
        hi=np.max(np.where(active,proj,-np.inf),axis=1)
        off=xyz[idx[rows]]-center
        proj_q=np.einsum("ni,ni->n",off,axis)
        orth=np.linalg.norm(off-proj_q[:,None]*axis,axis=1)
        fit=(ct>=6)&((hi-lo)*np.linalg.norm(axis[:,:2],axis=1)>=cfg["local_extent_m"]) & (
            (e[:,2]-e[:,1])/np.maximum(e[:,2],1e-12)>=cfg["min_linearity"]) & (
            np.sqrt(e[:,0]+e[:,1])<=cfg["max_local_rms_m"])
        fields["orthogonal_m"][rows[fit]]=orth[fit]
        in_span=(proj_q>=lo-cfg["extension_m"])&(proj_q<=hi+cfg["extension_m"])
        keep=rows[fit & in_span & (orth<=sigma*cfg["orthogonal_sigma_factor"])]
        fields["valid"][keep]=True
        fields["score"][keep]=np.exp(-.5*(fields["distance_m"][keep]/sigma)**2)
    if exclude_self:
        assert not np.any(fields["support_orig_idx"]==idx)
    return fields
