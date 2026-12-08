"""从完整场景 KNN 计算候选多尺度方向，保留原索引和退化状态。"""
import numpy as np
from scipy.spatial import cKDTree


def local_directions(xyz, idx, scales, cfg):
    direction=np.full((len(idx),len(scales),3),np.nan,np.float32)
    eigenvalues=np.full_like(direction,np.nan)
    density=np.full(direction.shape[:2],np.nan,np.float32)
    reliability=np.full_like(density,np.nan)
    knn_m=np.full_like(density,np.nan)
    duplicate=np.zeros(len(idx),bool)
    tree=cKDTree(xyz)
    assert len(xyz)>=scales[-1]
    for start in range(0,len(idx),cfg["batch_size"]):
        q=slice(start,min(start+cfg["batch_size"],len(idx)))
        distances,neighbors=tree.query(xyz[idx[q]],k=scales[-1],workers=cfg["workers"])
        duplicate[q]=distances[:,1]==0
        # 保持几何缓存使用的全点云 KNN 口径，含查询点本身。
        for j,k in enumerate(scales):
            x=xyz[neighbors[:,:k]].astype(float)
            dx=x-x.mean(axis=1,keepdims=True)
            cov=np.swapaxes(dx,1,2) @ dx / k
            e,u=np.linalg.eigh(cov)
            e=np.maximum(e,0.)
            gap=np.divide(e[:,2]-e[:,1],e[:,2],out=np.full(len(e),np.nan),where=e[:,2]>1e-12)
            reliability[q,j]=gap
            eigenvalues[q,j]=e
            direction[q,j]=np.where(np.isfinite(gap[:,None]),u[:,:,2],np.nan)
            rr=distances[:,k-1]
            knn_m[q,j]=rr
            density[q,j]=np.divide(k-1,(4*np.pi/3)*rr**3,out=np.full(len(rr),np.nan),where=rr>0)
    p=scales.index(cfg["primary_k"])
    cosine=np.abs(np.einsum("nsi,ni->ns",direction,direction[:,p]))
    good=(reliability>=cfg["reliability_min"])
    secondary=good & (cosine>=cfg["secondary_agreement_min"])
    secondary[:,p]=False
    reliable=good[:,p] & secondary.any(axis=1)
    return dict(orig_idx=idx,direction=direction,eigenvalues=eigenvalues,reliability=reliability,
                density_per_m3=density,knn_radius_m=knn_m,scale_direction_cosine=cosine,
                reliable=reliable,primary_direction=direction[:,p],duplicate_neighbor=duplicate)
