"""在共用的稀疏半径搜索内比较距离、方向以及位移对齐。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def radius_for(xyz,line_r,cfg):
    tree=cKDTree(xyz)
    nn=tree.query(xyz,k=2)[0][:,1] if len(xyz)>1 else np.empty(0)
    positive=nn[np.isfinite(nn)&(nn>0)]
    typical=float(np.median(positive)) if len(positive) else 0.
    radius=float(np.clip(max(line_r*cfg["baseline_radius_multiplier"],
                         typical*cfg["candidate_nn_multiplier"]),*cfg["radius_bounds_m"]))
    return radius,typical,tree


def graph(xyz,direction,valid,radius,cfg,tree=None):
    tree=cKDTree(xyz) if tree is None else tree
    n=len(xyz)
    estimated=(tree.count_neighbors(tree,radius)-n)//2
    if estimated>cfg["max_edges"]:
        raise MemoryError(f"候选半径边 {estimated} 超过预先配置的稀疏图内存上限")
    raw=tree.query_pairs(radius,output_type="ndarray")
    assert estimated==len(raw)
    offset=xyz[raw[:,1]].astype(float)-xyz[raw[:,0]].astype(float)
    dd=np.linalg.norm(offset,axis=1)
    keep=dd>1e-9
    pair=raw[keep]
    delta=offset[keep]/dd[keep,None]
    dd=dd[keep]
    i,j=pair.T
    joint=valid[i]&valid[j]
    da=np.abs(np.einsum("ni,ni->n",direction[i],direction[j]))
    al=np.minimum(np.abs(np.einsum("ni,ni->n",direction[i],delta)),
                  np.abs(np.einsum("ni,ni->n",direction[j],delta)))
    da=np.where(joint,np.clip(da,0,1),np.nan)
    al=np.where(joint,np.clip(al,0,1),np.nan)
    rd=np.exp(-.5*(dd/radius)**2)
    weights=rd*da*al
    mask2=joint & (da>=cfg["min_direction_cos"])
    mask3=mask2 & (al>=cfg["min_alignment_cos"])
    selected=np.stack([np.ones(len(pair),bool),mask2,mask3])
    labels=[]
    for keep_score,score in zip(selected,(rd,rd*da,weights)):
        take=pair[keep_score]
        matrix=coo_matrix((score[keep_score],(take[:,0],take[:,1])),shape=(n,n)).tocsr()
        labels.append(connected_components(matrix,directed=False)[1])
    return dict(pair=pair,dist_m=dd,r_dist=rd,r_dir=da,r_align=al,weight=weights,edge_masks=selected,
                labels=np.asarray(labels),zero_distance_edges=int(len(raw)-len(pair)),estimated_edges=int(estimated))
