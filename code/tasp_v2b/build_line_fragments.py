"""从旧种子和 G3 生成对象节点，原始编码和种子路径保持独立。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from inspect_line_components import memberships
from fit_local_line_models import model


def split_nodes(xyz,coarse,idx,labels,accept,edges,seed,reliable,cfg):
    # 按原语义保留 G3 诱导边，避免混合分量裁去节点后仍被视为连通。
    if edges is None:
        parts=memberships(np.where(accept,labels,-1))
    else:
        a,b=edges.T
        good=accept[a]&accept[b]&(coarse[idx[a]]==coarse[idx[b]])
        selected=edges[good]
        local=coo_matrix((np.ones(len(selected),dtype=np.uint8),(selected[:,0],selected[:,1])),
                         shape=(len(idx),len(idx))).tocsr()
        keys=connected_components(local,directed=False)[1]
        parts=memberships(np.where(accept,keys,-1))
    nodes=[]
    for block in parts.values():
        ids=idx[block]
        codes=np.unique(coarse[ids])
        assert len(codes)==1 and np.unique(labels[block]).size==1
        nodes.append(dict(node=len(nodes),members=ids.tolist(),source=int(codes[0]),path="A" if seed[ids].any() else "B",
                          g3_component=int(labels[block[0]]),fit=model(xyz,ids,reliable,seed,cfg)))
    return nodes
