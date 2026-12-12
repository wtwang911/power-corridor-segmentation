"""用现有全分辨率 K16 构造相对 XYZ 关系。"""
import torch
from torch import nn


def gather(points,neighbors):
    batch=torch.arange(points.shape[0],device=points.device)[:,None,None]
    return points[batch,neighbors]


class GeometryEdgeEncoder(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.projection=nn.Sequential(nn.Linear(7,width),nn.ReLU())

    def forward(self,xyz,neighbor):
        delta=gather(xyz,neighbor)-xyz[:,:,None]
        distance=torch.linalg.vector_norm(delta,dim=-1)
        horizontal=torch.linalg.vector_norm(delta[...,:2],dim=-1)
        height=delta[...,2].abs()
        vertical=height/distance.clamp_min(1e-8)
        own=torch.arange(xyz.shape[1],device=xyz.device)[None,:,None]
        # 同一规则排除中心与重合点。全掩膜邻域产生零空间支持。
        keep=(neighbor!=own)&(distance>0)
        raw=torch.cat((delta,torch.stack((distance,horizontal,height,vertical),dim=-1)),dim=-1)
        return self.projection(raw),keep
