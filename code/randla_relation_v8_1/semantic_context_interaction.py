"""用模型自身的软概率分配两个结构相同的邻域分支。"""
import torch
from torch import nn

from geometry_edge_encoder import GeometryEdgeEncoder, gather

DIAGNOSTIC_FIELDS=("tower_support_factor","line_support_factor","tower_effective_mass","line_effective_mass",
    "tower_feature_norm","line_feature_norm","initial_logit_norm","residual_logit_norm","residual_initial_ratio")


class ContextBranch(nn.Module):
    def __init__(self,feature_width,edge_width,width):
        super().__init__()
        self.values=nn.Linear(feature_width,width)
        self.score=nn.Sequential(nn.Linear(width+edge_width,width),nn.ReLU(),nn.Linear(width,1))

    def forward(self,features,edge,neighbor,keep,support):
        value=gather(self.values(features),neighbor)
        logit=self.score(torch.cat((edge,value),dim=-1)).squeeze(-1)
        spatial=logit.masked_fill(~keep,-1e4).softmax(dim=-1)*keep
        # 先归一空间权重，再乘软支持。保留邻域中前景证据的绝对大小。
        effective=spatial*support
        vector=(effective[...,None]*value).sum(dim=-2)
        return vector,effective.sum(dim=-1),spatial


class GSCI(nn.Module):
    def __init__(self,feature_width,edge_width,branch_width,fusion_width,group):
        super().__init__()
        assert group in ("R1","R2")
        self.group=group
        self.edge=GeometryEdgeEncoder(edge_width)
        self.branches=nn.ModuleList(ContextBranch(feature_width,edge_width,branch_width) for _ in range(2))
        self.fusion=nn.Sequential(nn.Linear(feature_width+2*branch_width,fusion_width),nn.ReLU())
        self.output=nn.Linear(fusion_width,3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def probabilities(self,initial):
        # 不经软支持向基础分类头附加反馈梯度。
        return initial.detach().softmax(dim=1).transpose(1,2)

    def aggregate(self,features,xyz,neighbor,probability):
        edge,keep=self.edge(xyz,neighbor)
        target=gather(probability[...,1:],neighbor)
        if self.group=="R1":
            target=target.mean(dim=-1,keepdim=True).expand_as(target)
        messages=[branch(features,edge,neighbor,keep,target[...,i])
                  for i,branch in enumerate(self.branches)]
        return messages,target,keep

    def forward(self,features,xyz,neighbor,initial,diagnostics=False):
        features=features.transpose(1,2)
        probability=self.probabilities(initial)
        messages,target,keep=self.aggregate(features,xyz,neighbor,probability)
        vectors,masses,spatial=zip(*messages)
        center_and_neighbors=self.fusion(torch.cat((features,*vectors),dim=-1))
        # 无有效支持或全重合时将残差置零，同一连续门控用于两组。
        gate=(masses[0]+masses[1])*0.5
        residual=(self.output(center_and_neighbors)*gate[...,None]).transpose(1,2)
        details=None
        if diagnostics:
            factor=(target*keep[...,None]).sum(-2)/keep.sum(-1).clamp_min(1)[...,None]
            base_norm=torch.linalg.vector_norm(initial,dim=1)
            residual_norm=torch.linalg.vector_norm(residual,dim=1)
            details=torch.stack((factor[...,0],factor[...,1],*masses,
               *(torch.linalg.vector_norm(v,dim=-1) for v in vectors),base_norm,residual_norm,
               residual_norm/base_norm.clamp_min(1e-8)),dim=-1)
        return residual,details
