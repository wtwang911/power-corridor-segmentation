"""仅在上游 fc3 之外追加 GSCI，分类路径仍只执行一次。"""
import torch

from runtime81 import CFG81
from semantic_context_interaction import GSCI


def factory(base,group):
    class ContextNetwork(base):
        def __init__(self,network_config):
            super().__init__(network_config)
            layer,=[m for m in self.fc3.modules() if isinstance(m,torch.nn.Conv2d)]
            assert layer.in_channels==32 and layer.out_channels==3
            # 保持其余 RNG 轨迹与 R0 相同，R1 和 R2 使用相同新增初始权重。
            with torch.random.fork_rng(devices=[]):
                self.gsci=GSCI(layer.in_channels,CFG81["edge_width"],CFG81["branch_width"],
                               CFG81["fusion_width"],group)

        def forward(self,inputs,relations=False,disable_residual=False):
            features=[]
            hook=self.fc3.register_forward_pre_hook(lambda _module,args: features.append(args[0]))
            try:
                result=super().forward(inputs)
            finally:
                hook.remove()
            endpoint,=features
            initial=result["logits"]
            if disable_residual:
                return result
            residual,details=self.gsci(endpoint.squeeze(-1),inputs["xyz"][0],inputs["neigh_idx"][0],initial,relations)
            result["logits"]=initial+residual
            if relations:
                result.update(initial_logits=initial,residual_logits=residual,relation_features=details)
            return result

    return ContextNetwork
