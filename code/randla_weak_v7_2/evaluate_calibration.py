"""沿用 V7 整景评价并核对 BN 在验证前后逐字节一致。"""
import hashlib
from unittest.mock import patch

import torch
from dataset import make_inputs
from evaluate import evaluate
import randla_weak_v6.evaluate as original_scene
from calibrate_batchnorm import bn_hash, move_inputs


class Evaluation:
    def __init__(self, scenes):
        self.scenes = scenes
        self.cache = {}
        self.expected = sum(len(scene[3]) for scene in scenes)

    def inputs(self, xyz, device):
        # 缓存原函数生成的 CPU 邻域张量，块划分、点序和整景计分保持原路径。
        key = hashlib.sha256(xyz).digest()
        if key not in self.cache:
            self.cache[key] = make_inputs(xyz,"cpu")
        return move_inputs(self.cache[key],device)

    def run(self, model):
        model.eval()
        before = bn_hash(model)
        count = 0

        def require_eval(module, inputs):
            nonlocal count
            if count == 0:
                assert not any(m.training for m in module.modules())
            assert not module.training and torch.is_inference_mode_enabled()
            count += 1

        hook = model.register_forward_pre_hook(require_eval)
        try:
            with patch.object(original_scene,"make_inputs",self.inputs):
                scores = evaluate(model,self.scenes)
        finally:
            hook.remove()
        after = bn_hash(model)
        assert before==after and count==self.expected
        return scores,dict(status="PASS",model_eval=True,forward_blocks=count,bn_sha256_before=before,bn_sha256_after=after)
