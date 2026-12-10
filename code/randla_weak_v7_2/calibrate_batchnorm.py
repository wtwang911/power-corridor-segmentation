"""冻结可学习参数，以累计批次方式重估 BN 缓冲区。"""
import math

import torch
from torch.nn.modules.batchnorm import _BatchNorm
from reproducibility_check import tensor_sha256


def bn_modules(model):
    layers = {name:m for name,m in model.named_modules() if isinstance(m,_BatchNorm)}
    assert layers and all(m.track_running_stats and m.running_mean is not None and m.running_var is not None and
                          m.num_batches_tracked is not None for m in layers.values())
    return layers


def allowed_buffers(model):
    return {f"{name}.{field}" for name in bn_modules(model) for field in ("running_mean","running_var","num_batches_tracked")}


def bn_hash(model):
    keys = allowed_buffers(model)
    return tensor_sha256((k,v) for k,v in model.state_dict().items() if k in keys)


def move_inputs(inputs, device):
    # RandLA-Net 会在映射中添加 logits。每块提供新的映射。
    return {k: [x.to(device) for x in v] if isinstance(v,list) else v.to(device) for k,v in inputs.items()}


def calibrate(model, blocks, device):
    model.eval()
    layers = bn_modules(model)
    allowed = allowed_buffers(model)
    parameters = tensor_sha256(model.named_parameters())
    before = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    momentum = {key:m.momentum for key,m in layers.items()}
    try:
        for name,m in layers.items():
            m.train()
            m.reset_running_stats()
            m.momentum = None
        assert {id(m) for m in model.modules() if m.training} == {id(m) for m in layers.values()}
        with torch.no_grad():
            for block in blocks:
                output = model(move_inputs(block,device))["logits"]
                assert output.shape==(1,3,4096) and torch.isfinite(output).all()
    finally:
        for name,m in layers.items():
            m.momentum = momentum[name]
        model.eval()
    after = {k:v.detach().cpu() for k,v in model.state_dict().items()}
    assert before.keys() == after.keys()
    changed = {k for k,v in before.items() if tensor_sha256([(k,v)]) != tensor_sha256([(k,after[k])])}
    parameter_after = tensor_sha256(model.named_parameters())
    assert parameter_after==parameters and changed<=allowed
    assert not any(m.training for m in model.modules())
    stats=[]
    for name,m in layers.items():
        tracked=f"{name}.num_batches_tracked"
        assert int(after[tracked]) == len(blocks)
        row=dict(layer=name,momentum_original=momentum[name],channels=m.num_features,
                 batches_before=int(before[tracked]),batches_after=int(after[tracked]))
        for field in ("running_mean","running_var"):
            k=f"{name}.{field}"
            a,b=before[k].double(),after[k].double()
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            if field=="running_var":
                assert (a>=0).all() and (b>=0).all()
            d=b-a
            row.update({f"{field}_before_mean":a.mean().item(),f"{field}_after_mean":b.mean().item(),
                        f"{field}_before_min":a.min().item(),f"{field}_after_min":b.min().item(),
                        f"{field}_before_max":a.max().item(),f"{field}_after_max":b.max().item(),
                        f"{field}_rms_delta":math.sqrt(d.square().mean().item()),f"{field}_max_abs_delta":d.abs().max().item()})
        stats.append(row)
    audit = dict(status="PASS",parameter_sha256_before=parameters,parameter_sha256_after=parameter_after,
                 non_bn_state_unchanged=True,changed_buffer_count=len(changed),bn_layers=len(layers),blocks=len(blocks),
                 bn_sha256_before=tensor_sha256((k,v) for k,v in before.items() if k in allowed),bn_sha256_after=bn_hash(model))
    return audit,stats
