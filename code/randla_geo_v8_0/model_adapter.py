"""只扩展上游网络的第一个卷积，保留原 XYZ 权重。"""
import random
import torch
import numpy as np

from common import configure, tensor_sha256
from runtime import CFG, original
from train_momentum_ablation import optimizer_hash


def network_factory(base,channels):
    def build(model_config):
        model=base(model_config)
        if channels==3:
            return model
        (name,layer),= [(name,layer) for name,layer in model.fc0.named_children()
                       if isinstance(layer,torch.nn.Conv1d)]
        assert layer.in_channels==3 and layer.out_channels==8 and layer.kernel_size==(1,)
        # 扩展层构造中的随机初始化不消耗正式训练随机流。
        with torch.random.fork_rng(devices=[]):
            expanded=torch.nn.Conv1d(channels,layer.out_channels,kernel_size=layer.kernel_size,
                      stride=layer.stride,padding=layer.padding,dilation=layer.dilation,groups=layer.groups,
                      bias=layer.bias is not None,padding_mode=layer.padding_mode)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:,:3].copy_(layer.weight)
            if layer.bias is not None:
                expanded.bias.copy_(layer.bias)
        setattr(model.fc0,name,expanded)
        return model
    return build


def random_state():
    import hashlib
    return dict(cpu_rng_sha256=tensor_sha256([("cpu",torch.get_rng_state())]),
                cuda_rng_sha256=tensor_sha256([("cuda",torch.cuda.get_rng_state())]),
                python_rng_sha256=hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                numpy_rng_sha256=hashlib.sha256(repr(np.random.get_state()).encode()).hexdigest())


def initialize_groups(network,cfg,baseline):
    controls,opt,baseline_hash=original.initialize(cfg,network,"cuda")
    assert baseline_hash==baseline["model_sha256"] and optimizer_hash(opt)==baseline["adam_initial_sha256"]
    rng=random_state()
    configure(controls,CFG["bn_momentum"])
    base_state=controls.state_dict()
    all_models={"F0":controls}
    rows={}
    for group in ("F1","F2"):
        width=CFG["channels"][group]
        factory=network_factory(network,width)
        model,adam,digest=original.initialize(cfg,factory,"cuda")
        configure(model,CFG["bn_momentum"])
        assert optimizer_hash(adam)==baseline["adam_initial_sha256"] and not adam.state_dict()["state"]
        assert random_state()==rng
        state=model.state_dict()
        assert state.keys()==base_state.keys()
        changed=[k for k in state if state[k].shape!=base_state[k].shape]
        (key,)=changed
        assert key.startswith("fc0.") and key.endswith(".weight")
        assert torch.equal(state[key][:,:3],base_state[key]) and not torch.count_nonzero(state[key][:,3:])
        assert all(torch.equal(t,base_state[k]) for k,t in state.items() if k!=key)
        rows[group]=dict(initial_state_sha256=digest,shared_f0_state_sha256=baseline_hash,
                         equal_same_shape_tensors=len(state)-1,expanded_tensor=key,
                         input_channels=width,extra_channels_initial_value=0,adam_initial_sha256=optimizer_hash(adam),
                         rng=rng,parameters=sum(p.numel() for p in model.parameters()))
        all_models[group]=model
    return all_models,rows
