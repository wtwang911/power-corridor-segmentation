"""验收原权重、软支持、梯度、BN 更新和单块开销。"""
import time
import numpy as np
import torch

from runtime81 import CFG81, original, tensor_sha256
from common import configure
from calibrate_batchnorm import bn_modules
from context_model import factory
from train_momentum_ablation import optimizer_hash
from randla_weak_v6.losses import weighted_cross_entropy


def rng_hash():
    return tensor_sha256([("cpu",torch.get_rng_state()),("cuda",torch.cuda.get_rng_state())])


def timer(net,inputs):
    net.eval()
    with torch.inference_mode():
        for _ in range(3):
            net(dict(inputs))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for _ in range(5):
            net(dict(inputs))
        torch.cuda.synchronize()
        return (time.perf_counter()-start)*200,torch.cuda.max_memory_allocated()/2**20


def synthetic_support(model,device):
    # 精确零前景证据和重复点分别验收，二者均不得制造强上下文。
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[1.,0.,0.],[0.,0.,1.]]],device=device)
    idx=torch.tensor([[[0,1,2,3],[1,2,0,3],[2,1,3,0],[3,0,1,2]]],device=device)
    initial=torch.zeros(1,3,4,device=device)
    features=torch.ones(1,32,4,device=device)
    initial[:,1:]=-1000
    zero,details=model.gsci(features,xyz,idx,initial,diagnostics=True)
    assert not zero.any() and not details[:,:,2:6].any() and torch.isfinite(details).all()
    initial.zero_()
    zero,details=model.gsci(features,torch.zeros_like(xyz),idx,initial,diagnostics=True)
    assert not zero.any() and not details[:,:,:6].any() and torch.isfinite(details).all()
    p=model.gsci.probabilities(initial.requires_grad_())
    assert not p.requires_grad and torch.allclose(p.sum(-1),torch.ones_like(p[...,0]))
    messages,factors,keep=model.gsci.aggregate(features.transpose(1,2),xyz,idx,p)
    assert not keep[0,1,1] and not keep[0,2,1]
    for _,mass,space in messages:
        assert torch.isfinite(space).all() and torch.isfinite(mass).all()
        assert torch.allclose(space.sum(-1),torch.ones_like(mass))
        assert (space[~keep]==0).all()
    return True


def audits(net,cfg,hist,blocks,order,cache):
    control,adam,base=original.initialize(cfg,net,"cuda")
    rng=rng_hash()
    assert base==hist["model_sha256"] and optimizer_hash(adam)==hist["adam_initial_sha256"]
    configure(control,CFG81["bn_momentum"])
    block=blocks[order[0]]
    demo=cache.inputs(block["xyz"],"cuda")
    control.eval()
    with torch.inference_mode():
        reference=control(dict(demo))["logits"].clone()
    base_params=sum(p.numel() for p in control.parameters())
    base_time,base_mem=timer(control,demo)
    new={}
    context_initial={}
    out={}
    for group in ("R1","R2"):
        model,opt,digest=original.initialize(cfg,factory(net,group),"cuda")
        assert rng_hash()==rng
        configure(model,CFG81["bn_momentum"])
        state=model.state_dict()
        assert all(torch.equal(x,state[k]) for k,x in control.state_dict().items())
        if group=="R1":
            context_initial={k:x.detach().clone() for k,x in state.items()}
            first_adam=optimizer_hash(opt)
        else:
            assert optimizer_hash(opt)==first_adam
            assert context_initial.keys()==state.keys() and all(torch.equal(x,context_initial[k]) for k,x in state.items())
        model.eval()
        with torch.inference_mode():
            out0=model(dict(demo),relations=True)
            assert out0["logits"].shape==(1,3,4096) and demo["features"].shape==(1,3,4096)
            assert torch.equal(out0["logits"],reference) and not out0["residual_logits"].any()
            assert torch.isfinite(out0["relation_features"]).all()
            if group=="R1":
                assert torch.equal(out0["relation_features"][...,0],out0["relation_features"][...,1])
        eval_ms,eval_mem=timer(model,demo)
        model.train()
        torch.cuda.reset_peak_memory_stats()
        counts={"fc3":0,"dropout":0}
        def count(name):
            def hook(module,args,value):
                counts[name]+=1
            return hook
        h1=model.fc3.register_forward_hook(count("fc3"))
        h2=model.dropout.register_forward_hook(count("dropout"))
        gradients=[]
        for step,j in enumerate(order[:3],1):
            b=blocks[j]
            x=cache.inputs(b["xyz"],"cuda")
            y,w=cache.targets(b["labels_by_version"][CFG81["supervision"]],"E2","cuda")
            opt.zero_grad(set_to_none=True)
            logits=model(dict(x))["logits"]
            loss=weighted_cross_entropy(logits,y,w)
            assert torch.isfinite(loss)
            loss.backward()
            gs={k:float(v.grad.detach().norm()) for k,v in model.gsci.named_parameters() if v.grad is not None}
            assert all(np.isfinite(list(gs.values())))
            gradients.append(dict(step=step,loss=loss.item(),gradient_l2=gs))
            opt.step()
        h1.remove()
        h2.remove()
        assert counts=={"fc3":3,"dropout":3}
        assert all(int(m.num_batches_tracked)==3 for m in bn_modules(model).values())
        assert gradients[0]["gradient_l2"]["output.weight"]>0
        checks=("edge.projection.0.weight","branches.0.values.weight","branches.1.values.weight",
                "branches.0.score.0.weight","branches.1.score.0.weight","fusion.0.weight")
        assert all(gradients[-1]["gradient_l2"][k]>0 for k in checks)
        synthetic_support(model,"cuda")
        new_params=sum(p.numel() for p in model.parameters())
        out[group]=dict(initial_sha256=digest,shared_base_sha256=base,initial_logits_max_diff=0.,
            parameters=new_params,added_parameters=new_params-base_params,rng_sha256=rng,first_adam_sha256=first_adam,
            initial_channels=[1,3,4096],fc3_input_channels=32,bn_updates=3,module_calls=counts,
            gradient_probes=gradients,zero_support_check=True,duplicate_check=True,
            forward_ms=eval_ms,forward_peak_mib=eval_mem,training_probe_peak_mib=torch.cuda.max_memory_allocated()/2**20)
    assert out["R1"]["initial_sha256"]==out["R2"]["initial_sha256"] and out["R1"]["parameters"]==out["R2"]["parameters"]
    return dict(R0=dict(initial_sha256=base,parameters=base_params,added_parameters=0,
                         forward_ms=base_time,forward_peak_mib=base_mem),**out)
