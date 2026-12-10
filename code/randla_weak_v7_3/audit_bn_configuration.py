"""记录实例化 BN 的源码和本地 PyTorch 对 momentum 的实际更新。"""
import inspect
import re
from pathlib import Path

from configure_bn_momentum import CFG,HERE,PROJECT,original,sha
from calibrate_batchnorm import bn_modules
from sampling import write_csv

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm


def audit(out,model):
    from network.pytorch_utils import _BNBase, set_bn_momentum_default, BNMomentumScheduler
    wrapper=Path(inspect.getsourcefile(_BNBase))
    lines,offset=inspect.getsourcelines(_BNBase.__init__)
    constructor,=[offset+i for i,line in enumerate(lines) if "momentum=0.99" in line]
    sources=[HERE.parent/"randla_weak_v7"/"train.py", HERE.parent/"randla_weak_v7_1"/"train_dynamic.py",
             HERE.parent/"randla_weak_v7_multiseed"/"run.py", HERE.parent/"randla_weak_v6"/"evaluate.py"]
    mutation=re.compile(r'\.momentum\s*=|BNMomentumScheduler\s*\(|set_bn_momentum_default\s*\(')
    assert not any(mutation.search(p.read_text()) for p in sources)
    # 已定义的上游调度器及 setter 在实际训练调用路径中未被使用。
    historical=PROJECT/"experiments/repository_replacement_2026-10-17/reference_sources/helper_tf_util.py"
    matches=[i for i,s in enumerate(historical.read_text(encoding="utf-8").splitlines(),1)
             if "tf.layers.batch_normalization(" in s and "momentum=0.99" in s]
    assert matches
    report=[]
    for name,m in bn_modules(model).items():
        parent=model.get_submodule(name.rpartition(".")[0])
        report.append(dict(module=name,bn_type=type(m).__name__,source_file=str(wrapper.relative_to(PROJECT)),
            source_line=constructor,wrapper_line=inspect.getsourcelines(type(parent))[1],
            momentum_source="_BNBase.__init__ literal 0.99",momentum=m.momentum,eps=m.eps,affine=m.affine,
            track_running_stats=m.track_running_stats,weight_requires_grad=m.weight.requires_grad,
            bias_requires_grad=m.bias.requires_grad,trainer_changes_momentum=False,trainer_freeze_bn=False,
            forward_control="model.train for training, model.eval for whole-scene validation"))
    assert len(report)==36 and all(row["affine"] and row["track_running_stats"] and row["weight_requires_grad"] and
                                   row["bias_requires_grad"] and row["momentum"]==.99 for row in report)
    write_csv(out/"bn_source_audit.csv",report)
    audit=dict(torch_version=str(torch.__version__),pytorch_forward_file=inspect.getsourcefile(_BatchNorm),
               pytorch_forward_line=inspect.getsourcelines(_BatchNorm.forward)[1],
               pytorch_formula="new = (1 - momentum) * old + momentum * batch",
               tf_reference_file=str(historical.relative_to(PROJECT)),tf_reference_sha256=sha(historical),
               tf_literal_lines=matches,tf_v1_15_formula="new = momentum * old + (1 - momentum) * batch",
               interpretation="framework coefficients differ; the repository evidence does not establish migration intent",
               upstream_scheduler_line=inspect.getsourcelines(BNMomentumScheduler)[1],
               upstream_setter_line=inspect.getsourcelines(set_bn_momentum_default)[1],trainer_path=[str(p) for p in sources],
               external_sources=["https://docs.pytorch.org/docs/2.10/generated/torch.nn.BatchNorm1d.html",
                  "https://github.com/tensorflow/tensorflow/blob/v1.15.0/tensorflow/python/layers/normalization.py#L28",
                  "https://github.com/tensorflow/tensorflow/blob/v1.15.0/tensorflow/python/keras/layers/normalization.py#L438"])
    original.write_json(out/"bn_source_context.json",audit)


def unit_test(out):
    values=torch.tensor([[[1.,3.,5.,7.]]],dtype=torch.float64)
    results=[]
    train_out={}
    for momentum in CFG["groups"].values():
        layer=nn.BatchNorm1d(1,eps=1e-6,momentum=momentum).double().train()
        for step,batch in enumerate((values,2*values-1),1):
            old_mean,old_var=layer.running_mean.clone(),layer.running_var.clone()
            with torch.no_grad():
                y=layer(batch)
            expected_mean=old_mean*(1-momentum)+momentum*batch.mean(dim=(0,2))
            expected_var=old_var*(1-momentum)+momentum*batch.var(dim=(0,2),correction=1)
            torch.testing.assert_close(layer.running_mean,expected_mean,rtol=0,atol=1e-13)
            torch.testing.assert_close(layer.running_var,expected_var,rtol=0,atol=1e-13)
            train_out.setdefault(step,y)
            assert torch.equal(y,train_out[step])
            results.append(dict(momentum=momentum,step=step,batch_mean=batch.mean().item(),batch_unbiased_variance=batch.var().item(),
                                mean=layer.running_mean.item(),variance=layer.running_var.item(),
                                expected_mean=expected_mean.item(),expected_variance=expected_var.item()))
    original.write_json(out/"bn_update_unit_test.json",dict(status="PASS",results=results,training_outputs_bitwise_equal=True,
                        dtype="float64",old_initial_mean=0,old_initial_variance=1,torch=str(torch.__version__)))
