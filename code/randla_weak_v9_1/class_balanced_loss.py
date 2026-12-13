"""保留原 E2 掩膜，唯一改动为按监督类别查权重。"""
from functools import partial
from unittest.mock import patch
from runtime91 import original
import torch

e2=original.weighted_cross_entropy


def balanced(logits,labels,valid,*,weights):
    # 阻止误传置信度。历史 CE 实现仅访问非 Ignore 标签，以有效权重之和归一化。
    if not torch.equal(valid,(labels!=255).float()):
        raise ValueError("E2 必须采用 0/1 有效掩膜")
    return e2(logits,labels,valid,class_weights=weights)


def use_weights(weights):
    # 仅在当前进程的上下文内绑定 V9.0 单步训练所用的损失，退出时自动还原。
    return patch.object(original,"weighted_cross_entropy",partial(balanced,weights=weights))


def unit_tests(weights):
    y=torch.tensor([[0,1,2,255,1]],device=weights.device)
    x=torch.tensor([[[2.,-1.,0.,1.,.2],[.5,.3,.4,2.,1.],[-1.,0.,3.,-1.,.5]]],device=y.device)
    def test(z,t,w):
        z=z.clone().requires_grad_()
        v=(t!=255).float()
        loss=e2(z,t,v) if w is None else balanced(z,t,v,weights=w)
        grad,=torch.autograd.grad(loss,z)
        assert torch.isfinite(loss) and torch.isfinite(grad).all()
        return loss.item(),grad
    a,b=test(x,y,None)
    c,d=test(x,y,torch.ones_like(weights))
    assert a==c and torch.equal(b,d)
    value,grad=test(x,y,weights)
    other=x.clone()
    other[:,:,3]=other.new_tensor([900.,-999.,10.])
    alt,alt_grad=test(other,y,weights)
    assert alt==value and torch.equal(grad,alt_grad) and grad[:,:,3].count_nonzero()==0
    # 独立双精度 logsumexp 手算，并直接构造 softmax 交叉熵的解析梯度。
    points=x[0].T.double()
    valid=y[0]!=255
    ids=y[0,valid]
    w=weights[ids].double()
    ce=points[valid].logsumexp(1)-points[valid].gather(1,ids[:,None])[:,0]
    expected=(w@ce/w.sum()).item()
    truth=torch.nn.functional.one_hot(ids,3)
    analytical=(points[valid].softmax(1)-truth)*w[:,None]/w.sum()
    assert abs(value-expected)<1e-6
    torch.testing.assert_close(grad[0].T[valid].double(),analytical,rtol=1e-5,atol=1e-7)
    for i in range(3):
        single=torch.full_like(y,i)
        m,g=test(x,single,weights)
        n,h=test(x,single,None)
        assert abs(m-n)<1e-6
        torch.testing.assert_close(g,h,atol=1e-7,rtol=1e-5)
    try:
        test(x,torch.full_like(y,255),weights)
    except ValueError as exc:
        error=str(exc)
    else:
        raise AssertionError("全 Ignore 块必须中止")
    return dict(status="PASS",unit_weights_e2_loss_and_grad_exact=True,ignore_invariant=True,
                ignore_gradient_zero=True,single_class_tests=3,zero_denominator_error=error,
                loss=value,manual_fp64=expected,analytic_gradient_pass=True,finite=True)
