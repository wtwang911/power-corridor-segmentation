"""按单块计算可靠性权重，类别总量保护只在 C2 生效。"""
import numpy as np
import torch
from torch.nn import functional as F


def weights(y, conf, group):
    y, conf = np.asarray(y), np.asarray(conf, np.float64)
    if y.ndim != 1 or y.shape != conf.shape or not np.isin(y, [0,1,2,255]).all():
        raise ValueError("单块点序或类别错误")
    valid = y != 255
    if not valid.any() or not np.isfinite(conf).all() or ((conf < 0) | (conf > 1)).any():
        raise ValueError("无有效监督或置信度非法")
    w = np.where(valid, conf, 0.)
    if group not in ("C0","C1","C2"):
        raise ValueError(group)
    for k in range(3):
        mask = y == k
        n = int(mask.sum())
        if not n:
            continue
        total = w[mask].sum()
        if total <= 0:
            raise ValueError(f"类别 {k} 有效监督权重和为零")
        if group == "C2":
            w[mask] = n * w[mask] / total
            np.testing.assert_allclose(w[mask].sum(), n, rtol=1e-12)
    return (valid if group == "C0" else w).astype(np.float32)


def weighted_ce(logits, y, w):
    # C2 归一化后个别系数可大于 1，不在旧接口的原始置信度范围内。
    if y.shape != w.shape or y.shape[0] != 1 or not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("权重或块形状异常")
    w = w.masked_fill(y == 255, 0.)
    denom = w.sum()
    if denom.item() <= 0:
        raise ValueError("有效监督权重和为零")
    ce = F.cross_entropy(logits, y, ignore_index=255, reduction="none")
    loss = (ce*w).sum()/denom
    if not torch.isfinite(loss):
        raise FloatingPointError("非有限损失")
    return loss, ce.detach()


def unit_tests(e2):
    y = torch.tensor([[0,1,2,255,1]])
    x = torch.tensor([[[2.,-1.,0.,1.,.2],[.5,.3,.4,2.,1.],[-1.,0.,3.,-1.,.5]]])
    def check(z, t, w, ref=False):
        z = z.clone().requires_grad_()
        v = e2(z,t,w) if ref else weighted_ce(z,t,w)[0]
        grad, = torch.autograd.grad(v,z)
        assert torch.isfinite(grad).all() and torch.isfinite(v)
        return v.item(),grad
    report = {}
    for g in ("C1","C2"):
        def make(t, c):
            return torch.from_numpy(weights(t[0].numpy(),c,g))[None]
        valid = (y!=255).float()
        a,b = check(x,y,valid,True)
        d,h = check(x,y,make(y,np.ones(5)))
        assert a==d and torch.equal(b,h)
        w = make(y,[1,1,.5,0,.5])
        val,grad = check(x,y,w)
        z = x.clone()
        z[:,:,3] = 1e4
        val2,h = check(z,y,w)
        assert val==val2 and torch.equal(grad,h) and h[:,:,3].count_nonzero()==0
        keep = y[0]!=255
        points,ids = x[0].T[keep].double(),y[0,keep]
        manual = torch.tensor([1,1,.5,.5] if g=="C1" else [1,4/3,1,2/3],dtype=torch.float64)
        ce = points.logsumexp(1)-points.gather(1,ids[:,None])[:,0]
        value = (ce@manual/manual.sum()).item()
        expected = (points.softmax(1)-F.one_hot(ids,3))*manual[:,None]/manual.sum()
        assert abs(val-value)<1e-6
        torch.testing.assert_close(grad[0].T[keep].double(),expected,rtol=1e-5,atol=1e-7)
        for k in range(3):
            t = torch.full_like(y,k)
            q = make(t,[.5]*5)
            if g=="C2":
                assert q.eq(1).all()
            m,h = check(x,t,q)
            n,j = check(x,t,torch.ones_like(q),True)
            assert m==n and torch.equal(h,j)
        for fn in (lambda:make(y,[1,0,1,0,0]),lambda:make(torch.full_like(y,255),[0]*5),
                   lambda:check(x,y,torch.zeros_like(valid))):
            try:
                fn()
            except ValueError:
                continue
            raise AssertionError("未阻止空监督或零权重")
        report[g] = dict(all_ones_exact=True,ignore_gradient_zero=True,single_and_absent_classes=True,
                         zero_mass_rejected=True,mixed=w.tolist(),loss=val,manual=value,analytic_gradient=True)
    return report
