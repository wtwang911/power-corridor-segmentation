"""固定训练输入上的线性响应诊断。只读独立模型，不更新参数或 BN。"""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from runtime93 import (old, base, reference, network_factory, network_for, geometry, SEEDS, DATA,
                       CHANNELS, read_csv, write_json, csv_out, same_hash, sources, run_dir)
import torch


def diagnose(out):
    ref,plan,_ = reference()
    factory = network_for(ref)
    blocks, = old.prepare(base.ds.check_fixed_baseline(),DATA,plan)
    geo = geometry()
    # 第一个 1×1 卷积逐点线性。使用 S0 中的实际点次，包括重复采样和 Ignore 上下文。
    vals = [np.concatenate((b["xyz"],geo.get(b["scene"],b["orig_idx"]).reshape(4096,18)),1) for b in blocks]
    del geo
    x = torch.from_numpy(np.stack(vals)).transpose(1,2).contiguous().double()
    assert x.shape==(252,21,4096)
    matrix = x.transpose(1,2).reshape(-1,21)
    gram = (matrix.T@matrix)/len(matrix)
    # 用样本二阶矩精确求所有训练点的映射 RMS 与投影。通道间交叉项保留在总响应中。
    models = {g:network_factory(factory,n)(SimpleNamespace(**ref["protocol"]["model"])).eval()
              for g,n in (("M0",3),("M1",21))}
    channels = {(int(r["seed"]),int(r["epoch"]),r["channel"]):r for r in read_csv(out/"geometry_channel_statistics.csv")}
    records = []
    for r in read_csv(out/"training_history.csv"):
        g,s,e = r["group"],int(r["seed"]),int(r["epoch"])
        path = Path(r["checkpoint"])
        same_hash(path,r["sha256"])
        model = models[g]
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        assert not model.training and old.state_hashes(model)["state_sha256"]==r["state_sha256"]
        layer = model.fc0.conv
        weight = layer.weight.detach()[:,:,0].double()
        width = weight.shape[1]
        cov = gram[:width,:width]
        total = ((weight@cov)*weight).sum()/8
        # 对第一块直接用首层前向复核线性拆分，排除偏置、BN 及激活。
        sample = x[:1,:width]
        with torch.inference_mode():
            measured = layer(sample.float()).double()
            if layer.bias is not None:
                measured -= layer.bias.double()[None,:,None]
        terms = torch.zeros_like(measured)
        for k,(i,j) in CHANNELS.items():
            if i>=width:
                continue
            w = weight[:,i:j]
            terms += w@sample[:,i:j]
            energy = ((w@cov[i:j,i:j])*w).sum()/8
            projection = ((w@cov[i:j])*weight).sum()/8
            hist = channels.get((s,e,k),{}) if g=="M1" else {}
            if hist:
                assert np.isclose(w.norm().item(),float(hist["weight_l2"]),rtol=1e-5)
            records.append(dict(seed=s,group=g,epoch=e,channel=k,weight_l2=w.norm().item(),
                  grad_l2_mean=hist.get("grad_l2_mean",""),grad_l2_max=hist.get("grad_l2_max",""),
                  input_rms=cov[i:j,i:j].diagonal().mean().sqrt().item(),response_rms=energy.sqrt().item(),
                  total_rms=total.sqrt().item(),signed_projection=(projection/total).item()))
        torch.testing.assert_close(measured,terms,rtol=1e-5,atol=1e-5)
        assert old.state_hashes(model)["state_sha256"]==r["state_sha256"]
    assert len(records)==300
    for g in models:
        for s in SEEDS:
            for e in range(1,21):
                parts = [r["signed_projection"] for r in records if (r["group"],r["seed"],r["epoch"])==(g,s,e)]
                assert abs(sum(parts)-1)<1e-10
    csv_out(out/"projection_contribution.csv",records)
    write_json(out/"projection_audit.json",dict(status="PASS",models=120,training_events=len(matrix),blocks=252,
        independent_eval=True,parameters_unchanged=True,updates=0,points_per_first_block_check=4096,
        method="RMS of Xg Wg before bias/BN, signed projection <Xg Wg, XW> / ||XW||^2, float64",
        M0_channel_gradients="not available in historical records",code_sha256=sources(),
        command=[sys.executable,"-Bu",*sys.argv]))
    print("PROJECTION_PASS",flush=True)


if __name__=="__main__":
    diagnose(run_dir(sys.argv[1]))
