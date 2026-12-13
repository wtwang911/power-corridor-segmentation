"""末轮只读回放，用同一口径补充 C0 缺少的来源分层，不纳入整景验证。"""
import sys
from types import SimpleNamespace
from pathlib import Path
from runtime92 import (ROOT, GROUPS, SEEDS, DATA, old, base, reference, network_for, read_csv, read_json,
                       csv_out, write_json, same_hash, source_hashes)
from train_confidence import source_stats, split_rows, inputs
import torch
import torch.nn.functional as F


def run(out):
    ref,plan,_ = reference()
    factory = network_for(ref)
    blocks, = old.prepare(base.ds.check_fixed_baseline(),DATA,plan)
    cache = old.FixedInputs(blocks,"V7-B")
    rows = read_csv(out/"training_history.csv")
    names = {int(k):v for k,v in read_json(out/"confidence_audit.json")["provenance"].items()}
    masks = []
    for b in blocks:
        src = b["labels_by_version"]["V7-B"]["provenance"]
        masks.append(torch.as_tensor(src,device="cuda")==torch.arange(7,device="cuda")[:,None])
    outputs = []
    audit = []
    for s in SEEDS:
        for g in GROUPS:
            h, = [r for r in rows if (r["group"],int(r["seed"]),int(r["epoch"]))==(g,s,20)]
            path = Path(h["checkpoint"])
            same_hash(path,h["sha256"])
            net = factory(SimpleNamespace(**ref["protocol"]["model"])).cuda()
            old.configure(net,.01)
            net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
            net.eval()
            assert not any(m.training for m in net.modules())
            before = old.state_hashes(net)
            assert all(h[k]==v for k,v in before.items())
            total = torch.zeros((6,7),dtype=torch.float64,device="cuda")
            with torch.inference_mode():
                for b,mask in zip(blocks,masks):
                    x,y,valid = inputs(cache,b)
                    logits = net(x)["logits"]
                    ce = F.cross_entropy(logits,y,ignore_index=255,reduction="none")
                    total += source_stats(ce,logits,y,valid,mask)
            assert old.state_hashes(net)==before and torch.isfinite(total).all()
            header = dict(group=g,seed=s,epoch=20)
            summaries = split_rows(header,total.cpu().numpy(),names)
            for level,records in zip(("class","source","confidence"),summaries):
                for r in records:
                    outputs.append(dict(**header,level=level,label=r["label"],events=r["events"],
                                        correct=r["correct"],pseudo_accuracy=r["pseudo_accuracy"],mean_ce=r["mean_ce"]))
            audit.append(dict(**header,checkpoint=str(path),sha256=h["sha256"],unchanged=True))
            print("PROBE_PASS",s,g,flush=True)
            del net
    csv_out(out/"checkpoint_fit_probe.csv",outputs)
    write_json(out/"fit_probe_audit.json",dict(status="PASS",mode="eval",blocks=252,optimizer_updates=0,
               checkpoints=audit,code_sha256=source_hashes(),command=[sys.executable,"-Bu",*sys.argv]))


if __name__=="__main__":
    run(ROOT/sys.argv[1])
