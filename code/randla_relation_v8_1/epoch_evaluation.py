"""以冻结的块、点序、中心和唯一归属执行单块 GPU 推理。"""
from pathlib import Path
import time

import numpy as np
import torch

from runtime81 import SCENES, read_coords, read_truth, same_hash, make_inputs, confusion, state_hashes
from evaluate_v8 import scores
from feature_cache import with_geometry


def vectors(inputs):
    for k,x in inputs.items():
        yield from (x if isinstance(x,list) else [x])


class FrozenBlocks:
    def __init__(self,ref,method,cache_cpu=False):
        self.method,self.cache_cpu=method,cache_cpu
        self.cache={}
        self.scenes={}
        self.audit=[]
        for sid in SCENES:
            sources=ref["validation_inputs"][sid]
            xyz=read_coords(sid,SCENES,sources["raw"])
            item=ref["plans"][sid]["G0_G1" if method=="G0" else "full_scene"]
            same_hash(Path(item["path"]),item["sha256"])
            with np.load(item["path"],allow_pickle=False) as f:
                if method=="G0":
                    rows,mask=f["rows"],f["mask"]
                    center=xyz[rows].mean(axis=1)
                else:
                    rows,mask=f["G2"],f["G2_mask"]
                    center=xyz[f["neighbors"]].mean(axis=1)
            assert rows.shape==mask.shape and rows.shape[1]==4096
            counts=np.bincount(rows[mask],minlength=len(xyz))
            assert len(counts)==len(xyz) and (counts==1).all()
            self.scenes[sid]=(xyz,rows,mask,center,sources["fine"])
            self.audit.append(dict(scene=sid,method=method,blocks=len(rows),points=len(xyz),scored_once=True,
             raw_sha256=sources["raw"],fine_sha256=sources["fine"],plan_sha256=item["sha256"],indices_sha256=item["indices_sha256"]))
        self.expected=sum(len(s[1]) for s in self.scenes.values())
        assert self.expected=={"G0":1591,"G2":3860}[method]

    def inputs(self,sid,i):
        key=(sid,i)
        if key not in self.cache:
            xyz,rows,_,center,_=self.scenes[sid]
            x=np.ascontiguousarray((xyz[rows[i]]-center[i]).astype(np.float32))
            base=make_inputs(x,"cpu")
            if self.cache_cpu:
                self.cache[key]=base
            return base
        return self.cache[key]

    def labels(self,sid):
        xyz,_,_,_,digest=self.scenes[sid]
        return read_truth(sid,xyz,digest)


def inputs_cuda(inputs):
    return {k:[t.to("cuda",non_blocking=True) for t in x] if isinstance(x,list)
            else x.to("cuda",non_blocking=True) for k,x in inputs.items()}


class Replays:
    """每个图捕获原始单块前向，共享固定输入槽并立即保存输出。"""
    def __init__(self,models,example,use_graph=True):
        self.use_graph=use_graph
        self.groups={}
        self.static={g:inputs_cuda(x) for g,x in example.items()}
        self.outputs={}
        self.graphs={}
        self.models=models
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        pool=torch.cuda.graph_pool_handle() if use_graph else None
        with torch.inference_mode():
            for key,(group,model) in models.items():
                model.eval()
                assert not any(m.training for m in model.modules())
                self.groups[key]=group
                x=self.static[group]
                if not use_graph:
                    continue
                output=torch.empty(4096,device="cuda",dtype=torch.uint8)
                # 同一存储池内的图按捕获次序串行回放。结果槽独立持有。
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        checked=model(dict(x))["logits"]
                    assert torch.isfinite(checked).all().item()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,pool=pool,stream=stream):
                    logits=model(dict(x))["logits"]
                    output.copy_(logits.argmax(dim=1)[0])
                self.outputs[key]=output
                self.graphs[key]=graph
        torch.cuda.current_stream().wait_stream(stream)

    def __call__(self,payload):
        if not self.use_graph:
            return torch.stack([m(dict(payload[g]))["logits"].argmax(1)[0].to(torch.uint8)
                                for _,(g,m) in self.models.items()])
        for g,x in payload.items():
            for a,b in zip(vectors(self.static[g]),vectors(x)):
                a.copy_(b)
        for replay in self.graphs.values():
            replay.replay()
        return torch.stack(list(self.outputs.values()))

    def audit(self,payload):
        got=self(payload)
        wanted=torch.stack([m(dict(payload[g]))["logits"].argmax(1)[0].to(torch.uint8)
                            for _,(g,m) in self.models.items()])
        if not torch.equal(got,wanted):
            raise RuntimeError("CUDA Graph 回放与同批 eager 的逐点预测不一致")


def evaluate(plan,models,geometry=None,use_graph=True):
    begin=time.perf_counter()
    hashes={key:state_hashes(model) for key,(_,model) in models.items()}
    torch.cuda.reset_peak_memory_stats()
    groups={g for g,_ in models.values()}
    cms={k:{} for k in models}
    seen_probes=0

    def feed(sid,i):
        base=inputs_cuda(plan.inputs(sid,i))
        if geometry is None:
            return {"XYZ":base}
        raw=plan.scenes[sid][1][i]
        f=geometry.get(sid,raw)
        return {g:with_geometry(base,f,g) for g in groups}

    with torch.inference_mode():
        replay=Replays(models,feed(SCENES[0],0),use_graph)
        for sid,(xyz,rows,mask,_,_) in plan.scenes.items():
            pred=torch.full((len(models),len(xyz)),255,dtype=torch.uint8,device="cuda")
            for i,ids in enumerate(rows):
                x=feed(sid,i)
                if i in (0,len(rows)//2,len(rows)-1):
                    replay.audit(x)
                    seen_probes+=1
                logits=replay(x)
                selected=np.flatnonzero(mask[i])
                ids_gpu=torch.from_numpy(ids[selected]).to("cuda",non_blocking=True).long()
                local_gpu=torch.from_numpy(selected).to("cuda",non_blocking=True)
                pred[:,ids_gpu]=logits[:,local_gpu]
                if not plan.cache_cpu and (i+1)%400==0:
                    print(f"{plan.method} {sid} {i+1}/{len(rows)} | models={len(models)}",flush=True)
            labels=pred.cpu().numpy()
            assert (labels!=255).all()
            y=plan.labels(sid)
            for key,votes in zip(models,labels):
                cm=confusion(y,votes)
                assert cm.sum()==np.count_nonzero(y!=255)
                cms[key][sid]=cm
            del pred
    after={key:state_hashes(model) for key,(_,model) in models.items()}
    assert hashes==after
    return {k:scores(v) for k,v in cms.items()},dict(status="PASS",model_eval=True,forward_blocks=plan.expected,
        graph_replay_vs_eager_probes=seen_probes*len(models),cuda_graph=use_graph,seconds=time.perf_counter()-begin,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20, state_hashes=after)
