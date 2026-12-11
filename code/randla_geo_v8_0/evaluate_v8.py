"""沿用冻结 G0/G2 点序、中心及归属，复用原混淆矩阵和指标定义。"""
import time
from pathlib import Path
import numpy as np
import torch

from common import confusion, metrics, make_inputs, state_hashes
from calibrate_batchnorm import move_inputs
from runtime import SCENES, SCOPES, read_coords, read_truth, same_hash


def scores(cms):
    values={scope:metrics(sum(cms[s] for s in ids)) for scope,ids in SCOPES.items()}
    for v in values.values():
        cm=v["confusion_matrix"]
        v["errors"]=dict(background_to_tower=cm[0][1],background_to_line=cm[0][2],
                        tower_to_line=cm[1][2],line_to_tower=cm[2][1])
    assert values["ALL_VAL"]["valid_points"]==6511006
    return dict(**values["ALL_VAL"],topology_dev=values["TOPOLOGY_DEV"],
                by_scene={s:values[s] for s in SCENES})


class FrozenEvaluation:
    def __init__(self,ref,geometry,method,cache_cpu=False):
        self.method,self.geometry,self.cache_cpu=method,geometry,cache_cpu
        self.scenes={}
        self.cache={}
        self.audit=[]
        key="G0_G1" if method=="G0" else "full_scene"
        for sid in SCENES:
            sources=ref["validation_inputs"][sid]
            xyz=read_coords(sid,SCENES,sources["raw"])
            p=ref["plans"][sid][key]
            same_hash(Path(p["path"]),p["sha256"])
            with np.load(p["path"],allow_pickle=False) as f:
                if method=="G0":
                    rows,mask=f["rows"],f["mask"]
                    reference=rows
                else:
                    rows,mask,reference=f["G2"],f["G2_mask"],f["neighbors"]
                count=np.bincount(rows[mask],minlength=len(xyz))
                assert len(count)==len(xyz) and (count==1).all(),sid
            assert rows.shape==reference.shape==mask.shape and rows.shape[1]==4096
            assert rows.min()>=0 and rows.max()<len(xyz)
            self.scenes[sid]=(xyz,read_truth(sid,xyz,sources["fine"]),rows,mask,reference)
            self.audit.append(dict(scene=sid,method=method,plan_sha256=p["sha256"],indices_sha256=p["indices_sha256"],
                                   scored_once=len(count),blocks=len(rows),fine_sha256=sources["fine"]))
        self.expected=sum(len(x[2]) for x in self.scenes.values())
        assert self.expected=={"G0":1591,"G2":3860}[method]

    def block(self,sid,i):
        xyz,_,rows,_,reference=self.scenes[sid]
        ids=rows[i]
        cache_key=(sid,i)
        if cache_key in self.cache:
            return move_inputs(self.cache[cache_key],"cuda"),self.geometry.get(sid,ids)
        # G2 的均值在冻结的 KNN 查询顺序上求和，随后按 G2 Morton+置换顺序构造输入。
        center=xyz[reference[i]].mean(axis=0)
        points=np.ascontiguousarray((xyz[ids]-center).astype(np.float32))
        device="cpu" if self.cache_cpu else "cuda"
        inputs=make_inputs(points,device)
        if self.cache_cpu:
            self.cache[cache_key]=inputs
            inputs=move_inputs(inputs,"cuda")
        return inputs,self.geometry.get(sid,ids)

    def run_many(self,models):
        hashes={k:state_hashes(m) for k,m in models.items()}
        groups={k:(k if isinstance(k,str) else k[1]) for k in models}
        cms={k:{} for k in models}
        timing=dict.fromkeys(models,0.)
        for model in models.values():
            model.eval()
            assert not any(m.training for m in model.modules())
        start=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for sid,(xyz,truth,rows,masks,_) in self.scenes.items():
                pred={k:np.full(len(xyz),255,dtype=np.uint8) for k in models}
                for i,(ids,mask) in enumerate(zip(rows,masks)):
                    base,geo=self.block(sid,i)
                    samples={g:with_geometry(base,geo,g) for g in set(groups.values())}
                    for key,model in models.items():
                        tick=time.perf_counter()
                        logits=model(dict(samples[groups[key]]))["logits"]
                        assert logits.shape==(1,3,4096)
                        label=logits.argmax(1).cpu().numpy()[0]
                        timing[key]+=time.perf_counter()-tick
                        assert (pred[key][ids[mask]]==255).all()
                        pred[key][ids[mask]]=label[mask]
                    if self.method=="G2" and (i+1)%400==0:
                        print(f"G2 {sid} {i+1}/{len(rows)}",flush=True)
                for k in models:
                    assert (pred[k]!=255).all()
                    cms[k][sid]=confusion(truth,pred[k])
                    assert cms[k][sid].sum()==(truth!=255).sum()
        elapsed=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**20
        assert all(state_hashes(m)==hashes[k] for k,m in models.items())
        return {k:scores(cm) for k,cm in cms.items()},dict(status="PASS",model_eval=True,forward_blocks=self.expected,
               before=hashes,after=hashes,seconds=elapsed,forward_seconds=timing,peak_allocated_mib=peak)

    def run(self,model):
        result,audit=self.run_many({self.group:model})
        hashes=audit["before"][self.group]
        return result[self.group],dict(status="PASS",model_eval=True,forward_blocks=self.expected,
                    bn_sha256_before=hashes["bn_sha256"],bn_sha256_after=hashes["bn_sha256"],
                    state_sha256=hashes["state_sha256"])

from feature_cache import with_geometry
