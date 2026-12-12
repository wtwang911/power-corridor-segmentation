"""冻结末轮 G2 基础头与残差输出，再以精标分层。"""
from pathlib import Path
import time

import numpy as np
import torch

from runtime81 import SCENES, SCOPES, csv_out, confusion, same_hash, sha, state_hashes, write_json
from epoch_evaluation import inputs_cuda, vectors
from compare_results_v8 import flat
from evaluate_v8 import scores
from semantic_context_interaction import DIAGNOSTIC_FIELDS


def diagnostic_payload(model,x):
    r=model(dict(x),relations=True)
    base=r["initial_logits"].argmax(1).float()
    after=r["logits"].argmax(1).float()
    return torch.cat((base[...,None],after[...,None],r["relation_features"]),dim=-1)[0]


def collect(plan,models,local,use_graph=True):
    """回放图只冻结原有逐点输出，CUDA 分配开销不参与模型比较。"""
    hashes={k:state_hashes(m) for k,m in models.items()}
    begin=time.perf_counter()
    static=inputs_cuda(plan.inputs(SCENES[0],0))
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    pool=torch.cuda.graph_pool_handle() if use_graph else None
    graphs=[]
    slots=[]
    files=[]
    channels=2+len(DIAGNOSTIC_FIELDS)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for m in models.values():
            m.eval()
            if not use_graph:
                continue
            assert not any(z.training for z in m.modules())
            slot=torch.empty((4096,channels),device="cuda")
            with torch.cuda.stream(stream):
                warm=diagnostic_payload(m,static)
                assert torch.isfinite(warm).all().item()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,pool=pool,stream=stream):
                slot.copy_(diagnostic_payload(m,static))
            slots.append(slot)
            graphs.append(graph)
        torch.cuda.current_stream().wait_stream(stream)
        for sid,(xyz,rows,mask,_,_) in plan.scenes.items():
            storage=torch.full((len(models),len(xyz),channels),float("nan"),device="cuda")
            for i,ids in enumerate(rows):
                sample=inputs_cuda(plan.inputs(sid,i))
                for a,b in zip(vectors(static),vectors(sample)):
                    a.copy_(b)
                if use_graph:
                    for graph in graphs:
                        graph.replay()
                    packed=torch.stack(slots)
                else:
                    packed=torch.stack([diagnostic_payload(m,static) for m in models.values()])
                if i in (0,len(rows)//2,len(rows)-1):
                    for j,m in enumerate(models.values()):
                        eager=diagnostic_payload(m,static)
                        assert torch.equal(eager,packed[j])
                        if m.gsci.group=="R2":
                            off=m(dict(static),disable_residual=True)["logits"].argmax(1)[0]
                            assert torch.equal(off,packed[j,:,0].long())
                selected=np.flatnonzero(mask[i])
                ids_gpu=torch.from_numpy(ids[selected]).to("cuda",non_blocking=True).long()
                select_gpu=torch.from_numpy(selected).to("cuda",non_blocking=True)
                storage[:,ids_gpu]=packed[:,select_gpu]
                if (i+1)%400==0:
                    print(f"RELATIONS_G2 {sid} {i+1}/{len(rows)}",flush=True)
            values=storage.cpu().numpy()
            del storage
            for (seed,g),v in zip(models,values):
                assert np.isfinite(v).all() and np.isin(v[:,:2],[0,1,2]).all()
                path=local/f"{sid}_{seed}_{g}_g2_relations.npz"
                assert not path.exists()
                np.savez(path,orig_idx=np.arange(len(xyz),dtype=np.int32),base=v[:,0].astype(np.uint8),
                         final=v[:,1].astype(np.uint8),stats=v[:,2:],feature_names=np.asarray(DIAGNOSTIC_FIELDS))
                files.append(dict(seed=seed,group=g,scene=sid,path=str(path),sha256=sha(path),points=len(xyz)))
    assert hashes=={k:state_hashes(m) for k,m in models.items()}
    return files,dict(status="PASS",frozen_all_predictions=True,seconds=time.perf_counter()-begin,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,forward_blocks=plan.expected,
        state_hashes=[dict(seed=s,group=g,**h) for (s,g),h in hashes.items()],
        disable_path_exact_probe=True,cuda_graph=use_graph)


def describe(x):
    if not len(x):
        return dict(points=0,mean=None,std=None,q05=None,q50=None,q95=None,total=0.)
    p=np.quantile(x,[.05,.5,.95])
    return dict(points=len(x),mean=float(x.mean(dtype=np.float64)),std=float(x.std(dtype=np.float64)),
                q05=float(p[0]),q50=float(p[1]),q95=float(p[2]),total=float(x.sum(dtype=np.float64)))


def analyze(out,plan,files):
    """读取冻结文件后才用标签分层。关闭残差使用同一次前向的初始头输出。"""
    assert len(files)==18
    truth={sid:plan.labels(sid) for sid in SCENES}
    mask_labels={None:"ALL_VALID",0:"Background",1:"Tower",2:"Line"}
    rows,flip,ablation=[],[],[]
    evaluated={}
    for seed,g in sorted({(x["seed"],x["group"]) for x in files}):
        loaded={}
        cms_final={}
        cms_base={}
        for f in files:
            if (f["seed"],f["group"])!=(seed,g):
                continue
            sid=f["scene"]
            path=Path(f["path"])
            same_hash(path,f["sha256"])
            with np.load(path,allow_pickle=False) as z:
                y=truth[sid]
                assert np.array_equal(z["orig_idx"],np.arange(len(y)))
                assert tuple(z["feature_names"])==DIAGNOSTIC_FIELDS
                x,b,p=z["stats"],z["base"],z["final"]
            cms_base[sid]=confusion(y,b)
            cms_final[sid]=confusion(y,p)
            loaded[sid]=(y,b,p,x)
        evaluated[seed,g]=scores(cms_final)
        for scope,scenes in SCOPES.items():
            cm_a=sum(cms_base[s] for s in scenes)
            cm_b=sum(cms_final[s] for s in scenes)
            if g=="R2":
                ablation.extend([dict(residual=mode,**flat("G2",5,seed,g,scope,cm,"frozen same-forward diagnostics"))
                    for mode,cm in (("off_jointly_trained_base",cm_a),("on",cm_b))])
            for k,label in mask_labels.items():
                chosen={sid:(loaded[sid][0]!=255 if k is None else loaded[sid][0]==k) for sid in scenes}
                count=sum(int(m.sum()) for m in chosen.values())
                for i,name in enumerate(DIAGNOSTIC_FIELDS):
                    z=np.concatenate([loaded[sid][3][chosen[sid],i] for sid in scenes])
                    rows.append(dict(scope=scope,group=g,seed=seed,truth=label,metric=name,**describe(z)))
                corrected=corrupted=stable=0
                for sid,m in chosen.items():
                    y,b,p,_=loaded[sid]
                    c0,c1=b[m]==y[m],p[m]==y[m]
                    corrected+=int((~c0&c1).sum())
                    corrupted+=int((c0&~c1).sum())
                    stable+=int((b[m]==p[m]).sum())
                if k is None:
                    assert corrected-corrupted==np.trace(cm_b)-np.trace(cm_a)
                flip.append(dict(scope=scope,group=g,seed=seed,truth=label,points=count,corrected=corrected,
                   corrupted=corrupted,same=stable,
                   tower_to_background_before=int(cm_a[1,0]) if k in (None,1) else None,
                   tower_to_background_after=int(cm_b[1,0]) if k in (None,1) else None,
                   line_to_tower_before=int(cm_a[2,1]) if k in (None,2) else None,
                   line_to_tower_after=int(cm_b[2,1]) if k in (None,2) else None))
        del loaded
    csv_out(out/"relation_support_statistics.csv",[r for r in rows if "logit" not in r["metric"] and "ratio" not in r["metric"]])
    csv_out(out/"residual_logit_statistics.csv",[r for r in rows if "logit" in r["metric"] or "ratio" in r["metric"]])
    csv_out(out/"corrected_vs_corrupted.csv",flip)
    csv_out(out/"residual_ablation_metrics.csv",ablation)
    return evaluated
