"""统计实际出现的点次、按场景去重的点和五轮累计覆盖。"""
from collections import defaultdict
from itertools import combinations

import numpy as np

from dynamic_sampling import CFG
from sampling import write_csv

CLASSES={"background":0,"tower":1,"line":2,"ignore":255}


def sources(mapping):
    # 旧来源映射为 V5.1 定义，新传播来源来自 TASP-4 冻结配置。
    return dict(tower_seed=2,line_seed=3,tower_expansion=4,tasp_tower=mapping["tower"],tasp_line=mapping["line"])


def counts(labels, provenance, src, suffix):
    return {f"{k}_{suffix}":int((labels==v).sum()) for k,v in CLASSES.items()} | {
        f"{k}_{suffix}":int((provenance==v).sum()) for k,v in src.items()}


def scene_audit(seed,group,sid,plans,data,src):
    labels,prov=(data[k] for k in ("labels","provenance"))
    total={key:int((prov==code).sum()) for key,code in src.items()}
    rows,unique_rows,overlap,block_rows=[],[],[],[]
    cumulative=np.array([],dtype=np.int64)
    uniques=[]
    for e,plan in enumerate(plans,1):
        sampled=plan["orig_idx"]
        assert sampled.shape==(CFG["blocks_per_scene"],4096) and len(plan["center_idx"])==len(sampled)
        assert sampled.min()>=0 and sampled.max()<len(labels)
        assert np.all([len(np.unique(block))==sampled.shape[1] for block in sampled])
        assert (plan["center_idx"]>=0).all() and (plan["center_idx"]<len(labels)).all()
        assert all(center in row for center,row in zip(plan["center_idx"],sampled))
        overall=np.unique(sampled)
        uniques.append(overall)
        cumulative=np.union1d(cumulative,overall)
        y,p=labels[sampled],prov[sampled]
        fg=np.isin(y,[1,2])
        each=fg.sum(1)
        actual=plan["actual_mode"]
        head=dict(seed=seed,group=group,epoch=e,scene=sid)
        rows.append(dict(**head,blocks=len(sampled),point_events=int(sampled.size),unique_points=len(overall),
                         same_epoch_center_repeats=len(sampled)-len(np.unique(plan["center_idx"])),
                         foreground_point_events=int(fg.sum()),empty_candidate_redraws=int(plan["empty_block_retries"].sum()),empty_supervision_blocks=int((y==255).all(1).sum()),
                         **{f"{kind.lower()}_centers":int((actual==kind).sum()) for kind in ("Uniform","Tower","Line","UniformFallback")},
                         **counts(y,p,src,"point_events"),**counts(labels[overall],prov[overall],src,"unique")))
        unique_rows.append(dict(**head,cumulative_unique_points=len(cumulative),**counts(labels[cumulative],prov[cumulative],src,"cumulative_unique"),
                                **{f"{k}_available":total[k] for k in src}))
        for i,idx in enumerate(sampled):
            block_rows.append(dict(**head,block=i,center_orig_idx=int(plan["center_idx"][i]),initial_center_orig_idx=int(plan["initial_center_idx"][i]),empty_block_retries=int(plan["empty_block_retries"][i]),requested_mode=str(plan["requested_mode"][i]),
                                   actual_mode=str(actual[i]),foreground_fraction=float(each[i]/len(idx)),
                                   effective_supervision_fraction=float((y[i]!=255).mean()),**counts(y[i],p[i],src,"point_events")))
    for first,second in combinations(range(len(uniques)),2):
        common=np.intersect1d(uniques[first],uniques[second],assume_unique=True).size
        a,b=len(uniques[first]),len(uniques[second])
        overlap.append(dict(seed=seed,group=group,scene=sid,epoch_a=first+1,epoch_b=second+1,unique_a=a,unique_b=b,
                            intersection=common,union=a+b-common))
    return rows,unique_rows,overlap,block_rows


def sum_scenes(rows,keys):
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys,key),scope="ALL_TRAIN",**{name:sum(r[name] for r in items)
                  for name in items[0] if name not in (*keys,"scene")}) for key,items in grouped.items()]


def write_audit(out,statistics,coverage,overlap,blocks,orders):
    total=sum_scenes(statistics,("seed","group","epoch"))
    for row in statistics+total:
        row["foreground_fraction"]=row["foreground_point_events"]/row["point_events"]
        assert row["empty_supervision_blocks"]==0,row
    for row in total:
        assert (row["blocks"],row["point_events"])==(252,1032192)
        assert sum(row[f"{name}_centers"] for name in ("uniform","tower","line","uniformfallback"))==252
    covered=sum_scenes(coverage,("seed","group","epoch"))
    for row in coverage+covered:
        for key in ("tasp_tower","tasp_line"):
            total_key=row[f"{key}_available"]
            row[f"{key}_coverage"]=row[f"{key}_cumulative_unique"]/total_key if total_key else None
    overlap_all=sum_scenes(overlap,("seed","group","epoch_a","epoch_b"))
    for row in overlap+overlap_all:
        row["jaccard"]=row["intersection"]/row["union"]
        row["fraction_of_a"]=row["intersection"]/row["unique_a"]
        row["fraction_of_b"]=row["intersection"]/row["unique_b"]
    block_index={(r["seed"],r["group"],r["epoch"],r["scene"],r["block"]):r for r in blocks}
    tail=[]
    for seed,by_epoch in orders.items():
        for group in ("S0","S1","S2"):
            for epoch,sequence in enumerate(by_epoch,1):
                for i,(sid,block) in enumerate(sequence,1):
                    r=block_index[seed,group,epoch,sid,block]
                    r["training_position"]=i
                tail.extend(block_index[seed,group,epoch,sid,block] for sid,block in sequence[-CFG["last_blocks"]:])
    write_csv(out/"sampling_exposure_by_epoch.csv",total)
    write_csv(out/"per_scene_sampling_statistics.csv",statistics)
    write_csv(out/"cumulative_unique_coverage.csv",covered+[{**{k:v for k,v in r.items() if k!="scene"},"scope":r["scene"]} for r in coverage])
    write_csv(out/"sampling_overlap_statistics.csv",overlap_all+[{**{k:v for k,v in r.items() if k!="scene"},"scope":r["scene"]} for r in overlap])
    write_csv(out/"sampling_per_block.csv",blocks)
    write_csv(out/"planned_last_blocks.csv",tail)
    return total,covered
