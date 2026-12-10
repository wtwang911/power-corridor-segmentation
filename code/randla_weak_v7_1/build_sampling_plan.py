"""训练前冻结动态索引并完成暴露量、覆盖率和重叠审计。"""
from datetime import datetime
import resource
import sys
import time
import traceback

import numpy as np
import scipy

from dynamic_sampling import (CFG,DATA,GROUPS,HERE,OUTPUT,PROJECT,SEEDS,check_fixed_baseline,cKDTree,
                              dynamic_scene,fixed_scene,original,plan_path,read_json,scene_inputs,schedule,sha)
from audit_sampling_exposure import scene_audit,sources,write_audit
from sampling import epoch_orders

PLANNING_CODE=("dynamic_sampling.py","build_sampling_plan.py","audit_sampling_exposure.py")


def write_plan(path,arrays,data,hashes):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**arrays)
    hashes[str(path.relative_to(data))]=sha(path)


def build(out,data):
    start=time.perf_counter()
    ctx=check_fixed_baseline()
    base=ctx["baseline"]
    assessment=read_json(base/"initial_state_audit.json")
    orders,order_ref={},{}
    canonical=[(sid,block) for sid in ctx["scenes"] for block in range(CFG["blocks_per_scene"])]
    for seed in SEEDS:
        permutation=epoch_orders(len(canonical),CFG["epochs"],seed)
        orders[seed]=[[canonical[i] for i in order] for order in permutation]
        path=ctx["source42"]/"sampling_order.json" if seed==42 else base/f"seed_{seed}"/"sampling_order.json"
        historical=read_json(path)
        assert historical["shuffled_block_ids"]==[[list(pair) for pair in epoch] for epoch in orders[seed]]
        assert sha(path)==assessment["seeds"][str(seed)]["sampling_order_sha256"]
        order_ref[seed]=dict(source=str(path),sha256=sha(path),shuffled_order_sha256=historical["shuffled_order_sha256"])
    original.write_json(out/"sampling_order.json",dict(orders=orders,historical=order_ref))
    manifest_hashes={}; file_hashes={}
    source_codes=sources(ctx["sources"])
    statistics=[]; coverage=[]; overlap=[]; blocks=[]
    for sid in ctx["scenes"]:
        xyz,by_version,digests=scene_inputs(ctx,sid)
        fixed=fixed_scene(ctx,sid)
        plan=plan_path(data,42,"S0",sid)
        write_plan(plan,fixed,data,file_hashes)
        manifest_hashes[sid]={**digests,"fixed_npz_sha256":ctx["fixed_hashes"][sid]}
        supervision=by_version[CFG["supervision"]]
        # 同一场景的所有种子、两组和四个动态轮次共用完整场景 KDTree。
        tree=cKDTree(xyz)
        pools={v:{name:np.flatnonzero(by_version[v]["labels"]==i) for name,i in (("Tower",1),("Line",2))}
               for v in ("V7-A","V7-B")}
        for seed in SEEDS:
            for group in GROUPS:
                if group=="S0":
                    plans=[fixed]*CFG["epochs"]
                else:
                    candidates=[schedule(pools[CFG["center_pool"][group]],len(xyz),seed,e,sid)
                                for e in range(2,CFG["epochs"]+1)]
                    if group=="S2":
                        reference=[schedule(pools[CFG["center_pool"]["S1"]],len(xyz),seed,e,sid)
                                   for e in range(2,CFG["epochs"]+1)]
                        for a,b in zip(reference,candidates):
                            assert [r[:2] for r in a]==[r[:2] for r in b]
                            for old,new in zip(a,b):
                                if old[2]==new[2] and old[2] in ("Uniform","UniformFallback"):
                                    assert old[3]==new[3]
                    generated=[dynamic_scene(xyz,supervision,tree,allocation,seed,e,sid) for e,allocation in enumerate(candidates,2)]
                    write_plan(plan_path(data,seed,group,sid),{key:np.stack([item[key] for item in generated]) for key in fixed},
                               data,file_hashes)
                    plans=[fixed,*generated]
                s,c,o,b=scene_audit(seed,group,sid,plans,supervision,source_codes)
                statistics.extend(s)
                coverage.extend(c)
                overlap.extend(o)
                blocks.extend(b)
        print(f"冻结场景 {sid} 的索引与审计",flush=True)
        del tree,xyz
    totals,covered=write_audit(out,statistics,coverage,overlap,blocks,orders)
    # 复核三种协议首轮类别分布及后续仍为 252 块。
    first=[r for r in totals if r["epoch"]==1]
    fields=("background_point_events","tower_point_events","line_point_events","ignore_point_events")
    assert {tuple(r[k] for k in fields) for r in first}=={(925670,46903,26267,33352)}
    assert len(file_hashes)==21*(1+3*2)
    original.write_json(data/"plan_hashes.json",dict(files=file_hashes, point_order="raw orig_idx stored per scene/block; fixed epoch stored once"))
    original.write_json(out/"input_hashes.json",manifest_hashes)
    original.write_json(out/"config.json",dict(
        experiment=CFG,fixed_protocol=ctx["protocol"],baseline_path=str(base),baseline_archive_commit=ctx["baseline_commit"],
        sampling_data=str(data),command=[sys.executable,"-B",*sys.argv],
        plan_hashes_sha256=sha(data/"plan_hashes.json"),input_hashes_sha256=sha(out/"input_hashes.json"),
        order_sha256=sha(out/"sampling_order.json"),planning_code_sha256={name:sha(HERE/name) for name in PLANNING_CODE},
        config_source_sha256=sha(HERE/"config.json"),numpy=np.__version__,scipy=scipy.__version__,
        outcome_independent_planning=True, test_data_used=False))
    original.write_json(out/"sampling_plan_result.json",dict(status="PASS",plan_files=len(file_hashes),audited_epochs=len(totals),
                          blocks_audited=len(blocks),elapsed_seconds=time.perf_counter()-start,
                          process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
    for row in covered:
        if row["epoch"]==5:
            print(f'{row["seed"]}/{row["group"]} 累计唯一点 {row["cumulative_unique_points"]:,}  TASP Tower {row["tasp_tower_coverage"]:.2%}  Line {row["tasp_line_coverage"]:.2%}',flush=True)


def main():
    run=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out,data=OUTPUT/run,DATA/run
    out.mkdir(parents=True,exist_ok=False)
    data.mkdir(parents=True,exist_ok=False)
    print("RUN_DIR:",out,flush=True)
    try:
        build(out,data)
    except BaseException as error:
        original.write_json(out/"sampling_plan_result.json",dict(status="FAIL",error=str(error),traceback=traceback.format_exc()))
        raise
    print("PLAN_PASS RUN_DIR:",out,flush=True)


if __name__=="__main__":
    main()
