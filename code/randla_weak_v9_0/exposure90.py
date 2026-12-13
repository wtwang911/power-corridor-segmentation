"""复用 V7.1 逐场景稽核，在原始场景和点索引上联合去重。"""
import numpy as np
from runtime90 import E, GROUPS, CFG, SEEDS, csv_out
from audit_sampling_exposure import scene_audit, sum_scenes, sources


def aggregate(out, rows, unique, overlaps):
    keys=("seed","group","epoch")
    total=sum_scenes(rows,keys)
    cum=sum_scenes(unique,keys)
    both=sum_scenes(overlaps,("seed","group","epoch_a","epoch_b"))
    for x in both:
        x["jaccard"]=x["intersection"]/x["union"]
        x["fraction_of_b"]=x["intersection"]/x["unique_b"]
    for seed in SEEDS:
        for group in GROUPS:
            targets=np.zeros((3,21),dtype=np.int64)
            for e in range(1,E+1):
                # 分别保留点次与累计唯一点；集中度按真实训练暴露点次度量。
                same=lambda r:(r["seed"],r["group"],r["epoch"])==(seed,group,e)
                t,=filter(same,total)
                u,=filter(same,cum)
                scenes=sorted(filter(same,rows),key=lambda r:r["scene"])
                assert len(scenes)==21 and t["blocks"]==252 and t["point_events"]==1032192
                assert not t["empty_supervision_blocks"]
                if e==1:
                    assert [t[c+"_point_events"] for c in ("background","tower","line","ignore")]==[925670,46903,26267,33352]
                t["foreground_fraction"]=t["foreground_point_events"]/t["point_events"]
                u["raw_coverage"]=u["cumulative_unique_points"]/CFG["raw_training_points"]
                for c in ("tasp_tower","tasp_line"):
                    u[c+"_coverage"]=u[c+"_cumulative_unique"]/u[c+"_available"]
                for name in ("point_events","background_point_events","tower_point_events","line_point_events",
                             "ignore_point_events","uniformfallback_centers","empty_supervision_blocks"):
                    u["cumulative_"+name]=t[name]+(prev["cumulative_"+name] if e>1 else 0)
                for idx,c in enumerate(("foreground","tower","line")):
                    targets[idx]+=[r[c+"_point_events"] for r in scenes]
                    shares=targets[idx]/targets[idx].sum()
                    u[c+"_top3_share"]=float(np.sort(shares)[-3:].sum())
                    u[c+"_hhi"]=float(shares@shares)
                prev=u
    assert len(total)==len(cum)==120
    csv_out(out/"sampling_exposure_by_epoch.csv",total)
    csv_out(out/"cumulative_unique_coverage.csv",cum)
    csv_out(out/"sampling_overlap_statistics.csv",both)
    csv_out(out/"per_scene_sampling_statistics.csv",rows)
    csv_out(out/"per_scene_unique.csv",unique)

