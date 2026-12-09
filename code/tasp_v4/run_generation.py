"""先复现冻结验证工作点，再生成并逐景回读两个训练版本。"""
import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np

HERE=Path(__file__).resolve().parent
for name in ("tasp_v0","tasp_v1","tasp_v2a","tasp_v2c","tasp_v3a"):
    sys.path.insert(0,str(HERE.parent/name))
from inspect_data import ROOT, SOURCE, read_json, sha, v5,write_csv,write_json
from run_diagnosis import read_npz,save_npz
from evaluate_propagation import memory_mib

from load_frozen_rules import cache,load,raw_scene
from joint_label_generation import proposals,training_update
from audit_training_labels import LABELS,SOURCES,distribution,foreground_share,read_arrays,readback,shares,totals,validate
from validate_reproduction import reproduce,v5_replay
from quality_review import review,plots

EXP=ROOT/"experiments/tasp_v4/label_generation"
AUDIT=ROOT/"data/processed/tasp_v4_audit"
VERSIONS={"TASP-4A":"v4a","TASP-4B":"v4b"}


def source_hashes():
    return {f.name:sha(f) for f in sorted(HERE.glob("*.py"))}


def preflight(cfg,frozen,out):
    ids=frozen["split"]["splits"]["train"]
    base=ROOT/cfg["v5_1_root"]
    assert {p.stem.split("_")[0] for p in base.glob("*_pseudo.npz")}==set(ids)
    ranked={}
    pooled={key:0 for key in LABELS.values()}
    invalid=0
    for sid in ids:
        raw=v5.RAW/f"{sid}.h5"
        geom=v5.FEATURE_DIR/f"{sid}_features.npz"
        preserved=base/f"{sid}_pseudo.npz"
        hashes={str(p.relative_to(ROOT)):sha(p) for p in (raw,geom,preserved)}
        key=str(raw.relative_to(ROOT))
        assert hashes[key]==frozen["raw_expected"][key]
        _,sem=raw_scene(sid,ids,False)
        idx,g=cache(sid,sem)
        prior=read_arrays(preserved)
        bad=validate(prior,sem,False)
        assert bad==(69581 if sid=="2408" else 0)
        replay=v5_replay(sem,idx,g)
        unlabelled=sem<0
        for k,val in (("pseudo_labels",255),("confidence",0.),("provenance",255)):
            replay[k][unlabelled]=val
            assert np.array_equal(prior[k],replay[k]),(sid,k,"V5.1 repair differs")
        amounts=totals(prior["pseudo_labels"])
        agree=frozen["table"][sid]
        assert len(sem)==int(agree["total"]) and all(n==int(agree[k]) for k,n in amounts.items())
        assert bad==int(agree["repaired"])
        for k,n in amounts.items():
            pooled[k]+=n
        invalid+=bad
        ranked[sid]=dict(input_sha256=hashes,base_counts=amounts,points=len(sem),invalid_raw_points=bad)
    assert pooled=={k:frozen["base_statistics"][k] for k in pooled}
    assert sum(pooled.values())==47908813 and invalid==69581
    write_json(out/"training_input_manifest.json",dict(status="PASS",split="train",scenes=ranked,
               total=sum(pooled.values()),original_v5_1_counts=pooled,invalid_raw_points=invalid,
               original_v5_1_replayed_exact=True,train_fine_labels_read=False))
    print("V5.1 预检通过：21 场景逐点复现，47,908,813 点，2408 无效点 69,581",flush=True)
    return ranked,pooled


def train(cfg,frozen,out,data,rid):
    pre,expected=preflight(cfg,frozen,out)
    folders={k:ROOT/v["output"]/rid for k,v in cfg["versions"].items()}
    assert not any(f.exists() for f in folders.values())
    for path in folders.values():
        path.mkdir(parents=True,exist_ok=False)
    (data/"decisions").mkdir(exist_ok=False)
    scenes=frozen["split"]["splits"]["train"]
    rows,pr,conflicts,audit,compare=[],[],[],[],[]
    score_store={(k,s):[] for k in VERSIONS for s in (5,6)}
    for sid in scenes:
        assert all(sha(ROOT/k)==h for k,h in pre[sid]["input_sha256"].items())
        xyz,sem=raw_scene(sid,scenes)
        idx,g=cache(sid,sem)
        priorfile=ROOT/cfg["v5_1_root"]/f"{sid}_pseudo.npz"
        origin=read_arrays(priorfile)
        q,t,ls,raw_scores,meta=proposals(sid,xyz,sem,origin["pseudo_labels"],origin["provenance"],idx,g,frozen)
        assert len(origin["pseudo_labels"])<np.iinfo(np.uint32).max
        oldcounts=pre[sid]["base_counts"]
        diag=dict(orig_idx=q,tower_proposal=t,**raw_scores,
                  tower_radius_m=np.array(meta["tower_radius_m"] if meta["tower_radius_m"] is not None else np.nan),
                  tower_multiplier=np.array(frozen["rules"]["tower_multiplier"]))
        ta={}
        la={}
        for name,short in VERSIONS.items():
            l=ls[name]
            after,changed=training_update(q,t,l,origin,cfg["new_confidence"])
            fn=folders[name]/f"{sid}_pseudo.npz"
            save_npz(fn,after)
            checked,invalid=readback(fn,origin,sem,after,changed,cfg["new_confidence"])
            assert invalid==pre[sid]["invalid_raw_points"]
            current=totals(checked["pseudo_labels"])
            tq,lq=checked["provenance"][q]==5,checked["provenance"][q]==6
            assert np.array_equal(tq,t) and np.array_equal(lq,l&~t)
            ta[name],la[name]=q[tq],q[lq]
            tower_num,line_num=int(tq.sum()),int(lq.sum())
            assert current["background"]==oldcounts["background"] and current["ignore"]+len(changed)==oldcounts["ignore"]
            assert current["tower"]==oldcounts["tower"]+tower_num and current["line"]==oldcounts["line"]+line_num
            assert sum(current.values())==sum(oldcounts.values())
            n=len(sem)
            key=dict(scene=sid,version=name)
            rows.append(dict(**key,total=n,eligible=len(q),**{f"old_{k}":v for k,v in oldcounts.items()},
                             **{f"updated_{k}":v for k,v in current.items()},new_tower=tower_num,new_line=line_num,
                             new_total=len(changed),conflicts=int((t&l).sum()),ignore_reduction=oldcounts["ignore"]-current["ignore"],
                             old_foreground_share=foreground_share(oldcounts),updated_foreground_share=foreground_share(current),
                             new_foreground_share=len(changed)/n,supervision_coverage=(n-current["ignore"])/n,
                             old_line_seed_points=oldcounts["line"],line_threshold=frozen["rules"]["gates"][name]["minimum_score"],**meta))
            diag.update({f"line_proposal_{short}":l,f"conflict_{short}":t&l,f"applied_{short}":checked["pseudo_labels"][q]})
            for k,source_name in SOURCES.items():
                value=raw_scores["tower_relative_distance"][tq] if k==5 else raw_scores["line_score"][lq] if k==6 else np.empty(0)
                if k in (5,6):
                    score_store[name,k].append(value)
                pr.append(dict(**key,provenance=k,source=source_name,points=int((checked["provenance"]==k).sum()),
                               score_kind="normalized_tower_distance" if k==5 else "L0_rank_score" if k==6 else "",**distribution(value)))
            conflicts.append(dict(**key,tower_only=int((t&~l).sum()),line_only=int((l&~t).sum()),both=int((t&l).sum()),
                                  conflict_assigned_tower=int((t&l).sum()),conflict_assigned_line=0,
                                  neither=int((~(t|l)).sum())))
            audit.append(dict(**key,status="PASS",label_length=n,original_index_length=len(checked["orig_idx"]),
                              all_rows_in_raw_index_order=True,unchanged_rows_identical=True,new_only_valid_electric_ignore=True,
                              original_invalid_points_preserved=invalid,
                              npz=str(fn),sha256=sha(fn)))
        assert np.array_equal(ta["TASP-4A"],ta["TASP-4B"])
        assert np.isin(la["TASP-4A"],la["TASP-4B"],assume_unique=True).all()
        extra=len(la["TASP-4B"])-len(la["TASP-4A"])
        compare.append(dict(scene=sid,tower_masks_equal=True,v4a_line_subset_of_v4b=True,equal_tower_count=len(ta["TASP-4A"]),
                            v4a_new_line=len(la["TASP-4A"]),v4b_new_line=len(la["TASP-4B"]),v4b_extra_line=extra))
        save_npz(data/"decisions"/f"{sid}_decisions.npz",diag)
        print(f"{sid} 两版回读通过 | Tower +{len(ta['TASP-4A']):,} | "
              f"Line +{len(la['TASP-4A']):,} / +{len(la['TASP-4B']):,}",flush=True)
    assert all(sha(ROOT/k)==h for r in pre.values() for k,h in r["input_sha256"].items())
    for folder in folders.values():
        assert {p.stem.split("_")[0] for p in folder.glob("*.npz")}==set(scenes)
    global_rows=[]
    for v in VERSIONS:
        ss=[r for r in rows if r["version"]==v]
        n=sum(r["total"] for r in ss)
        cat={k:sum(r["updated_"+k] for r in ss) for k in LABELS.values()}
        assert n==47908813 and sum(cat.values())==n
        global_rows.append(dict(version=v,scenes=len(ss),total=n,
                           **{f"original_{k}":v for k,v in expected.items()},
                           **{f"updated_{k}":v for k,v in cat.items()},
                           **{k:sum(r[k] for r in ss) for k in ("new_tower","new_line","new_total","conflicts","ignore_reduction")},
                           old_foreground_share=foreground_share(expected),updated_foreground_share=foreground_share(cat),
                           supervision_coverage=(n-cat["ignore"])/n,zero_new_tower_scenes=sum(r["new_tower"]==0 for r in ss),
                           zero_new_line_scenes=sum(r["new_line"]==0 for r in ss),
                           scenes_without_tower_seeds=sum(r["tower_seed_points"]==0 for r in ss),
                           scenes_using_historical_fallback=sum(r["tower_scale_status"].startswith("historical") for r in ss)))
        for k,source_name in SOURCES.items():
            val=np.concatenate(score_store[v,k]) if k in (5,6) else np.empty(0)
            pr.append(dict(scene="ALL_TRAIN",version=v,provenance=k,source=source_name,points=sum(
                r["points"] for r in pr if r["version"]==v and r["provenance"]==k and r["scene"]!="ALL_TRAIN"),
                score_kind="normalized_tower_distance" if k==5 else "L0_rank_score" if k==6 else "",**distribution(val)))
    compare.append(dict(scene="ALL_TRAIN",tower_masks_equal=True,v4a_line_subset_of_v4b=True,
                         **{k:sum(r[k] for r in compare) for k in ("equal_tower_count","v4a_new_line","v4b_new_line","v4b_extra_line")}))
    concentration=shares(rows,cfg["concentration_flag_share"])
    sampled=review(rows,cfg,folders,data,scenes)
    for name,values in (("scene_label_statistics",rows),("global_label_statistics",global_rows),
                        ("provenance_statistics",pr),("conflict_statistics",conflicts),("label_integrity_audit",audit),
                        ("class_concentration",concentration),("version_comparison",compare),("quality_review_manifest",sampled)):
        write_csv(out/f"{name}.csv",values)
    plots(out/"figures",rows)
    return folders,global_rows,concentration,sampled


def check(cfg):
    assert cfg["new_confidence"]==.5
    q=np.array([1,2,3,4])
    old=dict(pseudo_labels=np.array([0,255,255,255,255],np.uint8),
             confidence=np.array([1,0,0,0,0],np.float32),provenance=np.array([0,255,255,255,255],np.uint8))
    t=np.array([1,1,0,0],bool)
    line=np.array([1,0,1,0],bool)
    y,rows=training_update(q,t,line,old,.5)
    assert rows.tolist()==[1,2,3] and y["pseudo_labels"].tolist()==[0,1,1,2,255]
    assert y["provenance"].tolist()==[0,5,5,6,255]
    validate(y,np.full(5,200700),True)


def adapter_smoke(folders):
    from training_adapter import load_train_scene,make_supervision
    rows=[]
    for v,path in folders.items():
        for file in sorted(path.glob("*_pseudo.npz")):
            y=read_arrays(file,True)
            idx=np.flatnonzero(np.isin(y["provenance"],[5,6]))[:16]
            if not len(idx):
                continue
            sid=file.stem.split("_")[0]
            data=load_train_scene(sid,path)
            block={k:data[k][idx] for k in ("labels","confidence")}
            _,e2=make_supervision(block,"E2","cpu")
            _,e3=make_supervision(block,"E3","cpu")
            assert (e2.numpy()==1).all() and (e3.numpy()==.5).all()
            rows.append(dict(version=v,scene=sid,selected_added_points=len(idx),E2_new_weight=1.,E3_new_weight=.5,
                             optimizer_steps=0,status="PASS"))
            break
    assert len(rows)==len(folders)
    return rows


def report(out,folders,data,g,c,reviewed):
    txt=["# TASP-4 · 正式训练伪标签生成","",
         "先逐点复现 J3-50 与 J3-75。两者在三个验证场景和五个范围的完整混淆矩阵一致。"
         "按原冻结划分对 21 个训练景运行一次 Tower 优先传播。使用 V5.1、原始 Tower seed 与历史 L0 分数，"
         "3B 双向关联及人工核查未进入生成。","",
         "| 版本 | 原始点 | Background | Tower | Line | Ignore | 新增 Tower | 新增 Line | 冲突 Tower 优先 | 前景监督占比 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in g:
        txt.append(f"| {r['version']} | {r['total']:,} | {r['updated_background']:,} | {r['updated_tower']:,} | "
                   f"{r['updated_line']:,} | {r['updated_ignore']:,} | {r['new_tower']:,} | {r['new_line']:,} | "
                   f"{r['conflicts']:,} | {r['updated_foreground_share']:.4%} |")
    txt+=["","## 训练景集中度","",
          "| 版本 | 类别 | 最大贡献景 | Top1 | Top3 | 零新增场景 |","|---|---|---|---:|---:|---:|"]
    for r in c:
        if r["rank"]==1 and r["quantity"] in ("new_tower","new_line"):
            txt.append(f"| {r['version']} | {r['quantity']} | {r['scene']} | {r['top1_share']:.2%} | "
                       f"{r['top3_share']:.2%} | {r['zero_scene_count']} |")
    txt+=["","42 个训练输出均逐点回读。Tower 新增索引完全一致，A 新增 Line 是 B 的子集。"
          "2408 的 69,581 个无效点在两版均为 Ignore、来源 255、权重 0；未变更的旧标签、权重及来源逐点一致。"
          "训练景统计的是标签分布和监督覆盖，训练数据没有精细真值。",
          "新增监督权重为 0.5，独立加载器已在 CPU 验证 E2 中有效标签权重为 1。"
          "后续可先用 E2 比较数据版本，再在 E3 检验监督权重。","",
          f"训练抽样导出 {len(reviewed)} 个 PLY。位置与颜色见抽检清单，结果均待人工抽查。","",
          f"- TASP-4A 正式训练标签 `{folders['TASP-4A']}`",
          f"- TASP-4B 正式训练标签 `{folders['TASP-4B']}`",
          f"- 裁决与原分数、验证掩码摘要及训练抽检 `{data}`","",
          "[验证门](baseline_reproduction.json) · [冻结规则](frozen_rules.json) · [逐景](scene_label_statistics.csv) · "
          "[完整性](label_integrity_audit.csv) · [集中度](class_concentration.csv) · [输出摘要](output_hashes.json)"]
    (out/"summary.md").write_text("\n".join(txt)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=("validate","train"),required=True)
    p.add_argument("--run-id")
    args=p.parse_args()
    cfg=read_json(HERE/"config.json")
    check(cfg)
    frozen=load(cfg)
    clock=perf_counter()
    common=dict(**cfg,script_sha256=source_hashes(),preset_sha256=sha(HERE/"config.json"),
                git_base=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                python=sys.executable,python_version=platform.python_version(),numpy_version=np.__version__)
    if args.stage=="validate":
        assert args.run_id is None
        rid=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        out,data=EXP/rid,AUDIT/rid
        out.mkdir(parents=True,exist_ok=False)
        data.mkdir(parents=True,exist_ok=False)
        print(f"TASP-4 运行编号 {rid}",flush=True)
        try:
            write_json(out/"config.json",dict(**common,run_id=rid,local_audit=str(data)))
            write_json(out/"frozen_rules.json",frozen["rules"])
            reproduce(frozen,out,data)
        except Exception as e:
            write_json(out/"result.json",dict(status="FAIL",stage="validate",error=repr(e)))
            raise
        return
    assert args.run_id and args.run_id==Path(args.run_id).name
    rid=args.run_id
    out,data=EXP/rid,AUDIT/rid
    assert not (out/"result.json").exists()
    saved=read_json(out/"config.json")
    assert all(saved[k]==v for k,v in common.items())
    assert frozen["rules"]==read_json(out/"frozen_rules.json")
    reproduced=read_json(out/"baseline_reproduction.json")
    assert reproduced["status"]=="PASS" and reproduced["all_validation_prediction_masks_exact"] and reproduced["all_confusion_matrices_exact"]
    for r in read_json(out/"validation_prediction_freeze.json")["scenes"]:
        assert sha(Path(r["file"]))==r["sha256"]
    try:
        folders,g,c,reviewed=train(cfg,frozen,out,data,rid)
        smoke=adapter_smoke(folders)
        write_json(out/"training_adapter_check.json",dict(status="PASS",tests=smoke))
        report(out,folders,data,g,c,reviewed)
        records={str(p.relative_to(ROOT)):sha(p) for folder in [out,data,*folders.values()]
                 for p in sorted(folder.rglob("*")) if p.is_file()}
        write_json(out/"output_hashes.json",dict(algorithm="SHA256",control_files_excluded=["result.json","output_hashes.json"],
                                              files=records))
        write_json(out/"result.json",dict(status="PASS",run_id=rid,
                   output_dirs={k:str(v) for k,v in folders.items()},local_audit=str(data),
                   validation_masks_and_confusion_exact=True,training_scene_count=21,training_output_files=42,
                   outputs_readback=True,tower_masks_equal=True,v4a_line_subset_of_v4b=True,
                   protected_invalid_2408=69581,test_data_used=False,training_fine_labels_read=False,
                   network_training_performed=False,validation_training_files_generated=False,
                   output_hashes_sha256=sha(out/"output_hashes.json"),elapsed_seconds=perf_counter()-clock,peak_rss_mib=memory_mib()))
        print(f"TASP-4 两版验收完成 {out}",flush=True)
    except Exception as e:
        if not (out/"result.json").exists():
            write_json(out/"result.json",dict(status="FAIL",stage="train",error=repr(e)))
        raise


if __name__=="__main__":
    main()
