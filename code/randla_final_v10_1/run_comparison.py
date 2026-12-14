"""独立 V10.1 辅助审计，不调整 V10.0 工作点、模型或验证方案。"""
from datetime import datetime
from pathlib import Path
import sys
import json
import numpy as np
from network_predictions import (HERE, ROOT, PROJECT, CFG, GROUPS, SEEDS, run_dir, read_json, read_csv,
                                 write_json, csv_out, chosen, freeze_networks, sha, same_hash)
from geometry_replay import replay, MASKS, METHODS
from fair_metrics import (SCOPES, CLASSES, combined, count_masks, background, metrics, transitions, recovery,
                          mean_rows, self_check)

FIELDS = ("foreground_miou","miou","oa","coverage","covered_accuracy","background_errors","tower_to_background",
          "tower_to_line","line_to_tower","line_to_background",*[c+"_"+m for c in CLASSES
          for m in ("tp","precision","recall","f1","iou")])


def source_info():
    rows = []
    for key in (*METHODS,*GROUPS):
        geo = key in METHODS
        f2 = key in ("A3","A4")
        for variant in (("reject","force_background") if geo else ("raw","prior_all_candidates","prior_electric_only")):
            rows.append(dict(method=key,variant=variant,requires_coarse=geo or variant!="raw",uses_xyz=True,
                xyz_only_inference=not geo and variant=="raw",can_reject=variant=="reject",uses_fine_for_inference=False,
                geometry="K64 + frozen propagation" if key=="TASP-4A" else "K64" if geo else
                         "full scene XYZ K16/32/64" if f2 else "XYZ only",
                training_supervision="none" if geo else CFG["groups"][key][0],
                notes="200700 only for foreground" if geo else "G2 global; apply masks after inference only"))
    return rows


def protocol(out,dest):
    assert self_check()
    assert read_json(out/"result.json")["status"]=="PASS"
    selection = chosen(out)
    c = dict(run_id=dest.name,V10_0=str(out),method="frozen G2",primary="epoch20",
             auxiliary="scheduled_best per group and seed by G2 ALL_VAL; same checkpoint for all scenes",
             selections=selection,coarse_masks=MASKS,candidate_origin="raw H5 semantics, not derived from XYZ",
             auxiliary_prior="keep model classification inside mask and set every other prediction to Background",
             ignore="exclude human 255; count predicted 255 as rejection and FN; also force Background separately",
             counts="true rows 0/1/2 and prediction columns 0/1/2/255; null for undefined ratios",
             coverage="assigned / all human-valid; covered_accuracy=correct / assigned; OA=correct / human-valid",
             information="geometry needs coarse codes; raw networks use XYZ or XYZ-derived features at inference",
             model_selection="development validation only; not an independent test",test_used=False,training=False,
             source_sha256={p.name:sha(p) for p in HERE.glob("*.py")},
             v10_0_sha256={n:sha(out/n) for n in ("result.json","checkpoint_manifest.csv","epoch_metrics_g2.csv",
                                                  "g2_point_manifest.csv","baseline_run_reference.json")})
    write_json(dest/"comparison_protocol.json",c)
    csv_out(dest/"input_information_audit.csv",source_info())
    return selection


def compare(out,dest):
    protocol_info = read_json(dest/"comparison_protocol.json")
    for name,h in protocol_info["v10_0_sha256"].items():
        same_hash(out/name,h)
    assert protocol_info["selections"]==chosen(out)
    ref = read_json(out/"baseline_run_reference.json")["reference"]
    items,report = replay(ref)
    write_json(dest/"geometry_reproduction.json",report)
    snapshots = {(r["group"],int(r["seed"]),int(r["epoch"]),r["scene"]):r for r in read_csv(dest/"point_manifest.csv")}
    archived = {(r["group"],int(r["seed"]),int(r["epoch"]),r["scope"]):r for r in read_csv(out/"epoch_metrics_g2.csv")}
    geos = {k:combined({sid:count_masks(x["truth"],x[k],x["masks"]) for sid,x in items.items()}) for k in METHODS}
    full,subset,reject,priors,restored,distribution,check = [],[],[],[],[],[],[]
    for method,counts in geos.items():
        for scope,matrices in counts.items():
            info = dict(method=method,selection="fixed",seed="",epoch="",scope=scope)
            for mask,cm in matrices.items():
                primary = dict(**info,mask=mask,policy="reject",**metrics(cm))
                forced = dict(**info,mask=mask,policy="force_background",**metrics(background(cm)))
                # 强制归入背景不会改变前景的 TP、FP、FN。
                for k in ("tower_iou","line_iou","foreground_miou"):
                    assert primary[k]==forced[k]
                reject.extend([primary,forced])
                (full if mask=="full" else subset).append(primary)
                if method=="V5" and mask!="full":
                    a,b = cm.sum(1),matrices["full"].sum(1)-cm.sum(1)
                    distribution.append(dict(scope=scope,mask=mask,codes=str(MASKS[mask]),points=int(a.sum()),
                        outside_points=int(b.sum()),**{f"inside_{c}":int(a[i]) for i,c in enumerate(CLASSES)},
                        **{f"outside_{c}":int(b[i]) for i,c in enumerate(CLASSES)}))
    for sel in protocol_info["selections"]:
        g,s,e = sel["group"],sel["seed"],sel["epoch"]
        preds,links = {},{}
        for sid,item in items.items():
            r = snapshots[g,s,e,sid]
            path = Path(r["path"])
            same_hash(path,r["sha256"])
            pred = np.load(path,allow_pickle=False)
            y = item["truth"]
            assert pred.shape==y.shape and pred.dtype==np.uint8 and pred.max()<3
            preds[sid] = count_masks(y,pred,item["masks"])
            links[sid] = {k:transitions(y,item[k],pred) for k in METHODS}
        transitions_scoped = combined(links)
        for scope,matrices in combined(preds).items():
            info = dict(method=g,selection=sel["selection"],seed=s,epoch=e,scope=scope)
            source = archived[g,s,e,scope]
            cm = matrices["full"]
            assert not cm[:,3].any() and cm[:,:3].tolist()==json.loads(source["confusion_matrix"])
            check.append(dict(**info,exact=True))
            direct = metrics(cm)
            assert direct["points"]==int(source["valid_points"])
            assert direct["foreground_miou"]==float(source["foreground_miou"])
            full.append(dict(**info,mask="full",policy="raw",**direct))
            for mask,codes in MASKS.items():
                sub = matrices[mask]
                outside = cm-sub
                assert (outside>=0).all()
                assert np.array_equal(sub.sum(1),geos["V5"][scope][mask].sum(1))
                subset.append(dict(**info,mask=mask,policy="raw",**metrics(sub)))
                # 候选掩膜只在网络前向完成之后使用。子集外全部置背景，保留全景分母。
                adjusted = sub.copy()
                adjusted[:,0] += outside.sum(1)
                prior = metrics(adjusted)
                assert prior["points"]==direct["points"]
                priors.append(dict(**info,mask=mask,policy="outside_to_background",**prior,
                     raw_foreground_miou=direct["foreground_miou"],raw_background_errors=direct["background_errors"],
                     delta_foreground_miou=prior["foreground_miou"]-direct["foreground_miou"],
                     delta_background_errors=prior["background_errors"]-direct["background_errors"],
                     outside_tower_tp=int(outside[1,1]),outside_line_tp=int(outside[2,2]),
                     outside_true_targets=int(outside[1:].sum())))
            for method,t in transitions_scoped[scope].items():
                assert np.array_equal(t.sum(2),geos[method][scope]["full"])
                assert np.array_equal(t.sum(1),cm[:,:3])
                restored.append(dict(**info,reference=method,**recovery(t)))
    assert len(check)==150
    assert all(x["points"]==6511006 for x in full if x["scope"]=="ALL_VAL")
    tables = dict(full_scene_comparison=full,candidate_subset_comparison=subset,reject_handling_comparison=reject,
                  candidate_prior_ablation=priors,recovered_vs_corrupted=restored,candidate_composition=distribution,
                  point_prediction_check=check)
    coverage_keys = ("method","selection","seed","epoch","scope","mask","policy","points","assigned","reject",
                     "coverage","covered_accuracy","oa","tower_reject","line_reject","background_reject")
    tables["prediction_coverage"] = [{k:r[k] for k in coverage_keys} for r in full+subset+priors+reject[1::2]]
    keys = ("scope","selection","method","mask","policy")
    tables["mean_std_comparison"] = mean_rows(full+subset+priors+reject[1::2],keys,FIELDS)
    measures = [k for k in restored[0] if k not in ("method","scope","seed","selection","epoch","reference","reject_confusion_matrix")]
    tables["recovery_mean_std"] = mean_rows(restored,("scope","selection","method","reference"),measures)
    for name,rows in tables.items():
        csv_out(dest/(name+".csv"),rows)
    write_summary(dest,tables)
    write_json(dest/"result.json",dict(status="PASS",run_id=dest.name,V10_0=str(out),
               reference_masks_exact=True,geometry_ignore_test=self_check(),network_cm_exact=len(check),
               effective_points=6511006,uses_test=False,trained=False,physical_inference=read_json(dest/"network_reproduction.json")["unique_models"],
               table_rows={k:len(v) for k,v in tables.items()},hashes={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file()}))
    print("V10.1_PASS",dest,flush=True)


def write_summary(dest,tables):
    lines = ["# V10.1 几何直接分类与网络整景评价","",
             "沿用 G2，三个验证场景共 6,511,006 个有效点。每个网络汇总 42、43、44 三个种子。另列的最佳轮按同一个 ALL_VAL 规则选择，仅用于补充描述。",
             "几何方法在推理时依赖原始语义。网络主结果仅用 XYZ 或其几何特征。粗语义掩膜额外对网络输出做后处理，掩膜外改为背景，不能归入网络主结果。",
             "人工 Ignore 排除。预测拒绝计入真实类别 FN，已覆盖点准确率另报。拒绝改为背景保留相同前景 IoU，但会改变背景与总体指标。","",
             "| 方法 | 工作点 | 覆盖率 % | 已覆盖点准确率 % | Tower IoU % | Line IoU % | 前景 mIoU % | 背景误检均值 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in tables["mean_std_comparison"]:
        if r["scope"]=="ALL_VAL" and r["mask"]=="full":
            nums = [f'{100*r[k]:.4f}' for k in ("coverage","covered_accuracy","tower_iou","line_iou","foreground_miou")]
            lines.append(f'| {r["method"]} · {r["policy"]} | {r["selection"]} | '+" | ".join(nums)+f' | {r["background_errors"]:.1f} |')
    lines += ["","## 候选空间与信息限制",""]
    for r in tables["candidate_composition"]:
        if r["scope"]=="ALL_VAL":
            lines.append(f'- {r["codes"]} 共 {r["points"]:,} 个有效点，范围外有 {r["outside_tower"]:,} 个 Tower、{r["outside_line"]:,} 个 Line。')
    lines += ["","[范围内评价](candidate_subset_comparison.csv) · [外加先验](candidate_prior_ablation.csv) · [几何拒绝点与错对转换](recovery_mean_std.csv) · [输入说明](input_information_audit.csv)",
              "","三景均属于已参与开发的验证集。若某范围外没有真实目标，无法评价网络在该范围外的目标发现能力。"]
    (dest/"summary.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    out = run_dir(sys.argv[1])
    dest = ROOT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    print("V10.1",dest,flush=True)
    selection = protocol(out,dest)
    freeze_networks(out,dest,selection)
    compare(out,dest)
