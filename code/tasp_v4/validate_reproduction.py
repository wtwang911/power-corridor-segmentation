"""验证集只复现冻结规则，先逐景冻结，再读取精标。"""
from pathlib import Path
import json
import numpy as np

from inspect_data import ROOT, read_csv, read_truth, sha, v5, write_json
from run_diagnosis import read_npz,save_npz
from evaluate_joint_propagation import matrix
from evaluate_propagation import scores
from load_frozen_rules import cache,raw_scene
from joint_label_generation import decision,proposals


def v5_replay(coarse,idx,features):
    c=v5.generate_candidates(features[:,2],coarse[idx])
    return dict(zip(("pseudo_labels","confidence","provenance"),v5.write_full_scene(len(coarse),idx,*c)))


def reproduce(frozen,out,audit_data):
    scenes=frozen["split"]["splits"]["val"]
    gates=frozen["rules"]["gates"]
    items=[]
    folder=audit_data/"validation"
    folder.mkdir(parents=True,exist_ok=False)
    for sid in scenes:
        xyz,raw=raw_scene(sid,scenes)
        ci,g=cache(sid,raw)
        source=v5_replay(raw,ci,g)
        base,prov=source["pseudo_labels"],source["provenance"]
        reference=frozen["historical_files"][sid]
        p=Path(reference["file"])
        assert sha(p)==reference["sha256"]
        old=read_npz(p,("orig_idx","v5_prediction","v5_provenance","D","L0_score","D_score",
                        "loose_pass","case_names","eligible_predictions"))
        assert np.array_equal(old["v5_prediction"],base) and np.array_equal(old["v5_provenance"],prov)
        q,t,line,raw_scores,meta=proposals(sid,xyz,raw,base,prov,ci,g,frozen)
        assert np.array_equal(q,old["orig_idx"]) and np.array_equal(t,old["D"])
        assert np.array_equal(raw_scores["line_score"],old["L0_score"])
        assert np.array_equal(raw_scores["loose_scales_pass"],old["loose_pass"])
        assert np.array_equal(np.exp(-.5*raw_scores["tower_relative_distance"][t]**2),old["D_score"][t])
        assigned={}
        for v,lc in line.items():
            chosen=decision(q,t,lc,prov)
            target=f"s{gates[v]['fraction']:g}_J3"
            assert np.array_equal(chosen,old["eligible_predictions"][old["case_names"].tolist().index(target)]),(sid,v)
            assigned[v]=chosen
        fn=folder/f"{sid}_reproduction.npz"
        save_npz(fn,dict(orig_idx=q,**assigned))
        items.append(dict(scene=sid,file=str(fn),sha256=sha(fn),queries=len(q),predictions_equal=True,
                           frozen_Tower_D2_equal=True,frozen_L0_scores_equal=True,**meta))
        print(sid,"验证掩码逐点一致并冻结",flush=True)
    write_json(out/"validation_prediction_freeze.json",dict(status="PASS",precise_labels_opened=False,scenes=items))
    old_rows={(r["scope"],float(r["requested_fraction"])):r for r in
              read_csv(frozen["paths"]["joint_reference"]/"confidence_sensitivity.csv") if r["group"]=="J3"}
    confusion={}
    point_totals={}
    fine_hash={}
    for row in items:
        sid=row["scene"]
        assert sha(Path(row["file"]))==row["sha256"]
        xyz,sem=raw_scene(sid,scenes)
        ci,g=cache(sid,sem)
        base=v5_replay(sem,ci,g)["pseudo_labels"]
        out_file=read_npz(Path(row["file"]))
        q=out_file["orig_idx"]
        p=v5.FINE/f"{sid}.h5"
        digest=sha(p)
        assert digest==frozen["raw_expected"][str(p.relative_to(ROOT))]
        fine_hash[str(p.relative_to(ROOT))]=digest
        gt=read_truth(sid,xyz,sem)
        confusion[sid]={}
        point_totals[sid]={}
        for v in gates:
            pred=base.copy()
            pred[q]=out_file[v]
            assert np.array_equal(base[base!=255],pred[base!=255])
            confusion[sid][v]=matrix(gt,pred)
            point_totals[sid][v]=int(np.sum(out_file[v]!=255))
    scopes={sid:[sid] for sid in scenes}|{"TOPOLOGY_DEV":["1116","2428"],"ALL_VAL":scenes}
    checked=[]
    for name,ids in scopes.items():
        for v,g in gates.items():
            cm=sum(confusion[s][v] for s in ids)
            old=old_rows[name,g["fraction"]]
            assert cm.tolist()==json.loads(old["complete_confusion"]),(name,v,cm)
            total=sum(point_totals[s][v] for s in ids)
            assert total==int(old["new_total"])
            ti=scores(cm[:3],1,"tower")["tower_iou"]
            li=scores(cm[:3],2,"line")["line_iou"]
            fg=float(np.mean([m for m in (ti,li) if m is not None]))
            assert fg==float(old["foreground_miou"])
            checked.append(dict(scope=name,version=v,new_total=total,tower_iou=ti,line_iou=li,foreground_miou=fg,
                                confidence_sensitivity_matrix_exact=True,complete_confusion=cm.tolist()))
    assert [r["new_total"] for r in checked if r["scope"]=="ALL_VAL"]==[6481,8367]
    write_json(out/"baseline_reproduction.json",dict(status="PASS",all_validation_prediction_masks_exact=True,
               all_confusion_matrices_exact=True,scopes=checked,validation_fine_sha256=fine_hash,
               precise_labels_opened_after_predictions=True,validation_training_samples_generated=False))
    print("验证门通过：三景逐点及五范围混淆矩阵完全一致",flush=True)
