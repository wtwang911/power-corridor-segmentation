"""按数据分布选少量训练景，局部 PLY 显示监督来源。"""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from inspect_data import sha
from run_diagnosis import cloud,read_npz
from load_frozen_rules import raw_scene
from audit_training_labels import read_arrays

# role 为 PLY 的 component 字段，另一个字段只用于突出冲突点。
COLORS=np.array([[135,135,135],[82,82,89],[66,112,240],[37,202,204],
                 [56,194,79],[157,67,211],[243,148,39],[228,59,145]],np.uint8)


def review(rows,cfg,folders,data,scenes):
    baseline=[r for r in rows if r["version"]=="TASP-4B" and r["new_total"]>0]
    selected=[]
    for key in ("new_total","total","updated_foreground_share"):
        candidates=sorted((r for r in baseline if r["scene"] not in {s for _,s in selected}),
                          key=lambda r:(-r[key],r["scene"]))
        if candidates:
            selected.append((key,candidates[0]["scene"]))
    folder=data/"quality_review"
    folder.mkdir(exist_ok=False)
    rows=[]
    for reason,sid in selected:
        xyz,_=raw_scene(sid,scenes)
        d=read_npz(data/"decisions"/f"{sid}_decisions.npz")
        eligible=d["orig_idx"]
        candidates=eligible[d["conflict_v4b"]]
        if not len(candidates):
            candidates=eligible[d["tower_proposal"]|d["line_proposal_v4b"]]
        # 在冲突优先的新增候选中选择最接近该群中位坐标的真实原始行。
        p=xyz[candidates].astype(float)
        center=int(candidates[np.argmin(np.linalg.norm(p-np.median(p,axis=0),axis=1))])
        ids=np.sort(np.asarray(cKDTree(xyz).query_ball_point(xyz[center],cfg["review_radius_m"]),dtype=np.int64))
        for v,name in (("TASP-4A","v4a"),("TASP-4B","v4b")):
            updated=read_arrays(folders[v]/f"{sid}_pseudo.npz",True)
            src=updated["provenance"][ids]
            role=np.full(len(ids),0,dtype=np.int32)
            for k,val in ((255,1),(2,2),(4,3),(5,4),(3,5),(6,6)):
                role[src==k]=val
            clash=np.isin(ids,eligible[d[f"conflict_{name}"]])
            role[clash]=7
            path=folder/f"{sid}_{name}_review.ply"
            saved=cloud(path,xyz,ids,COLORS[role],role,clash)
            rows.append(dict(scene=sid,version=v,selection=reason,center_orig_idx=center,radius_m=cfg["review_radius_m"],
                             center_xyz=xyz[center].astype(float).tolist(),ply_path=str(path),ply_sha256=sha(path),
                             old_tower_seed=int((role==2).sum()),old_tower_expansion=int((role==3).sum()),
                             new_tower=int((src==5).sum()),old_line_seed=int((role==5).sum()),new_line=int((role==6).sum()),
                             conflict=int(clash.sum()),ignore=int((role==1).sum()),background=int((role==0).sum()),
                             review_status="PENDING_HUMAN_REVIEW",**saved))
    (folder/"README.md").write_text(
        "# TASP-4 监督来源抽检\n\n灰色 Background，深灰 Ignore，蓝色原 Tower seed，"
        "青色原 Tower expansion，绿色新增 Tower，紫色原 Line seed，橙色新增 Line，品红为 Tower 优先冲突裁决。"
        "原始索引与坐标偏移均保留。抽样来自训练景，台账仅检查监督分布与几何语境。",encoding="utf-8")
    return rows


def plots(folder,rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    folder.mkdir(exist_ok=False)
    fig,axes=plt.subplots(2,1,figsize=(12,6),sharex=True,layout="constrained")
    for ax,v in zip(axes,("TASP-4A","TASP-4B")):
        selected=[r for r in rows if r["version"]==v]
        x=np.arange(len(selected))
        ax.bar(x,[r["new_tower"] for r in selected],label="New Tower",color="#347c9b")
        ax.bar(x,[r["new_line"] for r in selected],bottom=[r["new_tower"] for r in selected],
               label="New Line",color="#d47a31")
        ax.set(title=v,ylabel="Added labels",xticks=x,xticklabels=[r["scene"] for r in selected])
        ax.legend(frameon=False)
    fig.savefig(folder/"added_labels_by_scene.png",dpi=155)
    plt.close(fig)
