"""真值 Ignore 整行排除，几何预测拒绝保留为第四列，不在覆盖率之外另删样本。"""
from statistics import mean, stdev
import json
import numpy as np
from geometry_replay import METHODS, MASKS, matrix

CLASSES = ("background","tower","line")
SCOPES = {"0923":["0923"],"1116":["1116"],"2428":["2428"],"TOPOLOGY_DEV":["1116","2428"],
          "ALL_VAL":["0923","1116","2428"]}


def div(a,b):
    return float(a/b) if b else None


def metrics(cm):
    assert cm.shape==(3,4)
    n = int(cm.sum())
    gt = cm.sum(1)
    assigned = int(cm[:,:3].sum())
    pred = cm[:,:3].sum(0)
    hit = cm.diagonal()
    info = dict(points=n,assigned=assigned,reject=n-assigned,coverage=div(assigned,n),
                covered_accuracy=div(hit.sum(),assigned),oa=div(hit.sum(),n),
                background_errors=int(cm[0,1]+cm[0,2]),tower_to_background=int(cm[1,0]),
                tower_to_line=int(cm[1,2]),line_to_tower=int(cm[2,1]),line_to_background=int(cm[2,0]),
                confusion_matrix=json.dumps(cm.tolist()))
    ious = []
    for i,k in enumerate(CLASSES):
        info.update({k+"_true":int(gt[i]),k+"_predicted":int(pred[i]),k+"_tp":int(hit[i]),k+"_reject":int(cm[i,3]),
                     k+"_precision":div(hit[i],pred[i]),k+"_recall":div(hit[i],gt[i]),
                     k+"_f1":div(2*hit[i],pred[i]+gt[i]),k+"_iou":div(hit[i],pred[i]+gt[i]-hit[i])})
        ious.append(info[k+"_iou"])
    for key,values in (("foreground_miou",ious[1:]),("miou",ious)):
        nums = [v for v in values if v is not None]
        info[key] = float(np.mean(nums)) if nums else None
    return info


def background(cm):
    forced = cm.copy()
    forced[:,0] += forced[:,3]
    forced[:,3] = 0
    return forced


def count_masks(y,pred,masks):
    result = dict(full=matrix(y,pred)[:3])
    for k,m in masks.items():
        result[k] = matrix(y[m],pred[m])[:3]
    return result


def transitions(y,geo,pred):
    # 真值、几何输出、网络输出三维联合计数。拒绝是单独一列，保留拒绝上的真实类分布。
    code = 12*np.minimum(y,3).astype(np.int32)+3*np.minimum(geo,3)+pred
    return np.bincount(code,minlength=48).reshape(4,4,3)[:3]


def recovery(t):
    row = {}
    for i,k in enumerate(CLASSES):
        n = int(t[i,3].sum())
        row[k+"_rejected"] = n
        row[k+"_recovered"] = int(t[i,3,i])
        row[k+"_recovery_rate"] = div(t[i,3,i],n)
        row[k+"_previously_correct_now_wrong"] = int(t[i,i].sum()-t[i,i,i])
        row[k+"_previously_misclassified_now_correct"] = int(t[i,:3,i].sum()-t[i,i,i])
    row["rejected_true_targets"] = int(t[1:,3].sum())
    row["recovered_targets"] = int(t[1,3,1]+t[2,3,2])
    row["net_target_predictions_on_rejects"] = int(t[:,3,1:].sum())
    row["target_precision_on_rejects"] = div(row["recovered_targets"],row["net_target_predictions_on_rejects"])
    row["background_false_positives_on_rejects"] = int(t[0,3,1:].sum())
    row["reject_confusion_matrix"] = json.dumps(t[:,3,:].tolist())
    return row


def combined(arrays):
    return {sc:{k:sum(arrays[s][k] for s in ids) for k in arrays[ids[0]]} for sc,ids in SCOPES.items()}


def mean_rows(rows,keys,fields):
    grouped = {}
    for r in rows:
        grouped.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result = []
    for group,items in grouped.items():
        row = dict(zip(keys,group),models=len(items))
        assert len(items) in (1,3)
        for k in fields:
            values = [r[k] for r in items if r[k] is not None]
            row[k] = mean(values) if values else None
            row[k+"_sd"] = stdev(values) if len(values)>1 else None
            row[k+"_n"] = len(values)
        result.append(row)
    return result


def self_check():
    y = np.array([0,0,1,1,2,2,255],np.uint8)
    g = np.array([0,255,1,255,1,255,2],np.uint8)
    pred = np.array([2,0,1,1,2,0,1],np.uint8)
    a = matrix(y,g)[:3]
    r = metrics(a)
    assert r["points"]==6 and r["coverage"]==.5 and r["covered_accuracy"]==2/3
    assert r["tower_iou"]==1/3 and r["line_iou"]==0 and r["tower_recall"]==.5
    assert metrics(background(a))["oa"]==.5
    t = transitions(y,g,pred)
    assert np.array_equal(t.sum(2),a) and np.array_equal(t.sum(1),matrix(y,pred)[:3,:3])
    q = recovery(t)
    assert q["recovered_targets"]==1 and q["rejected_true_targets"]==2 and q["target_precision_on_rejects"]==1
    return True
