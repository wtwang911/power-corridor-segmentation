"""沿用 V6 逐点验证，从同一分场景混淆矩阵计算开发子范围。"""
import numpy as np
from randla_weak_v6.evaluate import evaluate as evaluate_v6, metrics, prepare_validation, self_check


def evaluate(model, scenes):
    scores = evaluate_v6(model, scenes)
    topology = sum(np.array(scores["by_scene"][s]["confusion_matrix"], dtype=np.int64) for s in ("1116", "2428"))
    scores["topology_dev"] = metrics(topology)
    for scope in (scores, scores["topology_dev"], *scores["by_scene"].values()):
        cm = scope["confusion_matrix"]
        scope["errors"] = dict(background_to_tower=cm[0][1], background_to_line=cm[0][2],
                               tower_to_line=cm[1][2], line_to_tower=cm[2][1])
    return scores
