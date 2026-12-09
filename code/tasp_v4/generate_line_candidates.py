"""直接使用旧 L0 评分和跨场景冻结分界。"""
from propagate import loose_features


def line(geometry,line_cfg,gates):
    passed,eligible,score=loose_features(geometry,line_cfg["loose"])
    # 包含与分界完全相同的全部候选，无逐景百分比截断。
    chosen={k:eligible&(score>=g["minimum_score"]) for k,g in gates.items()}
    return chosen,passed,score
