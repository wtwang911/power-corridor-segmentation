"""从冻结结果生成逐种子图、邻域图及中文报告。"""
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import HERE, SEEDS, read_csv, read_json, sha, write_json

MODES = ("matched_subset","full_scene")
METRICS = ("foreground_miou","tower_iou","line_iou","line_recall")


def mean_sd(values):
    return f"{mean(values):.4%} ± {stdev(values)*100:.4f}"


def methods(data):
    return sorted({r["method"] for r in data})


def figure_results(fig, rows):
    colors = {"G0":"#3c556d","G1":"#ce8b47","G2":"#1a7f76","G3":"#a14f6d"}
    fig1, axes=plt.subplots(2,2,figsize=(9.5,6.8),layout="constrained")
    for ax,(mode,field) in zip(axes.flat,[(s,f) for s in MODES for f in ("foreground_miou","line_iou")]):
        subset=[r for r in rows if r["scope_type"]==mode and r["scope"]=="ALL_VAL"]
        for method in methods(subset):
            by_seed={r["seed"]:r[field] for r in subset if r["method"]==method}
            ax.plot(SEEDS,[100*by_seed[s] for s in SEEDS],marker="o",label=method,color=colors[method])
        label="Foreground mIoU" if field=="foreground_miou" else "Line IoU"
        ax.set(title=f"{mode.replace('_',' ').title()} | {label}",ylabel="%")
        ax.set_xticks(SEEDS)
        ax.set_xlabel("Model seed")
        ax.grid(axis="y",alpha=.24)
    axes[0,0].legend(ncol=4,loc="best")
    fig1.savefig(fig/"context_by_seed.png",dpi=160)
    plt.close(fig1)


def figure_neighborhood(fig, stats):
    entries=[("S0_TRAIN","ALL","S0 training"),("G0_VAL","ALL","G0 all"),
             ("G0_VAL","MORTON_INTERIOR","G0 Morton interior"),("G0_VAL","MORTON_EDGE","G0 Morton edge")]
    lookup={(r["split"],r["subset"],r["class_name"],r["metric"]):r for r in stats if r["scope"]=="ALL"}
    f,axes=plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    for ax, metric, label in zip(axes,("knn_overlap","local_k16_m"),("K16 overlap with scene","Local K16 radius (m)")):
        for i,(split,area,caption) in enumerate(entries):
            r=lookup[(split,area,"ALL",metric)]
            lo,mid,hi=(float(r[k]) for k in ("q05","q50","q95"))
            ax.errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt="o",color="#1a6573",capsize=4)
        ax.set(yticks=np.arange(len(entries)),yticklabels=[e[2] for e in entries],xlabel=label)
        ax.invert_yaxis()
        ax.grid(axis="x",alpha=.22)
    f.savefig(fig/"neighborhood_distributions.png",dpi=160)
    plt.close(f)


def summarize(out,local,gate,full,rows,changes,manifest,resources):
    assert read_json(out/"baseline_reproduction.json")["status"]=="PASS"
    lines=["# V7.5 · 训练与验证邻域一致性诊断","",
           "固定 TASP-4A、S0、XYZ 和 BN momentum 0.01。三个模型均为 V7.4 P1 的 RAW 第 5 轮。"
           " G0 完全复现三景、TOPOLOGY_DEV 和 ALL_VAL 共 15 份历史混淆矩阵及指标。"
           "每阶段的模型预测先冻结，精标随后只用于复现或评价。","",
           "S0 从完整原始场景以中心查询 4,096 个近邻，按历史采样置换保存。G0 使用 XY Morton 连续段，"
           "再按场景种子置换；尾块补点只提供上下文。两者都从 float64 原始坐标以块均值中心化，再转 float32。"
           "四层共享块内 K16，并以前缀保留 1,024、256、64、16 点。池化用保留点的邻域，上采样用最近的下采样点。"
           "G1 只重排同一批已中心化输入。G2 与 G3 共享 KNN 点集、中心和置换，"
           "分别将置换应用到 Morton 顺序和距离查询顺序。G0 与 KNN 组的比较同时涉及上下文成员和其组织方式。",""]
    for scope_type in MODES:
        lines += [f"## {scope_type}","",
                  "| 方法 | 前景 mIoU | Tower IoU | Line IoU | Line Recall |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        subset=[r for r in rows if r["scope"]=="ALL_VAL" and r["scope_type"]==scope_type]
        for method in methods(subset):
            group=[r for r in subset if r["method"]==method]
            lines.append(f"| {method} | "+" | ".join(mean_sd([r[k] for r in group]) for k in METRICS)+" |")
        lines += ["","百分数为三种子均值，± 后为样本标准差，单位是百分点。","",
                  "| 比较 | 点级一致率 | 变正确 | 变错误 | 与参考相比的 Line→Tower | 与参考相比的背景误检 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for a,b in sorted({(r["reference"],r["method"]) for r in changes if r["scope_type"]==scope_type}):
            g=[r for r in changes if (r["scope_type"],r["scope"],r["reference"],r["method"],r["region"])
               ==(scope_type,"ALL_VAL",a,b,"ALL")]
            assert len(g)==3
            lines.append(f"| {a}→{b} | {mean(r['agreement'] for r in g):.4%} | "
                         f"{mean(r['corrected'] for r in g):,.1f} | {mean(r['corrupted'] for r in g):,.1f} | "
                         f"{mean(r['delta_line_to_tower'] for r in g):+,.1f} | "
                         f"{mean(r['delta_background_to_line']+r['delta_background_to_tower'] for r in g):+,.1f} |")
        lines += ["","点数为三个种子的平均计数。",""]
    stats=read_csv(out/"neighborhood_distribution.csv")
    overlap={(r["split"],r["subset"]):r for r in stats if r["metric"]=="knn_overlap"
             and r["scope"]=="ALL" and r["class_name"]=="ALL"}
    val, edge, inside=(overlap[("G0_VAL",sub)] for sub in ("ALL","MORTON_EDGE","MORTON_INTERIOR"))
    train=overlap[("S0_TRAIN","ALL")]
    lines += ["## 邻域覆盖与基线选择","",
              f"以原场景 K16 的原始索引与实际块内 K16 计算交集，训练平均重合率 {float(train['mean']):.4%}，"
              f"G0 平均 {float(val['mean']):.4%}。按每个 Morton 评分段前后各 256 行定义边界，"
              f"边界与内部平均重合率分别为 {float(edge['mean']):.4%} 和 {float(inside['mean']):.4%}。"
              "不同场景和训练采样分布会影响训练／验证总体差值。边界对照在同一验证范围内报告。","",
              f"局部门槛检查包含 {gate['support']['tower']:,} 个真实 Tower、{gate['support']['line']:,} 个真实 Line。"
              f"整景 KNN 状态为 {full['status']}。逐景覆盖和是否完整计分可查覆盖表。","",
              "V8 的主对照保留 TASP-4A、S0、XYZ、RAW BN momentum 0.01 与原 G0 整景推理，"
              "使后续输入特征对照沿用同一评价流程。当前结果估计已训练模型对组织方式的敏感性。"
              "同一批固定权重上的推理对照无法识别训练末期退化的唯一成因。"
              "稀疏电杆及密集塔身采用预先冻结的 K16 半径代理，区域结果不等同于实例级结论。","",
              "[覆盖审计](coverage_statistics.csv) · [逐点一致性](point_prediction_consistency.csv) · "
              "[配对差](paired_improvement.csv) · [输入计划](inference_plan_audit.json) · [模型保护](checkpoint_protection.json)"]
    (out/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    fig=out/"figures"
    fig.mkdir(exist_ok=True)
    figure_results(fig,rows)
    figure_neighborhood(fig,stats)
    data_files=[dict(path=str(p),sha256=sha(p)) for p in sorted(local.glob("*.npz"))]
    write_json(out/"large_file_manifest.json", data_files)
    write_json(out/"result.json",dict(status="PASS", run=out.name, g0_exact_scopes=15, epoch=5, seeds=SEEDS,
               matched_gate=gate, full_knn=full, predictions=len(manifest), data_directory=str(local),
               optimizer_updates=0, test_data_used=False,
               code_sha256={p.name:sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".py",".json",".md")},
               report_path=str(out/"summary.md"), resource_records=len(resources)))
    print(f"V75_PASS {out}",flush=True)

