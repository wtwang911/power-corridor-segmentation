"""输出可查回种子和场景的主表。所有数值均由实际记录计算。"""
from runtime10 import read_csv, GROUPS, CFG, SEEDS


def markdown(headers,rows):
    return ["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
            *["| "+" | ".join(map(str,row))+" |" for row in rows],""]


def f(v,d=4,scale=100):
    return f"{float(v)*scale:.{d}f}" if v!="" and v is not None else "—"


def summary(out):
    table = read_csv(out/"final_ablation_table.csv")
    entries = {(r["scope"],r["period"],r["group"]):r for r in table if r["protocol"]=="G2"}
    def row(g,period="20",sc="ALL_VAL"):
        return entries[sc,str(period),g]
    def stats(name):
        return [r for r in read_csv(out/(name+".csv")) if r["protocol"]=="G2" and r["period"]=="20"
                and r["scope"]=="ALL_VAL" and r["metric"]=="foreground_miou"]
    def numerical(r):
        return [f(r[k]) for k in ("seed42","seed43","seed44","mean","sample_std")]
    lines = ["# V10.0 伪标签、置信度与几何输入组合消融","",
        "冻结的 G2 整景验证以第 20 轮 ALL_VAL 前景 mIoU 为主指标。三个种子为 42、43、44，每次 20 轮、5040 步。采用 S0、BN momentum 0.01。所有场景均参与过开发，未读独立测试集。","",
        "[复跑说明](../../../../code/randla_final_v10_0/README.md) · [完整配对表](paired_improvement.csv) · [交互](factorial_interaction.csv) · [数据审计](label_integrity_audit.json) · [核验](verification_audit.json)","",
        "## G2 前景 mIoU（%）",""]
    lines += markdown(["组别","监督、输入、损失","第 20 轮","样本标准差","10、15、20 轮平均","预设轮各自最佳","最佳轮 42/43/44"],
        [[g," / ".join(CFG["groups"][g]),f(row(g)["foreground_miou"]),f(row(g)["foreground_miou_sd"]),
          f(row(g,"late_mean")["foreground_miou"]),f(row(g,"scheduled_best")["foreground_miou"]),
          "/".join(row(g,"scheduled_best")[f"epochs_{s}"] for s in SEEDS)] for g in GROUPS])
    lines += ["先在各自种子内求后期均值或按 ALL_VAL 前景 mIoU 从预设轮选取最佳模型。逐景结果沿用同轮。主表不混合 G0、G2。所有差值在未舍入值上计算。",
              "","![逐轮指标](figures/g2_trajectories.png)","","## 末轮前景 mIoU 配对（百分点）",""]
    pairs = stats("paired_improvement")
    interaction, = stats("factorial_interaction")
    lines += markdown(["比较","42","43","44","平均","样本标准差","正值种子"],
        [[r["comparison"],*numerical(r),r["wins"]+"/3"] for r in pairs]+
        [["A4−A3−A2+A1",*numerical(interaction),interaction["positive"]+"/3"]])
    lines += ["交互为同一种子、同轮的置信度加权效应之差。只在固定轮计算。正交互不保证 A4 的绝对表现领先。三种子的描述统计不能支持统计显著性结论。",
              "","![种子配对](figures/paired_effects.png)","","## 第 20 轮类别表现与错误",""]
    lines += markdown(["组别","Tower P/R/F1/IoU（%）","Line P/R/F1/IoU（%）","背景误检","Tower→背景","Line→Tower","mIoU（%）","OA（%）"],
        [[g,*[" / ".join(f(row(g)[k+"_"+m],2) for m in ("precision","recall","f1","iou")) for k in ("tower","line")],
          *[f(row(g)[m],1,1) for m in ("background_errors","tower_to_background","line_to_tower")],
          f(row(g)["miou"]),f(row(g)["oa"])] for g in GROUPS])
    lines += ["## 分场景末轮与补充评价",""]
    lines += markdown(["组别","1116 前景 mIoU","2428 前景 mIoU","0923 Line IoU","0923 背景误检","TOPOLOGY_DEV 前景 mIoU"],
        [[g,f(row(g,20,"1116")["foreground_miou"]),f(row(g,20,"2428")["foreground_miou"]),
          f(row(g,20,"0923")["line_iou"]),f(row(g,20,"0923")["background_errors"],1,1),
          f(row(g,20,"TOPOLOGY_DEV")["foreground_miou"])] for g in GROUPS])
    lines += ["各 IoU 均以百分数列示，背景误检为点数均值。0923 无真实 Tower，未定义指标留空。",
              "","[逐景及种子](per_scene_comparison.csv) · [G0 补充](epoch_metrics_g0.csv) · [G2 主评价](epoch_metrics_g2.csv) · [混淆表](class_confusion_comparison.csv) · [资源记录](resource_statistics.csv)","",
              "## 训练监督与复现","",
              "V5.1 每轮有效监督 987,808 点次，4A 为 998,840 点次。新增 6028 个 Tower 点次、5004 个 Line 点次，涉及原始点 3565、2871 个，旧非 Ignore 标签不变。A2、A4 直接采用原 confidence，未增加类别权重。",
              "","A0 对 V7.4 P0 前五轮核查逐步输入、监督、损失、梯度、参数与 Adam 及每轮完整状态，G0 核对共同评价轮 1、5。A4 独立验收后重新初始化。训练拟合率按伪标签统计，不能解释为真实训练精度。不同损失数值不直接比较。"]
    (out/"summary.md").write_text("\n".join(lines)+"\n")
