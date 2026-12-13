"""固定 G2 末三次评价，分离同一种子的轮间波动和同轮的种子间波动。"""
import sys
from statistics import mean, stdev
from runtime92 import ROOT, GROUPS, SEEDS, read_csv, csv_out


def run(out):
    rows = read_csv(out/"epoch_metrics_g2.csv")
    result = []
    for g in GROUPS:
        for seed in SEEDS:
            samples = {int(x["epoch"]):x for x in rows if x["scope"]=="ALL_VAL"
                       and x["group"]==g and int(x["seed"])==seed}
            for metric in ("foreground_miou","tower_iou","line_iou","tower_recall","background_errors"):
                vals = [float(samples[e][metric]) for e in (10,15,20)]
                result.append(dict(group=g,seed=seed,metric=metric,epoch_10=vals[0],epoch_15=vals[1],
                                   epoch_20=vals[2],late_mean=mean(vals),within_seed_sample_sd=stdev(vals),
                                   range_max_minus_min=max(vals)-min(vals)))
    csv_out(out/"late_stability.csv",result)


if __name__=="__main__":
    run(ROOT/sys.argv[1])
