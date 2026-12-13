"""配对汇总训练资源、曝光与每类监督拟合指标。"""
import sys
from statistics import mean, stdev
from runtime90 import resolve, read_csv, csv_out, SEEDS, GROUPS


def run(out):
    lookup={}
    def collect(name,keys,kind,epoch=None):
        for row in read_csv(out/name):
            e=epoch or int(row["epoch"])
            prefix=kind+"_"+row["label"] if "label" in row else kind
            for k in keys.split():
                lookup.setdefault((e,prefix,k),{})[row["group"],int(row["seed"])]=float(row[k])
    collect("training_history.csv","train_loss gradient_l2_mean gradient_l2_max train_seconds peak_mib","training")
    collect("resource_statistics.csv","train_seconds peak_mib","full_run",20)
    collect("classwise_training_loss.csv","events mean_ce pseudo_accuracy","pseudo")
    collect("cumulative_unique_coverage.csv","cumulative_unique_points raw_coverage tasp_tower_coverage tasp_line_coverage "
            "foreground_top3_share line_top3_share tower_top3_share cumulative_uniformfallback_centers","cumulative")
    collect("seed_comparison.csv","cumulative_train_seconds","elapsed")
    rows=[]
    for (e,kind,k),data in sorted(lookup.items()):
        a,b=[[data[g,s] for s in SEEDS] for g in GROUPS]
        for g,v in (("L0",a),("L1",b),("L1-L0",[y-x for x,y in zip(a,b)])):
            rows.append(dict(epoch=e,category=kind,metric=k,group=g,seed42=v[0],seed43=v[1],seed44=v[2],
                             mean=mean(v),sample_std=stdev(v)))
    csv_out(out/"paired_training_exposure.csv",rows)


if __name__=="__main__":
    run(resolve(sys.argv[1])[0])

