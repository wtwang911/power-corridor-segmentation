
"""
多尺度几何特征统计与可视化分析

分析范围：
1. 原始200700类别内部
2. 全部候选类别（200700、200601、200900）

仅使用验证集，不读取测试集。
"""

import csv
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. 路径与参数
# ==========================================

PROJECT = Path(__file__).resolve().parents[2]

FEATURE_DIR = (
    PROJECT / "data/processed/geometry_pilot_v1"
)

SPLITS = PROJECT / "data/processed/splits_v1"

OUT = PROJECT / "experiments/geometry_analysis_v1"

OUT.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "Background",
    1: "Tower",
    2: "Line"
}

COLORS = {
    0: "#89929E",
    1: "#3977C3",
    2: "#27966B"
}

SCOPES = {
    "electric_only": [200700],
    "all_candidates": [200700, 200601, 200900]
}

plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 10


# ==========================================
# 2. 读取验证集特征
# ==========================================

manifest = json.loads(
    (SPLITS / "split_manifest.json").read_text()
)

scenes = manifest["splits"]["val"]

records = []

scales = None
feature_names = None

for sid in scenes:

    assert sid not in manifest["splits"]["test"]

    path = FEATURE_DIR / f"{sid}_features.npz"

    with np.load(path, allow_pickle=False) as data:

        record = {
            "scene": sid,
            "features": data["features"],
            "semantic": data["semantic"],
            "fine_labels": data["fine_labels"]
        }

        if scales is None:
            scales = data["scales"]
            feature_names = data["feature_names"]
        else:
            assert np.array_equal(
                scales, data["scales"]
            )
            assert np.array_equal(
                feature_names, data["feature_names"]
            )

    records.append(record)

    print(
        f"读取 {sid}: "
        f"{len(record['fine_labels']):,} points"
    )


# 合并验证集数据
pooled = {
    "scene": "ALL_VAL",
    "features": np.concatenate([
        r["features"] for r in records
    ]),
    "semantic": np.concatenate([
        r["semantic"] for r in records
    ]),
    "fine_labels": np.concatenate([
        r["fine_labels"] for r in records
    ])
}


# ==========================================
# 3. 提取指定类别的有效特征
# ==========================================

def get_values(record, source_labels,
               target, scale_idx, feature_idx):

    mask = (
        np.isin(
            record["semantic"], source_labels
        )
        & (record["fine_labels"] == target)
    )

    values = record["features"][
        mask, scale_idx, feature_idx
    ]

    # 排除NaN和无穷值
    return values[np.isfinite(values)]


# ==========================================
# 4. 分位数统计
# ==========================================

rows = []

for record in records + [pooled]:

    for scope, source_labels in SCOPES.items():

        for j, k in enumerate(scales):

            for i, name in enumerate(feature_names):

                for label, cls in CLASSES.items():

                    values = get_values(
                        record,
                        source_labels,
                        label,
                        j,
                        i
                    )

                    if len(values) == 0:
                        continue

                    q05, q25, q50, q75, q95 = (
                        np.percentile(
                            values,
                            [5, 25, 50, 75, 95]
                        )
                    )

                    rows.append({
                        "scene": record["scene"],
                        "scope": scope,
                        "scale": int(k),
                        "feature": str(name),
                        "class": cls,
                        "count": len(values),
                        "mean": float(values.mean()),
                        "std": float(values.std()),
                        "q05": float(q05),
                        "q25": float(q25),
                        "median": float(q50),
                        "q75": float(q75),
                        "q95": float(q95)
                    })

csv_path = OUT / "feature_statistics.csv"

with csv_path.open(
    "w", newline="", encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(rows)

print("\n特征统计表:", csv_path)


# ==========================================
# 5. 绘制直方图和箱线图
# ==========================================

for scope, source_labels in SCOPES.items():

    for j, k in enumerate(scales):

        fig, axes = plt.subplots(
            2, len(feature_names),
            figsize=(23, 8)
        )

        for i, name in enumerate(feature_names):

            values_list = []
            labels_list = []
            colors_list = []

            for label, cls in CLASSES.items():

                values = get_values(
                    pooled,
                    source_labels,
                    label,
                    j,
                    i
                )

                if len(values) == 0:
                    continue

                values_list.append(values)
                labels_list.append(cls)
                colors_list.append(COLORS[label])

            if not values_list:
                continue

            # 直方图显示范围
            if i < 4:
                upper = 1.0
            else:
                upper = max(
                    np.percentile(v, 99)
                    for v in values_list
                )

            upper = max(upper, 1e-8)

            bins = np.linspace(
                0, upper, 41
            )

            # 第一行：归一化频率直方图
            ax = axes[0, i]

            for values, cls, color in zip(
                values_list,
                labels_list,
                colors_list
            ):

                display_values = np.clip(
                    values, 0, upper
                )

                ax.hist(
                    display_values,
                    bins=bins,
                    weights=np.full(
                        len(values),
                        1.0 / len(values)
                    ),
                    alpha=0.45,
                    color=color,
                    label=cls
                )

            ax.set_title(str(name))
            ax.set_xlabel(str(name))
            ax.set_ylabel("Relative frequency")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)

            # 第二行：箱线图
            ax = axes[1, i]

            bp = ax.boxplot(
                values_list,
                showfliers=False,
                patch_artist=True
            )

            ax.set_xticks(
                range(1, len(labels_list) + 1)
            )

            ax.set_xticklabels(
                labels_list,
                rotation=20
            )

            for patch, color in zip(
                bp["boxes"], colors_list
            ):
                patch.set_facecolor(color)
                patch.set_alpha(0.55)

            ax.set_ylabel(str(name))
            ax.grid(alpha=0.2)

        fig.suptitle(
            f"Validation geometry analysis | "
            f"{scope} | K={k}",
            fontsize=15
        )

        fig.tight_layout(
            rect=[0, 0, 1, 0.94]
        )

        path = OUT / f"{scope}_K{k}.png"

        fig.savefig(
            path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("图片已保存:", path)


# ==========================================
# 6. 输出类别数量
# ==========================================

print("\n========== 验证集类别统计 ==========")

for scope, source_labels in SCOPES.items():

    print(f"\n分析范围: {scope}")

    mask = np.isin(
        pooled["semantic"], source_labels
    )

    for label, name in CLASSES.items():

        count = np.sum(
            mask & (pooled["fine_labels"] == label)
        )

        print(f"{name}: {count:,}")

print("\n========== 分析完成 ==========")
print("输出目录:", OUT)
