import h5py
import numpy as np
import json
from pathlib import Path
from datetime import datetime

base = Path.cwd()
h5_path = Path(
    "/home/wwt/projects/power-corridor/data/raw/"
    "whu_als/whu3d-dataset-wo-test-label/als/h5/1225.h5"
)

categories = ["tower", "line", "background", "ignore"]
expected_counts = {
    "tower": 15989,
    "line": 22182,
    "background": 165,
    "ignore": 25
}

errors = []
result = {}

# 1. 读取原始H5
with h5py.File(h5_path, "r") as f:
    xyz = f["coords"][:]
    sem = f["semantics"][:]

candidate_mask = np.isin(sem, [200700, 200900])
candidate_ids = set(np.flatnonzero(candidate_mask).tolist())

print("========== 1225 人工标注验收 ==========")
print("H5总点数:", len(xyz))
print("候选点数:", len(candidate_ids))

assert len(candidate_ids) == 38361, "原始候选数量异常"

# 2. 读取四个分类文件
sets = {}

for cat in categories:
    path = base / f"1225_{cat}.txt"

    try:
        arr = np.loadtxt(path, dtype=np.float64, ndmin=2)

        # CloudCompare导出格式：10列
        if arr.ndim != 2 or arr.shape[1] != 10:
            raise ValueError("不是预期的10列格式")

        if not np.isfinite(arr).all():
            raise ValueError("存在NaN或Inf")

        # 第8列：orig_idx（Python第7列）
        index_values = arr[:, 7]
        idx = np.rint(index_values).astype(np.int64)

        if not np.all(np.abs(index_values - idx) < 1e-7):
            raise ValueError("存在非整数orig_idx")

        ids = set(idx.tolist())
        sets[cat] = ids

        duplicates = len(idx) - len(ids)
        if duplicates:
            errors.append(f"{cat} 内部重复索引: {duplicates}")

        invalid = ids - candidate_ids
        if invalid:
            errors.append(
                f"{cat} 存在候选范围外索引: "
                f"{sorted(invalid)[:20]}"
            )

        valid_mask = (idx >= 0) & (idx < len(xyz))
        valid_mask &= np.isin(idx, list(candidate_ids))

        valid_idx = idx[valid_mask]
        valid_arr = arr[valid_mask]

        # XYZ坐标比对
        coord_diff = np.max(
            np.abs(valid_arr[:, :3] - xyz[valid_idx]),
            axis=1
        ) if len(valid_idx) else np.array([])

        coord_errors = int(np.sum(coord_diff > 1e-5))

        if coord_errors:
            errors.append(
                f"{cat} 坐标不一致: {coord_errors}个点"
            )

        # 第7列：原始semantic
        semantic_errors = int(np.sum(
            valid_arr[:, 6] != sem[valid_idx]
        ))

        if semantic_errors:
            errors.append(
                f"{cat} 原始语义不一致: {semantic_errors}"
            )

        # 第9列：semantic_vis
        correct_vis = np.where(
            sem[valid_idx] == 200700, 5, 7
        )

        vis_errors = int(np.sum(
            valid_arr[:, 8] != correct_vis
        ))

        if vis_errors:
            errors.append(
                f"{cat} semantic_vis不一致: {vis_errors}"
            )

        if len(arr) != expected_counts[cat]:
            errors.append(f"{cat} 点数与之前统计不一致")

        result[cat] = {
            "count": len(arr),
            "unique": len(ids),
            "duplicates": duplicates,
            "coord_errors": coord_errors,
            "semantic_errors": semantic_errors,
            "vis_errors": vis_errors
        }

        print(
            f"{cat:12s}: {len(arr):6d}点 | "
            f"唯一索引 {len(ids):6d} | "
            f"内部重复 {duplicates}"
        )

    except Exception as e:
        sets[cat] = set()
        errors.append(f"{cat} 文件检查失败: {e}")
        print(f"{cat}: FAIL - {e}")

# 3. 类别重叠检查
overlap_count = 0

for i, a in enumerate(categories):
    for b in categories[i+1:]:
        overlap = sets[a] & sets[b]
        overlap_count += len(overlap)

        if overlap:
            errors.append(
                f"{a}与{b}重叠: {sorted(overlap)[:30]}"
            )

# 4. 完整性检查
used = set().union(*sets.values())

missing = candidate_ids - used
extra = used - candidate_ids

if missing:
    errors.append(
        f"遗漏{len(missing)}个索引: {sorted(missing)[:30]}"
    )

if extra:
    errors.append(
        f"越界{len(extra)}个索引: {sorted(extra)[:30]}"
    )

passed = len(errors) == 0

report = {
    "scene": "1225",
    "time": datetime.now().isoformat(),
    "candidate_semantics": [200700, 200900],
    "candidate_count": len(candidate_ids),
    "categories": result,
    "covered_unique": len(used),
    "overlap_count": overlap_count,
    "missing_count": len(missing),
    "extra_count": len(extra),
    "errors": errors,
    "passed": passed
}

# 5. 生成报告
out_dir = base / "audit_reports"
out_dir.mkdir(exist_ok=True)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
json_path = out_dir / f"1225_audit_{stamp}.json"
md_path = out_dir / f"1225_audit_{stamp}.md"

json_path.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

with open(md_path, "w", encoding="utf-8") as f:
    f.write("# 1225 人工标注验收报告\n\n")
    f.write(f"时间：{report['time']}\n\n")
    f.write(f"结果：{'PASS' if passed else 'FAIL'}\n\n")
    f.write(f"候选点数：{len(candidate_ids)}\n\n")
    f.write("| 类别 | 点数 | 唯一索引 |\n")
    f.write("|---|---:|---:|\n")
    for cat, info in result.items():
        f.write(
            f"| {cat} | {info['count']} "
            f"| {info['unique']} |\n"
        )
    f.write(f"\n重叠：{overlap_count}\n\n")
    f.write(f"遗漏：{len(missing)}\n\n")
    f.write(f"越界：{len(extra)}\n\n")
    if errors:
        f.write("## 错误\n\n")
        for e in errors:
            f.write(f"- {e}\n")

print("\n========== 最终验收 ==========")
print("候选总点数:", len(candidate_ids))
print("已归类唯一索引:", len(used))
print("类别重叠:", overlap_count)
print("索引遗漏:", len(missing))
print("索引越界:", len(extra))
print("验收结果:", "PASS" if passed else "FAIL")

if errors:
    print("\n发现的问题：")
    for e in errors[:20]:
        print("-", e)

print("\nJSON报告:", json_path)
print("Markdown报告:", md_path)
print("原始标注文件未修改")
