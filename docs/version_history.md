# 版本与复现

首次提交一次归档已有 V0 与 V1。带注释标签 `v1.0.0` 标识验证后的几何规则阶段。可用 `git rev-parse 'v1.0.0^{commit}'` 获取完整哈希。上游依赖独立固定，需使用网络基线时，在新克隆的项目根目录执行：

```bash
git clone https://github.com/tsunghan-wu/RandLA-Net-pytorch.git code/randla_net_baseline/upstream
git -C code/randla_net_baseline/upstream checkout --detach 75adeacdb796db07e69ba990c36409c5d3ee886b
```

## 复核当前 V1

从干净的项目根目录运行。每次创建新的临时目录，固定输出路径的旧脚本只在副本内写入。原始 H5 与精标 H5 通过只读方式打开。0040 是训练侧特征提取样例，评价只汇总验证场景。

```bash
(
set -eu
py=/home/wwt/.venvs/whu-randla/bin/python
run=$(mktemp -d)
echo "$run"
mkdir -p "$run/data/processed"
cp -r scripts "$run/"
ln -s "$PWD/data/raw" "$run/data/raw"
for name in fine_labeled_v1 splits_v1; do
  ln -s "$PWD/data/processed/$name" "$run/data/processed/$name"
done
"$py" "$run/scripts/geometry/extract_features.py" --scenes 0040 0923 1116 2428
"$py" "$run/scripts/geometry/analyze_features.py"
"$py" "$run/scripts/pseudo_label/pilot_rules.py"
for f in experiments/geometry_analysis_v1/*.csv experiments/geometry_analysis_v1/*.png experiments/pseudo_label_pilot_v1/*.csv; do
  cmp "$f" "$run/$f"
done
)
```

## 复核 V3

标签 `pseudo-v3.0` 定位 V3-A 和 V3-B 的已核对代码，完整提交号可用 `git rev-parse 'pseudo-v3.0^{commit}'` 获取。两项使用 `splits_v1`（数据版本 `v1.0`）及 0923、1116、2428 的原始和精标 H5。先用 `sha256sum -c data/manifests/frozen_inputs_v1.sha256` 核对本地数据。复跑环境为 Python 3.11.17，依赖版本见实验总结。[V3-A](../experiments/neighborhood_ablation_v3/20261205_194615_469157/README.md) · [V3-B](../experiments/neighborhood_v3b/20261205_195002_743384/README.md)

在项目根目录执行以下命令。V3-B 的输入路径固定为原 V3-A 运行编号，因此将新生成的 V3-A 场景 CSV 复制到临时工程中的该位置。两次复跑的输出均写入临时工程。

```bash
(
set -eu
py=/home/wwt/.venvs/whu-randla/bin/python
run=$(mktemp -d)
a=experiments/neighborhood_ablation_v3/20261205_194615_469157
b=experiments/neighborhood_v3b/20261205_195002_743384
mkdir -p "$run/scripts/pseudo_label" "$run/scripts/geometry" "$run/data/processed"
cp scripts/pseudo_label/{neighborhood_ablation_v3,diagnose_v3b}.py "$run/scripts/pseudo_label/"
cp scripts/geometry/extract_features.py "$run/scripts/geometry/"
ln -s "$PWD/data/raw" "$run/data/raw"
for name in fine_labeled_v1 splits_v1; do
  ln -s "$PWD/data/processed/$name" "$run/data/processed/$name"
done
"$py" -B "$run/scripts/pseudo_label/neighborhood_ablation_v3.py"
a_run=$(find "$run/experiments/neighborhood_ablation_v3" -mindepth 1 -maxdepth 1 -type d)
for file in scene_metrics.csv summary_metrics.csv line_neighborhood_diagnostics.csv; do
  cmp "$a/$file" "$a_run/$file"
done
mkdir -p "$run/$a"
cp "$a_run/scene_metrics.csv" "$run/$a/"
"$py" -B "$run/scripts/pseudo_label/diagnose_v3b.py"
for file in scene_metrics.csv summary_metrics.csv; do
  cmp "$b/$file" "$run"/experiments/neighborhood_v3b/*/"$file"
done
)
```

五份 CSV 应与归档文件逐字节一致。JSON 中的运行编号、Git 元数据或绝对路径随复跑环境变化。点级诊断 PLY 存在本地，复跑时可在临时工程的 `data/processed/v3b_visualization/` 查看。

## 复核 V5

`pseudo-v5.0` 固定统一伪标签生成与初始置信度赋权方案。运行批次为验证 `20261205_201524_815250` 和训练 `20261205_201658_560350`，使用 `splits_v1`（`v1.0`）。原始配置中的 Git HEAD 为 V4-A 提交 `0468a8dae652e27953534092bccb6fff97de0bc3`，脚本 SHA-256 可与归档代码核对。运行命令、参数、输入哈希及结果见实验总结。[V5 实验总结](../experiments/pseudo_label_v5/README.md)

复核在临时工程中使用只读 H5 和既有的 K=16/32/64 特征包，依次运行生成脚本的 `--split val` 和 `--split train`。五份 CSV 与训练侧的 21 个 NPZ 均逐字节匹配。训练产物位于本地 `data/processed/pseudo_labels_v5/20261205_201658_560350/`，文件按场景编号索引。检查归档提交与脚本哈希可从项目根目录执行以下命令。

```bash
git rev-parse 'pseudo-v5.0^{commit}'
git show pseudo-v5.0:scripts/pseudo_label/generate_pseudo_v5.py | sha256sum
```

## 日常操作

```bash
git status --short --branch
git switch -c feature/v2-adaptive-geometry
# 修改代码与配置并检查，在实验前提交运行版本
git add -p
# 新文件用 git add -- <明确路径> 加入
git diff --cached --stat
git diff --cached
git commit -m "feat(geometry): 增加类别自适应判别"
git rev-parse HEAD
git push -u origin HEAD
```

新参数或消融对照使用新的 experiments/<编号>/；记录运行哈希后再独立提交配置、轻量结果、实验日志和 CHANGELOG。验证通过后在清洁工作区切到 main，执行 `git merge --ff-only feature/v2-adaptive-geometry` 并推送。如果分支已经分叉，先审查差异再合并。阶段稳定后执行 `git tag -a <新标签> -m "<验证范围>"` 并显式推送该标签。

查看旧代码用 `git show <标签>:<文件路径>`；在空的新目录复现实验可用 `git clone --branch <标签> <仓库地址> <新目录>`。撤销已发布的普通提交用 `git revert <提交号>`，验证后再推送。
