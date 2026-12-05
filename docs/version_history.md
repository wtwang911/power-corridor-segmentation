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
