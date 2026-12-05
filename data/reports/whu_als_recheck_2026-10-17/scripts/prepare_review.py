"""Recompute overlap/groups and render derived previews. No model execution."""
import csv
import hashlib
import html
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_whu import OUT, ROOT, RAW, PLY_DTYPE, digest, write_csv


def rows(name):
    return list(csv.DictReader((OUT / name).open(encoding='utf-8-sig')))


def unique_xyz(xyz, step):
    xyz = np.array(xyz, dtype=np.float64, copy=True)
    xyz[xyz == 0] = 0  # Canonicalize negative zero before exact comparison.
    kind = '<f8'
    if step:
        xyz = np.rint(xyz / step).astype('<i8')
        kind = '<i8'
    structured = np.ascontiguousarray(xyz).view(np.dtype([('x', kind), ('y', kind), ('z', kind)])).reshape(-1)
    return np.unique(structured, return_index=True)


def overlap_and_split(scenes):
    parent = {r['h5_id']: r['h5_id'] for r in scenes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    pairs = []
    for i, a in enumerate(scenes):
        for b in scenes[i+1:]:
            lower = np.maximum([float(a['min_'+c]) for c in 'xyz'], [float(b['min_'+c]) for c in 'xyz'])
            upper = np.minimum([float(a['max_'+c]) for c in 'xyz'], [float(b['max_'+c]) for c in 'xyz'])
            overlap = upper - lower
            # One native coordinate unit buffer; require overlap in the other XY direction.
            joined = (overlap[0] > 0 and overlap[1] >= -1) or (overlap[1] > 0 and overlap[0] >= -1)
            if joined:
                parent[find(b['h5_id'])] = find(a['h5_id'])
            if overlap[0] > 0 and overlap[1] > 0:
                pairs.append({'h5_a': a['h5_id'], 'h5_b': b['h5_id'],
                              'overlap_x': overlap[0], 'overlap_y': overlap[1],
                              'overlap_z': max(0., overlap[2]), 'xy_overlap_area': overlap[0]*overlap[1]})
    point_pairs = []
    for pair in pairs:
        aid, bid = pair['h5_a'], pair['h5_b']
        data = []
        for h5_id in [aid, bid]:
            with h5py.File(RAW / (h5_id+'.h5'), 'r') as f:
                row = next(r for r in scenes if r['h5_id'] == h5_id)
                data.append((f[row['coordinate_field']][:], f[row['semantic_field']][:]))
        for step in [0., .001]:
            ka, ia = unique_xyz(data[0][0], step)
            kb, ib = unique_xyz(data[1][0], step)
            _, ma, mb = np.intersect1d(ka, kb, assume_unique=True, return_indices=True)
            agree = int((data[0][1][ia[ma]] == data[1][1][ib[mb]]).sum())
            point_pairs.append({'h5_a': aid, 'h5_b': bid, 'quantization_step_native_units': step,
                'unique_xyz_a': len(ka), 'unique_xyz_b': len(kb), 'matched_unique_xyz': len(ma),
                'matched_fraction_smaller_unique_set': len(ma)/min(len(ka), len(kb)),
                'matched_fraction_smaller_raw_file': len(ma)/min(len(data[0][0]), len(data[1][0])),
                'representative_label_agreements': agree, 'representative_label_disagreements': len(ma)-agree,
                'label_comparison_rule': 'first original row per unique coordinate/bin; not a label correction'})
            print('Coordinate match', aid, bid, 'step', step, 'matched', len(ma), flush=True)
        del data
    write_csv('bbox_overlaps.csv', pairs, ['h5_a','h5_b','overlap_x','overlap_y','overlap_z','xy_overlap_area'])
    write_csv('cross_file_coordinate_matches.csv', point_pairs,
              list(point_pairs[0]) if point_pairs else ['h5_a','h5_b','matched_unique_xyz'])
    groups = {}
    for r in scenes:
        groups.setdefault(find(r['h5_id']), []).append(r['h5_id'])
    group_ids = {name: f'RG{i:03}' for i, names in enumerate(sorted(groups.values()), 1) for name in names}
    old = ROOT / 'data/reports/whu_als_audit/split_proposal.csv'
    proposal = {r['scene_id']: r['proposed_split'] for r in csv.DictReader(old.open(encoding='utf-8-sig'))}
    assert set(proposal) == set(parent)
    for names in groups.values():
        assert len({proposal[n] for n in names}) == 1, f'Old candidate crosses recomputed group: {names}'
    candidates = [{'h5_id': r['h5_id'], 'file_name': r['file_name'], 'source_h5': r['source_h5'],
        'sha256': r['sha256'], 'spatial_group_id': group_ids[r['h5_id']],
        'proposed_split': proposal[r['h5_id']], 'point_count': int(r['point_count']),
        'electric_points': int(r['electric_points']), 'unknown_label_points': int(r['unknown_label_points']),
        'source_acquisition_scene_id': 'unverified',
        'status': 'PROPOSAL_ONLY_REQUIRES_USER_CONFIRMATION'} for r in scenes]
    write_csv('candidate_splits.csv', candidates)
    write_csv('spatial_groups.csv', [{'spatial_group_id': group_ids[names[0]], 'h5_ids': ';'.join(names),
        'file_count': len(names), 'proposed_split': proposal[names[0]],
        'rule': 'XY overlapping or edge gap <=1 native coordinate unit; other XY axis must overlap'}
        for names in sorted(groups.values())])
    counts = {}
    for split in ['train','val','test']:
        selected = [r for r in candidates if r['proposed_split'] == split]
        counts[split] = {'files': len(selected), 'points': sum(r['point_count'] for r in selected),
            'electric_files': sum(r['electric_points'] > 0 for r in selected),
            'electric_points': sum(r['electric_points'] for r in selected),
            'unknown_label_points': sum(r['unknown_label_points'] for r in selected)}
    result = {'bbox_positive_xy_pairs': len(pairs), 'coordinate_matches': point_pairs,
        'recomputed_spatial_groups': len(groups), 'candidate_split_counts': counts,
        'cross_split_group_conflicts': 0, 'old_proposal_revalidated_not_official': True,
        'cross_split_positive_xy_bbox_pairs': sum(proposal[p['h5_a']] != proposal[p['h5_b']] for p in pairs),
        'lineage_limitation': 'H5 identifiers and coordinate groups; original acquisition lineage unverified'}
    (OUT / 'spatial_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return candidates


def read_ply(path):
    with path.open('rb') as stream:
        count = None
        for _ in range(32):
            line = stream.readline().decode('ascii').strip()
            if line.startswith('element vertex '): count = int(line.split()[-1])
            if line == 'end_header': break
        else:
            raise ValueError('Invalid generated PLY header')
        points = np.fromfile(stream, dtype=PLY_DTYPE, count=count)
    assert len(points) == count
    return points


def render_and_review(scenes, candidates, write_review=True):
    positive = sorted([r for r in scenes if int(r['electric_points']) > 0],
                      key=lambda r: (-int(r['electric_points']), r['h5_id']))
    manual, cards = [], []
    for position, scene in enumerate(positive, 1):
        name = scene['h5_id']
        points = read_ply(OUT / 'pointclouds' / (name+'.ply'))
        electric = points['is_electric'] == 1
        assert int(electric.sum()) == int(scene['electric_points'])
        xyz = np.column_stack([points[k] for k in ['x','y','z']])
        fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), layout='constrained')
        specs = [(0,1,'Scene context XY',True), (0,1,'Electric mixed class XY',False),
                 (0,2,'Electric mixed class XZ',False), (1,2,'Electric mixed class YZ',False)]
        for ax, (x, y, title, context) in zip(axes.flat, specs):
            if context:
                ax.scatter(xyz[~electric,x], xyz[~electric,y], c='#bababa', s=.55, alpha=.35, linewidths=0, rasterized=True)
                ax.scatter(xyz[electric,x], xyz[electric,y], c='#ee7428', s=2.5 if electric.sum()<2000 else .55, alpha=.85, linewidths=0, rasterized=True)
            else:
                ax.scatter(xyz[electric,x], xyz[electric,y], c=xyz[electric,2], cmap='viridis',
                           s=3 if electric.sum()<2000 else .7, alpha=.8, linewidths=0, rasterized=True)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel('XYZ'[x]+' offset (native units)', fontsize=9)
            ax.set_ylabel('XYZ'[y]+' offset (native units)', fontsize=9)
            ax.set_aspect('auto')
            ax.grid(alpha=.15)
            ax.tick_params(labelsize=8)
        fig.suptitle(f'{name}.h5 | Electric {int(scene["electric_points"]):,} / {int(scene["point_count"]):,} '
                     f'({float(scene["electric_percent"]):.4f}%)', fontsize=12)
        fig.supxlabel('All Electric points retained. Axes scale independently: use PLY for metric shape. No subtype inferred.', fontsize=9)
        fig.savefig(OUT / 'figures' / (name+'.png'), dpi=140)
        plt.close(fig)
        split = next(r['proposed_split'] for r in candidates if r['h5_id'] == name)
        manual.append({'原始文件名称': scene['file_name'], 'Electric点数': int(scene['electric_points']),
            '总点数': int(scene['point_count']), 'Electric占比百分数': float(scene['electric_percent']),
            '是否包含大型铁塔': '待核查', '是否包含普通电线杆': '待核查', '是否包含导线': '待核查',
            '结构完整性': '待核查', '是否适合后续精细标注': '待核查',
            '核查依据与疑问': '', '核查人': '', '核查日期': '', '候选划分': split,
            '预览图片': f'figures/{name}.png', '三维点云': f'pointclouds/{name}.ply',
            '原始文件SHA256': scene['sha256']})
        cards.append(f'<article id="scene-{name}"><h2>{name}.h5</h2><p>Electric {int(scene["electric_points"]):,} '
            f'点 · 占 {float(scene["electric_percent"]):.4f}% · 人工判断：待核查</p>'
            f'<a href="figures/{name}.png"><img loading="lazy" src="figures/{name}.png" alt="{name} projections"></a>'
            f'<p><a href="pointclouds/{name}.ply">下载三维 PLY</a> · <a href="scene_metadata/{name}.json">来源与坐标偏移</a></p></article>')
        print(f'Preview [{position}/{len(positive)}] {name}.png', flush=True)
    if write_review:
        write_csv('manual_review.csv', manual)
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>WHU Electric 人工核查</title>'
    page += '<style>body{font:16px system-ui;margin:24px auto;max-width:1500px;padding:0 20px;background:#f5f6f8;color:#162637}h1{font-size:28px}a{color:#165ba0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:20px}article{background:white;padding:18px;border:1px solid #ddd;border-radius:8px}img{width:100%}h2{margin:0}p{line-height:1.6}</style>'
    page += '<h1>WHU-ALS Electric 人工核查</h1><p>35 个含原始 Electric 标签的 H5。按 Electric 点数降序排列；点数多不代表有大型铁塔。橙色只表示混合 Electric 类，未自动判断铁塔、电线杆或导线。</p>'
    page += '<p>先看图片，疑似结构放大检查 PLY，必要时用 source_index 回查原始 H5。所有 Electric 点均保留，灰色背景最多抽取 10,000 个点；遮挡、稀疏采样或标签遗漏不能据此判定目标不存在。</p>'
    page += '<p><a href="manual_review.csv">人工核查表 CSV</a> · <a href="README.md">数据报告与拟议实验</a></p><div class="grid">'+''.join(cards)+'</div></html>'
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    return len(positive)


def main():
    scenes = rows('scenes.csv')
    candidates = overlap_and_split(scenes)
    count = render_and_review(scenes, candidates)
    repo = ROOT / 'code/randla_net_baseline/upstream'
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    model = repo / 'network/RandLANet.py'
    baseline = {'repository': subprocess.check_output(['git','-C',str(repo),'remote','get-url','origin'],env=env,text=True).strip(),
        'commit': subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],env=env,text=True).strip(),
        'git_clean': not subprocess.check_output(['git','-C',str(repo),'status','--porcelain'],env=env).strip(),
        'model_source_sha256': digest(model), 'model_interface': 'network.RandLANet.Network(config); features B,3,N; returns dict logits B,C,N',
        'current_verified_depth':4, 'proposed_binary_num_classes':2, 'network_source_modified':False,
        'forward_backward_optimizer_executed_in_this_audit':False}
    assert baseline['commit'] == '75adeacdb796db07e69ba990c36409c5d3ee886b' and baseline['git_clean']
    for r in scenes: assert digest(RAW / r['file_name']) == r['sha256']
    (OUT / 'preparation_verification.json').write_text(json.dumps({
        'raw_h5_hashes_still_match':True, 'preview_count':count, 'manual_review_rows':count,
        'all_manual_judgments_pending':True, 'baseline':baseline,
        'all_outputs_are_new_reports':True, 'script_sha256':digest(Path(__file__))},indent=2)+'\n')
    print(json.dumps(baseline, indent=2), flush=True)


if __name__ == '__main__':
    main()
