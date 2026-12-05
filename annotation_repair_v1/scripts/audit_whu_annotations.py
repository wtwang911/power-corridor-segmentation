#!/usr/bin/env python3
"""Read-only index audit; results are written to a new output directory."""
import argparse
import collections
import csv
import hashlib
import math
import shutil
from pathlib import Path

SCENES = ('1116', '2421', '2428', '4317', '4725', '5828')

def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)

def read(path):
    records, errors = [], []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        parts = line.split()
        if number == 1 and parts[:3] == ['X', 'Y', 'Z']:
            continue
        try:
            if len(parts) not in (6, 9): raise ValueError('unexpected column count')
            nums = [float(v) for v in parts]
            if not all(math.isfinite(v) for v in nums[:3]): raise ValueError('invalid XYZ')
            value = nums[5]
            idx = int(value) if math.isfinite(value) and value >= 0 and value.is_integer() else None
            if idx is None: errors.append(dict(file=path.name, line=number, reason='invalid orig_idx in column 6', raw=line))
            elif not all(math.isfinite(v) for v in nums[3:5]): errors.append(dict(file=path.name, line=number, reason='invalid original attribute in column 4 or 5', raw=line))
            records.append(dict(idx=idx, xyz=tuple(nums[:3]), nums=nums, raw=line, line=number))
        except ValueError as e:
            errors.append(dict(file=path.name, line=number, reason=str(e), raw=line))
    return records, errors

def main():
    p = argparse.ArgumentParser()
    p.add_argument('data', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); data = a.data.resolve(); out = a.output.resolve()
    if out.exists(): p.error('output already exists; choose a new directory to prevent overwriting results')
    if data == out or data in out.parents: p.error('output must be outside the input directory')
    for name in ('reports','candidate_points','original_hashes'): (out/name).mkdir(parents=True, exist_ok=True)
    files = sorted(data.glob('*.txt'))
    hashes = [(f, hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
    (out/'original_hashes'/'sha256_before.txt').write_text(''.join(f'{h}  {f}\n' for f,h in hashes), encoding='utf-8')
    inventory=[]
    for f in files:
        lines=f.read_text(encoding='utf-8-sig').splitlines()
        inventory.append(dict(file=f.name,bytes=f.stat().st_size,lines=len(lines),column_counts=str(dict(collections.Counter(len(line.split()) for line in lines))),header=lines[0] if lines and lines[0].split()[:3]==['X','Y','Z'] else '',encoding='UTF-8 compatible',delimiter='whitespace'))
    write_csv(out/'reports'/'file_inventory.csv',list(inventory[0]),inventory)
    summary=[]; missing_rows=[]; overlaps=[]; invalid=[]; reviews=[]; details=[]
    for scene in SCENES:
        original = data/f'{scene}_electric.txt'
        if not original.exists(): raise FileNotFoundError(original)
        records, errs = read(original); invalid.extend(errs)
        byidx=collections.defaultdict(list)
        for r in records:
            if r['idx'] is not None: byidx[r['idx']].append(r)
        cats={}; category_files=sorted(data.glob(f'{scene}_*.txt'))
        for f in category_files:
            if f == original: continue
            cat=f.stem[len(scene)+1:].replace('backgroud','background')
            if cat not in ('tower','line','background','ignore','other_electric'): continue
            if cat in cats: raise ValueError(f'duplicate category {scene} {cat}')
            cats[cat], errs=read(f); invalid.extend(errs)
        owners=collections.defaultdict(set); duplicates={}; outside=[]; mismatches=[]
        for cat, rows in cats.items():
            count=collections.Counter(r['idx'] for r in rows if r['idx'] is not None)
            duplicates[cat]=sum(n-1 for n in count.values() if n>1)
            for r in rows:
                idx=r['idx']
                if idx is None: continue
                owners[idx].add(cat)
                if idx not in byidx: outside.append((cat,idx,r['line']))
                elif not any(all(abs(x-y)<=0.00011 for x,y in zip(r['xyz'], q['xyz'])) for q in byidx[idx]): mismatches.append((cat,idx,r['line'],r['xyz'],byidx[idx][0]['xyz']))
        missing=sorted(set(byidx)-set(owners)); overlap=sorted(i for i,c in owners.items() if len(c)>1)
        directory=out/'candidate_points'/scene; directory.mkdir()
        def save_points(name, indices):
            (directory/name).write_text(''.join(byidx[i][0]['raw']+'\n' for i in indices if i in byidx), encoding='utf-8')
        save_points(f'{scene}_missing_candidate.txt',missing)
        save_points(f'{scene}_overlap_review.txt',overlap)
        if scene=='4725': save_points('4725_tower_recovery_candidate.txt',missing)
        for i in missing+overlap:
            if i not in byidx: continue
            r=byidx[i][0]; candidate={'2428':'line','4317':'tower','4725':'tower'}.get(scene,'') if i in missing else ''
            item=dict(scene=scene,orig_idx=i,x=r['xyz'][0],y=r['xyz'][1],z=r['xyz'][2],candidate_class=candidate,source_pre_label=r['nums'][3],reason='missing' if i in missing else 'overlap: '+','.join(sorted(owners[i])),review_status='pending',confirmed_class='')
            reviews.append(item)
            if i in missing: missing_rows.append(item)
            else: overlaps.append(item)
        summary.append(dict(scene=scene,original_rows=len(records),original_valid_unique=len(byidx),original_duplicate_indices=sum(len(v)-1 for v in byidx.values()), category_counts='; '.join(f'{k}:{len(v)}' for k,v in cats.items()),ignore_rows=len(cats.get('ignore',[])),ignore_unique=len({r['idx'] for r in cats.get('ignore',[]) if r['idx'] is not None}),ignore_ratio=(len({r['idx'] for r in cats.get('ignore',[]) if r['idx'] is not None})/len(byidx) if byidx else 0),missing=len(missing),overlap=len(overlap),within_file_duplicates=sum(duplicates.values()),outside_rows=len(outside),xyz_mismatch_rows=len(mismatches),invalid_records=sum(1 for e in invalid if e['file'].startswith(scene+'_'))))
        details.append(f'## {scene}\n\n原始有效索引重复：{[i for i,v in byidx.items() if len(v)>1]}；文件内重复：{duplicates}；越界记录：{outside}；坐标不一致记录（容差 0.00011）：{mismatches}\n')
        if scene in ('2428','4317'):
            i,j=(1382,1383) if scene=='2428' else (23,24)
            if i in byidx and j in byidx:
                x,y=byidx[i][0]['xyz'],byidx[j][0]['xyz']; details.append(f'索引 {i} {x} 与 {j} {y} 的距离：{math.dist(x,y):.8f}；索引 {j} 的类别：{sorted(owners[j])}。\n')
        if scene=='4725' and missing:
            xyz=[byidx[i][0]['xyz'] for i in missing]; details.append(f'4725 候选范围 XYZ：{[(min(v[k] for v in xyz), max(v[k] for v in xyz)) for k in range(3)]}；预分类分布：{dict(collections.Counter(byidx[i][0]["nums"][3] for i in missing))}。\n')
            try:
                import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
                fig,axes=plt.subplots(1,3,figsize=(15,5))
                for ax,(x,y),label in zip(axes,[(0,1),(0,2),(1,2)],['XY','XZ','YZ']):
                    ax.scatter([v[x] for v in xyz],[v[y] for v in xyz],s=1); ax.set_title(label); ax.set_aspect('equal',adjustable='box')
                fig.tight_layout(); fig.savefig(directory/'4725_projections.png',dpi=180); plt.close(fig)
            except ImportError: details.append('未生成投影图：未安装 matplotlib。\n')
        if scene=='5828':
            for f in (original,data/'5828_ignore.txt'):
                rs,_=read(f)
                for r in rs:
                    if r['idx'] is None:
                        matches=[i for i,vals in byidx.items() if any(v['xyz']==r['xyz'] and v['nums'][3:6]==r['nums'][6:9] for v in vals)]
                        details.append(f'{f.name} 第 {r["line"]} 行：第 7–9 列与原始有效记录的属性和索引匹配 {matches}；原始行保留在异常记录表。\n')
    for e in invalid:
        parts=e['raw'].split(); scene=e['file'].split('_')[0]
        reviews.append(dict(scene=scene,orig_idx='',x=parts[0] if len(parts)>0 else '',y=parts[1] if len(parts)>1 else '',z=parts[2] if len(parts)>2 else '',candidate_class='',source_pre_label='',reason=f'invalid record: {e["file"]} line {e["line"]}: {e["reason"]}',review_status='pending',confirmed_class=''))
    fields=['scene','orig_idx','x','y','z','candidate_class','source_pre_label','reason','review_status','confirmed_class']
    write_csv(out/'manual_review_manifest.csv',fields,reviews)
    write_csv(out/'reports'/'missing_points_report.csv',fields,missing_rows)
    write_csv(out/'reports'/'overlap_report.csv',fields,overlaps)
    write_csv(out/'reports'/'invalid_records_report.csv',['file','line','reason','raw'],invalid)
    write_csv(out/'reports'/'audit_summary.csv',list(summary[0]),summary)
    typo=data/'5828_backgroud.txt'
    if typo.exists(): shutil.copyfile(typo,out/'candidate_points'/'5828'/'5828_background.txt')
    after=[(f,hashlib.sha256(f.read_bytes()).hexdigest()) for f,_ in hashes]
    (out/'original_hashes'/'sha256_after.txt').write_text(''.join(f'{h}  {f}\n' for f,h in after),encoding='utf-8')
    report='# WHU-ALS 索引核查\n\n事实：原始文件未被修改：'+str(hashes==after)+'。第六列作为 orig_idx；坐标比较绝对容差 0.00011，适应导出精度。统计见 audit_summary.csv，异常行见 invalid_records_report.csv。候选文件保留原始行，不代表真值。\n\n'+'\n'.join(details)+'\n## 人工确认\n\n所有遗漏及交叉索引在 manual_review_manifest.csv 中为 pending；4725 杆塔、2428 导线、4317 杆塔仅为候选。5828 的错位行与有效记录匹配并不证明其导出成因，需保留并人工复核。索引完整性不代表语义准确。\n'
    (out/'reports'/'audit_report.md').write_text(report,encoding='utf-8')
    (out/'operation_log.md').write_text(f'输入：{data}\n输出：{out}\n步骤：读取 TXT 并计算操作前哈希；检查索引、坐标和异常；导出候选、清单、报告与规范命名副本；计算操作后哈希。未修改输入。\n',encoding='utf-8')
    if hashes != after: raise RuntimeError('input hashes changed during audit')
    print('\n'.join(str(s) for s in summary))

if __name__ == '__main__': main()
