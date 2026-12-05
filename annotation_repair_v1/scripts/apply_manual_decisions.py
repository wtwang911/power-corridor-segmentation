#!/usr/bin/env python3
"""Apply confirmed decisions to new copies, never the source files."""
import argparse
import collections
import csv
import shutil
from pathlib import Path
from audit_whu_annotations import read

CLASSES={'0':'background','1':'tower','2':'line','3':'other_electric','255':'ignore'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('data',type=Path); p.add_argument('manifest',type=Path); p.add_argument('output',type=Path)
    a=p.parse_args(); data=a.data.resolve(); out=a.output.resolve()
    if out.exists() or data==out or data in out.parents: p.error('output must be a new directory outside input')
    with a.manifest.open(encoding='utf-8-sig',newline='') as f: decisions=list(csv.DictReader(f))
    confirmed=[d for d in decisions if d['review_status'].strip()=='confirmed']
    if not confirmed: p.error('no confirmed decisions')
    grouped=collections.defaultdict(dict)
    for d in confirmed:
        scene=d['scene']; value=d['confirmed_class'].strip()
        if scene not in ('1116','2421','2428','4317','4725','5828') or value not in CLASSES: p.error(f'invalid scene or class: {scene} {value}')
        try: idx=int(d['orig_idx'])
        except ValueError: p.error('confirmed orig_idx must be an integer')
        if idx in grouped[scene]: p.error(f'duplicate confirmed decision: {scene} {idx}')
        grouped[scene][idx]=CLASSES[value]
    prepared={}
    for scene, chosen in grouped.items():
        original,errors=read(data/f'{scene}_electric.txt')
        if errors: p.error(f'{scene} original has invalid records; resolve explicitly before applying decisions')
        originals={r['idx']:r for r in original}
        if len(originals)!=len(original): p.error(f'{scene} has duplicate original indices')
        files={}; owners=collections.defaultdict(set)
        for f in data.glob(f'{scene}_*.txt'):
            cat=f.stem[len(scene)+1:].replace('backgroud','background')
            if cat not in CLASSES.values(): continue
            if cat in files: p.error(f'duplicate category {scene} {cat}')
            rows,errors=read(f)
            if errors or len({r['idx'] for r in rows}) != len(rows): p.error(f'{f.name} has invalid or duplicate records')
            for r in rows:
                if r['idx'] not in originals or any(abs(x-y)>0.00011 for x,y in zip(r['xyz'],originals[r['idx']]['xyz'])): p.error(f'{f.name}: index or coordinate mismatch')
                owners[r['idx']].add(cat)
            files[cat]=(f,rows)
        for idx,cat in chosen.items():
            if idx not in originals: p.error(f'{scene} {idx} not in original')
            d=next(d for d in confirmed if d['scene']==scene and int(d['orig_idx'])==idx)
            if any(abs(float(d[k])-v)>0.00011 for k,v in zip(('x','y','z'),originals[idx]['xyz'])): p.error(f'{scene} {idx} manifest coordinate mismatch')
        prepared[scene]=(originals,files,chosen)
    out.mkdir(parents=True)
    for f in data.glob('*.txt'): shutil.copy2(f,out/f.name)
    for scene,(originals,files,chosen) in prepared.items():
        for cat in set(files)|set(chosen.values()):
            source,rows=files.get(cat,(None,[]))
            target=out/(source.name if source else f'{scene}_{cat}.txt')
            kept=[r['raw'] for r in rows if r['idx'] not in chosen]
            kept.extend(originals[i]['raw'] for i,c in chosen.items() if c==cat)
            target.write_text(''.join(line+'\n' for line in kept),encoding='utf-8')
    shutil.copy2(a.manifest,out/'applied_manifest.csv')
    (out/'operation_log.txt').write_text(f'Input: {data}\nManifest: {a.manifest.resolve()}\nApplied {len(confirmed)} confirmed decisions to copies. Pending decisions remain unchanged. Ignore is a separate file.\n',encoding='utf-8')
    print(f'Applied {len(confirmed)} decisions to {out}')

if __name__=='__main__': main()
