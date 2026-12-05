"""Verify new artifacts and export small derived reports, never raw data."""
import ast
import csv
import importlib.metadata
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from audit_whu import OUT, ROOT, RAW, digest
from prepare_review import read_ply


def main():
    windows = Path('/mnt/e/codex/Projects/Research/论文')
    export = windows / 'data/reports' / OUT.name
    assert not export.exists(), f'Refusing to overwrite {export}'
    scene_rows = list(csv.DictReader((OUT/'scenes.csv').open(encoding='utf-8-sig')))
    manual = list(csv.DictReader((OUT/'manual_review.csv').open(encoding='utf-8-sig')))
    judgments = ['是否包含大型铁塔','是否包含普通电线杆','是否包含导线','结构完整性','是否适合后续精细标注']
    assert len(scene_rows) == 86 and len(manual) == 35
    assert all(row[key] == '待核查' for row in manual for key in judgments)
    preview_electric = 0
    for row in scene_rows:
        path = RAW / row['file_name']
        assert digest(path) == row['sha256']
        if int(row['electric_points']) == 0:
            continue
        h5_id = row['h5_id']
        points = read_ply(OUT/'pointclouds'/(h5_id+'.ply'))
        ids = points['source_index'].astype(np.int64)
        assert len(ids) == len(np.unique(ids)) and ids.max() < int(row['point_count'])
        with h5py.File(path,'r') as f:
            labels = f[row['semantic_field']][:]
            assert np.array_equal(labels[ids], points['semantic_code'])
            selected = np.sort(np.random.default_rng(0).choice(len(points), min(32,len(points)), replace=False))
            chosen_ids = ids[selected]
            order = np.argsort(chosen_ids)
            raw_xyz = f[row['coordinate_field']][chosen_ids[order]]
        meta = json.loads((OUT/'scene_metadata'/(h5_id+'.json')).read_text())
        shown_xyz = np.column_stack([points[k][selected[order]] for k in ['x','y','z']])
        assert np.allclose(shown_xyz, raw_xyz-np.asarray(meta['coordinate_offset']), atol=1e-4, rtol=0)
        count = int((points['is_electric'] == 1).sum())
        assert count == int(row['electric_points'])
        preview_electric += count
        with Image.open(OUT/'figures'/(h5_id+'.png')) as image:
            assert image.width >= 1200 and image.height >= 900
            image.verify()
    assert preview_electric == 754472
    reference_packages = json.loads((ROOT/'experiments/repository_replacement_2026-10-17/packages_after.json').read_text())
    current_packages = {d.metadata['Name']:d.version for d in importlib.metadata.distributions()}
    assert current_packages == reference_packages
    execution = json.loads((ROOT/'experiments/repository_replacement_2026-10-17/replacement_execution.json').read_text())
    for row in execution['parent_files']:
        assert digest(Path(row['path'])) == row['sha256']
    env = dict(os.environ,GIT_OPTIONAL_LOCKS='0')
    repo = ROOT/'code/randla_net_baseline/upstream'
    assert not subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--ignored'],env=env).strip()
    source = Path(__file__).resolve().parent
    scripts = OUT/'scripts'
    scripts.mkdir()
    for name in ['audit_whu.py','prepare_review.py','write_report.py','finalize.py']:
        ast.parse((source/name).read_text())
        shutil.copy2(source/name,scripts/name)
    final = {'completed_utc':datetime.now(timezone.utc).isoformat(), 'status':'passed',
        'raw_files_sha256_checked':86, 'raw_h5_modified':False,
        'source_index_and_semantic_values_verified_for_all_preview_points':True,
        'translated_xyz_spotcheck_per_file':32, 'total_electric_points_retained':preview_electric,
        'png_integrity_checked':35, 'manual_review_rows':35,
        'manual_judgments_all_pending':True, 'package_versions_unchanged':True,
        'installed_package_count':len(current_packages), 'legacy_baseline_files_unchanged':6,
        'upstream_clean':True, 'dependencies_installed':False,
        'training_or_optimizer_update_executed':False, 'experiment_plan_status':'awaiting_user_confirmation',
        'primary_manual_review_working_copy':'E:/codex/Projects/Research/论文/data/reports/'+OUT.name+'/manual_review.csv',
        'images_visually_reviewed':['0814.png (dense)','0050.png (sparse), after axis-layout correction'],
        'scripts_sha256':{p.name:digest(p) for p in scripts.iterdir()}}
    (OUT/'final_verification.json').write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n')
    files = [p for p in OUT.rglob('*') if p.is_file()]
    manifest = {str(p.relative_to(OUT)):digest(p) for p in files}
    (OUT/'output_checksums.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    shutil.copytree(OUT,export)
    for p in OUT.rglob('*'):
        if p.is_file():
            assert digest(p) == digest(export/p.relative_to(OUT))
    print(json.dumps(final,ensure_ascii=False,indent=2),flush=True)
    print('Derived report export verified:',export,flush=True)
    print('Total derived bytes:',sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()),flush=True)


if __name__ == '__main__':
    main()
