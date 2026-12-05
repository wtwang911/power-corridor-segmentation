"""Read-only WHU rescan; all derived outputs go to a new report directory."""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

ROOT = Path('/home/wwt/projects/power-corridor')
RAW = ROOT / 'data/raw/whu_als/whu3d-dataset-wo-test-label/als/h5'
OUT = ROOT / 'data/reports/whu_als_recheck_2026-10-17'
LABELS = {100500: 'vehicle', 100600: 'non_vehicle', 200000: 'bridge',
          200101: 'building', 200200: 'water', 200301: 'tree',
          200400: 'vegetation', 200500: 'low_vegetation', 200601: 'light',
          200700: 'electric', 200800: 'ground', 200900: 'others'}
SOURCE = 'https://whu3d.com/dataset/docs/whu-3d/en/dataset/WHU-ALS-Dataset.html'
ELECTRIC = 200700
CHUNK = 262144
PLY_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                      ('source_index', '<u4'), ('semantic_code', '<i4'),
                      ('is_electric', 'u1'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_csv(name, rows, fields=None):
    fields = fields or list(rows[0])
    with (OUT / name).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inspect_schema(f):
    datasets = {}
    def collect(name, obj):
        if isinstance(obj, h5py.Dataset):
            datasets[name] = obj
    f.visititems(collect)
    coords = [k for k, d in datasets.items()
              if d.ndim == 2 and d.shape[1] == 3 and np.issubdtype(d.dtype, np.floating)]
    semantics = [k for k, d in datasets.items()
                 if d.ndim == 1 and np.issubdtype(d.dtype, np.integer)
                 and any(s in k.lower() for s in ['semantic', 'class', 'label'])]
    if len(coords) != 1 or len(semantics) != 1:
        raise ValueError(f'Ambiguous fields: coordinates={coords}, semantics={semantics}')
    n = datasets[coords[0]].shape[0]
    if datasets[semantics[0]].shape != (n,):
        raise ValueError('Coordinate and semantic lengths differ')
    info = {k: {'shape': list(d.shape), 'dtype': str(d.dtype), 'chunks': d.chunks,
                'compression': d.compression, 'attributes': dict(d.attrs)}
            for k, d in datasets.items()}
    return coords[0], semantics[0], n, info


def write_ply(h5_id, electric_xyz, electric_ids, context_xyz, context_ids, context_labels, bounds):
    xyz = np.concatenate([electric_xyz, context_xyz])
    ids = np.concatenate([electric_ids, context_ids])
    labels = np.concatenate([np.full(len(electric_xyz), ELECTRIC), context_labels])
    assert len(ids) == len(np.unique(ids)) and ids.max(initial=0) < 2**32
    assert np.isin(labels, list(LABELS)).all()
    offset = (np.asarray(bounds[:3]) + np.asarray(bounds[3:])) / 2
    points = np.empty(len(xyz), dtype=PLY_DTYPE)
    for col, key in enumerate(['x', 'y', 'z']):
        points[key] = xyz[:, col] - offset[col]
    points['source_index'], points['semantic_code'] = ids, labels
    points['is_electric'] = labels == ELECTRIC
    for key, color in zip(['red', 'green', 'blue'], [244, 112, 32]):
        points[key] = np.where(points['is_electric'], color, 165)
    header = '\n'.join([
        'ply', 'format binary_little_endian 1.0',
        'comment Electric is a mixed source class; no subtype inferred',
        'comment source_h5 ' + h5_id + '.h5',
        'comment coordinate_offset ' + ' '.join(format(float(v), '.17g') for v in offset),
        'comment source_index is zero-based; translated display coordinates use float32',
        f'element vertex {len(points)}', 'property float x', 'property float y', 'property float z',
        'property uint source_index', 'property int semantic_code', 'property uchar is_electric',
        'property uchar red', 'property uchar green', 'property uchar blue', 'end_header', ''])
    with (OUT / 'pointclouds' / f'{h5_id}.ply').open('xb') as stream:
        stream.write(header.encode('ascii'))
        stream.write(points.tobytes())
    metadata = {
        'h5_id': h5_id, 'source_h5': str(RAW / (h5_id + '.h5')),
        'coordinate_offset': offset.tolist(), 'display_dtype': 'translated float32, original unchanged',
        'point_count': len(points), 'electric_points_in_preview': len(electric_xyz),
        'context_points_in_preview': len(context_xyz),
        'electric_sampling': 'all finite Electric points retained',
        'context_sampling': 'uniform sample of at most 10000 raw rows; keep known non-Electric finite points',
        'context_seed': 20261017 + int(h5_id), 'raw_point_index_property': 'source_index, zero-based',
        'class_meaning': 'mixed Electric only; tower/pole/wire judgments require human review',
        'crs_and_unit': 'unverified; axes are native coordinate units'}
    (OUT / 'scene_metadata' / f'{h5_id}.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return len(points)


def scan():
    assert os.environ.get('WSL_DISTRO_NAME') == 'Ubuntu-24.04'
    assert not OUT.exists(), f'Refusing to overwrite {OUT}'
    paths = sorted(RAW.glob('*.h5'))
    assert len(paths) == 86
    OUT.mkdir()
    for name in ['pointclouds', 'scene_metadata', 'figures']:
        (OUT / name).mkdir()
    prior = {r['file']: r['sha256'] for r in csv.DictReader(
        (ROOT / 'data/manifests/whu_h5_copy_2026-10-17.csv').open())}
    scenes, classes, schemas = [], [], {}
    total_counts = Counter()
    for position, path in enumerate(paths, 1):
        before = digest(path)
        row = {'h5_id': path.stem, 'file_name': path.name, 'source_h5': str(path),
               'file_bytes': path.stat().st_size, 'sha256': before, 'point_count': 0,
               'coordinate_field': '', 'semantic_field': '', 'min_x': '', 'min_y': '', 'min_z': '',
               'max_x': '', 'max_y': '', 'max_z': '', 'nonfinite_coordinate_rows': 0,
               'electric_points': 0, 'electric_percent': 0., 'unknown_label_points': 0,
               'label_values': '', 'empty': False, 'read_error': '', 'preview_points': 0,
               'raw_unchanged': False, 'matches_previous_raw_hash': before == prior.get(path.name)}
        counts = Counter()
        ex, ei, cx, ci, cl = [], [], [], [], []
        try:
            with h5py.File(path, 'r') as f:
                ckey, lkey, n, info = inspect_schema(f)
                schemas[path.name] = {'datasets': info, 'root_attributes': dict(f.attrs)}
                row.update(point_count=n, coordinate_field=ckey, semantic_field=lkey, empty=n == 0)
                samples = np.sort(np.random.default_rng(20261017 + int(path.stem)).choice(
                    n, min(n, 10000), replace=False))
                lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
                for start in range(0, n, CHUNK):
                    end = min(n, start + CHUNK)
                    xyz, labels = np.asarray(f[ckey][start:end]), np.asarray(f[lkey][start:end])
                    finite = np.isfinite(xyz).all(axis=1)
                    row['nonfinite_coordinate_rows'] += int((~finite).sum())
                    if finite.any():
                        lo = np.minimum(lo, xyz[finite].min(axis=0))
                        hi = np.maximum(hi, xyz[finite].max(axis=0))
                    codes, nums = np.unique(labels, return_counts=True)
                    counts.update({int(k): int(v) for k, v in zip(codes, nums)})
                    mask = (labels == ELECTRIC) & finite
                    if mask.any():
                        ex.append(xyz[mask])
                        ei.append(np.flatnonzero(mask) + start)
                    selected = samples[np.searchsorted(samples, start):np.searchsorted(samples, end)]
                    local = selected - start
                    keep = (labels[local] != ELECTRIC) & np.isin(labels[local], list(LABELS)) & finite[local]
                    if keep.any():
                        cx.append(xyz[local[keep]])
                        ci.append(selected[keep])
                        cl.append(labels[local[keep]])
                assert sum(counts.values()) == n
                bounds = [*lo.tolist(), *hi.tolist()]
                if n and np.isfinite(bounds).all():
                    row.update(dict(zip(['min_x', 'min_y', 'min_z', 'max_x', 'max_y', 'max_z'], bounds)))
                row['electric_points'] = counts[ELECTRIC]
                row['electric_percent'] = 100 * counts[ELECTRIC] / n if n else 0
                row['unknown_label_points'] = sum(v for k, v in counts.items() if k not in LABELS)
                row['label_values'] = ';'.join(str(k) for k in sorted(counts))
                for code, count in sorted(counts.items()):
                    classes.append({'h5_id': path.stem, 'file_name': path.name, 'raw_label': str(code),
                                    'semantic_class': LABELS.get(code, 'UNKNOWN_UNVERIFIED'),
                                    'point_count': count, 'percent_of_scene': 100 * count / n})
                if ex:
                    def concat(items, shape, dtype):
                        return np.concatenate(items) if items else np.empty(shape, dtype=dtype)
                    row['preview_points'] = write_ply(path.stem, np.concatenate(ex), np.concatenate(ei),
                        concat(cx, (0, 3), np.float64), concat(ci, (0,), np.int64),
                        concat(cl, (0,), np.int64), bounds)
                total_counts.update(counts)
        except Exception as exc:
            row['read_error'] = type(exc).__name__ + ': ' + str(exc)
        row['raw_unchanged'] = digest(path) == before
        scenes.append(row)
        print(f'[{position:02}/86] {path.name}: N={row["point_count"]}, Electric={row["electric_points"]}, '
              f'error={row["read_error"] or "none"}', flush=True)
    write_csv('scenes.csv', scenes)
    write_csv('scene_class_counts.csv', classes)
    positive = [r for r in scenes if r['electric_points'] > 0]
    write_csv('electric_scenes.csv', positive)
    total = sum(total_counts.values())
    write_csv('global_class_counts.csv', [
        {'raw_label': str(k), 'semantic_class': LABELS.get(k, 'UNKNOWN_UNVERIFIED'), 'point_count': v,
         'percent_of_all_points': 100 * v / total,
         'h5_file_count': sum(str(k) in r['label_values'].split(';') for r in scenes)}
        for k, v in sorted(total_counts.items())])
    groups = defaultdict(list)
    for r in scenes:
        groups[r['sha256']].append(r['file_name'])
    duplicates = [{'sha256': h, 'file_names': ';'.join(names), 'file_count': len(names)}
                  for h, names in groups.items() if len(names) > 1]
    write_csv('duplicate_files.csv', duplicates, ['sha256', 'file_names', 'file_count'])
    (OUT / 'schemas.json').write_text(json.dumps(schemas, ensure_ascii=False, indent=2, default=str) + '\n')
    summary = {'completed_utc': datetime.now(timezone.utc).isoformat(), 'raw_directory': str(RAW),
        'file_count': len(scenes), 'total_points': total, 'electric_label_code': ELECTRIC,
        'electric_points': total_counts[ELECTRIC], 'electric_percent': 100 * total_counts[ELECTRIC] / total,
        'electric_scene_count': len(positive),
        'unknown_label_counts': {str(k): v for k, v in total_counts.items() if k not in LABELS},
        'empty_files': [r['file_name'] for r in scenes if r['empty']],
        'read_errors': {r['file_name']: r['read_error'] for r in scenes if r['read_error']},
        'nonfinite_coordinate_rows': sum(r['nonfinite_coordinate_rows'] for r in scenes),
        'byte_duplicate_groups': duplicates,
        'all_raw_hashes_unchanged': all(r['raw_unchanged'] for r in scenes),
        'all_raw_hashes_match_previous_manifest': all(r['matches_previous_raw_hash'] for r in scenes),
        'official_label_source': SOURCE, 'label_reference': {str(k): v for k, v in LABELS.items()},
        'class_names_source': 'Official table; numeric codes/counts independently scanned, no old mapping imported',
        'raw_open_mode': 'r', 'h5_attributes_contain_class_names': False,
        'script_sha256': digest(Path(__file__))}
    (OUT / 'scan_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    assert not summary['read_errors'] and summary['all_raw_hashes_unchanged']
    assert total == sum(r['point_count'] for r in scenes)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    scan()
