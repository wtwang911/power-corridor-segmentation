import csv
import subprocess
import sys
import tempfile
from pathlib import Path
from audit_whu_annotations import read

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); data=root/'data'; data.mkdir()
    raw='X Y Z label linearity orig_idx\n0 0 0 1 0.5 10\n1 0 0 2 0.6 11\n2 0 0 1 0.7 12\n'
    (data/'1116_electric.txt').write_text(raw)
    (data/'1116_line.txt').write_text('0 0 0 1 0.5 10\n')
    (data/'1116_background.txt').write_text('0 0 0 1 0.5 10\n')
    (data/'1116_ignore.txt').write_text('2 0 0 1 0.7 12\n')
    rows,errors=read(data/'1116_electric.txt'); assert len(rows)==3 and not errors
    malformed=root/'bad.txt'; malformed.write_text('0 0 0 nan nan nan 1 0.5 10\n')
    assert read(malformed)[1][0]['reason']=='invalid orig_idx in column 6'
    manifest=root/'manifest.csv'; fields=['scene','orig_idx','x','y','z','review_status','confirmed_class']
    with manifest.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([
            dict(scene='1116',orig_idx='10',x='0',y='0',z='0',review_status='confirmed',confirmed_class='255'),
            dict(scene='1116',orig_idx='11',x='1',y='0',z='0',review_status='pending',confirmed_class='1')])
    script=Path(__file__).with_name('apply_manual_decisions.py'); output=root/'out'
    subprocess.run([sys.executable,str(script),str(data),str(manifest),str(output)],check=True)
    assert (data/'1116_electric.txt').read_text()==raw
    assert not (output/'1116_line.txt').read_text() and not (output/'1116_background.txt').read_text()
    assert {r['idx'] for r in read(output/'1116_ignore.txt')[0]}=={10,12}
    assert not (output/'1116_tower.txt').exists()
    assert subprocess.run([sys.executable,str(script),str(data),str(manifest),str(output)],capture_output=True).returncode != 0
    print('self-check passed: confirmed overlap, pending point, ignore separation, source protection, overwrite refusal, invalid index')
