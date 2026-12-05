"""V6 短周期诊断：固定已验收252块，三种监督模式共享采样与初始种子。"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import hashlib
import json
import random
import subprocess
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from dataset import PROJECT, PSEUDO, SPLITS, N_POINTS, load_train_scene, make_inputs, make_supervision
from losses import weighted_cross_entropy, self_check as loss_check
from evaluate import prepare_validation, evaluate, self_check as eval_check

PILOT = PROJECT / 'data/processed/sampling_v6/20261205_204923_312901'
PILOT_CONFIG = PROJECT / 'experiments/randla_v6/sampling_pilot/20261205_204923_312901/config.json'
UPSTREAM = PROJECT / 'code/randla_net_baseline/upstream'
EXPECTED_PSEUDO = PROJECT / 'data/processed/pseudo_labels_v5_1/from_v5_20261205_201658_560350'
SEED = 42


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_blocks():
    assert PSEUDO.resolve() == EXPECTED_PSEUDO.resolve(), '必须使用V5.1'
    manifest_path = SPLITS / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    scenes = manifest['splits']['train']
    assert len(scenes) == 21 and len(set(scenes)) == 21
    assert not set(scenes) & (set(manifest['splits']['val']) | set(manifest['splits']['test']))
    pilot = json.loads(PILOT_CONFIG.read_text())
    assert Path(pilot['pseudo_label_directory']).resolve() == PSEUDO.resolve()
    assert Path(pilot['sample_directory']).resolve() == PILOT.resolve()
    assert pilot['split_manifest_sha256'] == sha(manifest_path)
    assert pilot['train_scenes'] == scenes
    blocks, sample_hashes = [], {}
    totals = np.zeros(4, dtype=np.int64)
    for sid in scenes:
        scene = load_train_scene(sid)
        path = PILOT / f'{sid}_samples.npz'
        sample_hashes[sid] = sha(path)
        with np.load(path, allow_pickle=False) as f:
            rows_all = f['orig_idx']
        assert rows_all.shape == (12, N_POINTS) and np.issubdtype(rows_all.dtype, np.integer)
        for i, rows in enumerate(rows_all):
            assert np.all((rows >= 0) & (rows < len(scene['xyz']))) and len(np.unique(rows)) == N_POINTS
            xyz = scene['xyz'][rows]
            block = dict(scene=sid, block=i, xyz=np.ascontiguousarray((xyz-xyz.mean(0)).astype(np.float32)),
                         labels=scene['labels'][rows], confidence=scene['confidence'][rows],
                         provenance=scene['provenance'][rows], orig_idx=rows.copy())
            # 三组都必须有有效监督，避免按模式跳过不同训练块。
            for mode in ('E1','E2','E3'):
                _, w = make_supervision(block, mode, 'cpu')
                assert w.sum().item() > 0
            totals += [np.count_nonzero(block['labels'] == c) for c in (0,1,2,255)]
            blocks.append(block)
        print(f'TRAIN {sid}: 12 blocks loaded', flush=True)
        del scene
    assert len(blocks) == 252 and totals.tolist() == [925670,40875,21263,44384], totals
    print('Fixed pilot sampling check: PASS', flush=True)
    return blocks, sample_hashes


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['E1','E2','E3'], default='E2')
    p.add_argument('--epochs', type=int, default=5)
    args = p.parse_args()
    assert 1 <= args.epochs <= 5, '当前入口仅用于1至5轮诊断'
    assert torch.cuda.is_available()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    loss_check(); eval_check()
    blocks, hashes = load_blocks()
    val = prepare_validation()
    sys.path.insert(0, str(UPSTREAM))
    from network.RandLANet import Network
    upstream_commit = subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'], text=True).strip()
    upstream_remote = subprocess.check_output(['git','-C',str(UPSTREAM),'remote','get-url','origin'], text=True).strip()
    upstream_status = subprocess.check_output(['git','-C',str(UPSTREAM),'status','--porcelain'], text=True).strip()
    assert not upstream_status, f'上游工作区非干净，请核查：{upstream_status}'
    model_cfg = dict(num_layers=4, d_out=[16,64,128,256], num_classes=3)
    model = Network(SimpleNamespace(**model_cfg)).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    out = PROJECT / 'experiments/randla_v6' / 'short_train' / (args.mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    config = dict(mode=args.mode, epochs=args.epochs, seed=SEED, model=model_cfg,
                  points_per_block=N_POINTS, batch_size=1, optimizer='Adam', lr=.001,
                  class_weights=None, input_features='centered XYZ', precision='FP32',
                  sampling='fixed pilot blocks; shuffle order each epoch; no augmentation',
                  validation='full scene XY Morton blocks, score each original point exactly once, exclude fine ignore',
                  validation_epochs=list(range(1,args.epochs+1)), model_selection='max pooled foreground mIoU',
                  pseudo_label_version='V5.1', pseudo_directory=str(PSEUDO), sample_directory=str(PILOT),
                  sample_sha256=hashes, split_manifest_sha256=sha(SPLITS/'split_manifest.json'),
                  pilot_config_sha256=sha(PILOT_CONFIG), upstream_commit=upstream_commit, upstream_remote=upstream_remote,
                  code_sha256={n:sha(Path(__file__).with_name(n)) for n in ['train.py','evaluate.py','dataset.py','losses.py']},
                  torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0), test_data_used=False)
    write_json(out/'config.json',config)
    print('RUN_DIR:',out,flush=True)
    best = -1.
    history = []
    for epoch in range(1,args.epochs+1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        order = np.random.default_rng(np.random.SeedSequence([SEED,epoch])).permutation(len(blocks))
        loss_values, pred_counts = [], np.zeros(3,dtype=np.int64)
        for step,j in enumerate(order,1):
            block = blocks[j]
            inputs = make_inputs(block['xyz'], 'cuda')
            target, weights = make_supervision(block,args.mode,'cuda')
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)['logits']
            assert logits.shape == (1,3,N_POINTS)
            loss = weighted_cross_entropy(logits,target,weights)
            loss.backward()
            gradients = [v.grad for v in model.parameters() if v.grad is not None]
            assert gradients and all(torch.isfinite(g).all() for g in gradients)
            optimizer.step()
            assert all(torch.isfinite(v).all() for v in model.parameters())
            loss_values.append(loss.item())
            pred_counts += np.bincount(logits.detach().argmax(1).cpu().numpy().ravel(), minlength=3)
            del inputs, target, weights, logits, loss, gradients
            if step % 25 == 0 or step == len(blocks):
                print(f'Epoch {epoch}/{args.epochs} step {step}/{len(blocks)} loss={loss_values[-1]:.6f}',flush=True)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()/2**20
        print(f'Epoch {epoch}: mean train loss={np.mean(loss_values):.6f}; full validation',flush=True)
        scores = evaluate(model,val)
        write_json(out/f'validation_epoch_{epoch:03}.json',scores)
        row = dict(epoch=epoch, optimizer_steps=epoch*len(blocks), train_loss=float(np.mean(loss_values)),
                   train_pred_background=int(pred_counts[0]),train_pred_tower=int(pred_counts[1]),train_pred_line=int(pred_counts[2]),
                   peak_allocated_mib=peak, val_miou=scores['miou'], val_foreground_miou=scores['foreground_miou'], val_oa=scores['oa'])
        for c in ('Background','Tower','Line'):
            for k,v in scores['classes'][c].items(): row[f'val_{c.lower()}_{k}']=v
        history.append(row)
        with (out/'history.csv').open('a',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row))
            if epoch==1: writer.writeheader()
            writer.writerow(row)
        state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,config=config)
        torch.save(state,out/'last.pt')
        score=scores['foreground_miou']
        assert score is not None
        if score>best:
            best=score
            torch.save(state,out/'best.pt')
            write_json(out/'best.json',dict(epoch=epoch,foreground_miou=best))
        print(json.dumps(row,ensure_ascii=False),flush=True)
    write_json(out/'result.json',dict(status='PASS',mode=args.mode,epochs=args.epochs,optimizer_steps=args.epochs*len(blocks),best_foreground_miou=best,purpose='fixed-pilot short diagnostic, not final benchmark'))
    print('Short training: PASS\nRUN_DIR:',out,flush=True)


if __name__=='__main__':
    main()
