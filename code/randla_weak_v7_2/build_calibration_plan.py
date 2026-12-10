"""冻结 21 个训练景的 N1 固定块和 N2 Morton 空间块。"""
import h5py
import numpy as np

from dataset import PROJECT, RAW, SPLITS, N_POINTS, make_inputs, read_json, sha
from load_checkpoints import CFG, archive_file, original
from randla_weak_v6.evaluate import spatial_blocks


def build(out, data, run, protocol):
    split = SPLITS/"split_manifest.json"
    assert sha(split)==protocol["split_manifest_sha256"]
    splits = read_json(split)["splits"]
    scenes = splits["train"]
    assert len(scenes)==len(set(scenes))==21 and not (set(scenes)&(set(splits["val"])|set(splits["test"])))
    fixed = read_json(PROJECT/protocol["v6_reference"])["sample_sha256"]
    known = read_json(archive_file(run/"input_hashes.json"))
    assert set(known)==set(fixed)==set(scenes)
    tensors, manifest = {"N1":[],"N2":[]}, []
    n_per_scene = CFG["calibration_blocks_per_scene"]
    for sid in scenes:
        path = RAW/f"{sid}.h5"
        digest = sha(path)
        assert digest==known[sid]["raw_sha256"]
        with h5py.File(path,"r") as f:
            xyz = f["coords"][:]
        assert xyz.ndim==2 and xyz.shape[1]==3 and np.isfinite(xyz).all()
        archive = PROJECT/protocol["sampling_dir"]/f"{sid}_samples.npz"
        assert sha(archive)==fixed[sid]==known[sid]["fixed_npz_sha256"]
        with np.load(archive,allow_pickle=False) as src:
            old = src["orig_idx"]
        blocks,_ = spatial_blocks(xyz,seed=42+int(sid))
        # 取得每个等宽区间中的中点。只依赖 Morton 块的位置和总数。
        positions = ((2*np.arange(n_per_scene)+1)*len(blocks))//(2*n_per_scene)
        assert len(np.unique(positions))==n_per_scene and len(blocks)>=n_per_scene
        selected = {"N1":old,"N2":blocks[positions]}
        p=data/f"{sid}.npz"
        np.savez_compressed(p,**selected,n2_morton_block_positions=positions)
        info=dict(scene=sid,raw_sha256=digest,n1_source_sha256=fixed[sid],morton_blocks=len(blocks),
                  n2_positions=positions.tolist(),index_path=str(p),index_sha256=sha(p))
        for mode, ids in selected.items():
            assert ids.shape==(n_per_scene,N_POINTS) and ids.min()>=0 and ids.max()<len(xyz)
            assert all(len(np.unique(x))==N_POINTS for x in ids)
            info[f"{mode}_unique_points"]=int(np.unique(ids).size)
            for row in ids:
                value=xyz[row]
                centered=np.ascontiguousarray((value-value.mean(0)).astype(np.float32))
                tensors[mode].append(make_inputs(centered,"cpu"))
        manifest.append(info)
    assert all(len(v)==252 for v in tensors.values())
    original.write_json(out/"calibration_plan_audit.json",dict(status="PASS",scenes=scenes,split_sha256=sha(split),
                        blocks_per_method=252,point_events_per_method=252*N_POINTS,
                        training_only=True,coordinates_only=True,n2_selection=CFG["morton_selection"],
                        order="frozen split scene order followed by archived or ascending selected block order",
                        opposite_order="N1_reverse traverses backward with the original within-block order",files=manifest))
    print("校准索引冻结完成，N1 / N2 各 252 块",flush=True)
    return tensors
