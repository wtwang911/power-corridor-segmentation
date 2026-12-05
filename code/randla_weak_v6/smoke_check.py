
"""
V6：三分类弱监督单批次验收。
测试数据加载、网络前向、加权损失、
反向传播及一次优化器更新。
"""

import json
import sys
import subprocess
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from dataset import (
    PROJECT,
    load_train_scene,
    sample_block,
    make_inputs,
    make_supervision
)

from losses import (
    weighted_cross_entropy,
    self_check
)


UPSTREAM = (
    PROJECT / "code/randla_net_baseline/upstream"
)

sys.dont_write_bytecode = True

sys.path.insert(0, str(UPSTREAM))

from network.RandLANet import Network


def main():

    assert torch.cuda.is_available()

    device = "cuda"

    seed = 42

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rng = np.random.default_rng(seed)

    torch.set_num_threads(4)

    self_check()

    # ======================================
    # 1. 加载1318训练场景
    # ======================================

    sid = "1318"

    scene = load_train_scene(sid)

    tree = cKDTree(scene["xyz"])

    print("\n场景:", sid)
    print("完整场景点数:", len(scene["xyz"]))

    centers = np.flatnonzero(
        scene["provenance"] == 2
    )

    assert len(centers) > 0

    # 选择同时包含多个类别的诊断块
    block = None

    for center in rng.choice(
        centers,
        min(128, len(centers)),
        replace=False
    ):

        candidate = sample_block(
            scene, tree, center, rng
        )

        labels_present = set(
            candidate["labels"].tolist()
        )

        has_expansion = np.any(
            candidate["provenance"] == 4
        )

        if (
            {0, 1, 2, 255} <= labels_present
            and has_expansion
        ):

            block = candidate
            break

    if block is None:

        raise RuntimeError(
            "未找到满足条件的诊断块，"
            "需调整诊断块选择方式"
        )

    del tree, scene

    print("\n========== 局部块统计 ==========")

    for label, name in [
        (0, "Background"),
        (1, "Tower"),
        (2, "Line"),
        (255, "Ignore")
    ]:

        count = int(np.sum(
            block["labels"] == label
        ))

        print(name, count)

    print(
        "Tower seed:",
        int(np.sum(block["provenance"] == 2))
    )

    print(
        "Tower expansion:",
        int(np.sum(block["provenance"] == 4))
    )

    # ======================================
    # 2. 构建网络
    # ======================================

    config = SimpleNamespace(
        num_layers=4,
        d_out=[16, 64, 128, 256],
        num_classes=3
    )

    model = Network(config).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    inputs = make_inputs(
        block["xyz"], device
    )

    print("\n========== 网络输入 ==========")

    print("features:", inputs["features"].shape)

    for i in range(4):

        print(
            f"Layer {i}:",
            "xyz", inputs["xyz"][i].shape,
            "neighbors", inputs["neigh_idx"][i].shape,
            "pool", inputs["sub_idx"][i].shape,
            "interp", inputs["interp_idx"][i].shape
        )

    print(
        "模型参数量:",
        sum(p.numel() for p in model.parameters())
    )

    # ======================================
    # 3. 前向传播
    # ======================================

    model.train()

    torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)

    logits = model(inputs)["logits"]

    assert logits.shape == (1, 3, 4096)
    assert torch.isfinite(logits).all()

    print("\nLogits:", logits.shape)
    print("Forward: PASS")

    # ======================================
    # 4. 比较三种监督方式
    # ======================================

    losses = {}

    print("\n========== 损失函数检查 ==========")

    for mode in ["E1", "E2", "E3"]:

        target, weights = make_supervision(
            block, mode, device
        )

        loss = weighted_cross_entropy(
            logits,
            target,
            weights
        )

        losses[mode] = float(
            loss.detach().cpu()
        )

        print(
            f"{mode}: "
            f"Valid={(target != 255).sum().item()}, "
            f"Weight_sum={weights.sum().item():.2f}, "
            f"Loss={loss.item():.6f}"
        )

    # ======================================
    # 5. E3反向传播及参数更新
    # ======================================

    target, weights = make_supervision(
        block, "E3", device
    )

    loss = weighted_cross_entropy(
        logits, target, weights
    )

    logits.retain_grad()

    before = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
    }

    loss.backward()

    gradients = [
        p.grad
        for p in model.parameters()
        if p.grad is not None
    ]

    assert len(gradients) > 0

    assert all(
        torch.isfinite(g).all()
        for g in gradients
    )

    assert any(
        g.ne(0).any()
        for g in gradients
    )

    # Ignore点的直接分类梯度必须为零
    ignored = (target == 255).unsqueeze(1)

    assert torch.all(
        logits.grad.masked_select(
            ignored.expand_as(logits)
        ) == 0
    )

    print("\nBackward: PASS")
    print("Ignore gradient check: PASS")

    optimizer.step()

    changed = sum(
        not torch.equal(
            before[name],
            p.detach().cpu()
        )
        for name, p in model.named_parameters()
    )

    assert changed > 0

    assert all(
        torch.isfinite(p).all()
        for p in model.parameters()
    )

    torch.cuda.synchronize()

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**2
    )

    print("Optimizer step: PASS")
    print("更新参数张量数量:", changed)

    print(
        f"峰值分配显存: {peak_allocated:.2f} MiB"
    )

    print(
        f"峰值保留显存: {peak_reserved:.2f} MiB"
    )

    # ======================================
    # 6. 保存验收记录
    # ======================================

    run_id = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    out = (
        PROJECT / "experiments/randla_v6"
        / "smoke_check" / run_id
    )

    out.mkdir(parents=True, exist_ok=False)

    commit = subprocess.check_output(
        ["git", "-C", str(UPSTREAM),
         "rev-parse", "HEAD"],
        text=True
    ).strip()

    report = {
        "status": "PASS",
        "scene": sid,
        "seed": seed,
        "points": 4096,
        "batch_size": 1,
        "model_config": vars(config),
        "upstream_commit": commit,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "losses": losses,
        "optimizer_steps": 1,
        "updated_parameter_tensors": changed,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "test_data_used": False,
        "purpose": "Pipeline check, not accuracy experiment"
    }

    (out / "result.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    np.savez_compressed(
        out / "sampled_block.npz",
        **block
    )

    print("\n========== V6单批次验收 ==========")

    print("Data loading: PASS")
    print("Forward: PASS")
    print("Weighted loss: PASS")
    print("Backward: PASS")
    print("Optimizer update: PASS")
    print("总体检查: PASS")
    print("输出目录:", out)


if __name__ == "__main__":
    main()
