"""在 V7 原入口周围读取预测、梯度和 BatchNorm 状态。"""

import numpy as np
import torch
from torch.nn.utils import get_total_norm

from sampling import write_csv
from train import write_json
from reproducibility_check import tensor_sha256

CLASS_NAMES = ("background", "tower", "line", "ignore")
ERRORS = ((0, 1, "background_to_tower"), (0, 2, "background_to_line"),
          (1, 2, "tower_to_line"), (2, 1, "line_to_tower"))


def batchnorm_summary(model):
    # BN 状态按模块摘要，并检查方差非负，避免用汇总掩盖单层异常。
    rows, buffers = [], []
    for name, m in model.named_modules():
        if not isinstance(m, torch.nn.modules.batchnorm._BatchNorm) or not m.track_running_stats:
            continue
        mean = m.running_mean.detach().cpu().numpy()
        var = m.running_var.detach().cpu().numpy()
        finite = bool(np.isfinite(mean).all() and np.isfinite(var).all())
        row = dict(layer=name, channels=len(mean), tracked_batches=int(m.num_batches_tracked.item()), finite=finite,
                   nonnegative_variance=bool((var >= 0).all()))
        if finite:
            for field, values in (("running_mean", mean), ("running_variance", var)):
                row.update({f"{field}_{k}": float(f(values)) for k,f in (("mean",np.mean),("min",np.min),("max",np.max))})
        rows.append(row)
        buffers.extend(((f"{name}.mean", m.running_mean), (f"{name}.variance", m.running_var),
                        (f"{name}.batches", m.num_batches_tracked)))
    assert rows
    return dict(buffer_sha256=tensor_sha256(buffers),
                finite_and_nonnegative=all(r["finite"] and r["nonnegative_variance"] for r in rows), layers=rows)


def spread(values):
    arr = np.asarray(values, dtype=np.float64)
    return dict(count=len(arr), mean=float(arr.mean()), sample_std=float(arr.std(ddof=1)),
                **{name:float(np.quantile(arr,p)) for name,p in
                   (("min",0),("p25",.25),("median",.5),("p75",.75),("p95",.95),("max",1))})


class Observer:
    def __init__(self, folder, original_step, original_evaluate, blocks_per_epoch):
        self.folder = folder
        self.original_step = original_step
        self.original_evaluate = original_evaluate
        self.blocks_per_epoch = blocks_per_epoch
        self.rows = []
        self.epoch = 1

    def step(self, model, optimizer, block, version):
        predictions = []
        def capture(module, args, output):
            assert module.training
            predictions.append(output["logits"].detach().argmax(1).cpu().numpy().ravel())

        # 原模型前向的返回值及反向图均原样保留。
        handle = model.register_forward_hook(capture)
        try:
            original = self.original_step(model, optimizer, block, version)
        finally:
            handle.remove()
        pred, = predictions
        labels = block["labels_by_version"][version]["labels"]
        valid = labels != 255
        assert len(pred) == len(labels)
        counts = np.bincount(pred, minlength=3)
        valid_counts = np.bincount(pred[valid], minlength=3)
        cm = np.bincount(3 * labels[valid].astype(np.int64) + pred[valid], minlength=9).reshape(3,3)
        # 原优化器保留未裁剪梯度，更新后读取范数不会改动梯度。
        norm = get_total_norm([p.grad.detach() for p in model.parameters() if p.grad is not None],
                              norm_type=2, error_if_nonfinite=True).item()
        row = dict(epoch=self.epoch, step=len(self.rows)%self.blocks_per_epoch+1,
                   scene=block["scene"], block=block["block"], loss=original["loss"], gradient_l2_norm=norm)
        for name, code in zip(CLASS_NAMES, (0,1,2,255)):
            count = int((labels == code).sum())
            row[f"supervision_{name}_points"] = count
            row[f"supervision_{name}_fraction"] = count / len(labels)
        for i,name in enumerate(CLASS_NAMES[:3]):
            row[f"prediction_{name}"] = int(counts[i])
            row[f"prediction_supervised_{name}"] = int(valid_counts[i])
        row.update({f"pseudo_{key}": int(cm[i,j]) for i,j,key in ERRORS})
        self.rows.append(row)
        return original

    def evaluate(self, model, validation):
        before = batchnorm_summary(model)
        seen = []
        def ensure_eval(module, args):
            seen.append(not module.training and not torch.is_grad_enabled())
            if len(seen) == 1:
                assert not any(m.training for m in module.modules())
        handle = model.register_forward_pre_hook(ensure_eval)
        try:
            scores = self.original_evaluate(model, validation)
        finally:
            handle.remove()
        after = batchnorm_summary(model)
        selected = self.rows[-self.blocks_per_epoch:]
        assert len(selected) == self.blocks_per_epoch and all(r["epoch"] == self.epoch for r in selected)
        expected_blocks = sum(len(scene[3]) for scene in validation)
        kept = before["buffer_sha256"] == after["buffer_sha256"]
        fields = [k for k in selected[0] if k.startswith(("prediction_", "pseudo_"))]
        diagnostics = dict(epoch=self.epoch, batchnorm=before, batchnorm_unchanged_after_eval=kept,
                           validation_forwards=len(seen), validation_expected_forwards=expected_blocks,
                           validation_eval_mode=all(seen) and len(seen)==expected_blocks,
                           training_totals={k:sum(r[k] for r in selected) for k in fields},
                           loss=spread([r["loss"] for r in selected]), gradient_l2_norm=spread([r["gradient_l2_norm"] for r in selected]))
        write_csv(self.folder / "block_diagnostics.csv", self.rows)
        write_json(self.folder / f"diagnostics_epoch_{self.epoch:03}.json", diagnostics)
        assert diagnostics["validation_eval_mode"] and kept and before["finite_and_nonnegative"]
        self.epoch += 1
        return scores
