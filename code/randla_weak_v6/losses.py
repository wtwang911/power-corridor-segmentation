
"""
V6：支持Ignore与逐点置信度的交叉熵损失。
"""

import torch
import torch.nn.functional as F

IGNORE = 255


def weighted_cross_entropy(
    logits,
    labels,
    confidence,
    class_weights=None
):

    assert logits.ndim == 3
    assert logits.shape[1] == 3

    assert labels.shape == confidence.shape

    assert labels.shape == (
        logits.shape[0],
        logits.shape[2]
    )

    valid = labels != IGNORE

    assert torch.isfinite(logits).all()
    assert torch.isfinite(confidence).all()

    assert torch.all(
        (confidence >= 0) & (confidence <= 1)
    )

    assert torch.all(
        confidence[~valid] == 0
    )

    assert torch.all(
        (labels[valid] >= 0)
        & (labels[valid] < 3)
    )

    # 逐点交叉熵
    ce = F.cross_entropy(
        logits,
        labels,
        ignore_index=IGNORE,
        reduction="none"
    )

    weights = confidence.clone()

    weights[~valid] = 0.0

    # 可选类别权重
    if class_weights is not None:

        class_weights = torch.as_tensor(
            class_weights,
            dtype=logits.dtype,
            device=logits.device
        )

        assert class_weights.shape == (3,)
        assert torch.isfinite(class_weights).all()
        assert torch.all(class_weights > 0)

        weights[valid] *= (
            class_weights[labels[valid]]
        )

    denominator = weights.sum()

    if denominator.item() <= 0:

        raise ValueError(
            "当前批次没有有效监督点"
        )

    loss = (
        ce * weights
    ).sum() / denominator

    assert torch.isfinite(loss)

    return loss


# ==========================================
# 损失函数数学正确性验收
# ==========================================

def self_check():

    logits = torch.tensor(
        [[
            [2., 1., 0., 2.],
            [1., 2., 1., 0.],
            [0., 0., 2., 1.]
        ]],
        requires_grad=True
    )

    labels = torch.tensor([
        [0, 1, 2, 255]
    ])

    weights = torch.tensor([
        [1., 1., 1., 0.]
    ])

    ours = weighted_cross_entropy(
        logits, labels, weights
    )

    reference = F.cross_entropy(
        logits,
        labels,
        ignore_index=255
    )

    torch.testing.assert_close(
        ours, reference
    )

    # 验证非等权损失
    weights[0, 1] = 0.5

    loss = weighted_cross_entropy(
        logits, labels, weights
    )

    ce = F.cross_entropy(
        logits,
        labels,
        ignore_index=255,
        reduction="none"
    )

    expected = (
        ce[0, 0]
        + 0.5 * ce[0, 1]
        + ce[0, 2]
    ) / 2.5

    torch.testing.assert_close(
        loss, expected
    )

    loss.backward()

    # Ignore点不产生直接监督梯度
    assert logits.grad[:, :, 3].eq(0).all()

    # Background必须参与监督
    assert logits.grad[:, :, 0].ne(0).any()

    print("Loss mathematical check: PASS")


if __name__ == "__main__":
    self_check()
