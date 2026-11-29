# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_cross_entropy_parity.py
# Cross-entropy parity: CPU PyTorch vs nntile tensor ops.
# @version 2.0.0

import pytest
import torch
import torch.nn.functional as F
from conftest import nntile_cpu

from torch_nntile.training import cross_entropy


def test_cross_entropy_forward_mean_matches_cpu():
    torch.manual_seed(0)
    batch, classes = 8, 5
    logits_cpu = torch.randn(batch, classes, dtype=torch.float32)
    target = torch.randint(0, classes, (batch,))

    loss_cpu = F.cross_entropy(logits_cpu, target, reduction="mean")
    logits_nnt = logits_cpu.detach().to("nntile")
    loss_nnt = cross_entropy(logits_nnt, target.to("nntile"), reduction="mean")

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()),
        loss_cpu,
        rtol=1e-4,
        atol=1e-4,
    )


def test_cross_entropy_no_grad_skips_autograd_fn():
    """Inference must not attach grad_fn or retain maxsumexp via Function."""
    torch.manual_seed(2)
    logits = torch.randn(4, 3, dtype=torch.float32, requires_grad=True).to("nntile")
    target = torch.randint(0, 3, (4,)).to("nntile")
    with torch.no_grad():
        loss = cross_entropy(logits, target, reduction="mean")
    assert loss.grad_fn is None
    assert not loss.requires_grad


def test_cross_entropy_forward_sum_matches_cpu():
    torch.manual_seed(1)
    batch, classes = 4, 3
    logits_cpu = torch.randn(batch, classes, dtype=torch.float32)
    target = torch.randint(0, classes, (batch,))

    loss_cpu = F.cross_entropy(logits_cpu, target, reduction="sum")
    logits_nnt = logits_cpu.detach().to("nntile")
    loss_nnt = cross_entropy(logits_nnt, target.to("nntile"), reduction="sum")

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()),
        loss_cpu,
        rtol=1e-4,
        atol=1e-4,
    )


def test_cross_entropy_backward_matches_cpu():
    torch.manual_seed(2)
    batch, classes = 6, 4
    logits_cpu = torch.randn(batch, classes, dtype=torch.float32, requires_grad=True)
    target = torch.randint(0, classes, (batch,))

    loss_cpu = F.cross_entropy(logits_cpu, target, reduction="mean")
    loss_cpu.backward()
    grad_cpu = logits_cpu.grad.detach().clone()

    logits_nnt = logits_cpu.detach().clone().to("nntile").requires_grad_(True)
    loss_nnt = cross_entropy(logits_nnt, target.to("nntile"), reduction="mean")
    loss_nnt.backward()
    grad_nnt = nntile_cpu(logits_nnt.grad)

    assert torch.allclose(grad_nnt, grad_cpu, rtol=1e-4, atol=1e-4)


def test_cross_entropy_backward_multidim_labels_matches_cpu():
    torch.manual_seed(4)
    b1, b2, classes = 3, 4, 5
    # nntile: class dim is last; PyTorch CE expects (N, C, ...).
    logits_pytorch = torch.randn(
        b1, classes, b2, dtype=torch.float32, requires_grad=True
    )
    target = torch.randint(0, classes, (b1, b2))

    loss_cpu = F.cross_entropy(logits_pytorch, target, reduction="mean")
    loss_cpu.backward()
    grad_cpu = logits_pytorch.grad.detach()

    logits_nnt = (
        logits_pytorch.detach()
        .permute(0, 2, 1)
        .contiguous()
        .to("nntile")
        .requires_grad_(True)
    )
    loss_nnt = cross_entropy(logits_nnt, target.to("nntile"), reduction="mean")
    loss_nnt.backward()
    grad_nnt = nntile_cpu(logits_nnt.grad).permute(0, 2, 1).contiguous()

    assert torch.allclose(grad_nnt, grad_cpu, rtol=1e-4, atol=1e-4)


def test_cross_entropy_ignore_index_sum_matches_cpu():
    torch.manual_seed(3)
    batch, classes = 5, 3
    logits_cpu = torch.randn(batch, classes, dtype=torch.float32)
    target = torch.tensor([0, 1, -100, 2, -100], dtype=torch.long)
    ignore_index = -100

    loss_cpu = F.cross_entropy(
        logits_cpu,
        target,
        reduction="sum",
        ignore_index=ignore_index,
    )
    logits_nnt = logits_cpu.detach().to("nntile")
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="sum",
        ignore_index=ignore_index,
    )

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()),
        loss_cpu,
        rtol=1e-4,
        atol=1e-4,
    )


def test_cross_entropy_mean_with_ignore_index_matches_cpu():
    """Mean divides by the non-ignored count, forward and backward."""
    torch.manual_seed(5)
    batch, classes = 7, 4
    logits_cpu = torch.randn(
        batch, classes, dtype=torch.float32, requires_grad=True
    )
    target = torch.tensor([0, 1, -100, 3, 2, -100, 1])

    loss_cpu = F.cross_entropy(logits_cpu, target, reduction="mean")
    loss_cpu.backward()
    grad_cpu = logits_cpu.grad.detach().clone()

    logits_nnt = logits_cpu.detach().clone().to("nntile").requires_grad_(True)
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="mean",
        ignore_index=-100,
    )
    loss_nnt.backward()

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()),
        loss_cpu.detach(),
        rtol=1e-4,
        atol=1e-4,
    )
    grad_nnt = nntile_cpu(logits_nnt.grad)
    assert torch.allclose(grad_nnt, grad_cpu, rtol=1e-4, atol=1e-4)
    # Ignored rows contribute no gradient at all.
    ignored = target == -100
    assert torch.count_nonzero(grad_nnt[ignored]) == 0


def test_cross_entropy_mean_with_ignore_multidim_matches_cpu():
    """3D labels with ignored entries: forward and gradient parity."""
    torch.manual_seed(6)
    b1, b2, classes = 3, 4, 5
    logits_pytorch = torch.randn(
        b1, classes, b2, dtype=torch.float32, requires_grad=True
    )
    target = torch.tensor(
        [
            [0, 1, -100, 2],
            [3, -100, 4, 0],
            [1, 2, 3, -100],
        ]
    )

    loss_cpu = F.cross_entropy(
        logits_pytorch, target, reduction="mean", ignore_index=-100
    )
    loss_cpu.backward()
    grad_cpu = logits_pytorch.grad.detach()

    logits_nnt = (
        logits_pytorch.detach()
        .permute(0, 2, 1)
        .contiguous()
        .to("nntile")
        .requires_grad_(True)
    )
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="mean",
        ignore_index=-100,
    )
    loss_nnt.backward()
    grad_nnt = nntile_cpu(logits_nnt.grad).permute(0, 2, 1).contiguous()

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()),
        loss_cpu.detach(),
        rtol=1e-4,
        atol=1e-4,
    )
    assert torch.allclose(grad_nnt, grad_cpu, rtol=1e-4, atol=1e-4)
    # grad_nnt is (b1, C, b2); the label mask is (b1, b2).
    ignored_rows = grad_nnt.permute(0, 2, 1)[target == -100]
    assert torch.count_nonzero(ignored_rows) == 0


def test_cross_entropy_mean_ignore_multichunk_matches_cpu():
    """CI runs this under NNTILE chunk class 1 MiB: operands are multi-chunk."""
    torch.manual_seed(9)
    batch, classes = 2048, 1024
    logits_cpu = torch.randn(
        batch, classes, dtype=torch.float32, requires_grad=True
    )
    target = torch.randint(0, classes, (batch,))
    target[::3] = -100

    loss_cpu = F.cross_entropy(
        logits_cpu, target, reduction="mean", ignore_index=-100
    )
    loss_cpu.backward()
    grad_cpu = logits_cpu.grad.detach().clone()

    logits_nnt = logits_cpu.detach().clone().to("nntile").requires_grad_(True)
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="mean",
        ignore_index=-100,
    )
    loss_nnt.backward()

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()), loss_cpu.detach(), rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(
        nntile_cpu(logits_nnt.grad), grad_cpu, rtol=1e-3, atol=1e-3
    )
    grad_nnt = nntile_cpu(logits_nnt.grad)
    assert torch.count_nonzero(grad_nnt[target == -100]) == 0


def test_cross_entropy_mean_all_ignored_is_nan_with_zero_grad():
    logits_cpu = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
    target = torch.full((3,), -100)
    loss_cpu = F.cross_entropy(logits_cpu, target, reduction="mean")

    logits_nnt = logits_cpu.detach().clone().to("nntile").requires_grad_(True)
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="mean",
        ignore_index=-100,
    )
    loss_nnt.backward()
    loss_cpu.backward()

    assert torch.isnan(loss_cpu)
    assert torch.isnan(nntile_cpu(loss_nnt.detach()))
    grad_nnt = nntile_cpu(logits_nnt.grad)
    assert torch.count_nonzero(grad_nnt) == 0
    assert torch.count_nonzero(logits_cpu.grad) == 0
    assert grad_nnt.shape == logits_cpu.grad.shape


def test_cross_entropy_backward_non_unit_grad_matches_cpu():
    """The device inv_count must compose with a non-unit upstream scalar."""
    torch.manual_seed(7)
    batch, classes = 6, 4
    logits_cpu = torch.randn(
        batch, classes, dtype=torch.float32, requires_grad=True
    )
    target = torch.tensor([0, 1, -100, 2, -100, 3])

    loss_cpu = F.cross_entropy(
        logits_cpu, target, reduction="mean", ignore_index=-100
    )
    (2.0 * loss_cpu).backward()
    grad_cpu = logits_cpu.grad.detach().clone()

    logits_nnt = logits_cpu.detach().clone().to("nntile").requires_grad_(True)
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="mean",
        ignore_index=-100,
    )
    grad_nnt = torch.autograd.grad(
        loss_nnt,
        logits_nnt,
        grad_outputs=torch.tensor(2.0).to("nntile"),
    )[0]

    assert torch.allclose(
        nntile_cpu(grad_nnt), grad_cpu, rtol=1e-4, atol=1e-4
    )


def test_cross_entropy_backward_sum_with_ignore_matches_cpu():
    torch.manual_seed(8)
    batch, classes = 5, 3
    logits_cpu = torch.randn(
        batch, classes, dtype=torch.float32, requires_grad=True
    )
    target = torch.tensor([0, -100, 2, 1, -100])

    loss_cpu = F.cross_entropy(
        logits_cpu, target, reduction="sum", ignore_index=-100
    )
    loss_cpu.backward()
    grad_cpu = logits_cpu.grad.detach().clone()

    logits_nnt = logits_cpu.detach().clone().to("nntile").requires_grad_(True)
    loss_nnt = cross_entropy(
        logits_nnt,
        target.to("nntile"),
        reduction="sum",
        ignore_index=-100,
    )
    loss_nnt.backward()

    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()), loss_cpu.detach(), rtol=1e-4, atol=1e-4
    )
    assert torch.allclose(
        nntile_cpu(logits_nnt.grad), grad_cpu, rtol=1e-4, atol=1e-4
    )


def test_cross_entropy_module_mean_with_ignore_index():
    from torch_nntile.nn import CrossEntropyLoss

    torch.manual_seed(10)
    logits_cpu = torch.randn(5, 4, dtype=torch.float32)
    target = torch.tensor([0, 3, 5, 2, 1])
    module = CrossEntropyLoss(reduction="mean", ignore_index=5)
    loss_nnt = module(logits_cpu.to("nntile"), target.to("nntile"))
    loss_cpu = F.cross_entropy(
        logits_cpu, target, reduction="mean", ignore_index=5
    )
    assert torch.allclose(
        nntile_cpu(loss_nnt.detach()), loss_cpu, rtol=1e-4, atol=1e-4
    )


def test_cross_entropy_rejects_cpu_target():
    logits_nnt = torch.randn(4, 5, dtype=torch.float32).to("nntile")
    target = torch.randint(0, 5, (4,))
    with pytest.raises(ValueError, match="nntile target"):
        cross_entropy(logits_nnt, target, reduction="mean")
