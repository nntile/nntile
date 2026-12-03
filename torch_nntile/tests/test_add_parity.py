# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_add_parity.py
# Parity tests for nntile add via TensorGraph (libnntile).
# @version 2.0.0

import torch
from conftest import nntile_cpu


def test_add_matches_cpu():
    a_cpu = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b_cpu = torch.tensor([[0.5, -1.0], [2.0, 0.25]])

    a = a_cpu.to("nntile")
    b = b_cpu.to("nntile")
    z = a + b

    assert z.device.type == "nntile"
    assert torch.allclose(nntile_cpu(z), a_cpu + b_cpu)


def test_add_with_alpha_matches_cpu():
    a_cpu = torch.tensor([1.0, -2.0, 3.5])
    b_cpu = torch.tensor([0.25, 4.0, -1.5])

    a = a_cpu.to("nntile")
    b = b_cpu.to("nntile")
    z = torch.add(a, b, alpha=2.0)

    expected = torch.add(a_cpu, b_cpu, alpha=2.0)
    assert torch.allclose(nntile_cpu(z), expected)


def test_add_2d_shape_parity():
    shape = (4, 6)
    a_cpu = torch.randn(shape, dtype=torch.float32)
    b_cpu = torch.randn(shape, dtype=torch.float32)

    z_nntile = nntile_cpu(a_cpu.to("nntile") + b_cpu.to("nntile"))
    z_cpu = a_cpu + b_cpu

    assert torch.allclose(z_nntile, z_cpu, rtol=1e-5, atol=1e-5)


def test_add_repeated_operand_matches_doubling():
    # x + x lowers to a single scale, so gather the result and check the
    # numeric value rather than only the node structure.
    x_cpu = torch.tensor([1.5, -2.0, 0.25, 4.0], dtype=torch.float32)
    x = x_cpu.to("nntile")

    y_cpu = nntile_cpu(x + x)

    assert torch.allclose(y_cpu, 2.0 * x_cpu, rtol=1e-6, atol=1e-6)


def test_add_repeated_operand_with_scalars_matches_cpu():
    x_cpu = torch.tensor([[1.0, -2.0], [3.5, 0.5]], dtype=torch.float32)
    x = x_cpu.to("nntile")

    y_cpu = nntile_cpu(torch.add(x, x, alpha=2.0))

    assert torch.allclose(y_cpu, torch.add(x_cpu, x_cpu, alpha=2.0),
        rtol=1e-6, atol=1e-6)
