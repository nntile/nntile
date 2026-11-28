# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_dit_hf_loader_parity.py
# DiT forward parity vs Diffusers DiTTransformer2DModel via dit_hf_loader.
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("diffusers")

import torch
from conftest import nntile_cpu
from diffusers import DiTTransformer2DModel

from torch_nntile.nn.model.dit import DiT, patchify_nchw, unpatchify_nchw
from torch_nntile.nn.model.dit_hf_loader import (dit_config_from_hf,
                                                 load_hf_into_dit)


def _tiny_hf_model() -> DiTTransformer2DModel:
    hf = DiTTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=4,
        in_channels=3,
        out_channels=3,
        num_layers=2,
        dropout=0.0,
        attention_bias=True,
        sample_size=8,
        patch_size=2,
        activation_fn="gelu-approximate",
        num_embeds_ada_norm=16,
        norm_type="ada_norm_zero",
        norm_elementwise_affine=False,
        norm_eps=1e-5,
    )
    return hf.eval().float()


def test_dit_forward_matches_hf():
    torch.manual_seed(0)
    hf = _tiny_hf_model()
    model = DiT(dit_config_from_hf(hf.config)).eval().float()
    load_hf_into_dit(model, hf)
    model = model.to("nntile")

    x = torch.randn(2, 3, 8, 8)
    timestep = torch.randint(0, 16, (2,), dtype=torch.long)
    class_labels = torch.randint(0, 16, (2,), dtype=torch.long)

    tokens = patchify_nchw(x, model.config.patch_size)
    with torch.no_grad():
        ref = hf(
            hidden_states=x,
            timestep=timestep,
            class_labels=class_labels,
        ).sample
        out_tokens = nntile_cpu(
            model(tokens.to("nntile"), timestep.to("nntile"),
                  class_labels.to("nntile"))
        )
    out = unpatchify_nchw(
        out_tokens,
        patch_size=model.config.patch_size,
        out_channels=model.out_channels,
        grid_h=model.config.grid_size,
        grid_w=model.config.grid_size,
    )

    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
