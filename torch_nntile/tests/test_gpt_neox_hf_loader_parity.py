# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_gpt_neox_hf_loader_parity.py
# GPTNeoXCausal forward parity vs HuggingFace GPTNeoXForCausalLM (RoPE).
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import torch
from conftest import nntile_cpu
from transformers import GPTNeoXConfig as HfGPTNeoXConfig
from transformers import GPTNeoXForCausalLM

from torch_nntile.nn.model.gpt_neox import GPTNeoXCausal
from torch_nntile.nn.model.gpt_neox_hf_loader import (
    gpt_neox_config_from_hf, load_hf_into_gpt_neox_causal)


def _tiny_hf_config() -> HfGPTNeoXConfig:
    config = HfGPTNeoXConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=32,
        layer_norm_eps=1e-5,
        rotary_pct=0.25,
        rotary_emb_base=10000.0,
        use_parallel_residual=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    return config


def test_gpt_neox_causal_forward_matches_hf():
    torch.manual_seed(0)
    hf_config = _tiny_hf_config()
    hf = GPTNeoXForCausalLM(hf_config).eval().float()
    model = GPTNeoXCausal(gpt_neox_config_from_hf(hf_config)).eval().float()
    load_hf_into_gpt_neox_causal(model, hf)
    model = model.to("nntile")

    input_ids = torch.randint(0, hf_config.vocab_size, (2, 8))
    with torch.no_grad():
        ref = hf(input_ids).logits
        out = model(input_ids.to("nntile"))

    assert out.shape == ref.shape
    torch.testing.assert_close(nntile_cpu(out), ref, rtol=1e-4, atol=1e-4)
