# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_gpt_neo_hf_loader_parity.py
# GPTNeoCausal forward parity vs HuggingFace GPTNeoForCausalLM.
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import torch
from conftest import nntile_cpu
from transformers import GPTNeoConfig as HfGPTNeoConfig
from transformers import GPTNeoForCausalLM

from torch_nntile.nn.model.gpt_neo import GPTNeoCausal
from torch_nntile.nn.model.gpt_neo_hf_loader import (gpt_neo_config_from_hf,
                                                      load_hf_into_gpt_neo_causal)


def _tiny_hf_config() -> HfGPTNeoConfig:
    config = HfGPTNeoConfig(
        vocab_size=100,
        hidden_size=64,
        num_layers=2,
        num_heads=2,
        intermediate_size=128,
        max_position_embeddings=32,
        window_size=8,
        attention_types=[[["global"], 2]],
        attention_dropout=0.0,
        embed_dropout=0.0,
        resid_dropout=0.0,
        activation_function="gelu_new",
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    return config


def test_gpt_neo_causal_forward_matches_hf():
    torch.manual_seed(0)
    hf_config = _tiny_hf_config()
    hf = GPTNeoForCausalLM(hf_config).eval().float()
    model = GPTNeoCausal(gpt_neo_config_from_hf(hf_config)).eval().float()
    load_hf_into_gpt_neo_causal(model, hf)
    model = model.to("nntile")

    input_ids = torch.randint(0, hf_config.vocab_size, (2, 8))
    with torch.no_grad():
        ref = hf(input_ids).logits
        out = model(input_ids.to("nntile"))

    assert out.shape == ref.shape
    torch.testing.assert_close(nntile_cpu(out), ref, rtol=1e-4, atol=1e-4)
