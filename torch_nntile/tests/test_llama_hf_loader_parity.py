# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_llama_hf_loader_parity.py
# LlamaCausal forward parity vs HuggingFace LlamaForCausalLM (GQA).
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import torch
from conftest import nntile_cpu
from transformers import LlamaConfig as HfLlamaConfig
from transformers import LlamaForCausalLM

from torch_nntile.nn.model.llama import LlamaCausal
from torch_nntile.nn.model.llama_hf_loader import (llama_config_from_hf,
                                                    load_hf_into_llama_causal)


def _tiny_hf_config() -> HfLlamaConfig:
    config = HfLlamaConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    return config


def test_llama_causal_forward_matches_hf():
    torch.manual_seed(0)
    hf_config = _tiny_hf_config()
    hf = LlamaForCausalLM(hf_config).eval().float()
    model = LlamaCausal(llama_config_from_hf(hf_config)).eval().float()
    load_hf_into_llama_causal(model, hf)
    model = model.to("nntile")

    input_ids = torch.randint(0, hf_config.vocab_size, (2, 8))
    with torch.no_grad():
        ref = hf(input_ids).logits
        out = model(input_ids.to("nntile"))

    assert out.shape == ref.shape
    torch.testing.assert_close(nntile_cpu(out), ref, rtol=1e-4, atol=1e-4)
