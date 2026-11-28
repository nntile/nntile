# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_t5_hf_loader_parity.py
# T5 encoder-decoder forward parity vs HuggingFace T5ForConditionalGeneration.
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import torch
from conftest import nntile_cpu
from transformers import T5Config as HfT5Config
from transformers import T5ForConditionalGeneration

from torch_nntile.nn.model.t5 import T5ForConditionalGeneration as LocalT5
from torch_nntile.nn.model.t5_hf_loader import (disable_t5_relative_attention_bias,
                                                load_hf_into_t5,
                                                t5_config_from_hf)


def _tiny_hf_config() -> HfT5Config:
    config = HfT5Config(
        vocab_size=100,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=2,
        num_decoder_layers=2,
        num_heads=2,
        relative_attention_num_buckets=8,
        dropout_rate=0.0,
        feed_forward_proj="gated-gelu",
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    return config


def test_t5_forward_matches_hf():
    torch.manual_seed(0)
    hf_config = _tiny_hf_config()
    hf = T5ForConditionalGeneration(hf_config).eval().float()
    # The local model has no relative-position bias.
    disable_t5_relative_attention_bias(hf)
    model = LocalT5(t5_config_from_hf(hf_config)).eval().float()
    load_hf_into_t5(model, hf)
    model = model.to("nntile")

    encoder_ids = torch.randint(2, hf_config.vocab_size, (2, 6))
    # nntile SDPA requires equal query/key lengths; keep both stacks aligned.
    decoder_ids = torch.randint(2, hf_config.vocab_size, (2, 6))
    with torch.no_grad():
        ref = hf(
            input_ids=encoder_ids,
            decoder_input_ids=decoder_ids,
        ).logits
        out = model(
            encoder_ids.to("nntile"),
            decoder_ids.to("nntile"),
        )

    assert out.shape == ref.shape
    torch.testing.assert_close(nntile_cpu(out), ref, rtol=1e-4, atol=1e-4)
