# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_roberta_hf_loader_parity.py
# RobertaMlm forward parity vs HuggingFace RobertaForMaskedLM.
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import torch
from conftest import nntile_cpu
from transformers import RobertaConfig as HfRobertaConfig
from transformers import RobertaForMaskedLM

from torch_nntile.nn.model.roberta import RobertaMlm
from torch_nntile.nn.model.roberta_hf_loader import (load_hf_into_roberta_mlm,
                                                     roberta_config_from_hf)


def _tiny_hf_config() -> HfRobertaConfig:
    config = HfRobertaConfig(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=32,
        type_vocab_size=1,
        pad_token_id=1,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    config._attn_implementation = "eager"
    return config


def test_roberta_mlm_forward_matches_hf():
    torch.manual_seed(0)
    hf_config = _tiny_hf_config()
    hf = RobertaForMaskedLM(hf_config).eval().float()
    model = RobertaMlm(roberta_config_from_hf(hf_config)).eval().float()
    load_hf_into_roberta_mlm(model, hf)
    model = model.to("nntile")

    # Avoid pad_token_id so both stacks use plain ascending positions.
    input_ids = torch.randint(2, hf_config.vocab_size, (2, 8))
    with torch.no_grad():
        ref = hf(input_ids).logits
        out = model(input_ids.to("nntile"))

    assert out.shape == ref.shape
    torch.testing.assert_close(nntile_cpu(out), ref, rtol=1e-4, atol=1e-4)
