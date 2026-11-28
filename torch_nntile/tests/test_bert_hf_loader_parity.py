# @copyright (c) 2026-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#
# @file torch_nntile/tests/test_bert_hf_loader_parity.py
# BertMlm forward parity vs HuggingFace BertForMaskedLM via bert_hf_loader.
# @version 2.0.0

from __future__ import annotations

import pytest

pytest.importorskip("transformers")

import torch
from conftest import nntile_cpu
from transformers import BertConfig as HfBertConfig
from transformers import BertForMaskedLM

from torch_nntile.nn.model.bert import BertMlm
from torch_nntile.nn.model.bert_hf_loader import (bert_config_from_hf,
                                                  load_hf_into_bert_mlm)


def _tiny_hf_config() -> HfBertConfig:
    config = HfBertConfig(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=32,
        type_vocab_size=2,
        hidden_act="gelu",
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    config._attn_implementation = "eager"
    return config


def test_bert_mlm_forward_matches_hf():
    torch.manual_seed(0)
    hf_config = _tiny_hf_config()
    hf = BertForMaskedLM(hf_config).eval().float()
    model = BertMlm(bert_config_from_hf(hf_config)).eval().float()
    load_hf_into_bert_mlm(model, hf)
    model = model.to("nntile")

    input_ids = torch.randint(0, hf_config.vocab_size, (2, 8))
    with torch.no_grad():
        ref = hf(input_ids).logits
        out = model(input_ids.to("nntile"))

    assert out.shape == ref.shape
    torch.testing.assert_close(nntile_cpu(out), ref, rtol=1e-4, atol=1e-4)
