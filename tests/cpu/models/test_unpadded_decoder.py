#!/usr/bin/env python
"""The unpadded decoder keeps absolute positions and scatters each gradient only to its own document."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.attention.unpadded_decoder import _unpadded_forward, install_unpadded_decoder
from tests.common.models import TINY_QWEN3_CONFIG


def test_offsets_positions_and_gradients():
    ids = torch.arange(18).view(3, 6)
    mask = torch.tensor([[0, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [0, 0, 1, 0, 0, 0]])
    embeddings = torch.arange(18.0, requires_grad=True)

    def forward(input_ids, attention_mask, **kwargs):
        assert attention_mask is None and kwargs["use_cache"] is False
        assert input_ids.tolist() == [[1, 2, 3, 6, 7, 8, 9, 10, 11, 14]]
        assert kwargs["position_ids"].tolist() == [[1, 2, 3, 0, 1, 2, 3, 4, 5, 2]]
        assert kwargs["cu_seq_lens_q"].tolist() == [0, 3, 9, 10]
        assert kwargs["cu_seq_lens_k"] is kwargs["cu_seq_lens_q"]
        assert kwargs["max_length_q"] == kwargs["max_length_k"] == 6
        return SimpleNamespace(last_hidden_state=embeddings[input_ids].unsqueeze(-1))

    hidden = _unpadded_forward(forward, ids, mask, {}).last_hidden_state.squeeze(-1)
    torch.testing.assert_close(hidden, (ids * mask).float())
    (hidden * ids).sum().backward()
    torch.testing.assert_close(embeddings.grad, (ids * mask).flatten().float())


def test_reject_attention_that_cannot_read_flash_offsets():
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="sdpa"))
    with pytest.raises(ValueError, match="FlashAttention"):
        install_unpadded_decoder(model)
    with pytest.raises(ValueError, match="dense Qwen3"):
        install_unpadded_decoder(model.model)


def test_reject_cache_and_custom_positions(monkeypatch):
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation="sdpa")).train()
    # The refusal runs before the first attention call. No GPU backend is needed.
    monkeypatch.setattr(model.config, "_attn_implementation", "flash_attention_3")
    install_unpadded_decoder(model)
    ids = torch.tensor([[1, 2], [3, 4]])
    mask = torch.ones_like(ids)
    for key in ("cache", "past_key_values", "use_cache", "position_ids"):
        with pytest.raises(ValueError, match="without a cache"):
            model.model(input_ids=ids, attention_mask=mask, **{key: True})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
