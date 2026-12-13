"""Run the text decoder on attended tokens only, restoring its padded output before the LM head."""

import functools
import logging

import torch
from transformers import Qwen3ForCausalLM
from transformers import modeling_flash_attention_utils as flash_utils

from halo.models.attention.selection import effective_attn_implementation, is_flash_attn_implementation

logger = logging.getLogger(__name__)


def _unpadded_forward(forward, input_ids, attention_mask, kwargs):
    """One FlashAttention document per source row. RoPE still sees the column in the original left-padded batch."""
    batch, width = input_ids.shape
    indices, offsets, longest = flash_utils._get_unpad_data(attention_mask)
    kwargs.update(
        position_ids=indices.remainder(width).unsqueeze(0),
        cu_seq_lens_q=offsets,
        cu_seq_lens_k=offsets,
        max_length_q=longest,
        max_length_k=longest,
        use_cache=False,
    )
    ids = input_ids.flatten().index_select(0, indices)
    outputs = forward(input_ids=ids.unsqueeze(0), attention_mask=None, **kwargs)
    outputs.last_hidden_state = flash_utils._pad_input(outputs.last_hidden_state[0], indices, batch, width)
    return outputs


def install_unpadded_decoder(model: torch.nn.Module) -> None:
    """Compact this policy's training rows. The offline collator supplies one nonempty prompt per row."""
    if not isinstance(model, Qwen3ForCausalLM):
        raise ValueError("Unpadded offline GRPO needs dense Qwen3 text. Unset HALO_GRPO_UNPAD for other models.")
    backend = effective_attn_implementation(model.config)
    if not is_flash_attn_implementation(backend):
        raise ValueError(f"Unpadded offline GRPO needs FlashAttention, got {backend}. Unset HALO_GRPO_UNPAD.")
    backbone = model.model
    original = backbone.forward
    if getattr(original, "_halo_unpadded", False):
        return

    @functools.wraps(original)
    def forward(input_ids=None, attention_mask=None, **kwargs):
        if not backbone.training:
            return original(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        if (
            input_ids is None
            or attention_mask is None
            or attention_mask.shape != input_ids.shape
            or kwargs.get("position_ids") is not None
            or kwargs.get("cache") is not None
            or kwargs.get("past_key_values") is not None
            or kwargs.get("use_cache")
            or kwargs.get("output_attentions", model.config.output_attentions)
            or kwargs.get("output_hidden_states", model.config.output_hidden_states)
        ):
            raise ValueError("Unpadded GRPO needs masked rows without a cache, custom positions or saved states.")
        return _unpadded_forward(original, input_ids, attention_mask, kwargs)

    forward._halo_unpadded = True
    backbone.forward = forward
    logger.info(f"Unpadded decoder: {backend}, one document per row, original position ids.")
