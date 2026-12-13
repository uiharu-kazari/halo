#!/usr/bin/env python
"""Compare padded and compact Qwen3 scoring, a checkpointed DAPO update and isolation across rows."""

from types import SimpleNamespace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.attention.selection import preferred_flash_impl
from halo.models.attention.unpadded_decoder import install_unpadded_decoder
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.cp_grpo import gradient_agreement, optimizer_step_agreement
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.rank_log import log
from tests.common.tolerances import TOL


def _batch():
    samples = []
    generator = torch.Generator().manual_seed(723)

    def ids(length):
        return torch.randint(1, TINY_QWEN3_CONFIG["vocab_size"], (length,), generator=generator).tolist()

    for index, (prompt, answer) in enumerate(((43, 23), (1, 0), (13, 61), (75, 11))):
        samples.append(
            {
                "prompt_input_ids": ids(prompt),
                "completion_input_ids": ids(answer),
                "group_id": index // 2,
                "group_size": 2,
                "advantage": 1.0 if index % 2 == 0 else -1.0,
            }
        )
    return {key: tensor.cuda() for key, tensor in OfflineGRPODataCollatorWithPadding()(samples).items()}


def _score(model, batch):
    return OfflineGRPOTrainer._get_per_token_logps(
        SimpleNamespace(_scores_full_logits=True), model, *OfflineGRPOTrainer._joined_rows(batch)
    )


def _step(model, batch):
    mask = batch["completion_attention_mask"]
    logps = _score(model, batch)
    token_loss, _ = offline_token_objective(
        logps, logps, batch["advantage"], policy_gradient_formulation="prob_weighted"
    )
    loss = offline_loss(token_loss, mask, batch["group_size"], loss_type="dapo", max_completion_length=None)
    loss.backward()
    gradients = {name: p.grad.float() for name, p in model.named_parameters() if p.grad is not None}
    torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0).step()
    updated = {name: p.detach().float() for name, p in model.named_parameters()}
    return logps.detach()[mask.bool()], loss.item(), gradients, updated


def _model(backend=None):
    torch.manual_seed(921)
    config = Qwen3Config(**TINY_QWEN3_CONFIG, attn_implementation=backend or preferred_flash_impl(), use_cache=False)
    model = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def check_step(backend):
    batch = _batch()
    padded = _model(backend)
    initial = {name: p.detach().float() for name, p in padded.named_parameters()}
    reference, loss, grads, weights = _step(padded, batch)
    compact = _model()
    install_unpadded_decoder(compact)
    actual, value, compact_grads, compact_weights = _step(compact, batch)
    match, direction, scale, cosine, ratio = gradient_agreement(compact_grads, grads)
    log(
        f"Padded {backend} vs compact {preferred_flash_impl()}: loss {loss} vs {value}, "
        f"max logp delta {(actual - reference).abs().max().item()}, min gradient cosine {cosine}, norm ratio {ratio}"
    )
    torch.testing.assert_close(actual, reference, atol=TOL.logprob_atol, rtol=0)
    torch.testing.assert_close(value, loss, rtol=0.01, atol=1e-6)
    assert match and direction and scale
    assert optimizer_step_agreement(compact_weights, weights, initial)


@torch.no_grad()
def check_isolation():
    model = _model()
    install_unpadded_decoder(model)
    batch = _batch()
    before = _score(model, batch)
    batch["prompt_input_ids"][0].fill_(11)
    batch["completion_input_ids"][0].fill_(11)
    after = _score(model, batch)
    assert not torch.equal(before[0], after[0])
    torch.testing.assert_close(before[1:], after[1:], rtol=0, atol=0)


@gpu_test_main(exact_world_size=1, prefix="unpadded_decoder", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    record_check(checks, "step_sdpa", lambda: check_step("sdpa"))
    record_check(checks, "step_flash", lambda: check_step(preferred_flash_impl()))
    record_check(checks, "isolation", check_isolation)
    return {"checks": checks}


if __name__ == "__main__":
    run()
