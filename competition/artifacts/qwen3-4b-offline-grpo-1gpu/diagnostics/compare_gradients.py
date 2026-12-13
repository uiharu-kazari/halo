"""Same-batch BF16 diagnostic using the public checkpoint, independent of the official throughput run."""

import argparse
import json
import math
import statistics
import time
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import torch
from layout import MODEL, REVISION, groups_in_order
from transformers import Qwen3ForCausalLM

from halo.model_loading.buffer_repair import apply_buffer_repairs
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.attention.selection import preferred_flash_impl
from halo.models.attention.unpadded_decoder import install_unpadded_decoder
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.trainers.grpo.objective.offline_loss import offline_loss
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer


def build_model(backend, compact):
    torch.manual_seed(42)
    model = Qwen3ForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation=backend, device_map={"": "cuda:0"}
    )
    apply_family_patches(model.config, backend)
    model.config.use_cache = False
    model.train()
    apply_buffer_repairs(model)
    if compact:
        install_unpadded_decoder(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def backward(model, batch):
    model.zero_grad(set_to_none=True)
    trainer = SimpleNamespace(
        _scores_full_logits=True, beta=0.0, args=SimpleNamespace(policy_gradient_formulation="prob_weighted")
    )
    mask = batch["completion_attention_mask"]
    logps = OfflineGRPOTrainer._get_per_token_logps(trainer, model, *OfflineGRPOTrainer._joined_rows(batch))
    token_loss, _ = OfflineGRPOTrainer._token_objective(trainer, logps, batch["advantage"], None, -0.5)
    loss = offline_loss(token_loss, mask, batch["group_size"], loss_type="dapo", max_completion_length=6144)
    loss.backward()
    return loss.detach(), logps.detach()[mask.bool()].float()


def one_step(model, batch):
    loss, logps = backward(model, batch)
    grads = {name: p.grad.detach() for name, p in model.named_parameters() if p.grad is not None}
    assert len(grads) == len(list(model.parameters()))
    value = loss.detach().item()
    assert math.isfinite(value)
    return value, logps, grads


def compare(current, expected):
    loss, logps, grads = current
    reference_loss, reference_logps, reference_grads = expected
    assert grads.keys() == reference_grads.keys()
    dot = reference_norm2 = actual_norm2 = 0.0
    min_cos = 1.0
    for key in grads:
        x = grads[key].float().flatten()
        y = reference_grads[key].float().flatten()
        products = torch.stack([x @ y, x @ x, y @ y]).double().tolist()
        assert all(math.isfinite(s) for s in products)
        dot += products[0]
        actual_norm2 += products[1]
        reference_norm2 += products[2]
        if products[1] and products[2]:
            min_cos = min(min_cos, products[0] / math.sqrt(products[1] * products[2]))
        elif products[1] or products[2]:
            min_cos = 0.0
    delta = (logps - reference_logps).abs()
    return {
        "loss": loss,
        "reference_loss": reference_loss,
        "supervised_tokens": logps.numel(),
        "logp_max_abs": delta.max().item(),
        "logp_mean_abs": delta.mean().item(),
        "gradient_tensors": len(grads),
        "gradient_parameters": sum(g.numel() for g in grads.values()),
        "gradient_cosine_global": dot / math.sqrt(actual_norm2 * reference_norm2),
        "gradient_norm_ratio": math.sqrt(actual_norm2 / reference_norm2),
        "gradient_cosine_min": min_cos,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, collate = groups_in_order(args.canonical)
    batch = {k: v.cuda() for k, v in collate(rows[:8]).items()}
    models = {
        "sdpa": build_model("sdpa", False),
        "flash": build_model(preferred_flash_impl(), False),
        "compact": build_model(preferred_flash_impl(), True),
    }
    sdpa, flash, compact = [one_step(model, batch) for model in models.values()]
    result = {
        "flash_vs_sdpa": compare(flash, sdpa),
        "compact_vs_sdpa": compare(compact, sdpa),
        "compact_vs_flash": compare(compact, flash),
    }
    del sdpa, flash, compact
    batch = {k: v.cuda() for k, v in collate(rows[40:48]).items()}
    for model in models.values():
        backward(model, batch)
    timings = {name: [] for name in models}
    for order in permutations(models):
        for name in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            backward(models[name], batch)
            torch.cuda.synchronize()
            timings[name].append((time.perf_counter() - start) * 1000)
    result["batch6_forward_backward_ms"] = timings
    result["batch6_median_ms"] = {key: statistics.median(runs) for key, runs in timings.items()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
