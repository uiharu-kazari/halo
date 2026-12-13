"""A shared decoding control. Only label counts and the generated prefix reach the mask."""

from string import ascii_uppercase

import torch


class Permutation:
    """Generate each available label once, then EOS. No times, deadlines or solutions."""

    def __init__(self, tokenizer, lengths, prompt_width, device, *, screen=None):
        self.screen = screen
        maximum = max(lengths)
        if maximum < 1 or maximum > 26:
            raise ValueError("Expected 1–26 stops")
        self.prompt_width = prompt_width
        ids = []
        for space in ("", " "):
            encoded = [tokenizer.encode(space + c, add_special_tokens=False) for c in ascii_uppercase[:maximum]]
            if any(len(tokens) != 1 for tokens in encoded):
                raise ValueError("Each route symbol must be a single token")
            ids.append(torch.tensor([tokens[0] for tokens in encoded], device=device))
        self.first, self.rest = ids
        self.eos = tokenizer.eos_token_id
        self.length = torch.tensor(lengths, device=device)
        self.available = torch.arange(maximum, device=device)[None, :] < self.length[:, None]

    def __call__(self, input_ids, scores):
        generated = input_ids[:, self.prompt_width :]
        step = generated.shape[1]
        ids = self.first if step == 0 else self.rest
        allowed = self.available
        if step:
            allowed = allowed & (generated[:, :1] != self.first[None, :])
            if step > 1:
                used = (generated[:, 1:, None] == self.rest[None, None, :]).any(dim=1)
                allowed = allowed & ~used
        if self.screen is not None:
            symbols = torch.where(torch.arange(step, device=scores.device)[:, None] == 0, self.first, self.rest)
            prefix = (generated[:, :, None] == symbols[None, :, :]).long().argmax(dim=-1) + 1
            allowed = self.screen.filter_choices(allowed, prefix)
        out = torch.full_like(scores, -torch.inf)
        out[:, ids] = scores.index_select(1, ids).masked_fill(~allowed, -torch.inf)
        out[:, self.eos] = torch.where(self.length <= step, 0.0, -torch.inf)
        return out
