"""Optional hybrid probe. Only travel times and deadlines from the prompt are used."""

import torch


class Reachability:
    """Remove choices that would immediately make another deadline unreachable.

    This is a one-step necessary condition on these directed metric maps. A convenient
    Euclidean or grid distance satisfies the triangle inequality, as does our directed
    surcharge. A direct hop is a lower bound on any detour. If every choice already
    fails, keep all remaining labels and let the usual replay decide feasibility.
    """

    def __init__(self, problems, device):
        size = max(len(due) for times, due in problems)
        padded, limits = [], []
        for times, due in problems:
            gap = size - len(due)
            padded.append([line + [0] * gap for line in times] + [[0] * (size + 1)] * gap)
            limits.append(due + [0] * gap)
        self.times = torch.tensor(padded, device=device)
        self.due = torch.tensor(limits, device=device)
        self.batch = torch.arange(len(problems), device=device)

    def filter_choices(self, allowed, prefix):
        # Prefix uses one-based stop indices. Batch rows can have different lengths.
        path = torch.cat([torch.zeros_like(self.batch[:, None]), prefix], dim=1)
        elapsed = self.times[self.batch[:, None], path[:, :-1], path[:, 1:]].sum(dim=1)
        arrival = elapsed[:, None] + self.times[self.batch, path[:, -1], 1:]
        missed = arrival[:, :, None] + self.times[:, 1:, 1:] > self.due[:, None, :]
        safe = allowed & ~(missed & allowed[:, None, :]).any(dim=2)
        return torch.where(safe.any(dim=1, keepdim=True), safe, allowed)
