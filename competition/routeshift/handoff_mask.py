"""A batched necessary condition for all one-stop and two-stop continuations."""

import torch
from screen import Reachability


class PairScreen(Reachability):
    def __init__(self, problems, device):
        super().__init__(problems, device)
        # Indices are [batch, candidate, first, second]. After visiting candidate,
        # an order is possible if arrival is no later than both endpoint bounds.
        travel = self.times[:, 1:, 1:]
        latest_first = torch.minimum(self.due[:, :, None], self.due[:, None, :] - travel)
        ordered = latest_first[:, None, :, :] - travel[:, :, :, None]
        self.latest = torch.maximum(ordered, ordered.transpose(2, 3))

    def filter_choices(self, allowed, prefix):
        path = torch.cat([torch.zeros_like(self.batch[:, None]), prefix], dim=1)
        elapsed = self.times[self.batch[:, None], path[:, :-1], path[:, 1:]].sum(dim=1)
        arrival = elapsed[:, None] + self.times[self.batch, path[:, -1], 1:]
        # Diagonal pairs check single deadlines. Pairs containing the candidate
        # allow candidate first, so these entries impose no extra restriction.
        active = allowed[:, None, :, None] & allowed[:, None, None, :]
        impossible = (arrival[:, :, None, None] > self.latest) & active
        keep = allowed & ~impossible.any(dim=(2, 3))
        return torch.where(keep.any(dim=1, keepdim=True), keep, allowed)
