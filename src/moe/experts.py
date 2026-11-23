import torch
from torch import nn


def tilelang_experts(hidden, ids, weights, w13, w2):
    from .ops import grouped_experts

    return grouped_experts(hidden, ids, weights, w13, w2)


class Experts(nn.Module):
    def __init__(
        self, num_experts, hidden_size, intermediate_size, *, expert_start=0, compute=None
    ):
        super().__init__()
        self.expert_start = expert_start
        self.num_experts = num_experts
        self.intermediate_size = intermediate_size
        self.compute = compute or tilelang_experts
        self.w13_weight = nn.Parameter(torch.empty(num_experts, 2 * intermediate_size, hidden_size))
        self.w2_weight = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))

    def load_expert(self, global_id, projection, weight):
        local = global_id - self.expert_start
        if not 0 <= local < self.num_experts:
            return False
        i = self.intermediate_size
        slices = {
            "gate_proj": self.w13_weight.data[local, :i],
            "up_proj": self.w13_weight.data[local, i:],
            "down_proj": self.w2_weight.data[local],
        }
        target = slices[projection]
        if target.shape != weight.shape:
            raise ValueError(f"expert {global_id} {projection}: {weight.shape} != {target.shape}")
        target.copy_(weight)
        return True

    def load_fused(self, projection, weight):
        target = {"gate_up_proj": self.w13_weight, "down_proj": self.w2_weight}[projection]
        weight = weight[self.expert_start : self.expert_start + self.num_experts]
        if weight.shape != target.shape:
            raise ValueError(f"fused {projection}: {weight.shape} != {target.shape}")
        target.data.copy_(weight)

    def forward(self, hidden, ids, weights):
        return self.compute(hidden, ids, weights, self.w13_weight, self.w2_weight)
