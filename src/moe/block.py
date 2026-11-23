import torch
from torch import nn
from ..compute.models.qwen3 import Qwen3MLP

from .dispatch import AllToAllDispatcher, ExpertParallel
from .experts import Experts


def route_experts(logits, top_k, *, norm_topk_prob):
    if not 1 <= top_k <= logits.shape[-1]:
        raise ValueError("top_k must be in [1, num_experts]")
    scores = logits.float().softmax(-1)
    weights, ids = torch.topk(scores, top_k, dim=-1)
    if norm_topk_prob:
        weights = weights / weights.sum(-1, keepdim=True)
    return weights, ids


class SparseMoeBlock(nn.Module):
    def __init__(self, config, *, parallel=None, expert_compute=None):
        super().__init__()
        self.parallel = parallel or ExpertParallel.local()
        self.top_k = int(config.num_experts_per_tok)
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", False))
        num_experts, hidden = int(config.num_experts), config.hidden_size
        start, end = self.parallel.expert_range(num_experts)
        self.gate = nn.Linear(hidden, num_experts, bias=False)
        self.experts = Experts(
            end - start,
            hidden,
            config.moe_intermediate_size,
            compute=expert_compute,
            expert_start=start,
        )
        self.dispatcher = (
            AllToAllDispatcher(self.parallel, num_experts) if self.parallel.size > 1 else None
        )

    def route(self, hidden):
        return route_experts(self.gate(hidden), self.top_k, norm_topk_prob=self.norm_topk_prob)

    def forward(self, hidden_states):
        shape = hidden_states.shape
        hidden = hidden_states.reshape(-1, shape[-1])
        weights, ids = self.route(hidden)
        if self.dispatcher is None:
            output = self.experts(hidden, ids, weights)
        else:
            local, local_ids, plan = self.dispatcher.dispatch(hidden, ids, weights)
            unit_weights = torch.ones_like(local_ids, dtype=torch.float32)
            local_output = self.experts(local, local_ids, unit_weights)
            output = self.dispatcher.combine(local_output, plan)
        return output.reshape(shape)


class SharedMoeBlock(SparseMoeBlock):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.shared_expert = Qwen3MLP(config.hidden_size, config.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        shared = (
            self.shared_expert(hidden_states) * self.shared_expert_gate(hidden_states).sigmoid()
        )
        return super().forward(hidden_states) + shared
