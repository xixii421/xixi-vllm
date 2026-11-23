from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class ExpertParallel:
    group: object
    size: int
    rank: int

    @classmethod
    def local(cls):
        return cls(None, 1, 0)

    @classmethod
    def from_group(cls, group=None):
        if not dist.is_initialized():
            raise RuntimeError("Initialize a process group before enabling expert parallelism")
        return cls(group, dist.get_world_size(group), dist.get_rank(group))

    def expert_range(self, num_experts):
        if num_experts % self.size:
            raise ValueError("num_experts must be divisible by EP size")
        width = num_experts // self.size
        return self.rank * width, (self.rank + 1) * width


@dataclass
class DispatchPlan:
    token_rows: torch.Tensor
    weights: torch.Tensor
    send_counts: list[int]
    recv_counts: list[int]
    num_tokens: int


class AllToAllDispatcher:
    def __init__(self, parallel: ExpertParallel, num_experts: int):
        self.parallel = parallel
        parallel.expert_range(num_experts)
        self.experts_per_rank = num_experts // parallel.size

    def _exchange(self, tensor, send, recv):
        output = tensor.new_empty((sum(recv), *tensor.shape[1:]))
        dist.all_to_all_single(
            output,
            tensor.contiguous(),
            output_split_sizes=recv,
            input_split_sizes=send,
            group=self.parallel.group,
        )
        return output

    def dispatch(self, hidden, topk_ids, topk_weights):
        if self.parallel.size == 1:
            raise RuntimeError(
                "Single GPU bypasses dispatch; call the fused top-k experts directly"
            )
        k = topk_ids.shape[1]
        experts = topk_ids.reshape(-1)
        destinations = experts // self.experts_per_rank
        order = torch.argsort(destinations, stable=True)
        counts = torch.bincount(destinations, minlength=self.parallel.size).to(torch.int64)
        recv_counts = torch.empty_like(counts)
        dist.all_to_all_single(recv_counts, counts, group=self.parallel.group)
        send, recv = counts.cpu().tolist(), recv_counts.cpu().tolist()
        rows = torch.arange(hidden.shape[0], device=hidden.device).repeat_interleave(k)[order]
        packed = hidden.index_select(0, rows)
        local_ids = (experts[order] % self.experts_per_rank).to(torch.int64).unsqueeze(1)
        plan = DispatchPlan(rows, topk_weights.reshape(-1)[order], send, recv, hidden.shape[0])
        return (self._exchange(packed, send, recv), self._exchange(local_ids, send, recv), plan)

    def combine(self, local_output, plan):
        returned = self._exchange(local_output, plan.recv_counts, plan.send_counts)
        output = torch.zeros(
            (plan.num_tokens, returned.shape[-1]), device=returned.device, dtype=torch.float32
        )
        output.index_add_(0, plan.token_rows, returned.float() * plan.weights.float().unsqueeze(1))
        return output.to(returned.dtype)
