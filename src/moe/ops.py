import torch
import torch.nn.functional as F

from ..compute.layers.ops import silu_and_mul

from .kernels.grouped_gemm import BLOCK_M, grouped_gemm
from .kernels.combine import combine_routes


def group_routes(expert_ids, num_experts):
    flat_ids = expert_ids.reshape(-1)
    route_order = torch.argsort(flat_ids, stable=True)
    counts = torch.zeros(num_experts, dtype=torch.int32, device=expert_ids.device)
    counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int32))
    expert_offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    tile_counts = (counts + BLOCK_M - 1) // BLOCK_M
    tile_offsets = F.pad(tile_counts.cumsum(0, dtype=torch.int32), (1, 0))
    return route_order, expert_offsets, tile_offsets


def grouped_experts(hidden, expert_ids, routing_weights, w13, w2):
    if not hidden.shape[0]:
        return torch.empty_like(hidden)
    if not hidden.is_cuda:
        raise ValueError("TileLang experts require CUDA tensors")
    tokens, width = hidden.shape
    top_k, experts = expert_ids.shape[1], w13.shape[0]
    route_order, expert_offsets, tile_offsets = group_routes(expert_ids, experts)
    rows = tokens * top_k
    dtype = str(hidden.dtype).removeprefix("torch.")
    first = grouped_gemm(rows, tokens, width, w13.shape[1], experts, top_k, True, dtype)
    gate_up = first(hidden, w13, route_order, expert_offsets, tile_offsets)
    intermediate = silu_and_mul(gate_up)
    second = grouped_gemm(rows, rows, intermediate.shape[1], width, experts, top_k, False, dtype)
    down = second(intermediate, w2, route_order, expert_offsets, tile_offsets)
    combine = combine_routes(tokens, width, top_k, dtype)
    return combine(down.view(tokens, top_k, width), routing_weights)
