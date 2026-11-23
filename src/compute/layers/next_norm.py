import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _norm(
    X,
    R,
    W,
    Y,
    RO,
    N: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(X + row * D + col, col < D, other=0).to(tl.float32)
    if HAS_RESIDUAL:
        value += tl.load(R + row * D + col, col < D, other=0).to(tl.float32)
        value = value.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(RO + row * D + col, value, col < D)
    inv = tl.rsqrt(tl.sum(value * value, 0) / D + EPS)
    weight = 1 + tl.load(W + col, col < D, other=0).to(tl.float32)
    tl.store(Y + row * D + col, value * inv * weight, col < D)


@torch.library.custom_op("vllm::next_rmsnorm", mutates_args=())
def next_rmsnorm(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    y, out_residual = torch.empty_like(x), torch.empty_like(x)
    width = x.shape[-1]
    _norm[(x.numel() // width,)](
        x,
        residual,
        weight,
        y,
        out_residual,
        x.numel() // width,
        width,
        eps,
        residual is not None,
        triton.next_power_of_2(width),
    )
    return y, out_residual


@next_rmsnorm.register_fake
def _fake(x, residual, weight, eps):
    return torch.empty_like(x), torch.empty_like(x)


class NextRMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, hidden, residual=None):
        return next_rmsnorm(hidden, residual, self.weight, self.eps)
