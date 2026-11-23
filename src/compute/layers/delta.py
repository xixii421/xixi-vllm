import torch
import torch.nn.functional as F
from torch import nn

from .attention import current_metadata
from .conv_kernel import causal_conv
from .delta_kernel import delta_scan


@torch.library.custom_op("vllm::next_conv", mutates_args=("state",))
def next_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    return causal_conv(
        x.shape[0],
        slots.numel(),
        state.shape[0],
        x.shape[1],
        weight.shape[1],
        str(x.dtype).removeprefix("torch."),
    )(x, weight, state, offsets, slots)


@next_conv.register_fake
def _conv_fake(x, weight, state, offsets, slots):
    return torch.empty_like(x)


@torch.library.custom_op("vllm::next_delta", mutates_args=("state",))
def next_delta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    offsets: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    return delta_scan(
        q.shape[0],
        slots.numel(),
        state.shape[0],
        q.shape[1],
        v.shape[1],
        q.shape[2],
        v.shape[2],
        str(q.dtype).removeprefix("torch."),
    )(q, k, v, decay, beta, state, offsets, slots)


@next_delta.register_fake
def _delta_fake(q, k, v, decay, beta, state, offsets, slots):
    return torch.empty_like(v)


class GatedNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden, gate):
        normalized = F.rms_norm(hidden.float(), (hidden.shape[-1],), eps=self.eps).to(hidden.dtype)
        return ((normalized * self.weight).float() * F.silu(gate.float())).to(hidden.dtype)


class GatedDeltaNet(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        self.layer_id = layer_id
        self.key_heads = config.linear_num_key_heads
        self.value_heads = config.linear_num_value_heads
        self.key_dim = config.linear_key_head_dim
        self.value_dim = config.linear_value_head_dim
        self.ratio = self.value_heads // self.key_heads
        self.keys = self.key_heads * self.key_dim
        self.values = self.value_heads * self.value_dim
        channels = 2 * self.keys + self.values
        self.in_proj_qkvz = nn.Linear(
            config.hidden_size, 2 * self.keys + 2 * self.values, bias=False
        )
        self.in_proj_ba = nn.Linear(config.hidden_size, 2 * self.value_heads, bias=False)
        self.conv1d = nn.Conv1d(
            channels, channels, config.linear_conv_kernel_dim, groups=channels, bias=False
        )
        self.dt_bias = nn.Parameter(torch.ones(self.value_heads))
        self.A_log = nn.Parameter(torch.zeros(self.value_heads))
        self.norm = GatedNorm(self.value_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.values, config.hidden_size, bias=False)

    def forward(self, positions, hidden, rotary_emb, attn):
        tokens = hidden.shape[0]
        projected = self.in_proj_qkvz(hidden).view(
            tokens, self.key_heads, 2 * self.key_dim + 2 * self.ratio * self.value_dim
        )
        q, k, v, z = projected.split(
            (self.key_dim, self.key_dim, self.ratio * self.value_dim, self.ratio * self.value_dim),
            dim=-1,
        )
        mixed = torch.cat((q.flatten(1), k.flatten(1), v.flatten(1)), dim=-1)
        state = current_metadata().recurrent
        mixed = next_conv(
            mixed,
            self.conv1d.weight.squeeze(1),
            state.conv[self.layer_id],
            attn.cu_seqlens_q,
            attn.state_slots,
        )
        q, k, v = mixed.split((self.keys, self.keys, self.values), dim=-1)
        q = q.reshape(tokens, self.key_heads, self.key_dim).contiguous()
        k = k.reshape(tokens, self.key_heads, self.key_dim).contiguous()
        v = v.reshape(tokens, self.value_heads, self.value_dim).contiguous()
        ba = self.in_proj_ba(hidden).view(tokens, self.key_heads, 2 * self.ratio)
        b, a = (part.reshape(tokens, self.value_heads) for part in ba.chunk(2, dim=-1))
        beta = b.sigmoid().float()
        decay = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        output = next_delta(
            q, k, v, decay, beta, state.delta[self.layer_id], attn.cu_seqlens_q, attn.state_slots
        )
        output = self.norm(output, z.reshape(tokens, self.value_heads, self.value_dim))
        return self.out_proj(output.flatten(1))


class ModelInputs(nn.Module):
    def forward(self, attn):
        return attn


class RecurrentInputs(ModelInputs):
    def forward(self, attn):
        state = current_metadata().recurrent
        first = attn.block_tables[:, 0]
        slots = state.page_to_slot[first.clamp_min(0)]
        slots = torch.where(first >= 0, slots, -1)
        offsets = (
            attn.cu_seqlens_q if attn.is_prefill else state.decode_offsets[: first.shape[0] + 1]
        )
        return attn._replace(state_slots=slots, cu_seqlens_q=offsets)
