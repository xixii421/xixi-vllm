from torch import nn

from ..layers import Attention, RMSNorm, RotaryEmbedding, SiluAndMul
from ..layers.qk_norm_rope import qk_norm_rope
from ..layers.next_norm import NextRMSNorm


class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()

        self.gate_up_proj = nn.Linear(hidden_size, intermediate_size * 2, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = SiluAndMul()

    def forward(self, x):
        x = self.gate_up_proj(x)
        return self.down_proj(self.act_fn(x))


class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_id=0):
        super().__init__()
        self.gated = config.model_type == "qwen3_next"
        norm = NextRMSNorm if self.gated else RMSNorm
        self.head_dim = (
            getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        )
        self.num_heads, self.num_kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.qkv_proj = nn.Linear(
            config.hidden_size,
            (self.num_heads * (2 if self.gated else 1) + 2 * self.num_kv_heads) * self.head_dim,
            bias=getattr(config, "attention_bias", False),
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_size, self.kv_size = (
            self.num_heads * self.head_dim * (2 if self.gated else 1),
            self.num_kv_heads * self.head_dim,
        )
        self.attn = Attention(self.num_heads, self.head_dim, self.num_kv_heads, layer_id=layer_id)
        self.q_norm = norm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = norm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, positions, hidden_states, rotary_emb, attn):
        q, k, v = self.qkv_proj(hidden_states).split([self.q_size, self.kv_size, self.kv_size], -1)
        if self.gated:
            q, gate = q.unflatten(-1, (self.num_heads, 2 * self.head_dim)).chunk(2, dim=-1)
        else:
            q = q.unflatten(-1, (self.num_heads, self.head_dim))
        k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
        v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
        q, k = qk_norm_rope(
            q,
            k,
            self.q_norm.weight,
            self.k_norm.weight,
            positions,
            rotary_emb.cos_sin_cache,
            self.q_norm.eps,
            self.gated,
        )
        output = self.attn(q, k, v, attn)
        if self.gated:
            output = (
                output.unflatten(-1, (self.num_heads, self.head_dim)) * gate.sigmoid()
            ).flatten(-2)
        return self.o_proj(output)
