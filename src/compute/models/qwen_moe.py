import torch
from torch import nn

from ..layers import RMSNorm, RotaryEmbedding
from ..layers.next_norm import NextRMSNorm
from ..layers.delta import GatedDeltaNet, ModelInputs, RecurrentInputs
from .qwen3 import Qwen3Attention, Qwen3MLP

from ...moe.block import SharedMoeBlock, SparseMoeBlock
from .moe_weights import accepts_weight, load_weights


class MoeDecoderLayer(nn.Module):
    def __init__(self, config, layer_id, *, parallel, kind="full_attention", cache_id=None):
        super().__init__()
        cache_id = layer_id if cache_id is None else cache_id
        mixer = GatedDeltaNet if kind == "linear_attention" else Qwen3Attention
        self.self_attn = mixer(config, cache_id)
        norm = NextRMSNorm if config.model_type == "qwen3_next" else RMSNorm
        moe = (
            SharedMoeBlock
            if getattr(config, "shared_expert_intermediate_size", 0)
            else SparseMoeBlock
        )
        is_sparse = layer_id not in config.mlp_only_layers
        is_sparse &= config.num_experts > 0 and (layer_id + 1) % config.decoder_sparse_step == 0
        self.mlp = (
            moe(config, parallel=parallel)
            if is_sparse
            else Qwen3MLP(config.hidden_size, config.intermediate_size)
        )
        self.input_layernorm = norm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = norm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, positions, hidden, residual, attn, rotary_emb):
        hidden, residual = self.input_layernorm(hidden, residual)
        hidden = self.self_attn(positions, hidden, rotary_emb, attn)
        hidden, residual = self.post_attention_layernorm(hidden, residual)
        return self.mlp(hidden), residual


class QwenMoeForCausalLM(nn.Module):
    def __init__(self, config, *, parallel=None):
        super().__init__()
        self.config = config
        stateful = config.model_type == "qwen3_next"
        norm = NextRMSNorm if stateful else RMSNorm
        self.inputs = RecurrentInputs() if stateful else ModelInputs()
        self.model = nn.Module()
        self.model.rotary_emb = RotaryEmbedding.from_config(config)
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        types = config.layer_types if stateful else ["full_attention"] * config.num_hidden_layers
        indices = {kind: 0 for kind in set(types)}
        self.model.layers = nn.ModuleList()
        for layer_id, kind in enumerate(types):
            self.model.layers.append(
                MoeDecoderLayer(
                    config, layer_id, parallel=parallel, kind=kind, cache_id=indices[kind]
                )
            )
            indices[kind] += 1
        self.model.norm = norm(config.hidden_size, eps=config.rms_norm_eps)
        tied = config.tie_word_embeddings
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False, device="meta" if tied else None
        )
        self.tie_weights()

    def tie_weights(self):
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids, positions, attn):
        attn = self.inputs(attn)
        hidden, residual = self.model.embed_tokens(input_ids), None
        for layer in self.model.layers:
            hidden, residual = layer(positions, hidden, residual, attn, self.model.rotary_emb)
        return self.model.norm(hidden, residual)[0]

    def compute_logits(self, hidden, out=None):
        if out is not None:
            return torch.mm(hidden, self.lm_head.weight.t(), out=out)
        return self.lm_head(hidden)

    def load_weights(self, weights):
        load_weights(self, weights)

    def accepts_weight(self, name):
        return accepts_weight(self, name)
