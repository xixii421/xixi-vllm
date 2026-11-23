from __future__ import annotations

import os
from dataclasses import dataclass, field

from transformers import AutoConfig, PretrainedConfig


@dataclass
class EngineConfig:
    model: str

    context_len: int = 4096
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    mix_prefill_decode: bool = True

    kvcache_block_size: int = 256
    gpu_memory_utilization: float = 0.9
    num_kvcache_blocks: int = 0
    prefix_backend: str = "none"

    enforce_eager: bool = True
    torch_compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_dynamic: bool = True
    dtype: str = "bfloat16"
    device: str = "cuda:0"
    enable_zos: bool = False

    enable_ep: bool = False
    ep_group: object = field(default=None, repr=False)

    hf_config: PretrainedConfig = field(init=False)

    def __post_init__(self) -> None:
        self.model = os.path.expanduser(self.model)
        if not os.path.isdir(self.model):
            raise FileNotFoundError(
                f"Model path not found: {self.model}. "
                "Use a local directory (e.g. ~/huggingface/Qwen3-0.6B)."
            )
        if self.kvcache_block_size % 256 != 0:
            raise ValueError("kvcache_block_size must be a multiple of 256 (FA2 paged)")
        if self.prefix_backend not in ("none", "hash", "radix"):
            raise ValueError(f"prefix_backend must be none|hash|radix, got {self.prefix_backend!r}")
        self.hf_config = AutoConfig.from_pretrained(self.model, trust_remote_code=True)
        self.context_len = min(
            self.context_len, getattr(self.hf_config, "max_position_embeddings", self.context_len)
        )

        if self.hf_config.model_type not in ("qwen3_moe", "qwen3_next"):
            raise ValueError("v5 supports Qwen3-MoE and Qwen3-Next checkpoints")
        if self.hf_config.model_type == "qwen3_next" and self.prefix_backend != "none":
            raise ValueError(
                "Next prefix reuse requires recurrent-state snapshots; use prefix_backend='none'"
            )
        hf = self.hf_config
        hf.head_dim = hf.head_dim or hf.hidden_size // hf.num_attention_heads
        if hf.head_dim not in (64, 128, 256):
            raise ValueError("v5 attention supports head_dim 64, 128 or 256")

        if self.enable_ep and (not self.enforce_eager or self.torch_compile or self.enable_zos):
            raise ValueError("Variable-split EP requires eager synchronous execution")

    @property
    def block_size(self) -> int:
        return self.kvcache_block_size
