from collections import deque
from copy import copy

import torch

from .manager import KVManager


def cache_config(config):
    hf = copy(config.hf_config)
    if hf.model_type == "qwen3_next":
        hf.num_hidden_layers = hf.layer_types.count("full_attention")
    return hf


def state_bytes(config, dtype):
    hf = config.hf_config
    if hf.model_type != "qwen3_next":
        return 0
    layers = hf.layer_types.count("linear_attention")
    channels = (
        2 * hf.linear_num_key_heads * hf.linear_key_head_dim
        + hf.linear_num_value_heads * hf.linear_value_head_dim
    )
    conv = channels * hf.linear_conv_kernel_dim * dtype.itemsize
    delta = hf.linear_num_value_heads * hf.linear_key_head_dim * hf.linear_value_head_dim * 4
    return layers * config.max_num_seqs * (conv + delta)


class RecurrentState:
    def __init__(self, config, pages, device, dtype):
        hf = config.hf_config
        layers = hf.layer_types.count("linear_attention")
        slots = config.max_num_seqs
        channels = (
            2 * hf.linear_num_key_heads * hf.linear_key_head_dim
            + hf.linear_num_value_heads * hf.linear_value_head_dim
        )
        self.conv = torch.zeros(
            layers, slots, channels, hf.linear_conv_kernel_dim, device=device, dtype=dtype
        )
        self.delta = torch.zeros(
            layers,
            slots,
            hf.linear_num_value_heads,
            hf.linear_key_head_dim,
            hf.linear_value_head_dim,
            device=device,
            dtype=torch.float32,
        )
        self.page_to_slot = torch.full((pages,), -1, device=device, dtype=torch.int32)
        self.decode_offsets = torch.arange(slots + 1, device=device, dtype=torch.int32)
        self.free = deque(range(slots))
        self.owners = {}

    def acquire(self, seq):
        slot = self.free.popleft()
        self.owners[seq.seq_id] = slot
        self.conv[:, slot].zero_()
        self.delta[:, slot].zero_()
        self.page_to_slot[seq.block_table[0]] = slot

    def release(self, seq):
        slot = self.owners.pop(seq.seq_id)
        self.page_to_slot[seq.block_table[0]] = -1
        self.free.append(slot)


class HybridKVManager(KVManager):
    def __init__(self, config, num_blocks, device, dtype):
        super().__init__(
            cache_config(config),
            num_blocks=num_blocks,
            block_size=config.block_size,
            device=device,
            dtype=dtype,
            prefix_backend="none",
        )
        self.recurrent = RecurrentState(config, num_blocks, device, dtype)

    def allocate(self, seq, token_budget=None):
        if not self.recurrent.free:
            return False
        if not super().allocate(seq, token_budget):
            return False
        self.recurrent.acquire(seq)
        return True

    def deallocate(self, seq, *, publish=True):
        if seq.seq_id in self.recurrent.owners:
            self.recurrent.release(seq)
        super().deallocate(seq, publish=False)
