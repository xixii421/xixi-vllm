import glob
import os
from collections.abc import Iterable
from contextlib import contextmanager

import torch
from safetensors import safe_open
from torch import nn
from tqdm import tqdm

@contextmanager
def default_dtype_context(dtype: torch.dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def safetensors_weights_iterator(hf_folder: str, select=None) -> Iterable[tuple[str, torch.Tensor]]:
    files = sorted(glob.glob(os.path.join(hf_folder, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors files found in {hf_folder}")

    for path in tqdm(files, desc="Loading weights"):
        with safe_open(path, framework="pt", device="cpu") as shard:
            for name in shard.keys():
                if select is None or select(name):
                    yield name, shard.get_tensor(name)


def load_model(model: nn.Module, hf_folder: str) -> nn.Module:
    model.load_weights(safetensors_weights_iterator(hf_folder, model.accepts_weight))
    return model
