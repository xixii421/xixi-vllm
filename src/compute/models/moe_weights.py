import re

import torch


def copy_weight(target, source):
    if target.shape != source.shape:
        raise ValueError(f"Weight shape mismatch: {source.shape} != {target.shape}")
    target.copy_(source)


def accepts_weight(model, name):
    if name.startswith("mtp."):
        return False
    match = re.match(r"model.layers\.(\d+)\.mlp\.experts\.(\d+)\.", name)
    if match:
        experts = model.model.layers[int(match[1])].mlp.experts
        return experts.expert_start <= int(match[2]) < experts.expert_start + experts.num_experts
    return True


@torch.no_grad()
def load_weights(model, weights):
    params = dict(model.named_parameters(remove_duplicate=False))
    for name, weight in weights:
        if not accepts_weight(model, name):
            continue
        name = name.replace(".linear_attn.", ".self_attn.")
        expert = re.fullmatch(
            r"model.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight", name
        )
        fused = re.fullmatch(
            r"model.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)(?:\.weight)?", name
        )
        if expert:
            layer, expert_id, projection = int(expert[1]), int(expert[2]), expert[3]
            model.model.layers[layer].mlp.experts.load_expert(expert_id, projection, weight)
        elif fused:
            layer, projection = int(fused[1]), fused[2]
            model.model.layers[layer].mlp.experts.load_fused(projection, weight)
        else:
            target = params.get(name)
            if target is None:
                layer_id = int(name.split("layers.")[1].split(".")[0])
                layer = model.model.layers[layer_id]
                projection = name.split(".")[-2]
                if projection in ("q_proj", "k_proj", "v_proj"):
                    attn = layer.self_attn
                    offset, size = {
                        "q_proj": (0, attn.q_size),
                        "k_proj": (attn.q_size, attn.kv_size),
                        "v_proj": (attn.q_size + attn.kv_size, attn.kv_size),
                    }[projection]
                    target = params[name.replace(projection, "qkv_proj")][offset : offset + size]
                else:
                    packed = params[name.replace(projection, "gate_up_proj")]
                    gate, up = packed.chunk(2, dim=0)
                    target = {"gate_proj": gate, "up_proj": up}[projection]
            copy_weight(target, weight)
