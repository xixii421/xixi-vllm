import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM, Qwen3NextConfig, Qwen3NextForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compute.models.qwen_moe import QwenMoeForCausalLM as Model
from src.compute.models.loader import safetensors_weights_iterator
from src.moe.block import route_experts
from src.moe.dispatch import AllToAllDispatcher, ExpertParallel


def config(**kwargs):
    values = dict(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=512,
    )
    values.update(kwargs)
    return Qwen3MoeConfig(**values)


def unpack_experts(state):
    for name, value in state.items():
        if name.endswith("experts.gate_up_proj"):
            for expert, tensor in enumerate(value):
                for projection, part in zip(("gate_proj", "up_proj"), tensor.chunk(2, dim=0)):
                    yield name.replace("gate_up_proj", f"{expert}.{projection}.weight"), part
        elif name.endswith("experts.down_proj"):
            for expert, tensor in enumerate(value):
                yield name.replace("down_proj", f"{expert}.down_proj.weight"), tensor
        else:
            yield name, value


def ep_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        dispatcher = AllToAllDispatcher(ExpertParallel.from_group(), 4)
        for empty_receiver, empty_source in ((False, False), (True, False), (False, True)):
            hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4) + rank * 20
            ids = (
                torch.tensor([[3, 0], [0, 3], [2, 0]])
                if rank
                else torch.tensor([[1, 2], [2, 0], [1, 3]])
            )
            if empty_receiver:
                ids = ids % 2
            weights = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6]])
            if empty_source and rank == 1:
                hidden, ids, weights = hidden[:0], ids[:0], weights[:0]
            local, local_ids, plan = dispatcher.dispatch(hidden, ids, weights)
            global_ids = local_ids.squeeze(1) + rank * 2
            local_output = local * (global_ids[:, None] + 1)
            actual = dispatcher.combine(local_output, plan)
            expected = hidden * ((ids + 1) * weights).sum(1, keepdim=True)
            torch.testing.assert_close(actual, expected)
    finally:
        dist.destroy_process_group()


class MoeTests(unittest.TestCase):
    def test_router_keeps_checkpoint_normalization(self):
        logits = torch.tensor([[1.0, 3.0, -1.0, 2.0]], dtype=torch.bfloat16)
        expected, indices = logits.float().softmax(-1).topk(2, dim=-1)
        for normalize in (False, True):
            weights, ids = route_experts(logits, 2, norm_topk_prob=normalize)
            target = expected / expected.sum(-1, keepdim=True) if normalize else expected
            torch.testing.assert_close(ids, indices)
            torch.testing.assert_close(weights, target)

    def test_fused_and_separate_expert_files_load_the_same(self):
        cfg = config(mlp_only_layers=[0])
        reference = Qwen3MoeForCausalLM(cfg)
        fused, separate = Model(cfg), Model(cfg)
        fused.load_weights(reference.state_dict().items())
        separate.load_weights(unpack_experts(reference.state_dict()))
        for key, value in fused.state_dict().items():
            torch.testing.assert_close(value, separate.state_dict()[key], rtol=0, atol=0)
        attention = fused.model.layers[1].self_attn
        source = reference.model.layers[1].self_attn
        torch.testing.assert_close(
            attention.qkv_proj.weight,
            torch.cat([source.q_proj.weight, source.k_proj.weight, source.v_proj.weight]),
        )

    def test_tied_weights_share_storage(self):
        cfg = config(tie_word_embeddings=True)
        reference, model = Qwen3MoeForCausalLM(cfg), Model(cfg)
        model.load_weights(reference.state_dict().items())
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        torch.testing.assert_close(model.lm_head.weight, reference.lm_head.weight)
        hidden = torch.randn(3, cfg.hidden_size)
        output = torch.empty(3, cfg.vocab_size)
        with torch.inference_mode():
            model.compute_logits(hidden, out=output)
        torch.testing.assert_close(output, F.linear(hidden, model.lm_head.weight))

    def test_expert_parallel_loads_only_local_range(self):
        cfg = config()
        reference = Qwen3MoeForCausalLM(cfg)
        model = Model(cfg, parallel=ExpertParallel(None, 2, 1))
        model.load_weights(unpack_experts(reference.state_dict()))
        for actual, original in zip(model.model.layers, reference.model.layers):
            torch.testing.assert_close(
                actual.mlp.experts.w13_weight, original.mlp.experts.gate_up_proj[2:]
            )
            torch.testing.assert_close(
                actual.mlp.experts.w2_weight, original.mlp.experts.down_proj[2:]
            )

    def test_zero_experts_uses_dense_mlp(self):
        model = Model(config(num_experts=0))
        self.assertTrue(all(hasattr(layer.mlp, "down_proj") for layer in model.model.layers))

    def test_next_eight_rank_weight_slices(self):
        cfg = Qwen3NextConfig(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            moe_intermediate_size=64, shared_expert_intermediate_size=64,
            num_hidden_layers=2, full_attention_interval=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=32,
            num_experts=8, num_experts_per_tok=2, max_position_embeddings=128,
        )
        reference = Qwen3NextForCausalLM(cfg)
        for rank in range(8):
            model = Model(cfg, parallel=ExpertParallel(None, 8, rank))
            model.load_weights(unpack_experts(reference.state_dict()))
            for actual, source in zip(model.model.layers, reference.model.layers):
                torch.testing.assert_close(
                    actual.mlp.experts.w13_weight,
                    source.mlp.experts.gate_up_proj[rank : rank + 1],
                )
                torch.testing.assert_close(
                    actual.mlp.shared_expert.gate_up_proj.weight,
                    torch.cat([
                        source.mlp.shared_expert.gate_proj.weight,
                        source.mlp.shared_expert.up_proj.weight,
                    ]),
                )
            torch.testing.assert_close(
                model.model.layers[0].self_attn.in_proj_qkvz.weight,
                reference.model.layers[0].linear_attn.in_proj_qkvz.weight,
            )
            torch.testing.assert_close(model.lm_head.weight, reference.lm_head.weight)
        with tempfile.TemporaryDirectory() as folder:
            from safetensors.torch import save_file

            state = dict(unpack_experts(reference.state_dict()))
            state["mtp.fc.weight"] = torch.ones(1)
            save_file(state, str(Path(folder) / "model.safetensors"))
            keys = dict(safetensors_weights_iterator(folder, model.accepts_weight))
            self.assertNotIn("mtp.fc.weight", keys)
            self.assertNotIn("model.layers.0.mlp.experts.0.down_proj.weight", keys)
            self.assertIn("model.layers.0.mlp.experts.7.down_proj.weight", keys)

    def test_ep_roundtrip_with_empty_receiver(self):
        with tempfile.TemporaryDirectory() as folder:
            rendezvous = "file://" + str(Path(folder) / "rendezvous")
            mp.spawn(ep_worker, args=(rendezvous,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
