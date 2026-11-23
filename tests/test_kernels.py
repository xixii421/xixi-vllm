import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.moe.ops import group_routes, grouped_experts
from src.moe.kernels.combine import combine_routes


def reference(hidden, ids, weights, w13, w2):
    output = torch.zeros_like(hidden, dtype=torch.float32)
    for token in range(hidden.shape[0]):
        for lane in range(ids.shape[1]):
            expert = ids[token, lane].item()
            gate, up = F.linear(hidden[token : token + 1], w13[expert]).chunk(2, dim=-1)
            value = F.linear(F.silu(gate) * up, w2[expert])
            output[token] += value[0].float() * weights[token, lane]
    return output.to(hidden.dtype)


class KernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_combine_handles_tail_columns_and_non_power_of_two_topk(self):
        torch.manual_seed(42)
        for top_k in (1, 3, 10):
            with self.subTest(top_k=top_k):
                down = torch.randn(3, top_k, 97, device="cuda", dtype=torch.bfloat16)
                weights = torch.rand(3, top_k, device="cuda").softmax(-1)
                kernel = combine_routes(3, 97, top_k, "bfloat16")
                actual = kernel(down, weights)
                expected = (down.float() * weights[:, :, None]).sum(1).to(down.dtype)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.01, atol=0.005)

    @torch.inference_mode()
    def test_qwen3_30b_expert_shapes(self):
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        hidden = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
        w13 = torch.randn(128, 1536, 2048, device="cuda", dtype=hidden.dtype) / 2048**0.5
        w2 = torch.randn(128, 2048, 768, device="cuda", dtype=hidden.dtype) / 768**0.5
        ids = torch.randperm(128, device="cuda")[:64].reshape(8, 8)
        weights = torch.rand(8, 8, device="cuda").softmax(-1)
        actual = grouped_experts(hidden, ids, weights, w13, w2)
        expected = reference(hidden, ids, weights, w13, w2)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.03)

    @torch.inference_mode()
    def test_balanced_skewed_empty_and_tail_experts(self):
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        for tokens, width, intermediate in (
            (1, 256, 128),
            (3, 192, 96),
            (17, 256, 160),
            (32, 256, 128),
        ):
            for skewed in (False, True):
                with self.subTest(tokens=tokens, width=width, skewed=skewed):
                    hidden = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16)
                    w13 = (
                        torch.randn(8, 2 * intermediate, width, device="cuda", dtype=hidden.dtype)
                        / width**0.5
                    )
                    w2 = (
                        torch.randn(8, width, intermediate, device="cuda", dtype=hidden.dtype)
                        / intermediate**0.5
                    )
                    ids = torch.arange(tokens * 2, device="cuda").reshape(tokens, 2) % (
                        2 if skewed else 8
                    )
                    weights = torch.rand(tokens, 2, device="cuda").softmax(-1)
                    actual = grouped_experts(hidden, ids, weights, w13, w2)
                    expected = reference(hidden, ids, weights, w13, w2)
                    torch.testing.assert_close(
                        actual.float(), expected.float(), rtol=0.03, atol=0.03
                    )
                    order, offsets, tiles = group_routes(ids, 8)
                    self.assertEqual(offsets[-1].item(), tokens * 2)
                    self.assertEqual(order.unique().numel(), tokens * 2)
                    self.assertLessEqual(
                        tiles[-1].item(), min(tokens * 2, (tokens * 2 + 15) // 16 + 7)
                    )


if __name__ == "__main__":
    unittest.main()
