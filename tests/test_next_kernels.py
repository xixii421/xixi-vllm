import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen3_next.modeling_qwen3_next import torch_recurrent_gated_delta_rule

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compute.layers.conv_kernel import causal_conv
from src.compute.layers.delta_kernel import delta_scan


class NextKernelTests(unittest.TestCase):
    @torch.inference_mode()
    def test_varlen_conv_continuation_and_tail_channels(self):
        torch.manual_seed(42)
        state = torch.zeros(3, 130, 4, device="cuda", dtype=torch.bfloat16)
        state[1].fill_(7)
        weight = torch.randn(130, 4, device="cuda", dtype=state.dtype)
        inputs = [torch.randn(length, 130, device="cuda", dtype=state.dtype) for length in (7, 9)]
        slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
        actual = [[], []]
        for start, ends in ((0, (3, 3)), (3, (7, 9))):
            chunks = [x[start:end] for x, end in zip(inputs, ends)]
            x = torch.cat(chunks)
            offsets = torch.tensor([0, len(chunks[0]), len(x)], device="cuda", dtype=torch.int32)
            output = causal_conv(len(x), 2, 3, 130, 4, "bfloat16")(x, weight, state, offsets, slots)
            for index, piece in enumerate(output.split([len(part) for part in chunks])):
                actual[index].append(piece)
        for index, x in enumerate(inputs):
            reference = F.silu(
                F.conv1d(x.t()[None], weight[:, None], groups=130, padding=3)[0, :, : len(x)]
            ).t()
            torch.testing.assert_close(
                torch.cat(actual[index]).float(), reference.float(), rtol=0.02, atol=0.02
            )
            torch.testing.assert_close(state[slots[index]], x[-4:].t(), rtol=0, atol=0)
        self.assertTrue(torch.all(state[1] == 7).item())

    @torch.inference_mode()
    def test_delta_matches_hf_at_real_head_dimensions(self):
        torch.manual_seed(42)
        query = torch.randn(7, 16, 128, device="cuda", dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn(7, 32, 128, device="cuda", dtype=torch.bfloat16)
        decay = -torch.rand(7, 32, device="cuda")
        beta = torch.rand(7, 32, device="cuda")
        state = torch.zeros(3, 32, 128, 128, device="cuda")
        state[1].fill_(7)
        offsets = torch.tensor([0, 3, 7], device="cuda", dtype=torch.int32)
        slots = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
        output = delta_scan(7, 2, 3, 16, 32, 128, 128, "bfloat16")(
            query, key, value, decay, beta, state, offsets, slots
        )
        for row, (start, end) in enumerate(((0, 3), (3, 7))):
            expected, final = torch_recurrent_gated_delta_rule(
                query[start:end].repeat_interleave(2, 1)[None],
                key[start:end].repeat_interleave(2, 1)[None],
                value[start:end][None],
                decay[start:end][None],
                beta[start:end][None],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            torch.testing.assert_close(
                output[start:end].float(), expected[0].float(), rtol=0.02, atol=0.01
            )
            torch.testing.assert_close(state[slots[row]], final[0], rtol=0.002, atol=0.0001)
        self.assertTrue(torch.all(state[1] == 7).item())


if __name__ == "__main__":
    unittest.main()
