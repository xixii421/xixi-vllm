"""验证 dtype 转换不会损坏 RoPE 查找表；无需 GPU。"""

import importlib.util
import unittest
from pathlib import Path

import torch

path = Path(__file__).resolve().parents[1] / "src/compute/layers/rotary.py"
spec = importlib.util.spec_from_file_location("rotary_under_test", path)
rotary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rotary)


class RotaryPrecisionTests(unittest.TestCase):
    def test_model_dtype_conversions_preserve_original_fp32_values(self):
        layer = rotary.RotaryEmbedding(128, 128, 256, 1_000_000.0)
        expected = layer.cos_sin_cache.clone()
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            layer.to(dtype=dtype)
            self.assertEqual(layer.cos_sin_cache.dtype, torch.float32)
            self.assertTrue(torch.equal(layer.cos_sin_cache, expected))

    def test_half_conversion_preserves_original_fp32_values(self):
        layer = rotary.RotaryEmbedding(128, 128, 256, 1_000_000.0)
        expected = layer.cos_sin_cache.clone()
        layer.half()
        self.assertTrue(torch.equal(layer.cos_sin_cache, expected))


if __name__ == "__main__":
    unittest.main()
