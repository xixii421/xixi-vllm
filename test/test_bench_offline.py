"""CPU-only checks for benchmark timing boundaries and result validation."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from bench_offline import measure_v4, output_record, percentile


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now


class FakeEngine:
    def __init__(self, clock):
        self.clock = clock
        self.seqs = []

    def add_request(self, prompt, sp):
        self.clock.now += 2  # DP submission can already trigger work.
        seq = SimpleNamespace(token_ids=list(prompt), num_prompt_tokens=len(prompt),
                              num_completion_tokens=0, is_finished=False)
        self.seqs.append(seq)
        return seq

    def has_unfinished(self):
        return any(not s.is_finished for s in self.seqs)

    def step(self):
        self.clock.now += 1
        for seq in self.seqs:
            seq.token_ids.append(42)
            seq.num_completion_tokens += 1
            seq.is_finished = seq.num_completion_tokens == 2


class OfflineBenchTests(unittest.TestCase):
    def test_submission_is_included_in_throughput_and_ttft(self):
        clock = FakeClock()
        result = measure_v4(FakeEngine(clock), [[1], [2]],
                            SimpleNamespace(max_tokens=2), lambda: None, clock)
        self.assertEqual(result["wall_s"], 6)
        self.assertEqual(result["observed_ttft_ms"], [5000, 5000])
        self.assertAlmostEqual(result["output_tps"], 4 / 6)
        self.assertNotIn("decode_tps", result)

    def test_single_request_decode_excludes_prefill(self):
        clock = FakeClock()
        result = measure_v4(FakeEngine(clock), [[1]],
                            SimpleNamespace(max_tokens=2), lambda: None, clock)
        self.assertEqual(result["decode_tps"], 1)
        self.assertEqual(result["wall_s"], 4)

    def test_reject_truncated_outputs(self):
        with self.assertRaises(RuntimeError):
            output_record([[1]], 1, 2)
        with self.assertRaises(RuntimeError):
            output_record([[1, 2]], 2, 2)

    def test_fingerprint_and_percentile(self):
        self.assertEqual(output_record([[1, 2]], 1, 2), output_record([[1, 2]], 1, 2))
        self.assertNotEqual(output_record([[1, 2]], 1, 2), output_record([[2, 1]], 1, 2))
        self.assertEqual(percentile([4, 1, 3, 2], 0.5), 2.5)


if __name__ == "__main__":
    unittest.main()
