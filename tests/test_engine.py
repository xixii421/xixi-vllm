import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smoke import make_checkpoint
from src.config import EngineConfig
from src.control.engine import Engine
from src.sampling_params import SamplingParams


class EngineTests(unittest.TestCase):
    family = "qwen3_moe"
    prefixes = ("hash", "radix")

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.manual_seed(42)
        cls.folder = tempfile.TemporaryDirectory(prefix="dzyy-v5-engine-")
        cls.reference = make_checkpoint(Path(cls.folder.name), 2, cls.family)

    @classmethod
    def tearDownClass(cls):
        del cls.reference
        cls.folder.cleanup()
        torch.cuda.empty_cache()

    def engine(self, *, graph=False, zos=False, pages=8, prefix="none", budget=32):
        engine = Engine(
            EngineConfig(
                model=self.folder.name,
                context_len=512,
                max_num_seqs=8,
                max_num_batched_tokens=budget,
                num_kvcache_blocks=pages,
                prefix_backend=prefix,
                enforce_eager=not graph,
                enable_zos=zos,
            )
        )
        self.addCleanup(engine.destroy)
        return engine

    def request(self, engine, length=12, tokens=8, offset=0):
        return engine.add_request(
            [2 + (offset + i) % 100 for i in range(length)],
            SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True),
        )

    def finish(self, engine):
        for _ in range(1000):
            if engine.scheduler.is_finished():
                return
            engine.step()
        self.fail("requests did not complete")

    @torch.inference_mode()
    def assert_hf_tokens(self, seq):
        history = torch.tensor([seq.token_ids[:-1]], device="cuda")
        logits = self.reference(history, use_cache=False).logits[0, seq.num_prompt_tokens - 1 :]
        tokens = torch.tensor(seq.token_ids[seq.num_prompt_tokens :], device="cuda")
        best = logits.float().amax(-1)
        chosen = logits.float().gather(1, tokens[:, None]).squeeze(1)
        rounding = 2 * torch.finfo(torch.bfloat16).eps * logits.float().abs().amax(-1)
        self.assertTrue(torch.all(best - chosen <= rounding).item())

    def sync_tokens(self, length, tokens, offset=0):
        control = self.engine(budget=64)
        seq = self.request(control, length=length, tokens=tokens, offset=offset)
        self.finish(control)
        result = seq.token_ids
        control.destroy()
        return result

    def test_mixed_prefill_decode_runs_one_forward(self):
        engine = self.engine(budget=16)
        first = self.request(engine, length=8)
        engine.step()
        second = self.request(engine, length=24, tokens=4, offset=20)
        batch = engine.scheduler.schedule()
        self.assertEqual(batch.decodes, [first])
        self.assertEqual(batch.prefills, [second])
        calls = []
        hook = engine.executor.model.register_forward_pre_hook(lambda *args: calls.append(1))
        engine.execute_batch(batch)
        hook.remove()
        self.assertEqual(len(calls), 1)
        self.finish(engine)
        for seq in (first, second):
            self.assert_hf_tokens(seq)

    def test_graph_padding_and_shrinking_batch(self):
        engine = self.engine(graph=True)
        seqs = [
            self.request(engine, tokens=limit, offset=i * 7) for i, limit in enumerate((2, 5, 9))
        ]
        self.finish(engine)
        for seq in seqs:
            self.assert_hf_tokens(seq)
        self.assertEqual(engine.kv.num_free, 8)

    def test_zos_crosses_page_with_both_prefix_indexes(self):
        expected = self.sync_tokens(252, 10)
        for prefix in self.prefixes:
            with self.subTest(prefix=prefix):
                engine = self.engine(graph=True, zos=True, prefix=prefix, budget=64)
                first = self.request(engine, length=252, tokens=10)
                self.finish(engine)
                self.assertGreater(engine.async_decode.stats["lookahead_submitted"], 0)
                self.assert_hf_tokens(first)
                self.assertEqual(first.token_ids, expected)
                second = self.request(engine, length=252, tokens=10)
                self.finish(engine)
                self.assert_hf_tokens(second)
                self.assertEqual(first.token_ids, second.token_ids)
                engine.destroy()

    def test_zos_accepts_new_requests(self):
        engine = self.engine(graph=True, zos=True)
        first = self.request(engine, tokens=12)
        engine.step()
        engine.step()
        self.assertIsNotNone(engine.async_decode.pending)
        second = self.request(engine, length=48, tokens=4, offset=40)
        self.finish(engine)
        self.assertGreater(engine.async_decode.stats["waiting_drains"], 0)
        for seq in (first, second):
            self.assert_hf_tokens(seq)

    def test_page_pressure_recomputes_generated_history(self):
        engine = self.engine(pages=3, budget=64)
        seqs = [self.request(engine, length=252, tokens=10, offset=i * 9) for i in range(3)]
        preemptions = []
        preempt = engine.scheduler.preempt

        def record(seq):
            preemptions.append(seq.seq_id)
            preempt(seq)

        engine.scheduler.preempt = record
        self.finish(engine)
        self.assertTrue(preemptions)
        for seq in seqs:
            self.assertEqual(seq.num_completion_tokens, 10)
            self.assert_hf_tokens(seq)
        self.assertEqual(engine.kv.num_free, 3)
        engine.destroy()
        for i, seq in enumerate(seqs):
            self.assertEqual(seq.token_ids, self.sync_tokens(252, 10, i * 9))

    def test_graph_decode_logits_match_fixed_history(self):
        engine = self.engine(graph=True)
        seq = self.request(engine, length=12, tokens=8)
        engine.step()
        runner = engine.executor.runner.cuda_graph_runner
        with torch.inference_mode():
            while not seq.is_finished:
                history = torch.tensor([seq.token_ids], device="cuda")
                reference = self.reference(history, use_cache=False).logits[:, -1]
                engine.step()
                torch.testing.assert_close(
                    runner.logits[:1].float(), reference.float(), rtol=0.03, atol=0.03
                )


class NextEngineTests(EngineTests):
    family = "qwen3_next"
    prefixes = ("none",)

    def test_recurrent_slots_are_reset_before_reuse(self):
        engine = self.engine(budget=128)
        self.request(engine)
        self.finish(engine)
        for offset in range(8):
            self.request(engine, offset=offset)
        engine.scheduler.schedule()
        state = engine.kv.recurrent
        self.assertEqual(len(state.owners), 8)
        self.assertEqual(len(set(state.owners.values())), 8)
        self.assertEqual(torch.count_nonzero(state.conv).item(), 0)
        self.assertEqual(torch.count_nonzero(state.delta).item(), 0)

    def test_only_full_attention_layers_allocate_kv(self):
        engine = self.engine()
        self.assertEqual(engine.kv.kv_cache.shape[1], 1)
        self.assertEqual(engine.kv.recurrent.delta.shape[0], 1)


if __name__ == "__main__":
    unittest.main()
