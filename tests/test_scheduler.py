import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.control.scheduler import Scheduler
from src.data import KVManager, Sequence
from src.sampling_params import SamplingParams


class SchedulerTests(unittest.TestCase):
    def make_scheduler(self, *, pages=8, budget=3, prefix="none", eos=frozenset({99, 100})):
        hf = SimpleNamespace(
            num_hidden_layers=1,
            num_key_value_heads=1,
            num_attention_heads=1,
            hidden_size=4,
            head_dim=4,
        )
        kv = KVManager(
            hf,
            num_blocks=pages,
            block_size=4,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            prefix_backend=prefix,
        )
        return Scheduler(kv, max_num_seqs=8, max_num_batched_tokens=budget, eos_token_id=eos)

    def sequence(self, prompt, *, tokens=4):
        return Sequence.from_prompt(
            prompt, block_size=4, sampling=SamplingParams(max_tokens=tokens)
        )

    def test_prefill_only_reserves_this_chunk(self):
        scheduler = self.make_scheduler(pages=2)
        seq = self.sequence(list(range(20)))
        scheduler.add(seq)
        batch = scheduler.schedule()
        self.assertEqual(batch.prefills, [seq])
        self.assertEqual(seq.num_scheduled_tokens, 3)
        self.assertEqual(len(seq.block_table), 1)
        scheduler.postprocess(batch.sequences, [88])
        self.assertEqual(seq.num_cached_tokens, 3)
        self.assertEqual(seq.num_completion_tokens, 0)

    def test_mixed_batch_has_one_submission_order(self):
        scheduler = self.make_scheduler(budget=4)
        first, second = self.sequence([2, 3]), self.sequence([4, 5, 6])
        scheduler.add(first)
        scheduler.postprocess(scheduler.schedule().sequences, [7])
        scheduler.add(second)
        batch = scheduler.schedule()
        self.assertEqual(batch.decodes, [first])
        self.assertEqual(batch.prefills, [second])
        self.assertEqual(batch.sequences, [first, second])
        scheduler.postprocess(batch.sequences, [8, 9])
        self.assertEqual(first.token_ids, [2, 3, 7, 8])
        self.assertEqual(second.token_ids, [4, 5, 6, 9])

    def test_recomputation_does_not_sample_partial_history(self):
        scheduler = self.make_scheduler(budget=3)
        seq = self.sequence([2, 3])
        scheduler.add(seq)
        for token in (4, 5):
            scheduler.postprocess(scheduler.schedule().sequences, [token])
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        batch = scheduler.schedule()
        self.assertFalse(seq.need_sample)
        scheduler.postprocess(batch.sequences, [88])
        self.assertEqual(seq.token_ids, [2, 3, 4, 5])
        scheduler.postprocess(scheduler.schedule().sequences, [6])
        self.assertEqual(seq.token_ids, [2, 3, 4, 5, 6])

    def test_reserve_failure_changes_no_page_tables(self):
        scheduler = self.make_scheduler(pages=2)
        seqs = [self.sequence([2]), self.sequence([3])]
        self.assertTrue(scheduler.kv.reserve(seqs, [4, 4]))
        before = [list(seq.block_table) for seq in seqs]
        self.assertFalse(scheduler.kv.reserve(seqs, [8, 8]))
        self.assertEqual([seq.block_table for seq in seqs], before)

    def test_decode_preemption_completes_every_request(self):
        scheduler = self.make_scheduler(pages=3, budget=8)
        seqs = [self.sequence([2, 3, 4, 5], tokens=6) for _ in range(3)]
        for seq in seqs:
            scheduler.add(seq)
        preemptions = []
        preempt = scheduler.preempt

        def record(seq):
            preemptions.append(seq.seq_id)
            preempt(seq)

        scheduler.preempt = record
        for _ in range(100):
            if scheduler.is_finished():
                break
            batch = scheduler.schedule()
            scheduler.postprocess(batch.sequences, [7] * len(batch.sequences))
        self.assertTrue(preemptions)
        self.assertTrue(scheduler.is_finished())
        self.assertTrue(all(seq.num_completion_tokens == 6 for seq in seqs))
        self.assertEqual(scheduler.kv.num_free, 3)

    def test_full_prefix_still_executes_last_token(self):
        for prefix in ("hash", "radix"):
            with self.subTest(prefix=prefix):
                scheduler = self.make_scheduler(budget=8, prefix=prefix)
                prompt = [2, 3, 4, 5]
                first = self.sequence(prompt, tokens=1)
                scheduler.add(first)
                scheduler.postprocess(scheduler.schedule().sequences, [6])
                second = self.sequence(prompt, tokens=1)
                scheduler.add(second)
                batch = scheduler.schedule()
                self.assertEqual(second.num_cached_tokens, 3)
                self.assertEqual(second.num_scheduled_tokens, 1)
                scheduler.postprocess(batch.sequences, [6])
                self.assertEqual(second.token_ids, first.token_ids)

    def test_each_eos_and_zero_output_release_pages(self):
        for token, limit in ((99, 4), (100, 4), (7, 0)):
            with self.subTest(token=token, limit=limit):
                scheduler = self.make_scheduler()
                seq = self.sequence([2], tokens=limit)
                scheduler.add(seq)
                scheduler.postprocess(scheduler.schedule().sequences, [token])
                self.assertTrue(seq.is_finished)
                self.assertEqual(seq.num_completion_tokens, int(limit > 0))
                self.assertEqual(scheduler.kv.num_free, 8)


if __name__ == "__main__":
    unittest.main()
