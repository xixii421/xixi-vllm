import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/examples"))

from placement import plan_layer


class PlacementTests(unittest.TestCase):
    def test_permutation_balances_skewed_groups(self):
        loads = [70, 60, 5, 5, 4, 4, 3, 3]
        plan = plan_layer(loads, 2)
        placement = plan["physical_to_logical"]
        self.assertEqual(sorted(e for rank in placement for e in rank), list(range(8)))
        self.assertTrue(all(len(rank) == 4 for rank in placement))
        self.assertLess(max(plan["estimated_rank_load"]), max(sum(loads[:4]), sum(loads[4:])))

    def test_replicas_preserve_logical_load(self):
        loads = [1000, 1, 1, 1, 1, 1, 1, 1]
        plain = plan_layer(loads, 2)
        replicated = plan_layer(loads, 2, extra_experts=2)
        self.assertEqual(sum(replicated["replica_counts"]), 10)
        self.assertTrue(all(count >= 1 for count in replicated["replica_counts"]))
        self.assertAlmostEqual(sum(replicated["estimated_rank_load"]), sum(loads))
        self.assertLess(max(replicated["estimated_rank_load"]), max(plain["estimated_rank_load"]))
        for expert, count in enumerate(replicated["replica_counts"]):
            self.assertEqual(
                sum(rank.count(expert) for rank in replicated["physical_to_logical"]), count
            )

    def test_single_hot_expert_limits_permutation(self):
        plan = plan_layer([1000, 1, 1, 1, 1, 1, 1, 1], 2)
        self.assertGreaterEqual(max(plan["estimated_rank_load"]), 1000)

    def test_zero_load_still_places_every_expert(self):
        plan = plan_layer([0] * 8, 2)
        self.assertEqual(
            sorted(e for rank in plan["physical_to_logical"] for e in rank), list(range(8))
        )
        self.assertEqual(plan["estimated_rank_load"], [0, 0])


if __name__ == "__main__":
    unittest.main()
