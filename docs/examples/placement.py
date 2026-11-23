"""Plan expert placement from layer load counts without changing model routing."""

import argparse
import json
from pathlib import Path


def plan_layer(loads, ranks, extra_experts=0):
    experts = len(loads)
    physical = experts + extra_experts
    if physical % ranks:
        raise ValueError("physical expert count must be divisible by rank count")
    copies = [1] * experts
    for _ in range(extra_experts):
        expert = max(range(experts), key=lambda e: loads[e] / copies[e])
        copies[expert] += 1
    jobs = sorted(
        ((loads[e] / copies[e], e) for e in range(experts) for _ in range(copies[e])),
        key=lambda item: (-item[0], item[1]),
    )
    slots = physical // ranks
    placement = [[] for _ in range(ranks)]
    rank_load = [0.0] * ranks
    for work, expert in jobs:
        rank = min(
            (r for r in range(ranks) if len(placement[r]) < slots), key=lambda r: (rank_load[r], r)
        )
        placement[rank].append(expert)
        rank_load[rank] += work
    return {
        "physical_to_logical": placement,
        "replica_counts": copies,
        "estimated_rank_load": rank_load,
        "assumption": "Each logical expert's work is divided equally among its replicas",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loads", type=Path, required=True, help="JSON array: [layer][expert]")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--extra-experts", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plans = [
        plan_layer(loads, args.ranks, args.extra_experts)
        for loads in json.loads(args.loads.read_text())
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plans, indent=2) + "\n")


if __name__ == "__main__":
    main()
