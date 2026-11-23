"""Measure the complete local expert path with fixed BF16 inputs."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", choices=("tiny", "qwen3", "next"), default="tiny")
    parser.add_argument("--tokens", type=int, nargs="+", default=(1, 8, 64, 512))
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out/experts.json")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.moe.ops import grouped_experts

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    records = []
    with torch.inference_mode():
        shapes = {
            "tiny": (8, 256, 128, 2),
            "qwen3": (128, 2048, 768, 8),
            "next": (512, 2048, 512, 10),
        }
        experts, width, intermediate, top_k = shapes[args.shape]
        w13 = (
            torch.randn(experts, 2 * intermediate, width, device="cuda", dtype=torch.bfloat16)
            / width**0.5
        )
        w2 = (
            torch.randn(experts, width, intermediate, device="cuda", dtype=torch.bfloat16)
            / intermediate**0.5
        )
        for tokens in args.tokens:
            hidden = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16)
            ids = torch.stack(
                [torch.randperm(experts, device="cuda")[:top_k] for _ in range(tokens)]
            )
            weights = torch.rand(tokens, top_k, device="cuda").softmax(-1)
            for _ in range(3):
                grouped_experts(hidden, ids, weights, w13, w2)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = grouped_experts(hidden, ids, weights, w13, w2)
            graph.replay()
            timings = []
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            for _ in range(5):
                start.record()
                for _ in range(30):
                    graph.replay()
                end.record()
                end.synchronize()
                timings.append(start.elapsed_time(end) * 1000 / 30)
            row = dict(
                experts=experts,
                width=width,
                intermediate=intermediate,
                top_k=top_k,
                tokens=tokens,
                us=timings,
                median_us=median(timings),
            )
            del graph, output
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            result = grouped_experts(hidden, ids, weights, w13, w2)
            torch.cuda.synchronize()
            row["peak_extra_bytes"] = torch.cuda.max_memory_allocated() - base
            del result
            records.append(row)
            print(experts, tokens, round(row["median_us"], 2), flush=True)
        del w13, w2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cases": records}
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
