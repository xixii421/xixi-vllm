"""Measure model execution with a fixed checkpoint and request workload."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "out/model.json")
    parser.add_argument(
        "--modes", nargs="+", choices=("eager", "graph", "zos"), default=("eager", "graph", "zos")
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.config import EngineConfig
    from src.control.engine import Engine
    from src.sampling_params import SamplingParams

    torch.set_num_threads(4)
    result = {
        "model": str(Path(args.model).expanduser().resolve()),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    for mode in args.modes:
        engine = Engine(
            EngineConfig(
                model=args.model,
                context_len=512,
                max_num_seqs=16,
                max_num_batched_tokens=64,
                num_kvcache_blocks=20,
                prefix_backend="none",
                enforce_eager=mode == "eager",
                enable_zos=mode == "zos",
            )
        )
        try:
            for case, batch, prompt, tokens, late in (
                ("decode1", 1, 32, 64, False),
                ("decode8", 8, 32, 64, False),
                ("prefill8", 8, 192, 8, False),
                ("mixed8", 8, 96, 32, True),
            ):
                trials = []
                for trial in range(args.warmup + args.trials):
                    engine.reset_kv()
                    sp = SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True)
                    prompt_ids = [2 + i % 100 for i in range(prompt)]
                    seqs = [engine.add_request(prompt_ids, sp) for _ in range(batch)]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    steps = 0
                    while not engine.scheduler.is_finished():
                        engine.step()
                        steps += 1
                        if late and steps == 8:
                            seqs.extend(engine.add_request(prompt_ids, sp) for _ in range(batch))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    outputs = [s.token_ids[s.num_prompt_tokens :] for s in seqs]
                    assert all(len(x) == tokens for x in outputs)
                    if trial >= args.warmup:
                        trials.append(
                            {
                                "seconds": elapsed,
                                "tokens_per_second": len(seqs) * tokens / elapsed,
                                "digest": hashlib.sha256(json.dumps(outputs).encode()).hexdigest(),
                            }
                        )
                result[f"{mode}/{case}"] = {
                    "median_tokens_per_second": median(t["tokens_per_second"] for t in trials),
                    "trials": trials,
                }
                print(
                    mode,
                    case,
                    round(result[f"{mode}/{case}"]["median_tokens_per_second"], 1),
                    flush=True,
                )
        finally:
            engine.destroy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
