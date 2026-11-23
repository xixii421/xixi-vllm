import argparse
import os

import torch.distributed as dist
from src.config import EngineConfig
from src.sampling_params import SamplingParams


def main():
    parser = argparse.ArgumentParser(description="Qwen MoE inference with TileLang")
    parser.add_argument("--model", required=True, help="Local Qwen3-MoE or Qwen3-Next checkpoint")
    parser.add_argument("--prompt", default="Explain mixture of experts in a language model.")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--context-len", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--token-budget", type=int, default=512)
    parser.add_argument("--kv-blocks", type=int, default=16)
    parser.add_argument(
        "--ep", action="store_true", help="torchrun: shard experts, dispatch/combine by all-to-all"
    )
    parser.add_argument("--cg", action="store_true")
    parser.add_argument("--zos", action="store_true")
    args = parser.parse_args()
    from src.control.engine import Engine

    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.ep:
        import torch

        if int(os.environ.get("WORLD_SIZE", "1")) <= 1:
            parser.error("--ep requires torchrun --nproc-per-node >= 2")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    engine = None
    try:
        engine = Engine(
            EngineConfig(
                model=args.model,
                max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.token_budget,
                context_len=args.context_len,
                num_kvcache_blocks=args.kv_blocks,
                enforce_eager=not args.cg,
                enable_zos=args.zos,
                device=f"cuda:{os.environ.get('LOCAL_RANK', '0')}",
                enable_ep=args.ep,
            )
        )
        seq = engine.add_request(
            args.prompt,
            SamplingParams(temperature=0, max_tokens=args.max_new_tokens, ignore_eos=True),
        )
        emitted = 0
        while not seq.is_finished:
            engine.step()
            while emitted < seq.num_completion_tokens:
                if not args.ep or dist.get_rank() == 0:
                    print(
                        engine.tokenizer.decode([seq.token_ids[seq.num_prompt_tokens + emitted]]),
                        end="",
                        flush=True,
                    )
                emitted += 1
        print()
    finally:
        if engine is not None:
            engine.destroy()
        if args.ep and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
