import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MAX_JOBS", "2")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    PreTrainedTokenizerFast,
    Qwen3MoeConfig,
    Qwen3NextConfig,
)

from src.config import EngineConfig
from src.control.engine import Engine
from src.sampling_params import SamplingParams


def make_checkpoint(path, layers, family="qwen3_moe"):
    config_type = {"qwen3_moe": Qwen3MoeConfig, "qwen3_next": Qwen3NextConfig}[family]
    extra = {}
    if family == "qwen3_next":
        extra = dict(
            layer_types=[
                "linear_attention" if i % 2 == 0 else "full_attention" for i in range(layers)
            ],
            full_attention_interval=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            partial_rotary_factor=0.5,
            shared_expert_intermediate_size=128,
        )
    config = config_type(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=512,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
        **extra,
    )
    reference = AutoModelForCausalLM.from_config(config).to(dtype=torch.bfloat16).eval()
    reference.save_pretrained(path)
    vocabulary = {f"token_{i}": i for i in range(config.vocab_size)}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="token_0"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="token_0", pad_token="token_0", eos_token="token_1"
    ).save_pretrained(path)
    return reference.to("cuda")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="Run a tiny random MoE through the full engine")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--family", choices=("qwen3_moe", "qwen3_next"), default="qwen3_next")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--cg", action="store_true")
    parser.add_argument("--zos", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory(prefix="dzyy-v5-") as folder:
        reference = make_checkpoint(Path(folder), args.layers, args.family)
        engine = Engine(
            EngineConfig(
                model=folder,
                context_len=256,
                max_num_seqs=1,
                max_num_batched_tokens=64,
                num_kvcache_blocks=4,
                prefix_backend="none",
                enforce_eager=not args.cg,
                enable_zos=args.zos,
                torch_compile=args.compile,
            )
        )
        logits = []
        hook = engine.executor.model.lm_head.register_forward_hook(
            lambda module, inputs, output: logits.append(output.detach().clone())
        )
        try:
            prompt = "token_2 token_3 token_4 token_5"
            sequence = engine.add_request(
                prompt, SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True)
            )
            while not sequence.is_finished:
                engine.step()
            actual = sequence.token_ids[sequence.num_prompt_tokens :]
            input_ids = torch.tensor(
                [sequence.token_ids[: sequence.num_prompt_tokens]], device="cuda"
            )
            expected, expected_logits, cache = [], [], None
            for _ in range(args.tokens):
                output = reference(input_ids=input_ids, past_key_values=cache, use_cache=True)
                scores = output.logits[:, -1]
                token = scores.argmax(-1)
                expected.append(token.item())
                expected_logits.append(scores)
                input_ids, cache = token[:, None], output.past_key_values
            torch.testing.assert_close(
                logits[0].float(), expected_logits[0].float(), rtol=0.03, atol=0.03
            )
            assert actual == expected, (actual, expected)
            print(f"PASS: {args.layers} MoE layers, prefill + {args.tokens - 1} decode steps")
            print(f"Greedy tokens match Hugging Face: {actual}")
            print(f"Peak allocated: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
        finally:
            hook.remove()
            engine.destroy()


if __name__ == "__main__":
    main()
