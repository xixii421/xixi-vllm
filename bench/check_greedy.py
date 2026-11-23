"""用 Hugging Face BF16 输出校验 v4 各种并行布局；参考与验证分进程运行。"""

import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from common import dummy_ids


def weight_hashes(model_path: str) -> dict[str, str]:
    result = {}
    for path in sorted(Path(model_path).glob("*.safetensors")):
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(8 * 1024 * 1024):
                digest.update(block)
        result[path.name] = digest.hexdigest()
    if not result:
        raise FileNotFoundError("模型目录没有 safetensors 权重")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hf", "v4"), default="v4")
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--dp", type=int, default=1)
    parser.add_argument("--copies", type=int, default=1)
    parser.add_argument("--cg", action="store_true")
    parser.add_argument("--fixture", choices=("chat", "synthetic"), default="chat")
    args = parser.parse_args()
    if min(args.tp, args.pp, args.dp, args.copies) < 1:
        parser.error("并行度与 copies 必须 >= 1")
    model_path = str(Path(args.model).expanduser().resolve())
    config_sha = hashlib.sha256((Path(model_path) / "config.json").read_bytes()).hexdigest()
    weights_sha = weight_hashes(model_path)
    if args.fixture == "synthetic":
        prompts = [dummy_ids(64, salt=7), dummy_ids(256, salt=8)]
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        ) for text in (
            "用一句话解释大模型推理中的 KV Cache。",
            "Explain tensor parallelism in one sentence.",
        )]
    max_tokens = 16

    import torch

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.backend == "hf":
        if args.tp * args.pp * args.dp != 1 or args.cg or args.copies != 1:
            parser.error("HF 参考只支持单卡、copies=1、不启用 CG")
        if args.reference.exists():
            parser.error("参考文件已存在，请使用新路径以保留原始证据")
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2",
        ).to("cuda:0").eval()
        outputs = []
        with torch.inference_mode():
            for prompt in prompts:
                ids = torch.tensor([prompt], dtype=torch.long, device="cuda:0")
                result = model.generate(
                    ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    max_new_tokens=max_tokens, min_new_tokens=max_tokens,
                    eos_token_id=None, pad_token_id=0,
                )
                outputs.append(result[0, len(prompt):].tolist())
        if any(len(o) != max_tokens for o in outputs):
            raise RuntimeError("参考生成长度不符合要求")
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(json.dumps({
            "backend": "transformers", "version": __import__("transformers").__version__,
            "model_config_sha256": config_sha, "dtype": "bfloat16",
            "model_weights_sha256": weights_sha,
            "allow_bf16_reduced_precision_reduction": False,
            "fixture": args.fixture,
            "prompts": prompts, "outputs": outputs, "max_tokens": max_tokens,
        }, indent=2))
        print(f"REFERENCE_SAVED {args.reference}")
        return

    reference = json.loads(args.reference.read_text())
    if (reference["model_config_sha256"] != config_sha or reference["prompts"] != prompts
            or reference.get("model_weights_sha256") != weights_sha):
        raise RuntimeError("参考文件的模型或输入不匹配")
    from src import Engine, EngineConfig, SamplingParams

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    engine = Engine(EngineConfig(
        model=model_path, dtype="bfloat16", tp_size=args.tp, pp_size=args.pp, dp_size=args.dp,
        enforce_eager=not args.cg, prefix_backend="none", context_len=4096,
        max_num_seqs=16, max_num_batched_tokens=4096, num_kvcache_blocks=64,
        nccl_port=port,
    ))
    try:
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        seqs = [engine.add_request(p, sp) for p in prompts * args.copies]
        while engine.has_unfinished():
            engine.step()
        outputs = [s.token_ids[s.num_prompt_tokens:] for s in seqs]
        expected = reference["outputs"] * args.copies
        if outputs != expected:
            print(json.dumps({"actual": outputs, "expected": expected}))
            raise RuntimeError("greedy 输出与 HF BF16 参考不一致")
        print(f"PASS HF BF16 tp={args.tp} pp={args.pp} dp={args.dp} cg={args.cg} requests={len(seqs)}")
    finally:
        engine.destroy()


if __name__ == "__main__":
    main()
