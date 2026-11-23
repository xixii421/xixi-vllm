"""可复现的固定负载离线吞吐测试；v4 与官方 vLLM 共用计时边界。"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from common import dummy_ids, parse_int_list


def command_output(command: list[str]) -> str:
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=20, cwd=ROOT, check=False)
        return (p.stdout if p.returncode == 0 else p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def output_record(tokens: list[list[int]], expected_requests: int, output_len: int) -> dict:
    if len(tokens) != expected_requests or any(len(t) != output_len for t in tokens):
        raise RuntimeError("实际请求数或输出长度不符合负载，拒绝记录为成功")
    return {
        "output_tokens": sum(map(len, tokens)),
        "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def measure_v4(engine, prompts, sp, sync, clock=time.perf_counter) -> dict:
    # 必须在提交前计时：DP 子进程在 add_request 后就可能开始执行。
    sync()
    start = clock()
    seqs = [engine.add_request(prompt, sp) for prompt in prompts]
    first = [None] * len(seqs)
    completed = [None] * len(seqs)
    while engine.has_unfinished():
        engine.step()
        now = clock()
        for i, seq in enumerate(seqs):
            if first[i] is None and seq.num_completion_tokens:
                first[i] = now - start
            if completed[i] is None and seq.is_finished:
                completed[i] = now - start
    sync()
    wall = clock() - start
    tokens = [s.token_ids[s.num_prompt_tokens:] for s in seqs]
    result = output_record(tokens, len(prompts), sp.max_tokens)
    if any(t is None for t in first + completed):
        raise RuntimeError("存在没有观测到首 token 或完成的请求")
    result.update(wall_s=wall, output_tps=result["output_tokens"] / wall)
    # 从整批提交起到调用方收到结果，包含排队和 IPC；不是逐 token GPU 时间。
    result["observed_ttft_ms"] = [t * 1000 for t in first]
    result["observed_e2e_ms"] = [t * 1000 for t in completed]
    if len(seqs) == 1 and sp.max_tokens > 1:
        decode_s = completed[0] - first[0]
        result["decode_tps"] = (sp.max_tokens - 1) / decode_s if decode_s > 0 else None
    return result


def measure_vllm(llm, prompts, sp, sync) -> dict:
    sync()
    start = time.perf_counter()
    outputs = llm.generate(
        prompts=[{"prompt_token_ids": p} for p in prompts],
        sampling_params=sp,
        use_tqdm=False,
    )
    sync()
    wall = time.perf_counter() - start
    result = output_record([o.outputs[0].token_ids for o in outputs], len(prompts), sp.max_tokens)
    result.update(wall_s=wall, output_tps=result["output_tokens"] / wall)
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("v4", "vllm"), default="v4")
    p.add_argument("--model", required=True)
    for name, default in [("tp", 1), ("pp", 1), ("dp", 1), ("requests", 32),
                          ("input-len", 256), ("output-len", 128), ("repeats", 5),
                          ("warmup", 2), ("max-num-seqs", 64), ("context-len", 4096),
                          ("max-batched-tokens", 8192)]:
        p.add_argument(f"--{name}", type=int, default=default)
    p.add_argument("--num-kvcache-blocks", type=int, default=128)
    p.add_argument("--memory-utilization", type=float, default=0.85)
    p.add_argument("--device-ids", help="v4 的设备编号；vLLM 用 CUDA_VISIBLE_DEVICES")
    p.add_argument("--cg", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--tag", default="offline")
    p.add_argument("--out", type=Path, default=ROOT / "bench/out/offline.jsonl")
    return p


def validate(args) -> None:
    for name in ("tp", "pp", "dp", "requests", "input_len", "output_len", "repeats",
                 "warmup", "max_num_seqs", "context_len", "max_batched_tokens"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} 必须 >= 1")
    if args.input_len + args.output_len > args.context_len:
        raise ValueError("输入与输出总长度超过 context-len")
    if args.num_kvcache_blocks < 0 or not 0 < args.memory_utilization < 1:
        raise ValueError("KV 块数或显存比例不合法")
    if args.engine == "vllm" and (args.dp != 1 or args.pp != 1 or args.device_ids):
        raise ValueError("官方对照仅支持单卡/TP；通过 CUDA_VISIBLE_DEVICES 选卡")
    devices = parse_int_list(args.device_ids)
    if devices is not None and (
        len(devices) != args.tp * args.pp * args.dp or len(set(devices)) != len(devices)
    ):
        raise ValueError("device-ids 必须为每个 rank 指定不同 GPU")
    config = Path(args.model).expanduser() / "config.json"
    hf_config = json.loads(config.read_text())
    if args.input_len + args.output_len > hf_config.get("max_position_embeddings", args.context_len):
        raise ValueError("负载超过模型上下文窗口")
    if hf_config.get("vocab_size", 0) <= 150099:
        raise ValueError("合成 token 负载仅适用于当前 Qwen3 词表")
    # 防止单条请求永远无法分配足够块，导致调度器无进展。
    if args.num_kvcache_blocks and args.num_kvcache_blocks < math.ceil(
        (args.input_len + args.output_len) / 256
    ):
        raise ValueError("固定 KV 块数无法容纳一条完整请求")


def run(args) -> int:
    validate(args)
    record = {
        "schema": "offline-v1", "tag": args.tag,
        "utc": datetime.now(timezone.utc).isoformat(),  # noqa: UP017 -- 支持无依赖的 Python 3.10 验证
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "git_head": command_output(["git", "rev-parse", "HEAD"]),
        "git_diff_sha256": hashlib.sha256(command_output(["git", "diff"]).encode()).hexdigest(),
        "git_status": command_output(["git", "status", "--short"]),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(), "hostname": socket.gethostname(),
        "argv": sys.argv, "samples": [], "ok": False,
        "dtype": "bfloat16", "prefix_caching": False,
        "sampling": {"temperature": 0.0, "ignore_eos": True},
        "kv_tokens_per_gpu": args.num_kvcache_blocks * 256 or "automatic",
        "runtime_env": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NCCL_P2P_DISABLE", "NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME",
            "GLOO_SOCKET_IFNAME", "FLASHINFER_DISABLE_JIT", "CUDA_HOME",
        )},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "metric_scope": "finite offline batch, output tokens / submission-to-completion wall time",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    engine = None
    try:
        import torch

        record["torch_cuda"] = torch.version.cuda
        record["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
        record["gpu_before"] = command_output([
            "nvidia-smi", "--query-gpu=index,name,uuid,memory.total,memory.used,driver_version",
            "--format=csv",
        ])
        record["cpu"] = command_output(["lscpu"])
        record["topology"] = command_output(["nvidia-smi", "topo", "-m"])
        record["versions"] = {}
        for package in ("torch", "transformers", "flash-attn", "flashinfer-python", "vllm", "triton"):
            try:
                record["versions"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        model = str(Path(args.model).expanduser().resolve())
        record["model_config_sha256"] = hashlib.sha256((Path(model) / "config.json").read_bytes()).hexdigest()
        init_start = time.perf_counter()
        if args.engine == "v4":
            from src import Engine, EngineConfig, SamplingParams

            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            engine = Engine(EngineConfig(
                model=model, tp_size=args.tp, pp_size=args.pp, dp_size=args.dp,
                enforce_eager=not args.cg, torch_compile=args.compile, dtype="bfloat16",
                context_len=args.context_len, max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_batched_tokens, prefix_backend="none",
                num_kvcache_blocks=args.num_kvcache_blocks,
                gpu_memory_utilization=args.memory_utilization,
                device_ids=parse_int_list(args.device_ids), nccl_port=port,
            ))
            measure = measure_v4
        else:
            from vllm import LLM, SamplingParams

            engine = LLM(
                model=model, tensor_parallel_size=args.tp, dtype="bfloat16",
                max_model_len=args.context_len, max_num_seqs=args.max_num_seqs,
                max_num_batched_tokens=args.max_batched_tokens,
                gpu_memory_utilization=args.memory_utilization,
                num_gpu_blocks_override=args.num_kvcache_blocks * 16 or None,
                block_size=16, enable_prefix_caching=False,
                enforce_eager=not args.cg,
                compilation_config={"mode": 3 if args.compile else 0},
            )
            # vLLM 块大小为 16；按每卡 KV token 容量对齐 v4 的 256-token 块。
            measure = measure_vllm
        record["init_s"] = time.perf_counter() - init_start
        sp = SamplingParams(temperature=0.0, max_tokens=args.output_len, ignore_eos=True)
        prompts = [dummy_ids(args.input_len, salt=1000 + i) for i in range(args.requests)]
        record["prompt_sha256"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
        warm_start = time.perf_counter()
        for _ in range(args.warmup):
            measure(engine, prompts, sp, torch.cuda.synchronize)
        record["warmup_s"] = time.perf_counter() - warm_start
        for i in range(args.repeats):
            sample = measure(engine, prompts, sp, torch.cuda.synchronize)
            record["samples"].append(sample)
            print(f"{args.tag} repeat={i + 1} output={sample['output_tps']:.2f} tok/s", flush=True)
        throughputs = [s["output_tps"] for s in record["samples"]]
        record["summary"] = {
            "output_tps_median": statistics.median(throughputs),
            "output_tps_min": min(throughputs), "output_tps_max": max(throughputs),
            "output_tps_cv": statistics.pstdev(throughputs) / statistics.mean(throughputs),
        }
        for key in ("observed_ttft_ms", "observed_e2e_ms"):
            values = [v for s in record["samples"] for v in s.get(key, [])]
            if values:
                record["summary"][key + "_p50"] = percentile(values, 0.5)
                record["summary"][key + "_p95"] = percentile(values, 0.95)
        decodes = [s["decode_tps"] for s in record["samples"] if s.get("decode_tps") is not None]
        if decodes:
            record["summary"]["decode_tps_median"] = statistics.median(decodes)
        record["ok"] = True
        record["gpu_after"] = command_output([
            "nvidia-smi", "--query-gpu=index,memory.used,temperature.gpu,clocks.current.graphics,power.limit",
            "--format=csv",
        ])
        print(json.dumps(record["summary"], ensure_ascii=False), flush=True)
    except Exception as exc:  # noqa: BLE001 -- 保存失败记录供批量测试排查
        record["error"] = f"{type(exc).__name__}: {exc}"
        print(record["error"], file=sys.stderr, flush=True)
    finally:
        if engine is not None and args.engine == "v4":
            try:
                engine.destroy()
            except Exception as exc:  # noqa: BLE001 -- 清理失败仍需保存测量记录
                record["cleanup_error"] = str(exc)
                record["ok"] = False
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
