"""Compile the MoE kernels for several CUDA targets without executing them."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from tilelang import tvm
from tilelang.engine import lower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.moe.kernels.combine import combine_routes
from src.moe.kernels.grouped_gemm import grouped_gemm
from src.compute.layers.conv_kernel import causal_conv
from src.compute.layers.delta_kernel import delta_scan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arches", nargs="+", default=("sm_80", "sm_86", "sm_90", "sm_120"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    programs = {
        "gate_up": grouped_gemm.get_tir(16, 8, 256, 256, 8, 2, True, "bfloat16"),
        "down": grouped_gemm.get_tir(16, 16, 128, 256, 8, 2, False, "bfloat16"),
        "combine": combine_routes.get_tir(8, 256, 2, "bfloat16"),
        "next_conv": causal_conv.get_tir(8, 2, 2, 8192, 4, "bfloat16"),
        "next_delta": delta_scan.get_tir(8, 2, 2, 16, 32, 128, 128, "bfloat16"),
    }
    results = []
    for arch in args.arches:
        target = tvm.target.Target({"kind": "cuda", "arch": arch})
        for name, program in programs.items():
            with target:
                artifact = lower(program, target=target, enable_device_compile=True)
            results.append(
                {
                    "arch": arch,
                    "kernel": name,
                    "compiled": True,
                    "source_sha256": hashlib.sha256(artifact.kernel_source.encode()).hexdigest(),
                    "executed": False,
                }
            )
            print(arch, name, "compiled", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
