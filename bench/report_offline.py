"""从 offline-v1 原始记录生成 Markdown 表，不合并不同负载。"""

import argparse
import json
from pathlib import Path


def render(records: list[dict]) -> str:
    lines = [
        "| tag | engine | model | TP/PP/DP | requests | in/out | mode | output tok/s median [min, max] | CV | decode tok/s | observed TTFT p50 ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for record in records:
        if record.get("schema") != "offline-v1" or not record.get("ok"):
            continue
        c, s = record["config"], record["summary"]
        mode = "+".join(name for name, enabled in [("cg", c["cg"]), ("compile", c["compile"])] if enabled) or "eager"
        decode = s.get("decode_tps_median")
        ttft = s.get("observed_ttft_ms_p50")
        cells = [
            record["tag"], c["engine"], Path(c["model"]).name,
            f"{c['tp']}/{c['pp']}/{c['dp']}", str(c["requests"]),
            f"{c['input_len']}/{c['output_len']}", mode,
            f"{s['output_tps_median']:.1f} [{s['output_tps_min']:.1f}, {s['output_tps_max']:.1f}]",
            f"{s['output_tps_cv']:.1%}", f"{decode:.1f}" if decode is not None else "—",
            f"{ttft:.2f}" if ttft is not None else "—",
        ]
        lines.append("| " + " | ".join(cell.replace("|", "/").replace("\n", " ") for cell in cells) + " |")
    failures = [r for r in records if not r.get("ok")]
    if failures:
        lines.extend(["", "失败记录：", ""])
        lines.extend(f"- {r['tag']}: {r.get('error', r.get('cleanup_error'))}" for r in failures)
    lines.extend([
        "", "说明：输出吞吐包含整批提交、排队、prefill 与 decode；初始化和预热不计入。",
        "TTFT 为 v4 从整批提交起到调用方收到首 token 的观测时间，包含排队与 IPC。",
        "Decode 仅报告单请求结果。官方离线 generate 不提供相同边界的流式指标，因此留空。",
        "加速比仅在模型、精度、请求数、输入输出长度、采样、缓存与资源限制可比时计算。",
        "有限批次的请求数不等于稳定在线并发；本表不能用于声明在线 P99/SLO。",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, default=Path(__file__).parent / "out/offline.jsonl")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.jsonl.read_text().splitlines() if line.strip()]
    print(render(records), end="")
