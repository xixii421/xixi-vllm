#!/usr/bin/env bash










set -euo pipefail
cd "$(dirname "$0")"

fetch() {
  local out="$1" url="$2"
  echo "fetch $out"
  curl -sfL --max-time 60 -o "$out" "$url"
}



HF="https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/moe"
fetch hf_switch_layer.png     "$HF/00_switch_transformer.png"
fetch hf_shazeer_lstm.png     "$HF/01_moe_layer.png"
fetch hf_moe_encoder.png      "$HF/02_moe_block.png"
fetch hf_switch_layer2.png    "$HF/03_switch_layer.png"
fetch hf_ep_parallelism.png   "$HF/10_parallelism.png"
fetch hf_expert_matmuls.png   "$HF/11_expert_matmuls.png"


fetch mixtral_smoe.png \
  "https://arxiv.org/html/2401.04088v1/images/smoe.png"
fetch mixtral_routing_sample.png \
  "https://arxiv.org/html/2401.04088v1/images/routing-sample.png"
fetch mixtral_bench.png \
  "https://arxiv.org/html/2401.04088v1/images/231209_bench_combined.png"
fetch mixtral_scaling.png \
  "https://arxiv.org/html/2401.04088v1/images/231209_scaling.png"

fetch hf_experts_learning.png "$HF/05_experts_learning.png"


fetch deepseek_x1.png "https://arxiv.org/html/2401.06066/x1.png"
fetch deepseek_x2.png "https://arxiv.org/html/2401.06066/x2.png"
fetch deepseek_x3.png "https://arxiv.org/html/2401.06066/x3.png"



if command -v pdftoppm >/dev/null && command -v convert >/dev/null; then
  tmp="$(mktemp -d)"
  echo "fetch switch.pdf (Figure 1 / 3 crop)"
  curl -sfL --max-time 90 -o "$tmp/switch.pdf" "https://arxiv.org/pdf/2101.03961.pdf"
  pdftoppm -png -r 150 -f 3 -l 3 "$tmp/switch.pdf" "$tmp/p3"

  convert "$tmp/p3-03.png" -crop 1210x515+30+580 +repage switch_fig1_scaling.png
  pdftoppm -png -r 160 -f 6 -l 6 "$tmp/switch.pdf" "$tmp/p6"

  convert "$tmp/p6-06.png" -crop 1307x720+28+555 +repage switch_fig3_routing.png
  rm -rf "$tmp"
else
  echo "skip Switch PDF crops (need pdftoppm + convert)"
fi

echo "done"
echo "本地示意图请再跑: python docs/posts/gen_moe_figs.py"
