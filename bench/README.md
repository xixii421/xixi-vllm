# V5 的测量脚本

我们把两类时间分开观察：模型脚本测请求从提交到完成，专家脚本只测本地 MoE 计算。前者包含调度、Attention、LM Head 和采样；后者帮助定位排序、GEMM 与归并的成本。

这个目录保留四个脚本：core.py 测完整模型，experts.py 测专家路径，code_size.py 统计代码，compile_targets.py 检查设备代码生成。EPLB 的离线布局示例在 [docs/examples](../docs/examples/placement.py)。

## 先准备一个可重复的小模型

从仓库根目录执行。模型目录使用一个新的临时位置，随机种子固定为 42。

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from smoke import make_checkpoint
torch.manual_seed(42)
path = Path("/tmp/v5-bench-model")
path.mkdir()
make_checkpoint(path, 2, "qwen3_next")
PY
```

它保留混合注意力和共享专家的完整调用关系，但缩小了层数与维度。把 family 改为 qwen3_moe，可以研究普通 MoE。随机模型适合检查执行流程，语言能力需要用完整预训练模型评价。

## 模型时间

```bash
.venv/bin/python bench/core.py --model /tmp/v5-bench-model
```

脚本分别运行 eager、完整 decode Graph、Graph 加 ZOS。每种模式测单请求、八请求、较长输入，以及中途加入请求的混合负载。可以用 `--modes eager graph` 选择模式，用 `--warmup`、`--trials` 调整重复次数。

配置固定为 context=512、max_seqs=16、token_budget=64、20 个 256-token 页面、BF16、无前缀复用。预热发生在计时前；计时包含初始入队之后的执行和结果提交，混合负载也计入后续入队。每次试验重置缓存，记录逐次时间、生成吞吐和输出摘要。

默认写入 bench/out/model.json，`--out` 可修改路径。比较两份源码时，在各自检出目录中运行相同命令和 checkpoint，再比较原始样本，不需要在脚本里管理历史源码。

## 专家时间

```bash
.venv/bin/python bench/experts.py
.venv/bin/python bench/experts.py --shape qwen3
.venv/bin/python bench/experts.py --shape next --tokens 1 8 64
```

默认 tiny 形状为 E=8、H=256、I=128、Top-2。qwen3 使用 128 个专家、H=2048、I=768、Top-8；next 使用 512 个专家、H=2048、I=512、Top-10。权重是合成 BF16 张量，不需要下载 checkpoint。

测量范围包含路由分组、两次 GEMM、激活和归并。先预热三次，再捕获 CUDA Graph；五组计时各重放三十次，用 CUDA Event 记录每次重放的 GPU 时间。显存另在 eager 路径测额外 allocated 峰值，不与 Graph 池混为一项。

默认写入 bench/out/experts.json。模型时间与专家时间的范围不同，专家路径的加速比例不能直接当作完整模型的收益。

## 代码与编译检查

```bash
.venv/bin/python bench/code_size.py
# 可选：指定外部 V3 源码，比较新增行数
.venv/bin/python bench/code_size.py --base /path/to/dzyy-vllm/vllm-v3 --limit 1500
.venv/bin/python bench/compile_targets.py \
  --arches sm_90 sm_120 --out /tmp/v5-compile.json
```

有效代码包括 src 和正式 Python 入口，排除空行、注释、docstring、tests、bench、smoke。默认统计当前项目；传入 `--base` 后才报告相对该目录的新增、删除与净增，`--limit` 检查新增量。本项目不依赖相邻的版本目录。

编译脚本只生成目标设备代码，不执行目标 GPU 的程序。它与数值测试、性能测试分开使用。

## 正确性

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python smoke.py --cg --zos
.venv/bin/python smoke.py --compile
```

模块先对照数学参考，完整模型再沿相同历史对照 HF logits。Graph、ZOS 与抢占还要检查请求状态。性能 JSON、trace、日志和本机结论留在本地输出目录，源码仓库保留复现方法。
