# xixi-vllm：V5 MoE 与混合注意力

本项目已从 V4 迁移到 [dzyy-vllm 的 V5](https://github.com/dzyy-team/dzyy-vllm/tree/4cda33a720bc77dcf350c3a90f574daf8b23002d/vllm-v5)，用于本地学习、正确性验证、性能测试和后续扩展。迁移记录、V4 备份位置和验证情况见 [迁移说明](docs/MIGRATION_V5.md)。上游作者为杜子源源，使用范围见 [原始许可声明](LICENSE)。

V5 支持 Qwen3-MoE / Qwen3-Next，采用单卡或 EP；V4 的稠密 Qwen3 与 TP/PP/DP 入口已归档。原有 `config.yaml` 不再使用，运行参数由命令行和 `src/config.py` 管理。

这一课从 V3 的执行骨架出发，把稠密 MLP 换成稀疏专家，再加入 Qwen3-Next 的混合注意力。我们沿用请求调度、页面预留、混合前向、完整 decode Graph 和 ZOS，让模型变化集中在层组件与状态管理中。

[上一课 V4](https://github.com/dzyy-team/dzyy-vllm/tree/4cda33a720bc77dcf350c3a90f574daf8b23002d/vllm-v4) · [下一课 V6](https://github.com/dzyy-team/dzyy-vllm/tree/4cda33a720bc77dcf350c3a90f574daf8b23002d/vllm-v6)

## 先沿着一条执行路径读

从 [qwen_moe.py](src/compute/models/qwen_moe.py) 的层循环开始，进入 [block.py](src/moe/block.py) 的 Router，再看 [ops.py](src/moe/ops.py) 怎样整理专家任务。两次矩阵乘和归并由 TileLang 实现，EP 通信留在独立的 Dispatcher 中。

普通 Qwen3-MoE 和 Coder-Next 共用一个模型骨架。Next 增加 Gated DeltaNet、门控全注意力和共享专家；HybridKVManager 把递归状态槽的分配与释放接入原来的请求生命周期。

教程按计算机制展开：先理解路由专家，再理解混合注意力。Qwen3-Coder-Next 使用 qwen3_next 架构，是加载这套结构的一个真实 checkpoint；Qwen3.8-Flash-Next 的新增结构在 [架构对照](docs/09-新模型与多卡MoE的选择.md#9-从这里怎样理解-qwen38-flash-next) 中单独说明。

```text
src/
├── control/                  请求、调度与结果提交
├── data/                     批输入、KV 页面与递归状态
├── compute/
│   ├── executor.py           模型装配与加载
│   ├── model_runner.py       混合前向与 decode 执行
│   ├── layers/               Attention、DeltaNet、Norm、RoPE
│   └── models/               公共模型循环与权重映射
└── moe/                      路由、专家权重、通信与 TileLang 内核
```

为什么页面按 T 个 token 管理，而专家按 T×K 条任务执行，见 [从 V3 调度到 MoE 执行](docs/08-从V3调度到MoE执行.md)。两种 Qwen 架构的计算与缓存差异，见 [Coder-Next](docs/09-新模型与多卡MoE的选择.md)。

## 运行一个无需下载的模型

在仓库根目录安装环境：

```bash
uv sync
source .venv/bin/activate
python smoke.py
python smoke.py --cg --zos
python smoke.py --compile
```

默认演示创建两层、八个专家、Top-2 的随机 Qwen3-Next：一层递归注意力，一层全注意力，每层都有共享专家。它写出标准 checkpoint 和小 tokenizer，再通过正式 Engine 加载，对照 HF 的 prefill logits 和多步生成。

`--family qwen3_moe` 选择普通 MoE，`--layers 4 --tokens 16` 增加层数与输出长度。随机模型用于观察执行关系，输出不代表语言能力。

## 本地 checkpoint 与专家并行

```bash
python run.py --model /path/to/Qwen3-MoE --max-new-tokens 32

torchrun --nproc-per-node=8 run_torchrun.py \
  --ep --model /path/to/Qwen3-Coder-Next \
  --context-len 4096 --token-budget 128 --kv-blocks 32 \
  --max-num-seqs 1 --max-new-tokens 32
```

入口默认 BF16、eager、无前缀复用。单卡可以用 `--cg`、`--zos` 观察 decode 图与提前一步提交。`--context-len`、`--kv-blocks`、`--token-budget` 分别控制上下文上限、整个 KV 池的页面数和本轮执行量。

EP 只切分路由专家，Attention、共享专家、Embedding 与 LM Head 在各 rank 复制。当前入口使用相同固定请求和 ignore_eos，使各 rank 同步参与通信；它用于演示专家并行，尚不包含独立动态请求的跨 rank 协调。动态 split 使用同步 eager，不与 Graph/ZOS 组合。

完整模型需要常驻全部专家。缩小配置可在单卡学习；完整 checkpoint 的参数、KV、递归状态和临时空间分别计算，见 [显存实验](docs/07-24GB上的MoE实验.md)。Next 当前不保存前缀递归快照，因此统一从请求起点计算状态。

## 测试与测量

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python bench/experts.py
.venv/bin/python bench/code_size.py
```

[bench](bench/README.md) 分别测完整请求与本地专家路径，保留四个脚本。结果、trace、日志和机器相关的结论留在本地；教程保留计算过程与复现方法。

## 阅读顺序

[完整目录](docs/README.md) · [实现主线](docs/03-v5实现.md) · [TileLang 入门](docs/04-TileLang入门与选型.md) · [Grouped GEMM](docs/05-GroupedGEMM源码详解.md) · [专家并行](docs/02-专家并行.md)

环境以 Python 3.12、CUDA 13.0 的 PyTorch 2.13 和匹配的 FlashAttention 预编译 wheel 为基准。V5 新增 TileLang 0.1.13、Transformers >=5.17，并对齐上游 FlashInfer 0.7.2.post1；原 V4 虚拟环境需要先同步依赖。`requirements.txt` 提供相同直接依赖，供 `uv pip install -r requirements.txt` 使用。推理和 GPU 内核测试需要可访问的 NVIDIA GPU；仅调度器和专家布局测试可在 CPU 上执行。
