# 在 24GB 显存上开始 MoE 实验

24GB 显存足够开始本版 MoE 教学。第一步可以直接运行已经提供的随机小模型，把路由、权重加载、prefill、decode 与采样串起来。随后再扩大专家矩阵，或适配一个能常驻显存的预训练 MoE。

选择模型时，我们先计算全部权重需要多少空间，再为 KV、临时张量和设备运行留出空间。模型名称里的激活参数量适合描述每个 token 的计算规模，容量规划需要用到全部参数。

## 1. 先把 MoE 的参数账算清楚

设隐藏维度 H、专家中间维度 I、专家数 E。每个 SwiGLU 专家有三份权重：

$$
W_{gate},W_{up}\in\mathbb{R}^{I\times H},\quad
W_{down}\in\mathbb{R}^{H\times I}.
$$

所以一层专家参数约为：

$$
P_{expert}=3EHI.
$$

本版采用专家常驻 GPU，单卡保存 E 个专家。Top-k 改变一次前向执行哪些专家，参数张量仍然保持完整。BF16 每参数 2 bytes，单层专家权重需要 $6EHI$ bytes。

gate 另外需要 $EH$ 个参数，Attention、Norm、Embedding 和 LM head 也要一起计入。

## 2. Qwen3-30B-A3B 为什么放不下完整 BF16

[官方配置](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) 中：

| 项目 | 值 |
| --- | ---: |
| H | 2048 |
| I | 768 |
| E / Top-k | 128 / 8 |
| 层数 | 48 |
| 词表 | 151936 |
| Q heads / KV heads / head dim | 32 / 4 / 128 |
| Embedding 与 LM head | 两份独立参数 |

每层专家约 $3\times128\times2048\times768=603979776$ 个参数。加上 Attention、gate 与 Norm，48 层及输入输出词表权重的 BF16 存储约为 56.87 GiB。

这里按照配置和矩阵形状计算权重尺寸，GiB 使用 $2^{30}$ bytes。完整模型的这部分权重已经超过 24GB，运行空间还会进一步增加。

## 3. 用少层结构保留真实专家宽度

如果保留 Qwen3-30B-A3B 的 H、I、E、K 和词表，只减少层数，就可以用较小显存观察真实形状的专家矩阵：

| 层数 | BF16 权重估算 | 适合观察什么 |
| ---: | ---: | --- |
| 2 | 3.48 GiB | 128 专家、Top-8 和真实矩阵宽度 |
| 4 | 5.80 GiB | 多层执行、KV 与临时空间 |
| 48 | 56.87 GiB | 完整模型的容量 |

这些数值保留独立 Embedding 与 LM head。可以用随机初始化创建少层模型，也可以在已有 checkpoint 上取前几层构造实验模型。

减少层数会改变网络表达能力。这个实验适合研究执行流程、矩阵形状和显存，观察预训练模型的语言质量时使用其完整结构更有意义。

## 4. 当前最容易运行的入口

从仓库根目录执行：

```bash
source .venv/bin/activate
python smoke.py --family qwen3_moe
```

默认配置为：

```text
layers=2
hidden_size=256
moe_intermediate_size=128
num_experts=8
num_experts_per_tok=2
head_dim=64
```

脚本创建标准 HF checkpoint 和小 tokenizer，随后交给正式 Engine 加载。它运行一次 prefill 和 7 步 decode，并与 HF 的 logits 及 greedy token 对照。模型写在临时目录，结束后自动清理。

继续运行：

```bash
python smoke.py --family qwen3_moe --layers 4 --tokens 16
python smoke.py --family qwen3_moe --cg
python smoke.py --family qwen3_moe --zos
```

层数实验观察网络堆叠，`--cg` 观察 decode 图重放，`--zos` 观察提前一步提交。每次保持其他条件相同，就容易解释路径变化。

## 5. KV cache 怎样继续规划

每个 token 的 KV 大小为：

$$
B_{KV/token}=2L N_{kv}D_{head}b.
$$

第一个 2 表示 K 与 V，L 为层数，$N_{kv}$ 为 KV heads，$D_{head}$ 为 head dim，b 为元素字节数。

对 Qwen3-30B-A3B 的 2 层实验，BF16 下每 token 为：

$$
2\times2\times4\times128\times2=4096\ \text{bytes}.
$$

单请求 2048 token 的 KV 约 8 MiB。Next 还要单独计入递归状态，见 [混合缓存](09-新模型与多卡MoE的选择.md)。

Paged KV 按 block 分配，容量还要按 block 数取整，并累加所有并发请求的需求。较少 KV heads 的 GQA 在这一项上的成本会更小。

## 6. 除权重和 KV，还会占用什么

推理期间还需要路由元数据、专家中间激活、Attention workspace、CUDA Graph 池和框架临时张量。模型第一次执行还可能编译内核。

本版 MoE 的主要中间结果随 $TK$ 增长，完整尺寸推导见 [05-GroupedGEMM源码详解](05-GroupedGEMM源码详解.md)。扩大 batch 或 prefill token 预算时，可以先计算这些张量，再观察峰值分配。

初次运行本地 checkpoint 时，可以先使用较短上下文和固定 KV 池：

```bash
python run.py --model /path/to/Qwen3-MoE --context-len 512 --kv-blocks 4 --max-new-tokens 16
```

这个命令使用本版支持的 Qwen3-MoE checkpoint。`--kv-blocks` 表示整个池的 block 数，本版每个 block 为 256 token。增加请求或上下文时，再一起增加池容量。

## 7. 教学实验的一条递进路线

第一步运行默认 smoke，追踪一个 token 的两个专家任务。第二步阅读 `group_routes()`，把路由表、排序行号和专家区间手算出来。第三步运行普通 TileLang GEMM，对照 shared tile 和 fragment。第四步改变模型层数或矩阵规模，记录显存和预热后的延迟。

单卡路径读清楚以后，再用 CPU 两进程测试观察 EP 的 dispatch/combine。需要比较通信性能时，使用真正的多 GPU 设备。需要研究完整语言质量时，再进行完整预训练模型适配。

这条路线的每一步都有一个可观察的结果：张量形状、索引关系、输出 token、显存或时间线。代码可以围绕这些具体问题继续演进。
