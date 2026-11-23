# Qwen3-Next 的混合注意力：以 Coder-Next 为例

我们先区分模型与引擎：模型定义每层怎么算，引擎决定本轮算哪些 token、状态存在哪里、结果怎样提交。Qwen3-Coder-Next 使用 qwen3_next 架构，层内计算有变化，调度和执行流程仍可沿用 V3。

## 1. 它和原来的 Qwen3 有什么区别？

V3 中的 Qwen3-0.6B、1.7B 使用全注意力与稠密 MLP；V5 原来的 Qwen3-30B-A3B 保留全注意力，把 MLP 换成路由专家。Coder-Next 则同时改变这两部分。

它的 48 层按三层 Gated DeltaNet、一层门控全注意力交替，共有 36 层递归计算和 12 层全注意力。每层包含 512 个路由专家，选择其中 10 个，并计算一个共享专家。全注意力的 head_dim 为 256，RoPE 只旋转前 64 维，还增加了输出门控和零中心 RMSNorm。

这些结构见 [官方模型说明](https://huggingface.co/Qwen/Qwen3-Coder-Next) 与 [配置文件](https://huggingface.co/Qwen/Qwen3-Coder-Next/blob/main/config.json)。[技术报告](https://arxiv.org/abs/2603.00729) 解释了面向代码智能体的训练过程。推理内核实现的是模型计算；代码智能体的工具调用和执行环境属于上层应用。

## 2. 什么可以共用，什么必须改变？

我们保留 V3 的整个请求主线：Scheduler 决定本轮执行量，KVManager 预留页面，Batch 打包 token，ModelRunner 执行一次前向，结果按同一请求顺序提交。混合 prefill/decode、完整 decode Graph、LM Head 与 greedy argmax、ZOS 都沿用这条链路。

模型侧也只有一个 [qwen_moe.py](../src/compute/models/qwen_moe.py)。它负责 Embedding、DecoderLayer 循环、末尾 Norm 和 LM Head。普通 Qwen3-MoE 和 Next 的区别在构造时装配：层内使用哪种 mixer、哪种 Norm、是否带共享专家。前向不按模型名称反复选择另一套执行器。

![同一个模型循环，两类 mixer 与缓存](posts/qwen-next-architecture.png)

源码的阅读顺序可以很短：先看 qwen_moe.py 如何组成一层，再看 [delta.py](../src/compute/layers/delta.py) 如何完成线性注意力，最后看 [recurrent.py](../src/data/recurrent.py) 如何为请求保留状态。专家排序、GEMM 与归并继续留在 moe 目录。

## 3. Next 的计算，究竟比普通 MoE 多了什么？

先看全注意力层。它仍使用原来的 paged attention，但 query 投影同时产生 query 和输出门。Q/K 使用零中心参数化的 RMSNorm，实际缩放系数为 1 + weight；head_dim 为 256，而 RoPE 只旋转前 64 维。注意力结果还要乘 sigmoid(gate)。

因此，直接复用普通 Qwen3 的完整 RoPE 或把 query 与 gate 的内存布局读反，都可能让模型正常生成 token，却逐步偏离正确输出。本版扩展原有 QK Norm + RoPE 融合内核：同一个内核接受 head stride、旋转宽度和零中心参数，普通 Qwen3 仍走完整旋转。这里没有再复制一份注意力算子。

再看 Gated DeltaNet。投影先生成 q、k、v、z，其中 q/k 具有 16 个 head，v/z 有 32 个 head。checkpoint 按 key head 交错存放这些分量，需要先按组拆开，不能把整块投影简单切成四等份。q/k/v 经过深度可分离因果卷积和 SiLU，z 留给输出门控。

为了看清状态，我们把一个 head 的 key 记作 k，value 记作 v，状态矩阵记作 S。q/k 先做 L2 归一化，q 还要乘 head_dim 的负二分之一次幂。每个 token 的主要更新是：

$$
\begin{aligned}
S' &= \exp(g)S,\\
d &= \beta\,(v-k^\mathsf{T}S'),\\
S_{new} &= S' + kd^\mathsf{T},\\
o &= q^\mathsf{T}S_{new}.
\end{aligned}
$$

g 由 A_log、dt_bias 和投影结果构造，beta 来自 sigmoid。它们控制旧状态衰减与新信息写入。最后，对 o 做带 z 门的 RMSNorm，再投影回 hidden。

普通 attention 保存每个历史 token 的 K/V；这里不断更新固定大小的 S。这解释了线性注意力节省上下文缓存的原因，也解释了为什么它必须记住跨轮状态。

本版在 [conv_kernel.py](../src/compute/layers/conv_kernel.py) 和 [delta_kernel.py](../src/compute/layers/delta_kernel.py) 中分别实现 TileLang 的变长因果卷积和递归扫描。它们接受同一组序列边界与状态槽，可以在一个混合 batch 中处理单 token decode 和多 token prefill。状态用 FP32 累积，卷积历史和模型激活使用 BF16。

这里选择逐 token 递推，使 prefill、decode 和分块续算共享一个明确的状态更新规则。它适合教学与 decode，但长 prefill 在单条序列内部仍然串行，不能据此声称已经达到 Flash Linear Attention 一类分块并行算法的速度。后续如果 profiling 显示它是主要瓶颈，可以只替换 next_delta 的内部算法，不改 Scheduler、模型循环或缓存接口。

最后是共享专家。原本的 SparseMoeBlock 保留，SharedMoeBlock 只增加一条普通 MLP 和一个标量门：

$$
y=y_{routed}+\sigma(w_g^\mathsf{T}x)\,MLP_{shared}(x).
$$

共享专家复用现有 Qwen3MLP，路由专家仍使用同一套 grouped GEMM。这样我们增加的是一个真实模型组件，而不是第二套 MoE。

## 4. 页面与递归状态，怎样由同一个生命周期管理？

先算容量。全模型只有 12 层全注意力需要 KV；BF16 下，每个 token 的 KV 为：

$$
12\times2\times2\times256\times2=24576\ \text{bytes}=24\ \text{KiB}.
$$

36 层 Gated DeltaNet 则为每个并发请求保留：

$$
36\times32\times128\times128\times4=72\ \text{MiB}
$$

的 FP32 矩阵状态，另加约 2.25 MiB 卷积历史。8 个并发槽约需 594 MiB，256 个槽约需 18.56 GiB。这部分显存随并发上限增长，而不是随当前 token 数增长。因此，不能把原来面向纯 Attention 的 max_num_seqs 原封不动地调大。

HybridKVManager 扩展原来的 KVManager。它只在分配与释放请求时同时管理递归槽：首次分配页面后取得槽并清零；请求结束或被抢占时释放槽；重新计算历史时重新取得零状态。普通页面预留、抢占和调度的定义没有复制。

执行侧通过请求的第一个物理页面映射到状态槽，一次前向只构造一次 state_slots，各层据此访问自己的状态。全注意力层编号与递归层编号分别连续计数，因此不会为 36 层线性注意力分配空的 KV 层。

完整 decode Graph 的补齐行使用无效槽，内核可以计算这些占位行，但不写入真实状态。ZOS 沿用原来的执行时序，递归状态在同一执行流上推进。测试专门检查补齐 batch、请求中途加入、跨页、抢占重算与槽复用。

前缀复用需要再想一步：仅命中 K/V 页面还不够，还需要命中该前缀结束时的卷积和 S。当前 Next 统一使用 prefix_backend=none，抢占后从完整历史重算。这样不引入状态快照、多个前缀版本和淘汰协议，先把正确的教学主线保留下来。普通 Qwen3 的 hash/radix 前缀实现仍可以单独学习。

## 5. EP 怎样改变权重装载与容量？

Coder-Next 普通生成主干的参数空间约为 148.41 GiB。这里只将路由专家分片，Attention、Gated DeltaNet、共享专家、Embedding 和 LM Head 复制。EP=8 时，每卡参数约 22.41 GiB；EP=4 约 40.41 GiB；EP=2 约 76.41 GiB。容量还要加上状态、KV、临时张量和通信缓冲。

加载时，我们先在 meta 设备上建立本 rank 的模型形状，再直接分配 GPU 参数。safetensors 逐文件映射，独立专家格式在读取张量前筛掉远端专家；融合专家格式只拷贝本地切片。每个进程都不需要先构造一份完整 CPU 模型，也不预读整份 shard 列表。普通生成不会载入 checkpoint 中的 mtp 参数。

RoPE 是派生数据，在 GPU 参数分配后按实际 context_len 重建。共享 Embedding 的别名也在 to_empty 之后重新绑定。这些细节比额外增加一套加载线程框架更适合本课：内存所有权可以从源码直接追踪。

## 6. EP 的通信与请求所有权

现在的 EP 数据关系很直接：源 rank 路由，目标 rank 计算本地专家，结果返回源 rank 加权。每条专家路由发送一份 hidden。run_torchrun 中，各 rank 处理同一份固定请求，使 collective 次数保持一致；它是同步 EP 演示，会重复输入工作，不能当作完整动态服务的吞吐结果。

这条基线便于检查专家编号、split、发送顺序和返回顺序。其动态计数会回读 CPU，因此 EP 当前统一使用同步 eager，不和 Graph/ZOS 混搭。单卡普通执行可以使用 Graph/ZOS，两者是明确的部署配置。

EP 可以分摊权重容量，也增加了每层 MoE 的跨卡通信。一个可研究的方向是按 token、目标 rank 合并发送。一个 token 在同一目标卡选中多个专家时，目标卡只接收一次 hidden，再展开本地任务。若选择近似均匀，P 张卡、Top-K 涉及的目标数约为：

$$
U\approx P\left(1-(1-1/P)^K\right).
$$

它通常少于 K。返回时也可以先在目标端归并同一源 token 的贡献，但需要同时设计权重传递和部分和精度。优化边界仍在 Dispatcher，不让专家 GEMM 理解请求调度。

另一项是消除动态 split 的 CPU 同步，再考虑计算与通信重叠。它需要真实多卡 profiling，不能用单卡算子加速比推导端到端收益。当前 [DeepEP](https://github.com/deepseek-ai/DeepEP) 主分支要求 Hopper 或更新 GPU，也不能作为 A100、3090 的统一依赖。

对于教学版本，我们先保留可检查的通信基线。独立请求所有权、全 rank 空步协议、异步双缓冲与拓扑调度都需要新的系统概念；在没有实际负载证据前，把它们一起塞进来会淹没 MoE 主线。

## 7. EPLB 是否现在就应该进入 Engine？

我们先区分模型与系统的决定。Router 选择哪个逻辑专家，EPLB 决定逻辑专家的物理副本放在哪里。为了均衡而改变 Top-k，实际上会改变模型函数；正确的负载均衡发生在逻辑路由之后。

以八个专家的负载 [70,60,5,5,4,4,3,3] 为例，连续分片会得到 140 和 14。只重排专家即可变成 82 和 72；如果热点专家本身很重，再增加相同权重的副本并分流，才能继续改善。

[placement.py](examples/placement.py) 保留这个离线教学实验，参考 [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB) 的副本与布局思路。副本规划假设同一逻辑专家的任务能够均匀分流。

它没有进入 Engine。真正在线执行还需要非连续专家布局、按映射加载、选择物理副本、迁移权重与一致发布。Next 一个 BF16 专家约 6 MiB，在 PCIe 上频繁迁移并不免费。先收集逐层负载，再判断未来窗口节省的时间能否覆盖迁移成本，比默认打开在线 EPLB 更清楚。

因此，当前保持 Router 产生逻辑任务、Dispatcher 完成通信、Experts 计算本地权重三个职责。离线规划可以帮助教学和后续实验，而不增加每个 token 的运行分支。

## 8. 算子与状态怎样逐层检查？

专家计算沿用原来的 grouped GEMM。第二次 GEMM 按原路由顺序写回，结果可以按 [T,K,H] 读取；combine 在 FP32 寄存器中乘路由权重并累加，最后写 BF16。这样不需要完整的 FP32 weighted 张量，也不需要 index_add 归并。

scatter 的索引来自排序置换，每行只有一个写入者。编译器不一定能推导索引数组的置换性质，因此数值检查也要验证路由行不重复、不丢失。

我们先单独检查变长卷积的续算和尾部宽度，再用真实的 128 维 head 对照递推输出与最终状态。模型层检查投影布局、共享专家和权重切片，Engine 层再检查混合前向、Graph 补齐、跨页、抢占与 ZOS。这样能把计算误差和请求状态错误分开定位。

测试入口为 `python -m unittest discover -s tests -v`。模型与专家计时见 [bench](../bench/README.md)，编译目标检查由 compile_targets.py 单独完成。目标设备编译成功，只说明设备代码能够生成；运行正确性与性能需要在对应 GPU 上分别验证。

## 9. 从这里怎样理解 Qwen3.8-Flash-Next？

我们已经把模型拆成了 mixer、专家、残差和状态。再看 Qwen3.8-Flash-Next，就可以逐项判断哪些接口仍然成立，哪些地方需要新的数据关系。

它保留三层 Gated DeltaNet 加一层另一类注意力的布局，也保留 512 选 10 的路由专家和一个共享专家。专家中间宽度从 512 变为 640，GDN 的 value head 从 32 增至 48。这些是形状变化，排序与 grouped GEMM 的基本数据流仍可复用。

变化更大的是另外三处。

第一处是 Qwen Sparse Attention，简称 QSA。原来的全注意力层改为通过压缩索引选择微块，再对选中的历史执行注意力。官方配置的压缩比例为 4，索引器具有自己的投影与缓存，选择预算为 2048 token。执行器需要同时表达原始 K/V、压缩索引和被选中的块；把稠密 attention 的参数改小并不能得到相同模型函数。

第二处是 Gated Residual。残差流扩展成四个分支，通过数据相关的读门和写门连接各子层。现在一份 hidden 加一份 residual 的接口需要扩展，Norm、子层输入与输出归并也要遵循新的顺序。它不是在当前残差加法旁边再乘一个 sigmoid。

第三处是 n-gram embedding。它根据相邻 token 查询额外的词表，在指定层注入表示。官方模型有额外约 51B 的 n-gram 参数，论文的推理方案把表保存在主存并预取需要的行。因此，加载器还要考虑主存权重的所有权，执行流程要表达查询与传输，请求状态要保留跨 chunk 的短 token 历史。两条请求在打包矩阵中相邻，也不能被拼成同一个 n-gram。

这一点也影响 Graph 与 ZOS：预取结果何时可用、下一步 token 属于哪个请求、补齐行能否参与查表，都需要有明确的规则。单独省略视觉输入或 MTP 不影响普通文本生成的目标，但 QSA、Gated Residual 与 n-gram embedding 都属于文本模型本身，完整复现时仍需实现。

Qwen3.8 的 checkpoint 使用 qwen4_exp 配置，而本版装配的是 qwen3_next。两者可以共享专家计算等组件，不能仅替换 checkpoint 路径就认为已经支持新架构。这里列出的变化来自 [官方配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json)、[架构论文](https://arxiv.org/html/2608.30320v1) 和 [Transformers 模型实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py)。
