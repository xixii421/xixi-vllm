# MoE 都有哪些架构，代码要怎样跟着变化

阅读 MoE 论文时，经常会碰到 Top-1、Top-2、共享专家、细粒度专家、Expert Choice 和 Soft MoE。这些名词描述的层面有所不同。把它们按设计问题展开，就容易看出一个模型到底改变了哪一部分，也能判断现有代码可以复用多少。

这一节以 v5 为坐标：输入是 `[T,H]`，路由产生 `[T,K]` 专家编号与权重，专家执行 SwiGLU，结果加权回到 `[T,H]`。每介绍一种架构，我们都回到这条主线，看看代码接口需要怎样变化。

## 1. 先建立四个观察方向

| 观察方向 | 核心问题 | 对应的代码位置 |
| --- | --- | --- |
| 路由 | 谁选择谁，选多少，系数怎样产生？ | `block.py` 的 gate 与 `route_experts()` |
| 专家 | 一个专家多宽，是否有共享分支？ | `experts.py`、模型层 |
| 层结构 | 哪几层使用 MoE，其他子层是什么？ | `qwen_moe.py` 的 DecoderLayer |
| 部署 | 专家放在哪，token 怎样流动？ | `dispatch.py` 与执行器 |

例如“Top-8 + 细粒度 + 无共享专家 + EP”是一组可以同时成立的选择。Top-8 说明每个 token 选八个专家，细粒度说明专家本身较窄，无共享专家说明没有始终执行的专家分支，EP 则说明专家分布在多张卡上。

模型定义决定计算语义，部署方式决定这些计算怎样落到设备。阅读时将两者对齐，就能把论文结构图与运行流程连接起来。

## 2. Token Choice：每个 token 选择专家

这是 v5 使用的方式。对于每个 token，gate 给所有专家打分，再沿专家维选择 Top-k：

$$
S=\operatorname{softmax}(XW_g^\top),\qquad
\mathcal{E}_t=\operatorname{TopK}(S_{t,:}).
$$

输出为：

$$
y_t=\sum_{e\in\mathcal{E}_t}w_{t,e}f_e(x_t).
$$

![Expert Choice 论文 Figure 1(a)：Token Choice](posts/papers/token_choice.svg)

图源：[Mixture-of-Experts with Expert Choice Routing，Figure 1(a)](https://arxiv.org/html/2202.09368v2#S1.F1)。图中从 token 出发选择专家，可以直接对应本版 `[T,K]` 的路由表。

### 2.1. Top-1 与 Top-k

Top-1 时，每行只有一条专家任务；Top-2、Top-8 时，每行展开为两条、八条任务。v5 的任务总数为 $R=TK$，`Order[r] // K` 可以直接恢复原 token。

Switch Transformer 使用 Top-1 路由，Mixtral 使用 Top-2，Qwen3-30B-A3B 使用 Top-8。比较这些架构时，还需要一起看专家中间维度 I 和总专家数 E，才能理解参数容量与计算量。

在本版 grouped GEMM 中，改变 K 会改变路由总行数和归并关系，核心矩阵乘结构保持相同。模型是否还需要不同的 Attention、Norm 或权重映射，要继续查看其配置与模型源码。

### 2.2. 固定 K，专家负载仍然变化

每个 token 选择 K 个专家，所以总任务数固定；每个专家收到几行由输入和 gate 决定。例如 8 条路由可以分成 `[3,2,3,0]`，也可以分成 `[8,0,0,0]`。

这就是 `expert_offsets` 和 `tile_offsets` 存在的原因。v5 保留所有选中路由，以紧凑行区间和虚拟尾部补零处理负载变化。

训练阶段可以引入容量限制、负载均衡损失或其他路由约束。推理代码则根据 checkpoint 学到的 gate 完成路由，本版没有训练损失分支。

## 3. Expert Choice：每个专家选择 token

Expert Choice 改变了选择方向。对打分矩阵的每一列，每个专家从 token 中选固定数量的输入。专家的处理行数因此更规则，一个 token 被多少专家选中则可能变化。

![Expert Choice 论文 Figure 1(b)：专家选择 token](posts/papers/expert_choice.svg)

图源：[Expert Choice，Figure 1(b)](https://arxiv.org/html/2202.09368v2#S1.F1)。将这张图与上一张并排看，箭头的选择方就十分清楚。

如果要在本版实现这种路由，主要变化发生在任务表。可以把路由结果显式表示为：

```text
route_token_rows [R]
route_expert_ids [R]
route_weights [R]
```

这样每条路由直接记录原 token 行。按专家分组以后，矩阵乘仍然可以复用；GEMM1 的 gather 与最后的归并则使用 `route_token_rows`。本版固定 K 的 `Order // K` 需要相应替换。

Expert Choice 的原论文还讨论容量与额外约束。代码教学时可以先实现不等 K 的任务表，再研究一列 Top-k 如何与 batch、序列和因果执行相配合。

## 4. Soft MoE：先把 token 混合成 slot

Soft MoE 进一步改变专家输入的形成方式。设所有专家合计有 S 个 slot，先为每个 slot 形成一份 token 的加权组合，再让专家计算这些 slot，最后把 slot 输出组合回 token。

用简化的矩阵表示：

$$
Z=D^\top X,\qquad Z\in\mathbb{R}^{S\times H},
$$
$$
U_s=f_{e(s)}(Z_s),\qquad Y=C U.
$$

其中 D 沿 token 方向归一化，C 沿 slot 方向归一化。slot 的输入是多个 token 的加权组合，组合权重由模型学习。

![Soft MoE 论文 Figure 1：离散路由与 soft slot 的对照](posts/papers/soft_moe.png)

图源：[From Sparse to Soft Mixtures of Experts，Figure 1](https://arxiv.org/html/2308.00951v2#S2.F1)。图中右侧展示了输入 token 先混合成 slot 的过程。

放到 v5 的接口中，这会引入 dispatch 矩阵 D、combine 矩阵 C 和 slot 张量。原先通过整数索引完成的输入 gather，会变成加权混合运算。专家 MLP 本身仍可以保留，但整个 `ops.py` 的前后数据组织需要重新设计。

原论文的主要实验围绕视觉模型展开，并在第 6 节讨论自回归解码中的因果关系。将跨 token 混合放进语言模型，需要让 slot 只使用允许看到的 token。可以沿这一点研究新的模型层，再与逐 token 稀疏路由比较。

## 5. 共享专家：增加始终执行的 MLP 分支

共享专家的输出可以写为：

$$
y_t=f_{shared}(x_t)+\sum_{e\in\mathcal{E}_t}w_{t,e}f_e(x_t).
$$

一些模型还会对共享分支施加门控，具体公式由对应模型定义。共享分支覆盖所有 token，路由分支提供输入相关的专家组合。

从实现上看，最直接的放置位置是 `SparseMoeBlock`：一边调用 routed experts，一边执行 shared MLP，最后相加。专家内核可以继续只负责路由分支，模型结构在 block 中保持可见。

Qwen1.5-MoE-A2.7B 的 [官方配置](https://huggingface.co/Qwen/Qwen1.5-MoE-A2.7B/raw/main/config.json) 中，路由专家的 I 为 1408，共享分支中间维度为 5632，即 4 倍宽度。实现中可以用一条较宽的 MLP 表达这部分容量。

Qwen3-MoE 的本版模型没有共享分支，因此当前 `SparseMoeBlock` 的输出就是路由专家加权结果。阅读其他模型时，可以先看配置中是否有共享维度，再看具体门控和相加方式。

## 6. 细粒度专家：专家更多，每个专家更窄

对 SwiGLU 专家，主要参数量约为 $3HI$。如果将一个宽专家拆成若干更窄的专家，总容量可以保持接近，同时增加组合选择。

例如把每个专家宽度减半，专家数翻倍，再相应调整每个 token 的选择数量。实际激活计算量大致由 $K I$ 决定，全部专家参数量则大致由 $E I$ 决定。

这让 E、K、I 三者的关系更清楚：

$$
P_{experts}\approx3EHI,\qquad
F_{experts}\approx6TKHI.
$$

第一个式子描述存储，第二个式子描述两次投影的主要 FLOPs，其中乘加按两次运算计。gate、激活与归并还会额外产生计算和访存。

细粒度结构在本版主要体现为不同配置和专家张量形状。专家数增大会影响元数据大小、任务查找和跨卡负载，K 增大会增加路由行数。这些都是可以直接观察的系统成本。

## 7. 分组与受限路由：先选择一部分专家范围

模型还可以先按组选择，再在选中组内挑专家。这样能约束一次 token 访问的专家范围，也能与设备或节点摆放结合。

一个实现顺序可以是：计算专家分数，聚合组分数，选择组，屏蔽其他组，再进行专家选择。最终仍然可以输出 `[T,K]`，后续分组计算继续复用。

[DeepSeek-V3 技术报告的架构部分](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS2) 还引入了 sigmoid 亲和度、用于选择的专家偏置与受限路由。用于选择专家的分数和最终混合权重可以有不同定义，因此实现时适合把“选择哪些专家”和“这些专家的输出乘多少权重”分开阅读。

v5 当前的 `route_experts()` 使用全专家 softmax 与直接 Top-k。继续增加另一种路由时，可以先独立写出对应公式，再决定是否共用返回的 `weights,ids` 接口。

## 8. MoE 放在哪些层

模型可以每层都使用 MoE，也可以间隔放置，或保留前几层为稠密 MLP。v5 的 `decoder_sparse_step` 和 `mlp_only_layers` 就是层结构的两个控制点。

这一维度影响总参数和总计算，但通常不改变单个 MoE block 的输入输出约定。教学上可以保持 block 原样，先只改变层构造条件，观察层列表、参数量和显存的变化。

Attention 也属于模型结构的一部分。Qwen3 的 GQA、某些模型的 MHA、DeepSeek 的 MLA 各有自己的投影和 KV 表达。支持一个新的 MoE checkpoint 时，需要一起读取 Attention 的定义。

## 9. 将常见架构映射回代码

| 架构方向 | 路由特点 | 专家特点 | 在 v5 中最先查看的位置 |
| --- | --- | --- | --- |
| Switch 风格 | 每 token Top-1 | FFN 专家 | Router、专家激活定义 |
| Mixtral 风格 | 每 token Top-2 | SwiGLU 专家 | 模型 Attention、Router、权重映射 |
| DeepSeekMoE 风格 | token 选专家 | 细粒度 + 共享分支 | Router、Block、模型配置 |
| Qwen1.5/2-MoE | token 选专家 | 路由专家 + 共享 MLP | 共享门控与加载映射 |
| Qwen3-MoE | token Top-k | 细粒度，无共享分支 | 本版完整执行路径 |
| OLMoE | token Top-k | SwiGLU 专家 | Q/K Norm、配置、权重映射 |
| Expert Choice | 专家选 token | token 对应的专家数可变 | 显式路由行表、gather 和归并 |
| Soft MoE | token 加权混合为 slot | 专家处理 slot | 混合矩阵、slot、因果结构 |

表中列出的是结构对照和适配入口。本版 `EngineConfig` 对应 `qwen3_moe`，实现和运行演示围绕这一条路径展开。

## 10. 阅读新模型的一条实用顺序

可以先打开配置，记录 H、I、E、K、层数、共享专家以及 `norm_topk_prob`；再打开官方模型代码，读清楚路由、Attention 和 Norm；最后看 checkpoint 名称和张量形状。

这三步完成后，通常就能把适配工作分配到现有目录：模型层负责结构，权重文件负责名称映射，Router 负责选择语义，Experts 与 kernel 负责矩阵计算，Dispatcher 负责摆放与传输。

以 OLMoE 为例，64 专家、Top-8 和 SwiGLU 与现有专家路径有相近的数据组织；它的 Q/K 归一化与 Qwen3 有具体差异，需要在 Attention 模型里表达。下一节会结合 24GB 显存，说明如何选择第一步实验。
