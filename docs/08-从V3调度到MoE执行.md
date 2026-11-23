# 从 V3 调度到 MoE 执行

我们先看一个容易混淆的问题：一轮安排了 T 个 token，每个 token 选择 K 个专家，页面管理器应该按 T 还是 T×K 预留空间？

答案要从两种状态的用途推出来。Attention 为 token 保存 K/V，专家为 token 计算输出。一个 token 访问多个专家，不会因此产生多份历史 KV。所以页面需求按请求的 token 结束位置计算，专家内部再把这些 token 展开为 T×K 条任务。

![请求执行量与专家任务量](posts/v3-core-moe.png)

## 1. 本轮执行量怎样贯穿整个请求？

Scheduler 先确定每条请求本轮执行多少 token。等待的 prefill 可以只执行一个 chunk；运行中的 decode 通常执行一个 token。KVManager 随后为本轮结束位置预留页面，Batch 用相同的范围生成 token、position、slot 与页表。

这几处必须使用同一份执行量。如果页面只为 chunk 预留，输入却按完整 prompt 打包，就会写到尚未分配的位置。

V5 沿用 V3 的 reserve(sequences, ends)。它先计算整个批次需要的新页面，检查总空间，再修改各请求的页表。这样一次批量预留具有整体语义，ZOS 为下一步准备页面时也使用同一接口。

空间不足时，Scheduler 释放被抢占请求的页面，之后从其历史重算。Next 额外保存递归状态，但分配和释放仍挂在同一请求生命周期上，具体见 [混合缓存](09-新模型与多卡MoE的选择.md)。

## 2. prefill 与 decode 怎样进入同一次前向？

假设两条请求正在 decode，各提供一行；另一条请求正在 prefill，本轮执行六行。模型就收到八行 hidden。

QKV 投影、MLP、Router 和专家 GEMM 都可以一起处理这些行。Attention 则依靠累计序列长度、页表与 slot 区分请求，并保持各自的因果范围。Next 的递推算子使用序列边界和 state_slots 找到对应状态。

ScheduledBatch 按 decode、prefill 的顺序给出请求，Runner 打包一次模型前向，采样结果也按相同请求顺序返回。MoE 只接收二维 hidden，不需要知道哪一行来自 prefill。

## 3. 为什么还需要 need_sample？

一条被抢占的请求，其历史可能包含已经生成过的 token。重新执行这些历史时，不能每经过一个 chunk 就追加一次输出。

只有本轮到达当前历史末尾，才需要预测下一个 token。need_sample 表达的就是这一点，它把首次 prefill、分块续算与抢占重算放在同一个结果提交规则中。

postprocess 依据 num_scheduled_tokens 推进计算位置，再依据 need_sample 提交采样。请求状态由这一处更新，算子不直接修改 Python 侧的 token 历史。

## 4. 专家任务怎样组织？

Router 产生 [T,K] 的专家编号与权重。group_routes 把展开后的行按专家排序，并保存排序置换与专家区间。grouped GEMM 根据这些区间读取 hidden，依次计算 gate/up、SiLU 乘法和 down。

down 的输出按原路由顺序写回，因此可直接看作 [T,K,H]。combine 对每个 token 的 K 份结果乘路由权重，在 FP32 累积后写回 BF16 hidden。专家顺序、请求顺序与结果顺序由显式索引连接起来。

以 T=512、H=2048、I=768、K=8 为例，gate/up 中间结果约 12 MiB，激活后约 6 MiB，down 结果约 16 MiB。融合归并不再需要额外的完整 FP32 weighted 张量。token 预算因此同时影响页面推进与专家工作区，但两种预算的语义仍然独立。

## 5. Graph、ZOS 与模型的边界

纯 decode 由完整 CUDA Graph 捕获，包含模型、LM Head 与 greedy argmax。compute_logits 的 out 参数使 Head 直接写入已有 logits 缓冲，不必再复制一次词表输出。

混合批次由 Runner 打包前向。ZOS 管理在途结果与提前一步的执行，GPU 输入元数据由原来的执行协议推进。普通 MoE 层只处理 hidden、专家编号与权重，不参与请求是否结束的判断。

EP 的动态 split 会把计数回读到 CPU，因此当前同步 EP 使用 eager。单卡 Graph/ZOS 和多卡同步 EP 是两种明确的执行配置，不能仅把通信调用放进图中就认为已经实现异步多卡推理。

## 6. 装载与计算怎样保持独立？

QwenMoeForCausalLM 负责公共模型循环；moe_weights.py 把 checkpoint 名称映射到参数；Experts 只管理本地专家权重；ops.py 与 TileLang 内核负责计算。

模型先在 meta 上构造，再为本 rank 分配 GPU 参数。加载器按名称筛掉远端专家，逐张量拷入本地参数，融合专家张量则取本地切片。绑定的 Embedding 与 LM Head 在分配后重新建立别名，RoPE 缓存由配置重建。

这样，加载流程决定参数来自哪里，模型定义决定参数怎样计算，调度器只决定这一轮推进哪些请求。新增模型时，变化可以集中在层组件、配置映射和状态存储，而不用复制整个 Engine。

## 7. 从模块检查到完整请求

模块测试先检查路由置换、专家输出和权重映射，再检查模型 logits。请求测试覆盖混合到达、Graph 补齐、跨页、抢占重算与 ZOS。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python smoke.py --cg --zos
```

数值接近与 token 一致回答不同的问题。接近并列的 logits 可能因 BF16 运算顺序而交换排名，因此模型对照需要沿固定历史比较数值；同一执行实现的状态变换，还需要检查是否重复采样、漏 token 或使用了其他请求的缓存。

模型计时与专家计时见 [bench](../bench/README.md)。两者各自定义计时范围，避免把局部算子收益直接解释成完整请求收益。
