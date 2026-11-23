# v5 MoE 文档

这一组文章按“数学与背景 → 代码主线 → GPU 内核 → 并行与架构扩展”的顺序组织。已有 MoE 基础时，可以直接从第 03 篇进入源码。

| 文章 | 内容 |
| --- | --- |
| [00：MoE 概述](00-MoE概述.md) | 从条件计算到 Switch、Mixtral、DeepSeekMoE 与 Qwen3 |
| [01：路由与融合计算](01-路由与融合计算.md) | 数值例子、参数与 FLOPs、路由排序、两次矩阵乘 |
| [03：v5 实现](03-v5实现.md) | Engine → DecoderLayer → Router → Experts → 输出，逐步对照源码 |
| [04：TileLang 入门与选型](04-TileLang入门与选型.md) | 可运行 GEMM、tile/shared/fragment、流水、DSL 选型与适用范围 |
| [05：Grouped GEMM 源码详解](05-GroupedGEMM源码详解.md) | 专家区间、固定 grid 上界、gather、有效行边界、显存与性能 |
| [02：专家并行](02-专家并行.md) | 两卡逐行例子、split、dispatch、combine 和通信成本 |
| [06：MoE 架构与实现对照](06-MoE架构与实现对照.md) | Token Choice、Expert Choice、Soft MoE、共享与细粒度专家 |
| [07：24GB 上的 MoE 实验](07-24GB上的MoE实验.md) | 可运行小模型、权重/KV 估算与少层 Qwen3 |
| [08：从 V3 调度到 MoE 执行](08-从V3调度到MoE执行.md) | 本轮执行量、混合前向、页面与专家任务、装载与结果提交 |
| [09：Qwen3-Next 的混合注意力](09-新模型与多卡MoE的选择.md) | 共用模型骨架、递推公式、混合缓存，以及 Qwen3.8 的结构变化 |

相关系统章节：[v3 ZOS 异步调度与 DeepInfer 对照](https://github.com/dzyy-team/dzyy-vllm/blob/4cda33a720bc77dcf350c3a90f574daf8b23002d/vllm-v3/docs/11-ZOS异步调度.md)。

论文原图保存在 [posts/papers](posts/papers/SOURCES.md)，来源表记录论文版本、图号、原始地址与文件摘要。正文中的 Mermaid 和 ZOS 时间线用于说明本仓库实际执行过程。

运行入口见 [v5 README](../README.md)，全仓版本关系见 [上游版本目录](https://github.com/dzyy-team/dzyy-vllm/tree/4cda33a720bc77dcf350c3a90f574daf8b23002d)。
