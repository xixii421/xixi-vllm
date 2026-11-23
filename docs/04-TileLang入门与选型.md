# TileLang 入门：先写一个 GEMM，再走进 MoE

在上一节中，MoE 已经被拆成路由、分组、矩阵乘和归并。现在我们把注意力放到矩阵乘上。一个专家接收若干 token，拿自己的权重完成两次投影；专家之间的输入行数不同，矩阵乘的结构却相同。TileLang 就用在这一段计算里。

学习这部分需要三个基础：知道矩阵乘的维度，理解 global memory 与 shared memory，了解一个线程块由多个线程协作执行。我们先写普通 GEMM，再把输入寻址替换成 MoE 的路由索引。

## 1. 从一块输出矩阵说起

沿用 PyTorch Linear 的权重布局，设：

$$
X\in\mathbb{R}^{M\times K},\quad
W\in\mathbb{R}^{N\times K},\quad
Y=XW^\top\in\mathbb{R}^{M\times N}.
$$

这里 $K$ 是矩阵乘的归约维度。本章的 $K$ 与 MoE 中的 Top-k 属于不同语境，进入下一章时会用 `width` 表示归约宽度。

计算一个元素需要遍历整个归约维度：

$$
Y_{m,n}=\sum_{k=0}^{K-1}X_{m,k}W_{n,k}.
$$

如果每个线程独立计算一个元素，邻近输出会反复读取相同的输入。我们希望先把输入的一块搬到片上，再让一组线程共同使用它。于是输出按 $B_M\times B_N$ 分块，归约维度按 $B_K$ 分段。

对每一段，线程块加载 $[B_M,B_K]$ 的输入与 $[B_N,B_K]$ 的权重，计算一次局部乘加。循环结束后，得到一块完整的输出。

![TileLang 论文 Figure 3：矩阵分块与多级 tile 表达](posts/papers/tilelang_tiles.png)

图源：[TileLang，Figure 3](https://arxiv.org/html/2504.17577v2#S3.F3)。图中同时展示矩阵的逻辑分块与硬件执行层次。本文示例使用下文给出的固定分块参数。

## 2. TileLang 把什么交给我们写

TileLang 的基本编程单位是 tile。源码描述一块数据放在哪一级内存、怎样搬运、执行什么矩阵运算，以及归约循环怎样组织。编译器再根据 tile 操作推导线程布局并生成设备代码。

在下面的 GEMM 中，三个对象非常重要：

| 对象 | 创建方式 | 本例中的职责 |
| --- | --- | --- |
| global tensor | `T.Tensor` | 完整输入、权重和输出的形状与类型 |
| shared tile | `T.alloc_shared` | 一个线程块共享的输入分块 |
| fragment | `T.alloc_fragment` | 分布在线程中的局部累加结果 |

fragment 是一个逻辑矩阵，编译器将它的元素分配给参与计算的线程和寄存器。使用者先给出矩阵运算和分块形状，继续深入优化时再研究布局、指令和同步。

![TileLang 论文 Figure 2：编译流程](posts/papers/tilelang_compile.png)

图源：[TileLang，Figure 2](https://arxiv.org/html/2504.17577v2#S3.F2)。这张图说明 tile 程序经过布局与调度相关的编译过程后生成目标代码。具体 API 使用方法见官方的 [GEMM 教程](https://tilelang.com/deeplearning_operators/matmul.html)。

## 3. 一个可以直接运行的 GEMM

示例文件是 [examples/gemm.py](examples/gemm.py)。从仓库根目录运行：

```bash
source .venv/bin/activate
python docs/examples/gemm.py
```

本仓库使用 TileLang 0.1.13。示例采用 BF16 输入、FP32 累加，固定 $B_M=16,B_N=64,B_K=64$，每个线程块 128 个线程。下面是完整的内核定义：

```python
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[2])
def matmul(m, n, k, dtype="bfloat16"):
    bm, bn, bk = 16, 64, 64

    @T.prim_func
    def kernel(X: T.Tensor((m, k), dtype), W: T.Tensor((n, k), dtype), Y: T.Tensor((m, n), dtype)):
        with T.Kernel(T.ceildiv(m, bm), T.ceildiv(n, bn), threads=128) as (row, col):
            A = T.alloc_shared((bm, bk), dtype)
            B = T.alloc_shared((bn, bk), dtype)
            C = T.alloc_fragment((bm, bn), "float32")
            T.clear(C)
            for tile in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
                T.copy(X[row * bm : (row + 1) * bm, tile * bk : (tile + 1) * bk], A)
                T.copy(W[col * bn : (col + 1) * bn, tile * bk : (tile + 1) * bk], B)
                T.gemm(A, B, C, transpose_B=True)
            T.copy(C, Y[row * bm : (row + 1) * bm, col * bn : (col + 1) * bn])

    return kernel
```

这里有两层函数。外层 `matmul` 接收形状和类型，生成对应的内核；内层 `kernel` 声明 GPU 实际接收的张量。

调用时：

```python
output = matmul(m, n, k)(x, w)
```

`out_idx=[2]` 表示内层参数下标 2，也就是 `Y`，由 JIT 包装层作为输出分配并返回。外部只需要传入 `x` 和 `w`。

## 4. grid 与线程怎样理解

```python
with T.Kernel(T.ceildiv(m, bm), T.ceildiv(n, bn), threads=128) as (row, col):
```

grid 的第一维覆盖输出的行块，第二维覆盖输出的列块。以 $M=64,N=128$ 为例，行方向 4 块，列方向 2 块，总共有 8 个线程块。

`row=2,col=1` 的线程块处理输出行 `[32,48)`、列 `[64,128)`。其内部 128 个线程协作加载数据并执行乘法。`row` 和 `col` 是线程块坐标；tile 中的某个元素最终由哪个线程保存，由布局与矩阵操作的编译过程决定。

这使源码可以集中表达矩阵的分块关系。阅读时先跟踪 tile 的位置，就能看清每个线程块的工作范围。

## 5. shared memory 和 fragment 各存什么

```python
A = T.alloc_shared((bm, bk), dtype)
B = T.alloc_shared((bn, bk), dtype)
C = T.alloc_fragment((bm, bn), "float32")
```

每个归约分段使用两块输入。`A` 保存输入的 16×64 个元素，`B` 保存权重的 64×64 个元素。使用 BF16 时，一组这样的输入数据占用：

$$
(16\times64+64\times64)\times2=10240\ \text{bytes}.
$$

`C` 在整个归约循环中持续累加，逻辑上包含 16×64 个 FP32 元素。它分布在线程的寄存器中。

开启软件流水后，编译器可能安排多级输入缓冲、额外同步与临时存储。上面的数值用于理解一组输入 tile 的大小，实际资源使用应查看生成内核和 profiler。

## 6. 两次 copy 与一次 gemm

循环中的第一条 `T.copy` 取得输入的行块和当前归约分段；第二条取得权重的列块所需的行，以及同一个归约分段。

权重在内存中的布局是 `[N,K]`，因此 `T.gemm(A,B,C,transpose_B=True)` 在数学上执行：

$$
C\mathrel{+}=A B^\top.
$$

这正好对应 PyTorch 的 `x @ w.T`，也与 v5 的专家权重布局一致。使用这个布局，checkpoint 的投影权重可以直接按输出维和输入维存储。

归约循环之前的 `T.clear(C)` 将累加器清零。循环中的 `T.gemm` 逐段累加，最后一次 `T.copy` 将结果写入输出矩阵。

示例还运行 `[73,96] @ [130,96].T`，让 M、N、K 都出现边界分块。`T.copy` 会处理声明张量形状范围外的区域。进入 MoE 时，除了张量边界，还会多出“本专家有效行区间”的边界，所以我们会显式写出对应的有效性判断。

## 7. `T.Pipelined` 表达了什么

```python
for tile in T.Pipelined(T.ceildiv(k, bk), num_stages=2):
```

矩阵乘在归约方向重复“加载输入、执行乘加”。软件流水允许编译器交错安排不同迭代的数据搬运与计算，以利用片上缓冲隐藏部分等待。

`num_stages=2` 提供流水级数信息。具体使用何种加载指令、缓冲布局和同步，由目标架构、操作以及编译结果共同决定。阅读生成代码和 GPU 时间线，就能观察这段源码最终怎样执行。官方 [软件流水文档](https://tilelang.com/programming_guides/software_pipeline.html) 进一步解释了 stage、执行顺序及相关注解。

本版固定两级流水，教学时可以先把归约循环和输入复用读清楚，再改变 stage 或 tile 大小做单变量实验。

## 8. 从 GEMM 走到 grouped GEMM

普通 GEMM 的输出是一个矩形，线程块坐标直接对应输出位置。MoE 中，每个专家有自己的输入行区间和权重，输出行仍然可以紧凑拼在一起。

需要补上的信息只有两类：

1. 当前线程块属于哪个专家，处理该专家的哪 16 行。
2. 第一遍 GEMM 的每一行应从哪个原始 token 读取。

因此 v5 保留了同样的 shared tile、fragment、归约循环和 `T.gemm`，在外层加入 `Offsets`、`Tiles` 与 `Order`。第一遍加载输入时，通过 `Order[r] // top_k` 找回原始 token；第二遍直接读取已经按专家分组的中间张量。

这个变化很好地体现了 TileLang 在本项目里的用途：我们能够直接写出路由相关的加载逻辑，同时继续使用 tile 级矩阵运算。

## 9. 为什么本版选 TileLang

这里的选择围绕教学目标和算子形态展开。v5 需要展示 shared memory 分块、FP32 fragment、流水归约与不规则输入 gather。TileLang 可以将这几项放在同一个很短的函数中，学生能够从矩阵公式一路读到数据在 GPU 上的去向。

现有实现也有维护上的好处：两次专家矩阵乘共享一份生成函数，差别由形状和 `gather` 参数表达。固定分块减少了阅读时需要追踪的策略数量。

这个选择表达的是当前项目的取舍。判断某种实现的性能，需要在同一硬件、形状、精度和预热条件下测量；源码长度只反映阅读和维护成本。

### 9.1. 与 PyTorch、Triton、CuTe DSL 怎么比较

| 工具 | 编程时主要表达什么 | 放到本项目中的位置 |
| --- | --- | --- |
| PyTorch | 张量运算和算子组合 | 路由、前缀和、参考实现 |
| Triton `tl` | 程序实例上的张量块、指针和 `dot` | 可以实现 grouped GEMM，也适合融合逐元素操作 |
| Triton Gluon | 显式布局、shared memory 与较低层硬件控制 | 适合继续研究线程布局和架构专用调度 |
| TileLang | 显式存储层级中的 tile 操作与流水 | 本版的 gather + 两次 grouped GEMM |
| CuTe DSL | layout、tensor、copy、MMA 等组合 | 深入 NVIDIA 布局与指令级优化时使用 |
| CUDA C++ | 线程、内存、同步与设备指令 | 从底层控制完整内核执行 |

Triton 的 [矩阵乘教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) 可以与本文按相同维度对照阅读。它也能表达输入寻址与矩阵运算，比较时可以观察两种写法如何组织加载、累加和输出。

[Gluon 官方说明](https://triton-lang.org/main/gluon/index.html) 还提供 shared memory、布局和 warp specialization 等控制。介绍 DSL 时应区分常用的 `triton.language` 写法与 Gluon 这一层接口。

[CuTe DSL 文档](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/overview.html) 则适合进一步学习布局代数、copy 与 MMA 的组合。若课程转向具体架构的 Tensor Core 指令和布局设计，可以沿这个方向展开。

### 9.2. 什么样的任务适合 TileLang

当一个算子能够自然描述成“加载 tile、片上变换、矩阵乘或归约、写回结果”，TileLang 就有比较直接的表达空间。GEMM、Attention、带解量化的矩阵乘，以及本版按专家分组的矩阵乘都属于这一类。

遇到较简单的张量处理时，PyTorch 组合运算更容易直接观察语义。遇到已有成熟库覆盖的标准计算时，可以调用现成算子，把课程重点放在模型和系统。v5 的 Attention 与 SwiGLU 就复用了相应算子，专家矩阵乘保留为可阅读的教学内核。

目标硬件也需要一起考虑。TileLang 的目标覆盖见官方 [Targets 文档](https://tilelang.com/get_started/targets.html)。本版使用同一份 CUDA GEMM 与归并源码，bench/compile_targets.py 可以指定 SM80、SM86、SM90、SM120 等目标做离线设备编译。编译检查、数值对照和性能测量分别回答不同的问题。

## 10. 第一次实验看什么

先运行示例，确认矩阵形状与数值对照。然后可以依次做三个小实验：

1. 将 `num_stages` 从 2 改为 1，观察生成代码和预热后的延迟。
2. 在合法分块与资源范围内改变 `bm`，观察小 M 与大 M 的差别。
3. 改变 M、N、K，让边界 tile 出现，跟踪哪些数据需要补零。

每次只改变一个因素，就容易将现象与代码对应起来。测延迟时先完成 JIT 和预热，再用 CUDA event 或 profiler 记录 GPU 执行时间。整个 Python 进程的首次耗时还包含导入、初始化和编译。

接下来进入 [05-GroupedGEMM源码详解](05-GroupedGEMM源码详解.md)，把这里的普通矩阵乘变成专家区间上的矩阵乘。
