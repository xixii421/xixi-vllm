# Grouped GEMM：沿着一个线程块读完 v5 内核

普通 GEMM 的每个线程块都有规则的输出位置。MoE 多了一个问题：每个专家收到的 token 数不同，我们需要先确定当前线程块属于哪个专家，再找到输入行。

这一节沿着 [grouped_gemm.py](../src/moe/kernels/grouped_gemm.py) 的执行顺序读代码。配合 [ops.py](../src/moe/ops.py)，整个专家计算只需要追踪三份元数据、两次矩阵乘与一次归并。

## 1. 从一组不均匀的专家输入开始

设 $T=4,K=2,E=4$，展平后的路由一共有 $R=TK=8$ 条：

```text
原 token      0     1     2     3
专家编号    [2,0] [1,2] [0,1] [0,2]
原路由编号  [0,1] [2,3] [4,5] [6,7]
```

按专家分组以后：

| 排序后行 r | 原路由编号 | 原 token | 专家 |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 0 | 0 |
| 1 | 4 | 2 | 0 |
| 2 | 6 | 3 | 0 |
| 3 | 2 | 1 | 1 |
| 4 | 5 | 2 | 1 |
| 5 | 0 | 0 | 2 |
| 6 | 3 | 1 | 2 |
| 7 | 7 | 3 | 2 |

专家 0、1、2 分别计算 3、2、3 行，专家 3 计算 0 行。我们可以把它理解成几次具有相同输入宽度和输出宽度、行数不同的矩阵乘。

![MegaBlocks 论文 Figure 3：将路由后的专家计算组织为块稀疏计算](posts/papers/megablocks.svg)

图源：[MegaBlocks，Figure 3](https://arxiv.org/html/2211.15841v1#S2.F3)。这张原图展示了按专家组织 token 与矩阵计算的关系。v5 使用连续专家区间和 grouped GEMM 来表达这类不均匀工作负载，下面对照的是本仓库自己的数据结构。

## 2. 三份元数据分别描述什么

内核参数里有三个整数数组：

```python
Order: T.Tensor((rows,), "int64")
Offsets: T.Tensor((experts + 1,), "int32")
Tiles: T.Tensor((experts + 1,), "int32")
```

它们由 `group_routes()` 在 GPU 上生成：

```python
flat_ids = expert_ids.reshape(-1)
route_order = torch.argsort(flat_ids, stable=True)
counts = torch.zeros(num_experts, dtype=torch.int32, device=expert_ids.device)
counts.scatter_add_(0, flat_ids, torch.ones_like(flat_ids, dtype=torch.int32))
expert_offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
tile_counts = (counts + BLOCK_M - 1) // BLOCK_M
tile_offsets = F.pad(tile_counts.cumsum(0, dtype=torch.int32), (1, 0))
```

`Order` 从排序后的行映射回原路由编号。`Offsets[e:e+2]` 给出专家 e 的有效数据行区间。`Tiles[e:e+2]` 给出专家 e 对应的线程块行区间。

对上述例子，$B_M=16$ 时：

```text
Order   = [1,4,6,2,5,0,3,7]
Offsets = [0,3,5,8,8]
Tiles   = [0,1,2,3,3]
```

这里没有存储专家编号数组。一个 tile 属于哪个专家，后续通过 `Tiles` 的区间查找得到。

## 3. 内核参数中的形状怎样变化

生成函数为：

```python
def grouped_gemm(rows, inputs, width, outputs, experts, top_k, gather, dtype):
```

这些参数都是本次生成内核时确定的形状或选项。内层张量的对应关系如下：

| 参数 | GEMM1 | GEMM2 |
| --- | --- | --- |
| `rows` | $TK$ | $TK$ |
| `inputs` | $T$ | $TK$ |
| `width` | $H$ | $I$ |
| `outputs` | $2I$ | $H$ |
| `experts` | 本地专家数 | 本地专家数 |
| `gather` | `True` | `False` |
| `X` | `[T,H]` | `[TK,I]` |
| `W` | `[E,2I,H]` | `[E,H,I]` |
| `Y` | `[TK,2I]` | `[TK,H]` |

每个专家的权重都是 `[outputs,width]`，所以两次乘法都使用 `transpose_B=True`。第一次读取原始 token、保存专家顺序；第二次读取专家顺序、恢复原始路由顺序。

## 4. 动态路由怎样配上固定的 grid

实际需要的行 tile 数为：

$$
Q=\sum_{e=0}^{E-1}\left\lceil\frac{n_e}{B_M}\right\rceil,
\qquad \sum_e n_e=R.
$$

$n_e$ 由本轮路由决定，保存在 GPU 上。如果先把 $Q$ 回读 CPU，再决定 launch grid，就会引入一次主机等待。

v5 使用由静态形状确定的上界：

$$
Q_{max}=\min\left(R,\left\lceil\frac{R}{B_M}\right\rceil+E-1\right).
$$

为什么这个上界成立呢？每个非空专家至少有一行，且一个 tile 至少承载一行，因此 $Q\le R$。另一方面，将 R 行拆成至多 E 段，每增加一个分段，向上取整至多多出一个 tile，所以：

$$
\sum_e\left\lceil\frac{n_e}{B_M}\right\rceil
\le \left\lceil\frac{R}{B_M}\right\rceil+E-1.
$$

取两者较小值就得到代码里的 `num_tiles`：

```python
num_tiles = min(rows, tilelang.cdiv(rows, bm) + experts - 1)
```

空输入在外层提前返回。正常执行时，内核先检查：

```python
if tile < Tiles[experts]:
```

`Tiles[E]` 是本轮实际需要的 Q，超过它的线程块直接结束。因此 grid 取决于形状，本轮负载取决于 GPU 元数据。

单 token、Top-8、128 专家时，$R=8$，上界就是 8。专家数量很多，也只会启动最多 8 个行 tile。列方向还会根据输出维度继续分块。

## 5. 一个线程块处理哪个专家

grid 为：

```python
with T.Kernel(num_tiles, T.ceildiv(outputs, bn), threads=128) as (tile, col):
```

`tile` 选择行任务，`col` 选择输出列块。找到专家的逻辑是：

```python
expert = 0
for e in T.serial(experts):
    if tile >= Tiles[e]:
        expert = e
```

循环结束后，`expert` 是前缀起点不超过当前 tile 的最后一个专家。入口的 `tile < Tiles[E]` 保证当前 tile 落在有效任务范围中。

以 `Tiles=[0,1,2,3,3]` 为例，tile 0、1、2 分别落到专家 0、1、2。专家 3 的区间长度为 0，最后一个有效 tile 达不到它的起点。

如果中间出现空专家，若干前缀值会相同。后续非空专家会在同一起点接过该区间，循环保留最后一个符合条件的编号，仍能定位到承担当前 tile 的专家。

线性扫描让寻址逻辑比较容易读，代价是每个有效线程块都有一次与 E 成正比的查找。以后研究调度优化，可以比较直接 tile→expert 映射、二分查找或持久化任务队列。

## 6. 计算这个专家的起止行

```python
start = Offsets[expert] + (tile - Tiles[expert]) * bm
end = Offsets[expert + 1]
```

`tile - Tiles[expert]` 是该专家内部的 tile 编号。乘以 16 后，加上有效数据区间的起点，就得到本线程块的首行。

为了看清多个 tile 的情况，我们暂时用概念上的 $B_M=2$。前例会变为：

```text
Offsets = [0,3,5,8,8]
Tiles   = [0,2,3,5,5]
```

专家 0 占 tile 0 和 1。tile 1 的 `start=0+(1-0)*2=2`，`end=3`，只有第一行有效；第二行在加载时补零。专家 1 从有效行 3 开始，仍然紧挨着前一个专家的数据。

实际内核固定 $B_M=16$，这里改变分块大小只是为了把区间关系画清楚。

## 7. 两块 shared memory 与一个累加器

```python
A = T.alloc_shared((bm, bk), dtype)
B = T.alloc_shared((bn, bk), dtype)
C = T.alloc_fragment((bm, bn), "float32")
T.clear(C)
```

v5 固定 `bm=16,bn=64,bk=64`。`A` 保存本专家的一块输入，`B` 保存本专家的一块投影权重，`C` 累加 16×64 的输出。

同一个线程块中的输入 tile 会参与多个输出列的乘加，权重 tile 也会服务于多行输入。这种复用发生在线程块内部。不同线程块之间的重复读取与缓存命中，要结合实际 grid 和 GPU 缓存行为分析。

## 8. GEMM1 的 gather 在哪里发生

输入加载写为：

```python
for m, d in T.Parallel(bm, bk):
    if start + m < end and k * bk + d < width:
        source = Order[start + m] // top_k if gather else start + m
        A[m, d] = X[source, k * bk + d]
    else:
        A[m, d] = 0
```

第一个条件检查行是否属于当前专家，第二个条件检查归约维度。条件之外写入 0，让边界 tile 可以继续使用完整矩阵运算。

`gather=True` 时，`Order[start+m]` 找到原路由编号，除以 Top-k 得到原 token 行。这样 GEMM1 从 `[T,H]` 直接加载对应数据，避免单独物化复制后的 `[TK,H]`。

`gather=False` 时，`source=start+m`。这是 GEMM2 使用的路径，因为上一阶段输出和激活已经按专家顺序保存。

`gather` 在外层生成内核时确定，分别生成两种寻址形式。实际运行的 GPU kernel 使用对应的一种形式。

## 9. 权重加载与 Tensor Core 计算

```python
T.copy(W[expert, col * bn : (col + 1) * bn, k * bk : (k + 1) * bk], B)
T.gemm(A, B, C, transpose_B=True)
```

第一维 `expert` 选取本地专家，第二维选择输出列块，第三维选择当前归约分段。输入和权重具有同一个归约宽度，所以 $A B^\top$ 得到 16×64 的输出。

这些操作位于 `T.Pipelined(..., num_stages=2)` 循环中，沿输入宽度累加。编译器负责将 tile 操作映射到目标指令、线程布局和同步。

权重的前置布局是 `[gate | up]`。GEMM1 输出的前 I 列用于 gate，后 I 列用于 up；随后的 `silu_and_mul` 执行 `SiLU(gate) * up`。GEMM2 再用 down 权重投影回 H。

## 10. 只写有效行，保持紧凑输出

```python
for m, n in T.Parallel(bm, bn):
    if start + m < end and col * bn + n < outputs:
        target = start + m if gather else Order[start + m]
        Y[target, col * bn + n] = C[m, n]
```

行条件防止一个专家的尾 tile 写入下一个专家的区域，列条件处理输出维度的末尾。输入加载时补零的虚拟行会参与 tile 运算，写回时只保留有效行。

因此输出始终是 `[R,outputs]`。`Offsets` 也始终统计真实路由行数，内存中无需为每个专家补齐到 16 行。GEMM1 保留专家顺序，GEMM2 按 Order 写回原始路由顺序；Order 是置换，每个原始路由只有一个写入者。

## 11. 中间张量占多少显存

主要中间结果为：

| 张量 | 形状 | BF16/FP32 |
| --- | --- | --- |
| `gate_up` | `[R,2I]` | 输入类型 |
| `intermediate` | `[R,I]` | 输入类型 |
| `down` | `[R,H]` | 输入类型 |
| `output` | `[T,H]` | 输入类型 |

例如 $T=128,K=8,H=2048,I=768$，$R=1024$。`gate_up` 约 3 MiB，`intermediate` 约 1.5 MiB，`down` 约 4 MiB，BF16 输出约 0.5 MiB。

这些尺寸相加为 9 MiB。加权与求和由 [combine.py](../src/moe/kernels/combine.py) 在 FP32 寄存器中完成，不再生成完整的 FP32 weighted 和输出归并张量。实际峰值还受排序临时空间、框架分配和其他层影响。完整模块的显存与计时对照见 [新模型与多卡 MoE](09-新模型与多卡MoE的选择.md)。

## 12. 小 batch 与大 batch 为什么表现不同

小 batch 中，每个专家可能只收到一行。$B_M=16$ 的 tile 会有较多填零行，计算效率和内核启动开销比较显眼。单 token decode 还可能被串行的路由、排序和归并启动拖长。

batch 增大以后，同一个专家收到更多行，权重在一个 tile 内的复用增加，矩阵乘更容易形成有效工作。与此同时，中间张量和重排流量也随 $TK$ 增长。

固定 tile 让源码的控制流保持简洁，也提供了明确的实验起点。继续优化时，可以按下面的顺序观察：先看两次 GEMM 各占多少时间，再看元数据与归并，最后判断是否需要改变小 batch 的 tile 或融合范围。

## 13. 怎么验证这一段代码

我们可以从矩阵、模块、通信与完整模型四个层面观察：

```bash
python docs/examples/gemm.py
.venv/bin/python -m unittest discover -s tests -p test_kernels.py -v
.venv/bin/python -m unittest discover -s tests -p test_moe.py -v
python smoke.py
```

第一个入口练习普通 tile 矩阵乘，随后分别检查专家组合与两进程通信，最后通过正式 Engine 对照完整模型。每一层都有对应的参考结果。

性能实验应在内核完成编译和预热之后进行。要观察完整 MoE 时间，计时区域应包含路由、分组、两次 GEMM、激活和归并；要单独研究 GEMM，就固定路由元数据并分别测量两次调用。
