import tilelang
import tilelang.language as T

BLOCK_M = 16


@tilelang.jit(out_idx=[5])
def grouped_gemm(rows, inputs, width, outputs, experts, top_k, gather, dtype):
    bm, bn, bk = BLOCK_M, 64, 64
    num_tiles = min(rows, tilelang.cdiv(rows, bm) + experts - 1)

    @T.prim_func
    def kernel(
        X: T.Tensor((inputs, width), dtype),
        W: T.Tensor((experts, outputs, width), dtype),
        Order: T.Tensor((rows,), "int64"),
        Offsets: T.Tensor((experts + 1,), "int32"),
        Tiles: T.Tensor((experts + 1,), "int32"),
        Y: T.Tensor((rows, outputs), dtype),
    ):
        with T.Kernel(num_tiles, T.ceildiv(outputs, bn), threads=128) as (tile, col):
            A = T.alloc_shared((bm, bk), dtype)
            B = T.alloc_shared((bn, bk), dtype)
            C = T.alloc_fragment((bm, bn), "float32")
            expert = T.alloc_var("int32")
            expert = 0
            if tile < Tiles[experts]:
                for e in T.serial(experts):
                    if tile >= Tiles[e]:
                        expert = e
                start = Offsets[expert] + (tile - Tiles[expert]) * bm
                end = Offsets[expert + 1]
                T.clear(C)
                for k in T.Pipelined(T.ceildiv(width, bk), num_stages=2):
                    for m, d in T.Parallel(bm, bk):
                        if start + m < end and k * bk + d < width:
                            source = Order[start + m] // top_k if gather else start + m
                            A[m, d] = X[source, k * bk + d]
                        else:
                            A[m, d] = 0
                    T.copy(W[expert, col * bn : (col + 1) * bn, k * bk : (k + 1) * bk], B)
                    T.gemm(A, B, C, transpose_B=True)
                for m, n in T.Parallel(bm, bn):
                    if start + m < end and col * bn + n < outputs:
                        # Order is a permutation, so each original route has one writer.
                        target = start + m if gather else Order[start + m]
                        Y[target, col * bn + n] = C[m, n]

    return kernel
