import torch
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


def main():
    torch.manual_seed(42)
    for m, n, k in [(64, 128, 128), (73, 130, 96)]:
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        output = matmul(m, n, k)(x, w)
        expected = (x.float() @ w.float().T).to(x.dtype)
        torch.testing.assert_close(output, expected, rtol=0.02, atol=0.125)
        print(f"PASS: [{m}, {k}] @ [{n}, {k}].T -> {tuple(output.shape)}")


if __name__ == "__main__":
    main()
