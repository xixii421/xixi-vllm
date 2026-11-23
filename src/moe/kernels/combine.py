import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[2])
def combine_routes(tokens, width, top_k, dtype):
    block = 256

    @T.prim_func
    def kernel(
        X: T.Tensor((tokens, top_k, width), dtype),
        Weights: T.Tensor((tokens, top_k), "float32"),
        Y: T.Tensor((tokens, width), dtype),
    ):
        with T.Kernel(tokens, T.ceildiv(width, block), threads=128) as (token, column):
            total = T.alloc_fragment((block,), "float32")
            T.clear(total)
            for lane in T.serial(top_k):
                for offset in T.Parallel(block):
                    channel = column * block + offset
                    if channel < width:
                        total[offset] += (
                            T.cast(X[token, lane, channel], "float32") * Weights[token, lane]
                        )
            for offset in T.Parallel(block):
                channel = column * block + offset
                if channel < width:
                    Y[token, channel] = total[offset]

    return kernel
