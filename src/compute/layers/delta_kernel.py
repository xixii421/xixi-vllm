import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[8])
def delta_scan(tokens, batches, slots, key_heads, value_heads, key_dim, value_dim, dtype):
    block_v = 32

    @T.prim_func
    def kernel(
        Query: T.Tensor((tokens, key_heads, key_dim), dtype),
        Key: T.Tensor((tokens, key_heads, key_dim), dtype),
        Value: T.Tensor((tokens, value_heads, value_dim), dtype),
        Decay: T.Tensor((tokens, value_heads), "float32"),
        Beta: T.Tensor((tokens, value_heads), "float32"),
        State: T.Tensor((slots, value_heads, key_dim, value_dim), "float32"),
        Offsets: T.Tensor((batches + 1,), "int32"),
        Slots: T.Tensor((batches,), "int32"),
        Output: T.Tensor((tokens, value_heads, value_dim), dtype),
    ):
        with T.Kernel(batches, value_heads, T.ceildiv(value_dim, block_v), threads=128) as (
            batch,
            head,
            column,
        ):
            state = T.alloc_fragment((key_dim, block_v), "float32")
            product = T.alloc_fragment((key_dim, block_v), "float32")
            query = T.alloc_fragment((1, key_dim), "float32")
            key = T.alloc_fragment((1, key_dim), "float32")
            square_q = T.alloc_fragment((1, key_dim), "float32")
            square_k = T.alloc_fragment((1, key_dim), "float32")
            norm_q = T.alloc_fragment((1,), "float32")
            norm_k = T.alloc_fragment((1,), "float32")
            prediction = T.alloc_fragment((block_v,), "float32")
            update = T.alloc_fragment((block_v,), "float32")
            slot = Slots[batch]
            source_head = head // (value_heads // key_heads)
            T.clear(state)
            if slot >= 0:
                for k, v in T.Parallel(key_dim, block_v):
                    if column * block_v + v < value_dim:
                        state[k, v] = State[slot, head, k, column * block_v + v]
            for token in T.serial(Offsets[batch], Offsets[batch + 1]):
                for k in T.Parallel(key_dim):
                    query[0, k] = T.cast(Query[token, source_head, k], "float32")
                    key[0, k] = T.cast(Key[token, source_head, k], "float32")
                    square_q[0, k] = query[0, k] * query[0, k]
                    square_k[0, k] = key[0, k] * key[0, k]
                T.reduce_sum(square_q, norm_q, dim=1)
                T.reduce_sum(square_k, norm_k, dim=1)
                for k in T.Parallel(key_dim):
                    query[0, k] *= T.rsqrt(norm_q[0] + 1e-6) * (key_dim**-0.5)
                    key[0, k] *= T.rsqrt(norm_k[0] + 1e-6)
                for k, v in T.Parallel(key_dim, block_v):
                    state[k, v] *= T.exp(Decay[token, head])
                    product[k, v] = state[k, v] * key[0, k]
                T.reduce_sum(product, prediction, dim=0)
                for v in T.Parallel(block_v):
                    if column * block_v + v < value_dim:
                        update[v] = (
                            T.cast(Value[token, head, column * block_v + v], "float32")
                            - prediction[v]
                        ) * Beta[token, head]
                    else:
                        update[v] = 0
                for k, v in T.Parallel(key_dim, block_v):
                    state[k, v] += key[0, k] * update[v]
                    product[k, v] = state[k, v] * query[0, k]
                T.reduce_sum(product, prediction, dim=0)
                for v in T.Parallel(block_v):
                    if column * block_v + v < value_dim:
                        Output[token, head, column * block_v + v] = prediction[v]
            if slot >= 0:
                for k, v in T.Parallel(key_dim, block_v):
                    if column * block_v + v < value_dim:
                        State[slot, head, k, column * block_v + v] = state[k, v]

    return kernel
