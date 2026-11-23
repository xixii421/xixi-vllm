import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[5])
def causal_conv(tokens, batches, slots, channels, kernel_size, dtype):
    block = 128

    @T.prim_func
    def kernel(
        X: T.Tensor((tokens, channels), dtype),
        Weight: T.Tensor((channels, kernel_size), dtype),
        State: T.Tensor((slots, channels, kernel_size), dtype),
        Offsets: T.Tensor((batches + 1,), "int32"),
        Slots: T.Tensor((batches,), "int32"),
        Y: T.Tensor((tokens, channels), dtype),
    ):
        with T.Kernel(batches, T.ceildiv(channels, block), threads=128) as (batch, column):
            channel = column * block + T.get_thread_binding()
            history = T.alloc_local((kernel_size,), dtype)
            weight = T.alloc_local((kernel_size,), "float32")
            total = T.alloc_var("float32")
            slot = Slots[batch]
            for tap in T.serial(kernel_size):
                history[tap] = 0
                weight[tap] = 0
                if channel < channels:
                    weight[tap] = T.cast(Weight[channel, tap], "float32")
                    if slot >= 0:
                        history[tap] = State[slot, channel, tap]
            for token in T.serial(Offsets[batch], Offsets[batch + 1]):
                for tap in T.serial(kernel_size - 1):
                    history[tap] = history[tap + 1]
                if channel < channels:
                    history[kernel_size - 1] = X[token, channel]
                total = 0
                for tap in T.serial(kernel_size):
                    total += T.cast(history[tap], "float32") * weight[tap]
                if channel < channels:
                    value = T.cast(T.cast(total, dtype), "float32")
                    Y[token, channel] = value / (1 + T.exp(-value))
            if slot >= 0 and channel < channels:
                for tap in T.serial(kernel_size):
                    State[slot, channel, tap] = history[tap]

    return kernel
