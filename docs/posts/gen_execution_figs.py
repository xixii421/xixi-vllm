from gen_moe_figs import OUT, FancyBboxPatch, plt


def save(fig, name, output):
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_request_flow(output):
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set(xlim=(-0.12, 15), ylim=(0, 6))
    ax.axis("off")

    def row(y, texts, color):
        for index, text in enumerate(texts):
            x = index * 3 + 0.05
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    2.45,
                    1.15,
                    boxstyle="round,pad=.06",
                    facecolor=color,
                    edgecolor="#94A3B8",
                    linewidth=1,
                )
            )
            ax.text(
                x + 1.225, y + 0.575, text, ha="center", va="center", fontsize=11, linespacing=1.7
            )
            if index < 4:
                ax.annotate(
                    "",
                    xy=(x + 2.86, y + 0.575),
                    xytext=(x + 2.55, y + 0.575),
                    arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.5},
                )

    ax.text(0, 5.65, "请求的执行量与专家的任务量，分别由两层管理", fontsize=17)
    ax.text(0, 4.9, "V3 核心：每轮按请求推进 token", fontsize=12, color="#475569")
    row(
        3.4,
        (
            "Scheduler\n选择请求与执行量",
            "KVManager\n为结束位置预留页面",
            "Batch\n打包行与元数据",
            "ModelRunner\n一次模型前向",
            "postprocess\n按请求提交结果",
        ),
        "#EFF6FF",
    )
    ax.text(0, 2.65, "MoE 子层：把 T 个 token 展开成 T×K 条专家任务", fontsize=12, color="#475569")
    row(
        1.15,
        (
            "Hidden\n[T, H]",
            "Router\n编号与权重 [T, K]",
            "Group routes\n按专家形成行区间",
            "Grouped experts\n处理 T×K 条路由",
            "Combine\n回到 [T, H]",
        ),
        "#FFF7ED",
    )
    ax.text(
        0,
        0.3,
        "Attention 为每个 token 保存一份 K/V；选择 K 个专家不会产生 K 份 KV。",
        fontsize=11,
        color="#475569",
    )
    save(fig, "v3-core-moe", output)


def draw_next_model(output):
    fig, ax = plt.subplots(figsize=(11.5, 6.1), constrained_layout=True)
    ax.set(xlim=(0, 12), ylim=(0, 7))
    ax.axis("off")
    ax.text(0.1, 6.65, "Qwen3-Coder-Next：共享执行骨架，只增加模型计算与状态", fontsize=17)

    def box(x, y, width, height, label, added=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=.05",
            facecolor="#FFF7ED" if added else "#EFF6FF",
            edgecolor="#D97706" if added else "#93C5FD",
        ))
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=11)

    def arrow(start, end):
        ax.annotate("", xy=end, xytext=start,
                    arrowprops={"arrowstyle": "->", "color": "#64748B", "lw": 1.4})

    ax.text(1.7, 5.85, "V3 执行流程", ha="center", fontsize=13)
    for y, label in ((4.7, "Scheduler\n执行量与页面预留"),
                     (3.3, "Batch / ModelRunner\n混合前向、Graph、ZOS"),
                     (1.9, "统一模型循环\nEmbedding → Layers → Head")):
        box(0.2, y, 3, 1, label)
    arrow((1.7, 4.7), (1.7, 4.3))
    arrow((1.7, 3.3), (1.7, 2.9))

    ax.text(5.95, 5.85, "每层的模型计算", ha="center", fontsize=13)
    box(4.1, 4.65, 3.7, 1, "统一 Layer 接口\nNorm、Residual 与层循环")
    box(4.1, 2.95, 3.7, 1.1, "Mixer：36 层 Gated DeltaNet\n12 层门控全注意力", added=True)
    box(4.1, 1.3, 3.7, 1, "路由专家：512 选 10\n共享专家：始终执行", added=True)
    arrow((3.2, 2.4), (4.1, 5.15))
    arrow((5.95, 4.65), (5.95, 4.05))
    arrow((5.95, 2.95), (5.95, 2.3))

    ax.text(10.2, 5.85, "统一缓存生命周期", ha="center", fontsize=13)
    box(8.7, 4.65, 3, 1, "12 层 paged KV\n随上下文长度增长")
    box(8.7, 2.95, 3, 1.1, "36 层卷积历史 + S\n每请求固定大小", added=True)
    box(8.7, 1.3, 3, 1, "HybridKVManager\n分配、清零、释放状态槽", added=True)
    arrow((7.8, 3.9), (8.7, 5.15))
    arrow((8.7, 3.5), (7.8, 3.5))
    arrow((10.2, 2.3), (10.2, 2.95))
    ax.text(0.2, 0.4, "蓝色：复用的框架职责     橙色：Next 需要的计算或状态扩展", fontsize=11, color="#475569")
    save(fig, "qwen-next-architecture", output)


if __name__ == "__main__":
    draw_request_flow(OUT)
    draw_next_model(OUT)
