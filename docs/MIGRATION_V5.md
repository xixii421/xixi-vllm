# V4 → V5 本地迁移记录

迁移日期：2026-11-23。目标是建立可以测试和继续扩展的 V5 基线。

## 来源与范围

- 源目录：`/home/xixii/projects/dzyy-vllm/vllm-v5`。
- 上游仓库：[dzyy-team/dzyy-vllm](https://github.com/dzyy-team/dzyy-vllm)，提交 `4cda33a720bc77dcf350c3a90f574daf8b23002d`。
- 迁移前本项目 HEAD：`32f68a8f3a2a52cf4ab805749095ba8c7e0081eb`。
- `src/`、`tests/` 和推理入口直接来自 V5；核心代码及测试按文件摘要校验与源目录一致。
- 替换旧 `src/`、`bench/`、`test/`，迁入 V5 的 `tests/`、`docs/`、`smoke.py` 和四个 benchmark 脚本。
- 删除 V4 `config.yaml`；V5 通过命令行和 `EngineConfig` 配置。
- 保留当前 Git 历史、`assets/`、本地 `resume/` 和 `.python-version`。`resume/` 与迁移备份仅保存在本地，由 `.gitignore` 排除；迁移提交见 Git 历史。
- 更新 `pyproject.toml`、`requirements.txt`、`uv.lock` 和忽略规则，补充上游完整 [LICENSE](../LICENSE)。
- README 与教程命令改为本项目根目录路径；跨版本引用指向固定上游提交。
- `bench/code_size.py` 默认统计本项目；通过 `--base` 显式比较外部源码，避免依赖不存在的相邻版本目录。

## V4 备份与恢复

完整备份保存在本地忽略目录：

```text
.migration-backups/v4-before-v5-20261123-170052/
├── working-tree.tar.gz    # 迁移前文件，包含未提交和未跟踪的工作
├── sha256.json            # 文件摘要；归档后已逐一读回校验
├── uncommitted.patch     # 相对 HEAD 的已跟踪改动
├── git-status.txt         # 原工作区状态
├── v4-head.txt            # 原 HEAD
└── environment.txt        # 原 Python 环境的已安装版本
```

归档包括原离线评测脚本、`test_rotary_precision.py`、`test_bench_offline.py`、RoPE/worker 的未提交修复、文档及个人简历资料，共 126 个文件。不复制 `.git`、虚拟环境和缓存；Git 历史仍在当前仓库，环境版本单独记录。

需要找回旧文件时，先解压到独立目录检查：

```bash
mkdir -p /tmp/xixi-vllm-v4-restore
tar -xzf .migration-backups/v4-before-v5-20261123-170052/working-tree.tar.gz \
  -C /tmp/xixi-vllm-v4-restore
```

不要直接把归档解压覆盖到 V5；归档不负责删除 V5 新增文件。恢复完整 V4 时，应在独立目录使用该归档，或先备份当前 V5 再替换工作目录中的项目文件。单独使用 `git restore` 无法恢复迁移前未提交的工作。

## 运行与能力边界

```bash
uv sync --locked
source .venv/bin/activate
python smoke.py --family qwen3_moe
python smoke.py                  # Qwen3-Next 混合注意力
python smoke.py --cg --zos
python -m unittest discover -s tests -v
```

V5 支持 Qwen3-MoE 与 Qwen3-Next 的单卡执行和 EP 专家并行，不保留 V4 的稠密 Qwen3、TP/PP/DP 入口。原有稠密模型 checkpoint 不能直接用作 V5 的 MoE 模型。EP 当前为同步 eager，不能组合 Graph/ZOS；Next 尚不支持前缀递归状态快照，因此前缀复用应设为 `none`。

无需下载模型权重的 `smoke.py` 会创建临时随机小模型，检查与 Hugging Face 的 logits / greedy token 一致性。GPU 内核与完整引擎需要可访问的 NVIDIA GPU；调度与布局测试可单独在 CPU 上运行：

```bash
python -m unittest discover -s tests -p test_scheduler.py -v
python -m unittest discover -s tests -p test_placement.py -v
```

## 扩展与项目记录

先用 [模型与专家基准](../bench/README.md) 建立正确性和性能基线，再一次修改一个模块。记录 GPU、软件版本、模型、输入输出长度、并发、执行模式、预热与重复次数；区分完整请求吞吐与专家内核计时。

简历可以说明“基于 dzyy-vllm V5 学习与扩展 MoE 推理引擎”，再列出自己实际完成的功能、修复和可复现实测结果。迁入的上游功能属于项目基线；个人贡献应有后续代码提交、测试或测量结果支撑。

## 本次验证

- CPU：调度器 7 项、专家布局 4 项通过。
- 静态检查：Ruff、Python 语法、依赖清单一致性、迁移文件摘要通过。
- 代码统计：当前有效代码 3254 行；与源仓库 V3 比较新增 961 行，删除 343 行，净增 618 行。
- 依赖：`uv lock --check --offline` 通过，项目虚拟环境已同步；PyTorch 2.13.0+cu130、Transformers 5.24.0、TileLang 0.1.13、FlashInfer 0.7.2.post1、FlashAttention 2.8.3。
- GPU：RTX 4060 Laptop 8GB 上执行 `python -m unittest discover -s tests -v`，37 项全部通过，首次编译运行耗时约 198 秒。包括普通 MoE / Next 引擎、Graph、ZOS、抢占、前缀复用、递归状态、Grouped GEMM、归并、卷积与 DeltaNet，以及 CPU/Gloo 的两进程 EP 通信测试。
- 最终环境：`uv sync --locked` 清理 V4 遗留的旧 cubin 与 nvdisasm 包后，`python smoke.py` 通过；两层随机 Next 模型的 prefill logits 和 8 个 greedy token 与 Hugging Face 对照通过，输出为 `[0, 16, 75, 78, 89, 88, 2, 81]`。这是正确性检查，不是预训练模型的语言能力或性能结果。
- 编译期间 TileLang 对 `grouped_gemm.py` 的散射写入发出潜在 data race 警告。源码通过 `Order` 为排列来保证每条 route 只有一个写入者；本次没有修改或关闭检查，相关数值测试通过。测试结果不能代替额外的并发分析。
- Hugging Face 的 Next 参考模型使用 PyTorch 回退实现进行数值对照；本次没有测完整预训练 checkpoint 的性能，也未验证多 GPU NCCL 推理或 `--compile` 模式。
