<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img alt="SimpleLoop" src="docs/assets/logo-light.svg" width="440">
  </picture>
</h1>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

**SimpleLoop** 是面向 **loop 大模型**（looped / recurrent-depth 模型）的训推一体框架，架构参照 SGLang。框架把深度当成自己的概念，而不是把循环展开成更深的层栈：
- 每个请求自己选深度；
- KV cache 显式记录每次 (layer, loop) 访问对应的位置；
- 每个结果都记录生成它的深度。

**[文档](docs/index.md)** · [快速上手](docs/getting_started/quickstart.md) · [支持的模型](docs/user_guide/supported_models.md) · [性能数据](docs/performance/benchmarks.md) · [架构](docs/design/architecture.md)

https://github.com/user-attachments/assets/d5b360fd-fac9-4639-9600-5099c57b6f39

<p align="center"><sub>79 秒了解 SimpleLoop（1080p，无声）· <a href="https://github.com/user-attachments/assets/1016a830-96d7-440d-862c-a6feed287001">English</a></sub></p>

（文档为英文。）

## 特性

- **按请求设定深度。** 每个请求在 checkpoint 训练过的深度范围内选深度；不同深度的请求可以拼在同一个 batch 里，不需要 gather / scatter。
- **KV 策略是数据。** 支持每个 loop 一个 slot、所有 loop 共用一个 slot，以及第一个 loop 全局、之后的 loop 用局部窗口。短卷积的历史存在逐 token 的状态 slot 里，和 KV 放在一起。
- **窗口化的 KV 池。** 滑动窗口 KV 和短卷积状态各自有独立的池，只保留之后的 query 还会读到的位置；前缀缓存按池分别记录。
- **SGLang 的服务核心。**
    - continuous batching 和 overlap scheduling；
    - chunked prefill 和分页 KV；
    - 按深度分命名空间的 radix 前缀缓存：prompt 在 prefill 后即可共享，同一批里的相同前缀只算一次，支持每个 prompt 采样 `n` 次；
    - 准入时为后续 token 预留 KV，显存不足时撤回请求；
    - 在线调度：下一个 decode step 等在跑的那一步快结束时才发射，这期间到达的 prompt 紧跟在它后面；没有 side stream 接手时（默认：H200 上所有模型，B200 上的 Inkling 2 Mini），新 prompt 也可以直接搭进下一个 decode step（prefill + decode 混合 CUDA graph）；
    - 投机解码：n-gram 草稿，以及 Ouro-2.6B 的 LFlash（学出来的块级草稿模型加分层验证），在每轮循环各存一份 KV（`per_loop`）时两者都无损（`last_loop` 下的 n-gram 不是，见[投机解码](docs/user_guide/speculative_decoding.md)）。
- **H200 和 B200 上的快速路径。**
    - FlashInfer 和 trtllm-gen 注意力；
    - 用 programmatic dependent launch 串起来的融合 kernel；
    - decode（包括请求深度各不相同的 batch，以及超过 131,072 token 的上下文）、prefill、prefill + decode 混合以及（Ouro 的）投机验证的 CUDA graph。
- **硬件 profiling 与自动设置。** `python -m simpleloop.profile` 测量本机硬件（显存带宽、GEMM 吞吐、kernel 启动开销、多卡互联），每张卡约 5 秒；`python -m simpleloop.profile MODEL --goal throughput|latency|balanced` 通过真实引擎在几分钟内搜索和机器相关的设置，只保存确认有收益的改动，之后的引擎和 HTTP 服务自动使用；显式传入的参数始终优先（[Profiling 与自动设置](docs/user_guide/profiling.md)）。
- **兼容 OpenAI 的 HTTP 服务。** 支持 chat 和 completions 接口（含流式输出），以及 SGLang 的 `/generate`。引擎跑在单独的进程里，吞吐和进程内调用相差约 2% 以内（[HTTP 服务](docs/user_guide/http_server.md)）。
- **图像输入**（Inkling 2 Mini）：视觉塔原生实现（编码器使用 CUDA graph；图像行叠加进 prefill 和混合 graph），支持 `Engine.generate(image_data=...)` 和 HTTP 服务中 OpenAI 格式的 `image_url`（[多模态输入](docs/user_guide/multimodal.md)）。
- **单机多卡。** 层切分（`device_map`）让一个模型用上多张卡的 KV 显存，计算与单卡相同（bf16 的对数概率末位可能有差别）；张量并行（`tp_size`）在一个进程里把每层的 head 分到各卡，all-reduce 放在 CUDA graph 里（[多 GPU](docs/user_guide/multi_gpu.md)）。
- **按 checkpoint 声明的精度运行。** Inkling 2 Mini 的 NVFP4 / MXFP8 专家连同激活量化一起运行：B200 上用块缩放张量核；H200 上算成精确的 fp16 乘积，NVFP4 直接读 checkpoint 的 4 bit 编码，MXFP8 用无损的单字节编码。默认开了一处近似，和 vLLM 的 kernel 一样：SwiGLU 里的 tanh、指数和倒数用 GPU 的近似指令（[SwiGLU math](docs/user_guide/expert_precision.md#swiglu-math)；`swiglu_math="exact"` 可关闭）。
- **训练和推理共用一份模型定义。** 训练器直接用引擎自己的模型文件开梯度训练：Ouro、Dory、Nanbeige 和 IQuest 架构的继续训练，FSDP2（循环层每步只 gather 和 reduce 一次），弹性深度采样，以及把稠密的 Qwen3、Qwen3-MoE、Qwen2 / Qwen2.5、Llama 或 Mistral checkpoint 改造成循环模型的 retrofit：改造后与原模型逐位一致，并可选近期循环模型的机制（逐 token 门、后续轮次共享或滑窗 KV、Inkling 式带门控消息的重启轮次）。训好的 checkpoint 仍是它自己的 Hugging Face 格式，引擎直接加载（[训练](docs/user_guide/training.md)）。

## 支持的模型

| 模型 | 厂家 | Checkpoint |
|---|---|---|
| Ouro | ByteDance Seed | `ByteDance/Ouro-1.4B`、`ByteDance/Ouro-2.6B`（每个请求可选深度 1–4；可选 `last_loop` KV；2.6B 支持 LFlash 投机解码） |
| Dory | NVIDIA | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`（`per_loop` / `last_loop` KV，深度 1–4） |
| Inkling 2 Mini | Thinking Machines Lab | `thinkingmachines/Inkling-2-Mini`、`thinkingmachines/Inkling-2-Mini-Base`（文本和图像；权重中没有视频部分） |
| TML-d24-varloop-research | Thinking Machines Lab | `thinkingmachines/TML-d24-varloop-research`（与 Inkling 2 Mini 同架构，每个请求可选深度 1–5；深度 4–5 需设 `max_loops=5`） |
| IQuest-Coder-Loop | IQuestLab | `IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct`、`IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking`（Thinking：第二轮 loop 用 8192 token 的局部窗口） |
| Nanbeige | Nanbeige | `Nanbeige/Nanbeige4.2-3B`、`Nanbeige/Nanbeige4.3-3B`（4.3：设 `max_context_len=524288` 时上下文最长 524,288 token，默认 131,072） |
| SenseNova-Loop | SenseTime | `sensenova/SenseNova-Loop-9B`（文本；已在 B200 上验证；图像和 MTP 层尚未支持） |

所有模型都已用真实权重验证：Ouro、Dory、Inkling 2 Mini、IQuest-Coder-V1-40B-Loop-Instruct 和 Nanbeige4.2-3B 在单张 H200 和单张 B200 上；Inkling 2 Mini Base、TML-d24-varloop-research、IQuest-Coder-V1-40B-Loop-Thinking、Nanbeige4.3-3B 和 SenseNova-Loop-9B 在单张 B200 上。目前只支持大厂发布的 loop 模型，学术微调和改造的模型暂不考虑。

## 性能

在同一节点上与 vLLM / SGLang 先后对比（bf16，除特别说明外为单卡），2026-12-03 测量（长上下文和混合深度：2026-12-09 和 2026-12-10）：

- **高并发**（每个引擎最多 256 个并发请求）。离线输出 tok/s 相对基线的倍数，依次为固定长度 / 变长 / 真实文本（遇 EOS 结束）：

    | | H200 | B200 |
    |---|---|---|
    | Dory-4B（vLLM） | **1.13× / 1.12× / 1.14×** | **1.06× / 1.09× / 1.26×** |
    | Nanbeige4.2-3B（SGLang） | **1.07× / 1.11× / 1.04×** | **1.07× / 1.15× / 1.10×** |
    | IQuest-40B（vLLM；SGLang），固定长度 | **1.06×**；**1.71×** | **1.10×**；**1.57×** |
    | Inkling 2 Mini（vLLM nightly） | **1.11× / 1.20× / 1.18×** | **1.33× / 1.31× / 1.37×** |
    | 共享 prompt，每组 8 个：Dory / Nanbeige / Inkling | **1.39× / 2.14× / 1.19×** | **1.08× / 1.93× / 1.44×** |

    在线（泊松到达）：两种 GPU 上三个模型、三种负载的每一项（TTFT p50 / p99、ITL p50 / p99、端到端）都领先或持平；最接近的是 Nanbeige 对 SGLang 的 TTFT p99（B200：固定长度 38.4 对 38.5 ms，变长 27.1–27.5 对 26.7–31.5；H200 变长，第 18 轮四次：64.9–67.3 对 67.6–70.1）。
- **固定批量。** 所有稠密模型 batch 1 的解码都领先（1.05–1.45×），稠密模型的每一格都领先（第 15 轮起都在 1.01× 以上）；第 13 轮把 Nanbeige 在 B200 上 batch 16 / 64 的解码从 SGLang 的 1.05× / 1.01× 提到 1.12× / 1.05×，Dory 对 vLLM 为 1.41× / 1.19×；第 15 轮把 H200 上 Nanbeige batch 16 / 64 的解码从 SGLang 的 1.02× / 1.04× 提到 1.13× / 1.05×，IQuest-40B batch 16 / 32 从 vLLM 的 1.04× / 1.01× 提到 1.07× / 1.05×，输出逐位一致。Inkling 2 Mini 按 checkpoint 精度运行，对比 vLLM nightly：

    | | H200 | B200 |
    |---|---|---|
    | 解码，batch 1 / 16 / 32 | **1.21× / 1.11× / 1.16×** | **1.34× / 1.16× / 1.14×** |
    | 单步解码，batch 64 / 128 / 256（关键路径） | **1.22× / 1.17× / 1.15×** | **1.15× / 1.30× / 1.45×** |
    | 预填充，batch 1 / 16 / 32 | **1.59× / 1.18× / 1.11×** | **1.19× / 1.17× / 1.13×** |

- **多卡**（IQuest-40B，B200 上张量并行，对比同样并行度的 vLLM；2 卡时也对比 SGLang）：2 卡解码 1.22× / 1.13× / 1.10×（batch 1 / 16 / 32），batch 32 / 64 / 128 / 256 为 1.14× / 1.13× / 1.11× / 1.07×（第 14–15 轮），预填充 1.04–1.09×，离线 1.03×，每秒 2 个请求的在线测试每一格都领先两个基线（第 14 轮的分段预填充：ITL p99 59 ms，SGLang 79 ms，输出逐位相同）；4 卡解码 1.13–1.35×，预填充 1.03–1.07×；8 卡解码 1.34–1.37× / 1.14–1.16× / 1.17–1.19× / 1.13–1.15×（batch 1 / 16 / 32 / 64），预填充 1.03–1.12×。
- **图像**（Inkling 2 Mini，B200，对比 vLLM nightly）：在线每个请求一张照片，4–32 req/s 每一列都领先（TTFT p99 36–95 ms，vLLM 95–903 ms）；固定批量全部领先（8 个短图像提示词一起预填充是 1.30×，走多请求预填充 graph）。Inkling 对话（文本提示词经对话模板、开启前缀缓存）：B200 上 16–32 req/s 每一列都领先 vLLM nightly；H200 上 16 req/s 时，在之后一次同一节点、两边服务都已预热的测试中，测到的每一列都领先（TTFT p50 / p99 32 / 52 ms，vLLM 49 / 973 ms；ITL p99 19.8–20.0 ms，vLLM 25.5 ms；端到端 2.62 s，vLLM 3.03 s）。
- **HTTP 服务：** 吞吐与进程内调用相差约 2% 以内；B200 上（第 16 轮）离线是 `vllm serve` 的 1.08× / 1.11× / 1.26×（Dory，定长 / 变长 / 真实文本）、SGLang 服务端的 1.07× / 1.14× / 1.74×（Nanbeige），共享 prompt 时是 vLLM 服务端的 1.10×（Dory）、SGLang 服务端的 2.04×（Nanbeige）。
- **启动时间**（B200，服务默认设置）：[kernel 缓存](docs/design/autotuning.md#the-kernel-cache)存好本机的矩阵乘选择后为 18–20 s（第四轮之前 28–29 s）；一台机器第一次启动要测速，需 25–29 s。Triton 缓存为空时，启动阶段还会预先编译后续批次会用到的 kernel 变体（15–25 s，缓存后不到 0.5 s），服务过程中不再编译：Inkling 长提示在线 TTFT p99 在冷缓存下从 3.7 s 降到 0.37 s（第 12 轮，[Triton kernel 变体](docs/design/autotuning.md#triton-kernel-variants)）。FlashAttention 4 编译好的 kernel 也缓存后，Inkling 2 Mini 启动只需 50 s（第 14 轮之前 60 s）。
- **长上下文**（B200）：Inkling 2 Mini 默认支持它声明的 1M token；从 8k 到 1M，首 token 是 vLLM nightly 的 1.16–1.38 倍快，从 8k 到 1M，token 间隔快 1.09–1.30 倍（第 13–15 轮；8 个 32k 请求为 1.10 倍），在线长 prompt（8–32k token，每秒 0.5 个请求）首 token 快 1.41 倍、token 间隔快 1.33 倍（第 15 轮），共享 32k 前缀快 1.27 倍（与 vLLM nightly 同一任务内对比），128 个请求共用一个已缓存的 32k 前缀也能在一个 batch 里跑；长 prompt 离线吞吐为 1.06–1.07×（第 14–15 轮；第 8 轮为 0.95×）。Dory 在所有长上下文格子里领先 vLLM（在线 TTFT p99 1.17×，ITL p99 6.4×），Nanbeige 在所有长上下文格子里领先 SGLang（32k–256k 首 token 1.02×，其余 1.01–1.13×），IQuest-40B 离线为 vLLM 的 1.03×（第 12 轮；之前为 0.99×）（[长上下文](docs/performance/benchmarks.md#long-context)）。
- **混合深度 batch**（Ouro、Dory；没有其他引擎支持按请求选深度）：深度 1–4 混合的 decode batch 走 CUDA graph，耗时是同样请求全部跑深度 4 的 0.7–0.98 倍（第 7 轮走 eager，B200 上慢 2.3–23 倍）；在线时 Ouro 输出 3,716 tok/s，ITL 8 ms；新深度的首批请求不再等 CUDA graph 现场捕获（Dory 深度 1–4：TTFT p99 在 B200 上 787 → 35 ms，H200 上 514 → 90 ms，代价是启动多 4–10 秒）（[混合深度 batch](docs/performance/benchmarks.md#mixed-depth-batches)）。
- **LFlash 投机解码**（Ouro-2.6B，对比我们自己的普通解码，因为没有别的引擎支持 Ouro）：单请求时 GSM8K 上输出吞吐是 8.0×（B200）和 7.2×（H200），论文的七个数据集混合（大多是长推理链）上是 3.8× 和 3.6×；GSM8K 上 16 个并发请求时 5.0× 和 4.4×；混合数据集 32 个并发时 2.8× 和 2.5×。无损：每个 token 都是全深度模型的贪心选择。
- **新加入的 checkpoint**（B200，2026-12-14；还没有 H200 数据）：
    - Inkling 2 Mini Base 对 vLLM nightly：固定 batch 1.13–1.34 倍，离线 1.31–1.33 倍，在线每列领先；
    - TML-d24-varloop-research 对 vLLM nightly：深度 1、3、5 下固定 batch 1.08–1.37 倍，深度 3 离线 1.32 倍；
    - Nanbeige4.3-3B 对 SGLang：除一格外全部领先（固定长度在线 TTFT p99，37.8 对 37.3 ms），共享 prompt 1.93 倍，520k token 时首 token 1.02 倍；
    - IQuest-Coder-V1-40B-Loop-Thinking：离线是 vLLM 的 1.09 倍、SGLang 的 1.41 倍，在线全面领先两者；离线长 prompt（8–32k）是 vLLM 的 0.99 倍；
    - Inkling 2 Mini 对同样支持它的 SGLang main：每格领先（固定 batch 1.19–2.23 倍，离线 1.43–1.67 倍，共享 prompt 2.04 倍）；
    - SenseNova-Loop-9B 没有基线（vLLM 和 SGLang 都不支持）：batch 1 输出 151 tok/s，256 并发 4,331 tok/s（[SenseNova-Loop-9B](docs/design/sensenova.md#speed)）。

完整数据和测试设置见[性能数据](docs/performance/benchmarks.md)（[新加入的 checkpoint](docs/performance/benchmarks.md#newer-checkpoints-b200)）。

## 快速上手

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
# CUDA kernel
.venv/bin/pip install flashinfer-python flashinfer-jit-cache --extra-index-url https://flashinfer.ai/whl/cu130
```

```python
from simpleloop import Engine

engine = Engine(model_path="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", max_loops=4)
out = engine.generate("1+1=", {"max_new_tokens": 16, "temperature": 0.0, "num_loops": 3})
print(out["text"], out["meta_info"]["loop_schedule"])
```

用 OpenAI 的接口通过 HTTP 提供服务：

```bash
.venv/bin/pip install -e ".[server]"
.venv/bin/python -m simpleloop.launch_server --model-path nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --max-loops 4 --port 30000
curl http://127.0.0.1:30000/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "num_loops": 4}'
```

可选的 FlashAttention 后端和环境要求见[安装](docs/getting_started/installation.md)；按请求设深度、批量生成见[快速上手](docs/getting_started/quickstart.md)；服务端的接口和字段见 [HTTP 服务](docs/user_guide/http_server.md)；多卡见[多 GPU](docs/user_guide/multi_gpu.md)。

## 文档

文档是 `docs/` 下的 Markdown，用 MkDocs（Material 主题）构建。本地预览：

```bash
pip install -r docs/requirements.txt
mkdocs serve        # http://127.0.0.1:8000
```

## 开发

```bash
.venv/bin/python -m pytest -q tests                                # CPU 上需 12 分钟以上，跳过只能在 CUDA 上跑的测试
SIMPLELOOP_TEST_DEVICE=cuda .venv/bin/python -m pytest -q tests   # 在 GPU 上跑
```

[开发者指南](docs/developer_guide/adding_a_model.md)包括：
- 怎么加模型；
- 测试用的 oracle；
- 真实权重检查；
- 性能与精度测试：统一的框架 `python -m simpleloop.bench`，分文本和多模态两条线，各有速度和精度测试（以 vLLM、SGLang 为基线），结果格式统一，并有生成报告的命令。

## 路线图

- 还没做：
    - 跨进程、跨节点的张量并行（两种多卡模式都在一个节点的一个进程里运行）；
    - 张量并行下的投机解码，以及多卡上的 LFlash（层切分可以跑 n-gram 投机，走 eager）；
    - 树状投机解码 / EAGLE；
    - Ouro 以外模型的投机验证 CUDA graph（n-gram 验证走 eager）；
    - 逐 token 提前退出。
- 训练：RL 后训练及到引擎的权重同步（[训练设计](docs/design/training.md)）。

## 许可证

SimpleLoop 以 [Apache License 2.0](LICENSE) 发布。

## 引用

SimpleLoop 由 SimpleLoop Team 开发。如果 SimpleLoop 对你的研究有帮助，请引用：

```bibtex
@misc{simpleloop2026,
  title        = {SimpleLoop: A Training and Inference Framework for Looped LLMs},
  author       = {{SimpleLoop Team}},
  year         = {2026},
  howpublished = {\url{https://github.com/fscdc/SimpleLoop}}
}
```

GitHub 页面上的 "Cite this repository" 按钮读取的是 [`CITATION.cff`](CITATION.cff) 里的同一条目。
