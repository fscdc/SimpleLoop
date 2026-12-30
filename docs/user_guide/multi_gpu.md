# Multiple GPUs

One model on several GPUs of one node, in one process. Two modes:

| Mode | What it adds | Exact? | Models |
|---|---|---|---|
| Layer split (`device_map`) | memory: a model, or a KV pool, too big for one GPU | the one-GPU engine's computation; the last bits can differ ([below](#layer-split)) | Ouro, IQuest, Nanbeige, Dory |
| Tensor parallelism (`tp_size`) | memory, and speed where the weights' memory traffic bounds a step | within the bf16 envelope (partial sums are rounded before they are added) | Ouro, IQuest, Nanbeige |

Use the layer split when the goal is to fit; use tensor parallelism for a large model whose decode step waits for its weights. For a small model at small batches tensor parallelism is slower than one GPU ([numbers below](#when-it-pays)).

## One engine per GPU

`device="cuda:1"` puts a whole engine on that GPU. Kernels, streams and events that name no device follow the calling
thread's current CUDA device, so the engine makes its GPU the current device while it is built and during each
`generate` call, then gives the caller's back; the HTTP server's engine thread keeps it. Several engines of one process
may sit on different GPUs, each called from a thread of its own (on Blackwell each GPU after the first builds its own copy of FlashInfer's TRT-LLM-gen
attention library once, as the layer split does). The fused-kernel switch is process-wide: engines of one process
need the same `disable_fused_kernels`.

## Layer split

```python
from simpleloop import Engine

engine = Engine(model_path="IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct", device_map="auto")  # every visible GPU
engine = Engine(model_path="...", device_map="auto:2")                                  # the first two
engine = Engine(model_path="...", device_map="cuda:0=0-39,cuda:1=40-79")                # explicit layer ranges
```

Contiguous groups of layers live on different devices, in one process. A token's hidden state is handed from device to device as it passes the layers. A loop model runs its stack once per loop, so the state crosses every boundary once per loop and returns to the first device for the next one.

- **It adds memory, not speed.** At any moment one device works, so a step takes what it takes on one GPU plus the hand-overs. Use it when the weights or the KV pool do not fit one GPU.
- **It is exact, up to the kernel a GEMM runs.** Every layer sees the inputs it sees on one device; in fp32 on the CPU the outputs are the one-device engine's, bit for bit. On GPUs bf16 log-probabilities can differ in their last bits, and with them a near-tie between two tokens: a batch that mixes depths runs eagerly at its own row count instead of in a depth graph, and a GEMM shape that no start-up run covered is timed where the one-device engine takes cuBLAS ([Kernel choice](../design/autotuning.md)). Ouro-1.4B on two B200, 16 running requests: with one depth 40 of 40 outputs equal and 36–40 of 40 bit for bit, with depths 1–4 mixed 40 of 40 equal and 15–16 bit for bit.
- **Everything else keeps working:** continuous batching, chunked prefill, the prefix cache, retraction, windowed KV families, every KV policy, a depth per request, decode and prefill CUDA graphs, overlap scheduling.

### What lives where

| On the layer's device | On the first device of the map (the home device) | On every device |
|---|---|---|
| the layer's weights; the K/V buffers of its KV slots | embeddings and LM head; sampling; the KV allocators; the scheduler's index tables | RMSNorm weights; a replica of the `req_to_token` tables; an attention backend with its workspace and graph buffers |

Loops share a layer's weights, so the weights count once however deep the model runs. K/V does not: with `per_loop` every loop of a layer has its own slot, and all of them live on that layer's device.

### The map

- **`"auto"` / `"auto:N"`** splits the layers so that the KV pool is as large as it can be. A token's row exists in every KV slot, so the pool is as large as the device with the least room allows: the split evens out, per device, the weights plus the K/V per token of its layers against its free memory. The pool then follows the one-device rule on each device (`mem_fraction_static` of what the weights leave), and the smallest device capacity is the pool.
- **Explicit ranges** (`"cuda:0=0-23,cuda:1=24-47"`) must cover the layers in order. Uneven splits are allowed.
- The start-up log line reports the split: `layer split: cuda:0: layers 0-39; cuda:1: layers 40-79`.

### CUDA graphs

A CUDA graph belongs to one device. A decode step, or a prefill, is therefore captured as a chain of graphs, one per stretch of the program on one device (two per loop for two devices, plus the LM head's), with the hand-over copies replayed between them. Each device keeps one memory pool for all its graphs.

### What it costs and what it adds

Two B200 of one node, bf16, 1024-token prompts, the default attention backend; one GPU against the split on the same node, two runs each (2026-12-02).

| | Ouro-2.6B (48 layers x 4 loops) | IQuest-40B (80 layers x 2 loops) |
|---|---|---|
| hand-overs per decode step | 8 | 4 |
| decode step, batch 1: one GPU -> split | 7.9-8.1 -> 8.3 ms | 27.3-27.4 -> 27.3-27.4 ms |
| decode step, batch 16 | 11.7-11.8 -> 11.9 ms | 30.4-30.5 -> 30.4-30.6 ms |
| decode step, batch 64 (IQuest: 32) | 25.3-25.9 -> 25.8-25.9 ms | 35.3-35.5 -> 35.4-35.8 ms |
| prefill tok/s, batch 16 | 51.0k -> 57.6k | 8.17k -> 8.48k |
| KV pool the engine takes by itself | 100,096 -> 202,752 tokens | 222,656 -> 712,448 tokens |
| outputs, one GPU against the split | equal, every batch | equal, every batch |

- A hand-over costs 20-60 us (a peer copy queued between two graph launches, and the launches): 3-5% of a batch-1 step of the small model, nothing measurable on the large one or at batch 64.
- The KV pool grows by more than the card count where the weights fill much of one card (IQuest: 74 of 178 GiB).
- Prefill ran 4-12% faster on the split in these runs although one device works at a time; the cause is not established, so do not plan with it.
- Outputs are compared between two processes here. With graphs they were equal in every run. Without graphs one of 16 requests differed once, between two one-GPU processes as well: the decode-size GEMM kernel was chosen by timing in each process (`SIMPLELOOP_SMALL_M_GEMM=0` turns the choice off; then every pair was equal). Processes now take the choices from the [kernel cache](../design/autotuning.md#the-kernel-cache), so processes of one machine run the same kernels.

### Limits

- Models: Ouro, IQuest, Nanbeige and Dory. Inkling 2 Mini is not covered (its layers read each other's residuals and state).
- LFlash is single-device (its drafter pass and loop-range graphs). The n-gram speculation works, eagerly as on one device.
- Side-stream prefill is off with a split: its graphs are chains over the devices, and nothing runs beside a chain.
- Mixed steps (`prefill_mixed_step`) run on request only (`prefill_mixed_step=True`): a mixed graph is then a chain of graphs over the devices like the others (the prompt's last row is picked on the home device).
- The `trtllm` attention backend builds one more copy of FlashInfer's TRT-LLM-gen attention library per extra device at the first start (about a minute, cached): the library keeps its loaded kernels per process, bound to the first device that used them.
- Eager decode (no CUDA graphs) is host-bound and slow, with or without a split. Serve a split with graphs.

## Tensor parallelism

```python
engine = Engine(model_path="IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct", tp_size=2)       # cuda:0 and cuda:1
engine = Engine(model_path="...", tp_size=2, tp_devices="cuda:2,cuda:3")
```

Every rank holds a replica of the model with its share of the attention heads and of the MLP columns, on a device of its own, and the K/V of its heads. The two projections that bring a layer's result back to the hidden size (`o_proj`, `down_proj`) give a partial result on every rank; the sum of the partials is the hidden state, which every rank then holds. That sum, the all-reduce, runs twice per layer visit: 320 times per token for IQuest-40B, 384 times for Ouro-2.6B.

- **One process.** The scheduler, the KV allocators and the request tables stay where they are on one GPU (rank 0). KV slots are indices, the same on every rank; each rank has its own KV pool, a replica of the tables and its own attention backend. Embeddings and norms are replicated; logits are computed on rank 0.
- **CUDA graphs: a graph per rank**, replayed together; the graphs' inputs go from rank 0 to every rank in one copy kernel before them (ordered by events: rank 0 after every rank's previous graph, every rank's graph after the copy). The all-reduce inside them is one kernel per rank: a rank's kernel stores its partial into its peers' memory over the peer mapping and waits for theirs, so nothing on the host has to order the ranks. It adds the partials in rank order in fp32 and rounds once: the exact rank-order sum, except that the kernels of the smaller partials (below) return +0.0 where that sum is -0.0, an equal value. Every rank holds the same bits.
- **Decode-size partials** (with two ranks, up to 2048 tokens) take a one-shot kernel whose data marks its own arrival: a peer's slot holds bf16 -0.0 while it is empty (a -0.0 in the data is sent as +0.0, an equal value), so a rank sees the data arrive without a flag that could only be published once the link had acknowledged the data. The kernel launches with programmatic dependent launch: it starts while the GEMM before it drains, and lets the next one start loading its weights once its own partial is on its way (`SIMPLELOOP_TP_LAMPORT=0` / `SIMPLELOOP_TP_PDL=0` switch these off). Larger partials take a push kernel with a flag per block of the data.
- **More than two ranks:** partials from 512k elements (1 MiB) on take a two-shot kernel: every rank sums one chunk of the partials and sends its sum to every peer, so 2 (R - 1) / R times a partial leaves a rank instead of R - 1 times (`SIMPLELOOP_TP_TWO_SHOT_MIN` sets the threshold).
- **Decode sizes through the NVSwitch:** where the GPUs share a multicast object (NVLink through NVSwitches; set up with the driver's `cuMulticastCreate` through `cuda-python`), decode partials take a multicast two-shot kernel. Every row belongs to one rank (with fewer than five ranks a segment of every row belongs to each): every rank stores its partial of the row into the owner's buffer, the owner adds the partials in rank order (fp32, rounded once) and stores the sum once to the multicast address, which the switch writes into every rank's memory. (R - 1) / R of a partial leaves a rank in the first hop and 1 / R in the second, where the one-shot kernel sends R - 1 copies of all of it (eight ranks, 64 rows: 4.5 MB from every rank per call). It runs with the residual add and RMSNorm like the one-shot kernel. Eight ranks, the all-reduce + norm of an IQuest layer: 7.5 µs per call at 64 rows against 12.5 µs for the fused one-shot kernel and 13.7 µs for the one-shot kernel with the norm after it. Used from two ranks (`SIMPLELOOP_TP_MC_MIN_RANKS`), with more than four from 24 rows (`SIMPLELOOP_TP_MC_MIN_ROWS`), for decode batches (prefill graphs of two ranks keep the one-shot kernel); `SIMPLELOOP_TP_MULTICAST=0` turns it off. The same sums as the one-shot kernel's: the exact rank-order sum, the same bits on every rank. Fused with the norm the two kernels differ: each reduces a row's sum of squares in its own order, so an element of a few rows per call gets other bits (two B200). So `SIMPLELOOP_TP_MULTICAST=0` changes outputs. With two ranks the fused one-shot kernel is the faster one per call from about 192 rows (8.7 / 9.1 / 9.9 µs at 128 / 192 / 256 rows against 8.0 / 10.0 / 11.1), but IQuest TP=2 decode at batch 256 gained nothing measurable from it once the GEMMs were faster.
- **At decode sizes** the all-reduce runs in the same kernel as the residual add and the RMSNorm that take its sum, and for Ouro's sandwich norms as the inner RMSNorm, the residual add and the next RMSNorm (`SIMPLELOOP_TP_FUSE=0` keeps them apart). A row is split over several CTAs; from three ranks on they form one thread-block cluster: each reads its share of the row from every rank, and the row's sum of squares is put together over distributed shared memory (`SIMPLELOOP_TP_CLUSTER_MIN_RANKS`). Without the cluster every CTA read the whole row from every rank: with eight ranks 19 µs per call at 32 rows, where the plain all-reduce takes 9.4 µs. With more than four ranks, partials of fewer than 56 rows take the plain one-shot kernel and then the norm, which is faster there even with the cluster (`SIMPLELOOP_TP_FUSE_MIN_ROWS`).
- **Prefill batches** (several prompts, a later chunk of a long prompt, a prompt behind a cached prefix) replay [chunk graphs](cuda_graphs.md#chunk-graphs) with more than two ranks: a graph per rank of the whole forward, padded to a token bucket and a request bucket. Eager, one process launches every rank's kernels and the GPUs wait for it (IQuest-40B, 16 prompts of 1024 tokens: the rank threads' host work was 85% of the forwards' time at TP=8, 90% at TP=4).
- **Eager forwards** (two ranks; batches of mixed depths) run a thread per rank that take turns at the all-reduces. With two ranks, large partials are not all-reduced by a kernel there: the projection is computed in pieces of tokens, and each finished piece is copied to the peer by the copy engine while the next one is computed. With more ranks they take the two-shot kernel.
- **Loop-split slots** (`prefill_split_loops`, on by default with tensor parallelism): a prompt that arrives while requests decode gets a prefill slot between two decode steps, and the decoding requests wait for the whole prefill and a step (IQuest-40B TP=2, 1024 tokens: 76 ms of prefill, 95 ms in all). With the split, a fresh prompt whose prefill bucket is 512 tokens or more, alone in its slot with nothing else waiting, runs as two graphs per rank cut at the loop boundary half way through its depth (the loop state passes through a buffer per rank), and the owed decode step runs between the halves: the device runs decode step, first half, decode step, second half, decode step. The decoding requests' longest gap becomes half the prefill and a step (59 ms); that prompt's first token comes one decode step later. The forwards hold the same requests as without the split, stop tokens and EOS included, so the outputs are the same bit for bit: the decode step between the halves is read back while the second half runs, but the step after the second half is launched only once the prompt's first token is read back (a stop token there keeps its request out, as after the one prefill graph), and a request that a stop token ends in the step between the halves rides in it, its token dropped, as it rides in the step after the one behind the whole prefill. Sampled requests draw the same noise: the engine's one random generator is drawn from at each launch, so the prompt's sampling draws from the generator's state kept at the first half's launch, and the decode step between the halves from where that draw leaves it, as the decode step behind the one prefill graph does. That launch costs a gap of the host's launch time on the device after the second half; a prompt that arrives during the second half gets its slot after that step. Prompts at another depth than the server's, prompts while requests of automatic depth wait, behind a prefix-cache hit, of a bucket below 512 tokens, or with other requests waiting (their first tokens would wait for the step too) take the one prefill graph. Not with a layer split, speculative decoding, or without overlap scheduling or CUDA graphs; `prefill_split_loops=False` turns it off, `True` turns it on on one GPU where the side stream is off. Start-up captures two more graphs per rank for each prefill bucket from 512 tokens (IQuest-40B: 26 graphs, 2.4 s at TP=2; the engine's start-up 3-5 s longer at TP=4, 10 s at TP=8). At four and eight ranks the trade is the same (2 requests/s, same node: inter-token latency p99 56 -> 35 ms at TP=4 and 43 -> 27 ms at TP=8, first token p50 53 -> 65 and 41 -> 52 ms, end to end level).
- **Everything else keeps working:** continuous batching, chunked prefill, the prefix cache, retraction, windowed KV families, KV policies, a depth per request, decode and prefill CUDA graphs, overlap scheduling, and mixed steps with `prefill_mixed_step=True` (a mixed graph per rank).

### When it pays

B200 of one node, bf16, 1024-token prompts, ours on one GPU against `tp_size=2` and `tp_size=4` on the same node, two runs each (2026-12-03; IQuest's one-GPU row from 2026-12-02: that path did not change; the TP=4 prefill row with chunk graphs, a later job on one node).

| | IQuest-40B (80 layers x 2 loops) | Ouro-2.6B (48 layers x 4 loops) |
|---|---|---|
| all-reduces per token | 320 | 384 |
| decode, batch 1: one GPU -> TP=2 -> TP=4 | 37.2 -> 59.6 -> 82.6 tok/s | 126.8 -> 141.6 -> 158.8 tok/s |
| decode, batch 16 | 527.6 -> 842-843 -> 1120-1127 | 1372 -> 1779 -> 2121 |
| decode, batch 32 (Ouro: 64) | 908.7 -> 1513-1519 -> 1974-2013 | 2515 -> 3957 -> 5092 |
| decode, batch 64 (Ouro: 128) | -> 2606-2610 -> 3628-3665 | (does not fit one GPU) -> 5220 -> 7398 |
| prefill of 16 prompts | 8.1k -> 14.8k -> 25.5k tok/s | 52.3-53.0k -> 47.0k -> 100.5k tok/s |
| KV pool the engine takes by itself | 222,656 -> 711,104 tokens (TP=2) | 100,096 -> about 200,000 tokens (TP=2) |

- **It pays when a step waits for the weights:** a 40B model at every batch size. Since the all-reduce became a one-shot kernel whose data marks its own arrival (4-5 us between two GPUs at decode sizes, where the flag-based kernel took 9-21 us), a 2.6B model gains from batch 1 on too.
- **Prefill of a small model needs graphs:** an eager forward of a small model has 0.1-0.2 ms of GPU work between two all-reduces, and the one process that launches every rank's kernels cannot keep up: Ouro-2.6B's eager prefill at TP=2 is slower than one GPU. From three ranks on, prefill batches replay [chunk graphs](cuda_graphs.md#chunk-graphs): Ouro-2.6B at TP=4 prefills 16 prompts at 100.5k tok/s, against 34.2k eagerly (2026-12-03, same node). A single prompt of up to 4096 tokens replays a prefill graph with any number of ranks.
- **The KV pool grows with the cards** in both modes: each rank holds the K/V of its heads.

IQuest-40B against vLLM 0.34 and SGLang 0.5.23, both with `tensor_parallel_size=2`, same node, two runs each (2026-12-03): decode 1.21x / 1.13-1.14x / 1.08-1.09x the faster of the two at batch 1 / 16 / 32, prefill 1.06x / 1.03-1.04x / 1.03-1.04x, offline at 256 running requests 1.03x (vLLM; SGLang 1.28x). Online (Poisson arrivals, 2 requests/s): first token 86 ms at the median against vLLM's 131 and SGLang's 123, inter-token latency 18.9 ms against 20.9 and 24.3, end to end 5.6 s against 6.3 and 7.4; the 99th percentile of the inter-token latency is 95 ms against vLLM's 98 and SGLang's 79. Mixed steps (`prefill_mixed_step=True`: a prompt rides in the next decode step, a mixed graph per rank) bring that percentile to 82 ms and the median end to end 2-6% lower, for a median first token 5-10% later; they stay off by default with several GPUs. Loop-split slots (on by default with tensor parallelism since 2026-12-13, see above) bring that percentile to 59 ms on the same node as SGLang's 78.5, for a median first token of 105 ms against 86 without them (vLLM 134, SGLang 124), outputs bit for bit. With the graphs' inputs sent in one copy kernel and the multicast all-reduce (later the same day), decode is 1-3% faster: 60.3-60.4 / 841-843 / 1545-1548 tok/s at batch 1 / 16 / 32 against vLLM's 49.5 / 744 / 1404 on the same node (1.22x / 1.13x / 1.10x). With cuBLASLt algorithms that give cuBLAS's bits for the ranks' decode shapes ([Small-M GEMMs](cuda_graphs.md#small-m-gemms), 2026-12-13): 1605-1609 / 2738-2739 / 4245-4249 / 5747-5758 tok/s at batch 32 / 64 / 128 / 256 against 1565 / 2673-2678 / 4139-4149 / 5680-5686 without them and vLLM's 1396 / 2441 / 3923 / 5728 on the same node (1.15x / 1.12x / 1.08x / 1.00x), offline 2292 against 2282 and vLLM's 2237 tok/s (1.025x).

With more ranks (B200 of one node, vLLM 0.34 with the same `tensor_parallel_size`; ours two runs each, alternating with the tree before these changes, and vLLM on the same node, 2026-12-03):

| IQuest-40B, tok/s | decode, batch 1 / 16 / 32 / 64 | prefill of 16 / 32 / 64 prompts |
|---|---|---|
| TP=4, ours | 89.5-89.6 / 1200-1204 / 2231-2233 / 4021-4039 | 25.5-25.6k / 25.4k / 25.3k |
| TP=4, vLLM 0.34 | 66.4 / 1015 / 1939 / 3553 | 23.9k / 24.3k / 24.6k |
| TP=8, ours | 116.0-116.1 / 1501-1503 / 2975-2982 / 5294-5326 | 39.2-39.3k / 38.9-39.1k / 39.1k |
| TP=8, vLLM 0.34 | 84.7-86.4 / 1295-1319 / 2508-2551 / 4635-4670 | 35.1-35.5k / 37.1k / 37.4-37.9k |

- **Prefill with four and eight ranks** replays [chunk graphs](cuda_graphs.md#chunk-graphs): a graph per rank of the whole forward instead of one process launching every rank's kernels in turn, which left the GPUs waiting (eight ranks: 9.4k tok/s eagerly, 39k with the graphs).
- **Decode with eight ranks** leads at every batch size: 1.34-1.37x / 1.14-1.16x / 1.17-1.19x / 1.13-1.15x at batch 1 / 16 / 32 / 64 (prefill 1.03-1.12x). Against the tree before (round five) +12.5% / +10.4% / +20.0% / +22.1%, from two changes: the graphs' inputs go to the ranks in one copy kernel and a table write's rows once per rank (every rank had sat idle about 1 ms a step between its graphs, waiting for 77 small copies a step queued in series on rank 0's stream: +12.4% / +9.9% / +9.1% / +8.2% by itself); and from 24 rows the multicast all-reduce (+9.4% / +13.2% on top at batch 32 / 64). vLLM 0.34 runs FlashInfer's multicast two-shot all-reduce at eight ranks too, with the norm in a kernel of its own.
- **Decode with four ranks** leads at every batch size: 1.35x / 1.18-1.19x / 1.15x / 1.13-1.14x at batch 1 / 16 / 32 / 64 (prefill 1.03-1.07x); the step boundary and the multicast all-reduce added 3-6% this round.

### Limits

- Models: Ouro, IQuest and Nanbeige (the attention heads and KV heads must divide by `tp_size`, or the KV heads divide it), up to 8 ranks. Inkling 2 Mini is not covered. Dory's heads would divide, but its gated attention output and its MLP activation are normalized over their whole width, which tensor parallelism shares out: every layer would need one more all-reduce (of a sum of squares per token); not covered.
- Speculative decoding is single-device; side-stream prefill is off (loop-split slots take its place); mixed steps run on request only (`prefill_mixed_step=True`). Not combined with `device_map`.
- CUDA graphs need bf16 and GPUs that can write each other's memory (peer access; NVLink or one PCIe root). Without them all-reduces go through the host and decode runs eagerly.
- Ranks that share a GPU (`tp_devices="cuda:0,cuda:0"`, for tests) run eagerly too.
- Outputs are not bit-identical to one GPU: a rank's partial is rounded to bf16 before the partials are added, where one GPU rounds the whole sum once. They stay within the engine's bf16 envelope (tested against fp32 and against the uncached oracle).
- Every rank reads the checkpoint once at start-up.

## How many GPUs does a model need?

`scripts/plan_capacity.py` answers from a config alone (no weights are read; a model whose weights take their size from the checkpoint reads its tensor headers, see below):

```bash
python scripts/plan_capacity.py MODEL_DIR_OR_CONFIG_JSON --requests 64 --length 4096 --gpu-gb 178
```

```text
IQuestLoopCoderForCausalLM: 80 layers x 2 loops, KV policy loop0_global+local_window
  weights             74.12 GiB (loops share them; 1.46 GiB outside the layers)
  K/V per token       0.312 MiB (full-attention slots; 160 KV slots in all)
  window 64       28736 rows x 0.312 MiB = 8.77 GiB
  wanted           64 requests x 4096 tokens = 262144 tokens (80.0 GiB of K/V)
   1 x 178 GiB: layers [80], KV pool 260589 tokens
   2 x 178 GiB: layers [40, 40], KV pool 752289 tokens  <-- enough
```

A row is enough when its KV pool holds every request's rows in whole pages: a request of `--length` tokens holds `ceil(length / page_size)` pages of its own (no prefix sharing is assumed), and the pool counts only whole pages (the `--page-size` default, 64, is trtllm's; FlashInfer's 1 makes tokens and rows the same). Two requests of 66 tokens need 4 pages, 256 rows, and a pool of 200 rows (3 pages) is not enough although 132 tokens are fewer than 200; the planner prints the rows when they differ from the tokens. A model the engine does not split over devices (the layer split covers Ouro, IQuest, Nanbeige and Dory) gets the one-device row only, then the tensor-parallel rows if it supports tensor parallelism.

What decides the number of cards for a looped model:

- **Weights** count once: loops reuse them.
- **K/V per token** is what depth multiplies. With `per_loop`, K/V is `loops x` a plain model's: Ouro-2.6B keeps 1.5 MiB per token in 192 slots, so one B200 holds its 5 GiB of weights and a pool of 100k tokens, and 64 requests of 4096 tokens need three cards. A policy that shares slots across loops (`last_loop`), or windows for the later loops (IQuest: only the first loop keeps a full row per token), cuts that term directly.
- **Fixed rows:** windowed KV families hold rows for `max_running_requests` windows, whatever the pool size, but never more rows than the full-attention pool has tokens: a family whose share would be larger (IQuest-Coder-V1-40B-Loop-Thinking's 8192-token window) splits the budget with that pool, as on one device.
- **The rest:** `1 - mem_fraction_static` of what the weights leave on a device is kept for activations, CUDA graph pools and the attention workspaces.
- **A checkpoint-declared quantization** shrinks the weights only (Inkling 2 Mini's NVFP4 experts: 4 bits per weight); K/V stays in the model dtype. Inkling 2's experts are set at load in the format each stack has in the checkpoint, so the planner counts them from the checkpoint's tensor headers (14.59 GiB for Inkling 2 Mini, printed as "set at load") and needs the model directory: given its `config.json` alone it gives no plan. It counts the stacks as stored; the copies some GPUs' kernels add beside them (B200's TRT-LLM-gen layout, about 16 GiB) are not counted: [Checkpoint-precision experts](expert_precision.md) lists them, and `--gpu-gb` less those is the budget to give.
