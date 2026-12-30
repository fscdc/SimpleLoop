# CUDA graphs and scheduling

A looped model launches layers × loops times more kernels per token than a plain model of the same width. Small-batch decode is therefore bound by kernel launches unless the launches are replayed from CUDA graphs.

## Decode graphs

- **What a graph covers.** One graph replays a whole decode step: the embedding, every loop iteration, the coda and the LM head. There is one graph per (padded batch size, depth).
- **Batch sizes.** Graphs are captured for 1, 2, 4, 8 and then every multiple of 8, up to `cuda_graph_max_bs`, never past `max_running_requests`. By default the limit is `max_running_requests` itself (`cuda_graph_runner.graph_max_bs`), 256 at most with speculative decoding (below). A decode or stage step of more rows than the largest graph runs eagerly, and a looped model pays layers × loops launches for it: until round 25 the default limit was 256 whatever the bound, and a bound of 512 set alone ran such steps eagerly (B200, TML-d24-varloop-research, depths 1–5, 512 prompts of 512–1024 tokens with 256 output tokens each, up to 288–294 running: 37.0 → 19.4 s with `depth_schedule="sync"`, 33.1–41.5 → 12.8–13.0 s with stage steps; the tokens are those of `cuda_graph_max_bs=512` bit for bit). The 32 graphs above 256 cost start-up time and memory: graphs phase 40.4 → 52.4 s (sync) and 49.0–52.4 → 67.6–69.2 s (stage steps), free memory after start-up 8.0 → 6.6 and 7.3 → 5.1 GiB. `cuda_graph_max_bs=256` keeps the former start-up. Up to 256 rows each decode graph keeps a logits output of its own; a larger one writes its logits into the largest graph's (one copy of its rows per step). Outputs of their own add up to the sum of the captured sizes times the vocabulary: TML-d24-varloop-research (200,058 float32 logits per row) kept 3.15 GiB of them at 256 and 12.4 GiB at 512, where 20 GiB were left beside the KV pool, and ran out of memory at start-up with graphs up to 512; now 3.5 GiB (B200: the engine starts with 6.7 GiB free and runs a 768-request offline load). With speculative decoding every graph keeps its own output: one graph's logits may still be read while another replays.
- **Long contexts** (`trtllm`, contexts beyond 131,072 tokens): the graphs' kernels keep a KV bound of 131,072, from which trtllm-gen picks its kernel configuration, and a decode step with a request beyond it replays a long-context graph of its batch size, bound by the context length and captured the first time such a step runs ([Context length](kv_cache.md#context-length)).
- **When they are captured.** Graphs for the engine's default depth are captured at start-up. Where requests may run other depths (one device, `max_loops` above the shallowest trained depth: Ouro, Dory), start-up also captures the [prefill graphs](#prefill-graphs) and [depth graphs](#depth-graphs) of every depth they may run (`cuda_graph_other_depths`; by default for a trained range of at most 4 depths, not with `allow_untrained_loop_config`, for more depths or for a model whose graphs are costly to capture such as Inkling 2 Mini: those capture them on first use), without warm-up runs where a graph of the same size and two loops or more exists (it ran the same kernels: the passes after the first are alike; the outputs are bit for bit those of graphs captured after two warm-up runs), else after one (a default depth of 1: Inkling's first pass lacks the messages of the later ones, whose GEMMs have shapes of their own; see the next point). A batch of one other depth then replays the depth graph of its size and depth (every row active: the decode graph's kernels, bit for bit; +0.6–1.1% per step, the state copies and masks), and only a batch whose depth has no depth graph (the shallowest) captures a decode graph, by the same rule, after replaying a deeper depth graph as a [stand-in](#depth-graphs) until the capture pays, its logits into the default depth's output of its size (an output of its own keeps bs × vocabulary floats alive: 1.8 GiB for Dory's 35 sizes). `cuda_graph_all_depths` captures the decode graphs of every depth at start-up as well.
- **One warm-up run.** A graph whose shapes no graph captured before ran (decode, prefill, mixed and extend graphs; the chunk and stage graphs had one already) is captured after one eager run of the same forward (`CAPTURE_WARMUPS`), two until round 21. Every first-use decision is made at an eager run and read inside the capture: the GEMM choices of a new shape (taken from the kernel cache or timed, and checked bit for bit against cuBLAS's default), Triton compiles and binary loads, scratch allocated at a kernel's first use, FlashInfer's per-loop wrappers. A second run decided nothing new: TML-d24-varloop-research on B200 with one and with two runs, the same kernels in every graph (decode, prefill, mixed, chunk, depth and stage graphs: their CUDA graphs' kernel nodes, launch shapes and scalar arguments compared; the TRT-LLM-gen MoE GEMM's tactic, which each process ranks among near-equal ones, aside), no GEMM shape first met inside a capture, and the same outputs bit for bit on offline loads of depths 1–5 with and without stage steps. Nanbeige4.3-3B too (decode and prefill graphs; outputs bit for bit, kernels the same). The vision encoder's graphs (Inkling 2 Mini's images) keep two runs: one was not checked for them. Start-up with warm caches, graphs phase: TML 50.5–51.5 → 41.0–45.1 s, with stage steps (`depth_schedule="carry"`) 60.1 → 47.8 s (the second runs had cost 6.1 s of the 72 mixed graphs' 19.7 s and 2–3 s of the decode and prefill graphs'); Nanbeige 12.4–12.8 → 11.1–11.3 s.
- **Padding.** Padded rows point at a reserved request row and the dummy token slot, so they write only the dummy KV slot, and their logits are dropped.
- **What runs eagerly.** A decode batch of one depth replays a decode graph, a batch that mixes depths a [depth graph](#depth-graphs). Prefill (outside the graphs below) and n-gram speculative verification run eagerly.
- **Turning them off.** `disable_cuda_graph=True`.

## Depth graphs

A decode batch whose requests run at different depths ([Mixed-depth batches](loop_depth.md#mixed-depth-batches)) replays a depth graph: a whole-step graph, like a decode graph, one per (padded batch size, deepest depth in the batch).

- **What it runs.** Every loop iteration over every row, the rows of requests whose depth is reached included: a graph has one shape whatever the depths. Those rows are masked. Their state stays what it was after their last loop (the coda reads each request's state after its own depth, as eagerly). The K/V they would write in a later loop goes to the reserved dummy slot, so a slot that the loops share (`kv_policy="last_loop"`) keeps the request's own KV. Their query in a later loop reads one key instead of its context: the `trtllm` backend gets KV lengths per loop, `flashinfer` decode wrappers planned per loop (one plan workspace per loop and KV group, shared by the batch sizes); on `rel_bias` (Inkling 2 Mini) the decode attention's programs of those rows return at once (unless [`SIMPLELOOP_SKIP_UNUSED_ROWS=0`](../reference/environment_variables.md)). With other backends they read their context, which is correct and costs what a uniform batch of the deepest depth costs.
- **What it costs.** A masked row still takes part in each loop's GEMMs. It skips what the model can skip (unless `SIMPLELOOP_SKIP_UNUSED_ROWS=0`, the A/B switch) (`ForwardBatch.active_rows`): on Inkling 2 Mini's TRT-LLM-gen MoE (B200) masked and padding rows take no expert rows, so the experts only they chose are not read, and in its Triton kernels the programs of those rows return at once (the decode attention always; AttnRes, message gates, the router and gate GEMMs' row tiles, attention prologue and convs in launches of two waves of programs or more, where that saves waves: a smaller launch takes one program's time whatever the other rows do). TML-d24-varloop-research on B200, depths 1–5 in equal shares, 1024-token prompts (512 at batch 256): 7.97 / 12.66 / 22.06 → 7.18 / 11.55 / 18.35 ms per decode step at batch 16 / 64 / 256 (60% depth 1, 40% depth 5: 7.96 / 12.76 / 22.19 → 7.00 / 11.70 / 17.74; all at depth 3: unchanged), every request's tokens and log-probabilities the same bit for bit (greedy and at temperature 1). Every GEMM runs at the padded batch size, as in the decode graph of that size and depth, so a depth graph meets no GEMM shape that a graph of its size and two loops or more has not timed (where none exists, its own warm-up runs do). At decode batch sizes those GEMMs are bound by their weight reads, and a step costs about what the eager prefix views' kernels cost. Depths 1–4 in equal shares, 1024-token prompts (512 at batch 256), ms per decode step; the base runs such a batch eagerly:

    | GPU, model | Batch | eager (before) | depth graph | all at depth 4 | all at depth 2 |
    |---|---|---|---|---|---|
    | B200, Ouro-1.4B | 16 / 64 / 256 | 120.0 / 76.0 / 40.3 | 5.18 / 10.00 / 17.85 | 5.71 / 12.46 / 22.8 | 2.92 / 6.30 / 11.35 |
    | B200, Dory-4B | 16 / 64 / 256 | 148.8 / 82.5 / 47.6 | 6.38 / 9.78 / 15.32 | 6.52 / 10.73 / 17.44 | 3.89 / 6.38 / 10.4 |
    | H200, Ouro-1.4B | 16 / 64 / 256 | 38.6 / 34.2 / 36.9 | 7.74 / 14.36 / 23.8 | 8.72 / 19.1 / 33.9 | 4.42 / 9.56 / 16.75 |
    | H200, Dory-4B | 16 / 64 / 256 | 46.6 / 44.1 / 44.2 | 10.15 / 13.94 / 23.6 | 10.42 / 15.22 / 27.7 | 6.23 / 9.05 / 16.95 |

    The eager step was bound by the host: the GPU was busy 6% of an eager B200 step at batch 16, most of the rest the host cost of launching the low-M GEMM kernels one by one (with every decode GEMM on cuBLAS it took 32 instead of 122 ms). Each prefix's row count was also a GEMM shape of its own, timed at first use beside a full KV pool: online with depths 1–4 (512 requests at 16 per second), the engine ran out of memory doing that at the default `mem_fraction_static`, and at 0.8 it served 7–9 requests per second with an ITL p50 of 44–51 ms against 8.6 (Ouro) and 9.6 ms (Dory) with depth graphs (B200). Without per-loop attention metadata (masked rows reading their context) the H200 steps were 8.70 / 18.90 / 33.34 ms (Ouro) and 10.48 / 15.28 / 27.40 ms (Dory). One graph per depth group instead (each group's requests in the decode graph of its depth, one after the other) re-reads the weights per group: the four groups of these batches took 10.8 / 14.6 / 22.8 ms (Ouro) and 15.7 / 18.3 / 25.0 ms (Dory) on B200.
- **Batch sizes.** The decode graphs'. Padding to fewer sizes costs a step 2–8% (B200: 65 requests in a graph of 96 rows +8% for Ouro, 129 in 160 +5%).
- **Capture.** Into the decode graphs' pool, after every other graph, all of them into one shared logits buffer. At start-up for every depth above the shallowest a request may run where `cuda_graph_other_depths` holds (by default for a trained range of at most 4 depths: Ouro, depths 2–4; Dory with `max_loops=4`: depths 2–4), else for the default depth and `max_loops` (round 8's policy), wherever a request may run shallower; with speculative decoding not at all. Where a decode or depth graph of the same batch size and two loops or more exists (the passes after the first run the same kernels and GEMM shapes) no warm-up run precedes the capture, one with FlashInfer (its per-loop wrappers are set up at a first run), else one (two until round 21); the outputs are bit for bit those of graphs captured after two warm-up runs. Round 8, of the default depth and `max_loops` only (Ouro 35 depth graphs, now 105; Dory 70, now 105), B200, same node, start-up of a later start: Ouro 17.0–17.3 → 19.1–19.5 s (35 depth graphs in 2.1–2.3 s, +0.08 GiB of device memory), Dory with `max_loops=4` 16.7–17.0 → 20.4–20.5 s (70 in 3.8–4.1 s, +0.44 GiB), the KV pool the same; H200, Ouro 18.4 → 22.1 s (35 in 3.0 s, one warm-up run each). A depth graph's own memory is small next to a decode graph's, which keeps a logits output of its own: 35 depth graphs of Dory's depth 4 on first use took 7.1 s and 2 MiB more of the pool (with warm-up runs), 35 decode graphs of that depth 7.0 s and 1.8 GiB. Captured on first use while serving, before this policy, they stalled the batch 0.13–0.5 s each as it grew: TTFT p99 about 1 s online (B200, 512 requests at 16 per second), 45 ms with the start-up captures.
- **Stand-ins.** A decode batch whose graph was not captured at start-up (a depth graph of a depth other than those above, or a uniform batch's decode graph of a depth without one) first replays the next deeper depth graph of its size, its later loops masked for every row (`DepthGraphs.stand_in`; with per-loop attention metadata each row reads one key there): its outputs are bit for bit those of its own graph (its rows' loops run the same kernels at the same padded size; the masked loops write their KV to the dummy row and keep the states), for one masked pass per depth more per step. It captures its own graph once those masked passes have cost what the capture would (`DepthGraphs.capture_cost`: per loop the cheapest capture of a graph of its size so far, decode or depth graph, each timed without its warm-up runs, times its loops and its own warm-up runs; against the masked loops' share of the deeper graph's replay time, timed with CUDA events at its first replay as a stand-in): at most twice the cheaper of the two, and a batch shape that comes back rarely never stalls the running requests for a capture. The cheapest per loop, as the first captures of a size may hold their kernels' first uses, which a later capture does not pay: in a process whose compile caches were empty TML's start-up depth graphs of depth 3 (captured without warm-up runs) took 2.8–7.4 s each at 1–64 rows against 0.14–0.19 s warm, and priced so, uniform batches of depth 1 stood in on the depth-3 graph for good (an online load at 8 requests/s of depths 1,1,1,1,5: 45–289 stand-in replays per size, none captured; its depth-1 requests' end-to-end p50 813 ms against 765 without stand-ins); priced by the cheapest capture per loop they capture after 5–19 replays there (766 ms). Per loop prices a capture's fixed part (its instantiation, the host's work around the loops) low where the price comes from a deeper graph (TML: warm depth-5 graphs took 0.11–0.21 s, depth-3 ones 0.13–0.19 s, a depth-1 decode graph 0.04–0.11 s): at least depth / d of the true price, d the depth of the graph that set it, so a stand-in captures no later than at the true price, and where its batch never comes back it has paid at most 1 + d / depth times the best in hindsight (2 at the true price). A batch stands in only on a graph at most twice its depth (`STAND_IN_MAX_RATIO`), else it captures its own at once: a stand-in's steps take deeper / depth times as long for every request in it, and with uniform batches of depth 1 on the depth-3 graph that online load's depth-1 requests had an end-to-end p50 of 787–814 ms in 6 of 11 runs (763–768 in the others) against 760–768 in all 8 runs without them, its other metrics within 1% either way; depths 2 on 3 and 4 on 5 still stand in, which is where a first load's tail saves its captures. TML-d24-varloop-research on B200 (Inkling's start-up captures depth graphs of depths 3 and 5 only): a capture while serving took 40–180 ms, the host launching the whole forward, against 0.6–1.0 ms of GPU per masked pass at 1–64 rows; a fresh process's first offline load of 512 requests at depths 1–5 captured 5–8 graphs at its tail (5 after a run of 64 requests, which captured 3; depth 4 at 8–24 rows, depth 2 at 2 and 4, depth-1 decode graphs), each replayed 6–41 times after: 19.03 and 18.96 → 18.47 and 18.47 s; the three loads after it in the same process (a repeat, then depths 1,1,1,1,5 twice) pay the stand-ins not yet worth a capture, −0.3 to +1.6% each, the four loads 69.46 and 69.21 → 68.95 and 69.21 s (same job, alternating processes, the same tokens); stage steps (`depth_schedule="carry"`) unchanged (14.41 / 14.27 → 14.42 / 14.26 s). This was most of the first sync load's extra time over a repeat (0.75–0.82 s). The cache release that `torch.cuda.graph` makes before each capture cost about 6 ms of those captures (the next large prefill then allocates its activations again: skipping it changed nothing measurable). A batch of one depth (whose capture is a decode graph) and a batch of several (a depth graph) of one size and deepest depth each pay for their own capture. `STAND_IN = False` in `model_executor/depth_graph.py` captures at a batch's first step instead, as before.
- **Exactness.** Real checkpoints, 16 requests at depths 1–4, 48 tokens each: the batch's outputs match each request run alone as often as the eager prefix views' do (Ouro-1.4B: 14 of 16 identical on B200, 13 on H200; Dory: 10 of 16, eager 9), and the error against the uncached full-prefill oracle is the tests' (Ouro 0.0064 against a bf16 noise of 0.057, Dory 0.0101 against 0.044). Against the eager path, a request whose loops ran GEMMs of the same row counts gets the same logits bit for bit (Ouro's depth-1 and depth-2 requests); a deeper request's later loops ran 8- and 4-row GEMMs eagerly, other kernels.
- **First-use captures while serving** (round 9; B200, 512 requests at 16 per second, prompts of 256–1024 tokens and outputs of 64–256, two runs each). Before, every first prompt of a (bucket, depth) and every first batch of a (size, depth) captured a graph while the others waited (0.13–0.5 s each with warm-up runs), and on B200 a prompt of another depth could not start on the side stream until its prefill graph existed. Dory with `max_loops=4`, depths 1–4: TTFT p99 787 → 34 ms, ITL p99 22.1 → 19.1 ms, end to end 1325 → 1238 ms (21 captures while serving → none); every request at depth 4: TTFT p99 1411 → 52 ms, end to end 1593 → 1409 ms; Ouro-1.4B, depths 1–4: TTFT p99 132 → 22 ms, end to end 835 → 798 ms. Start-up: Dory 21–22 → 26 s (220 graphs instead of 118), Ouro 20 → 25 s; `cuda_graph_all_depths` 31 s and 27 s (325 graphs) for the same tails and the last +1% of uniform batches of another depth. H200 (same workloads): Dory TTFT p99 514–550 → 89–92 ms, ITL p99 57–61 → 48–49 ms, end to end 2654–2660 → 2502 ms; Ouro TTFT p99 128–153 → 44–46 ms; start-up Dory 22–27 → 32–35 s, Ouro 22–25 → 33–35 s (graph captures cost more there). Those start-up costs are why `cuda_graph_other_depths` is off by default for more than 4 depths or untrained depths.
- Not with a layer split or tensor parallelism: there mixed-depth batches run eagerly. `SIMPLELOOP_DEPTH_GRAPHS=0` turns depth graphs off. In those cases, and with speculative decoding, start-up captures the default depth's graphs only and `cuda_graph_other_depths` / `cuda_graph_all_depths` do nothing (the engine logs a warning where one is set): prompts and batches of another depth capture theirs on first use.

## Stage graphs

With `depth_schedule="carry"` ([mixed-stage steps](loop_depth.md#mixed-stage-steps-depth_schedule)) a decode step of a batch that mixes depths runs loop passes in which every request is at a pass of its own. Each pass has three parts, each a graph per padded batch size (the decode graphs' sizes, `model_executor/stage_graph.py`): `pre` (embed + prelude of the requests that start a token), a loop pass with each request at its own pass (`plain` where every request is at its first pass: the loop step without messages; `later` where none is: messages for every request, as a sync step's later passes; `mixed` where some are: the requests at their first pass drop their messages) and `coda` (coda + LM head of the requests that end a token). A graph runs what the eager part runs (`loop/stage.py` `run_part`): at its own row count the same values bit for bit. A graph reads its requests' rows, positions and passes from static inputs and their loop state from a store with a row per request, and writes it back; the K/V rows come from the request tables inside the graph, plus each request's pass offset in the stacked slots. The attention tables are the decode graphs' static ones (the parts run one after another on one stream), and each graph builds them itself from its static inputs: a kernel per window size inside the graph writes the per-request arrays and fills the KV index table (`RelBiasAttnBackend.device_decode_tables`, the values the host build gives the same rows), so a replay is one host-to-device copy of the inputs and the graph's launch. Built on the host before each part instead (as the decode graphs do, once per step), the tables were most of a stage step's launch, with about 11 parts in a step of 5 passes (B200, TML, depths 1,1,1,1,5, round 21: host time per stage-step launch 4.0 / 4.2-4.4 → 2.1-2.2 / 2.3-2.4 ms at 4 / 16 requests, per part 0.22-0.25 → 0.06 ms; the same tokens bit for bit; tokens/s and online first tokens unchanged within noise, since these steps are bound by the GPU). `SIMPLELOOP_STAGE_DEVICE_TABLES=0` builds them on the host. Sampling runs between the graphs, eagerly. Captured at start-up into the decode graphs' pool after every other graph, one warm-up run each. Padding rows (the dummy request row) skip what the model can skip for them, as a depth graph's stopped rows do (`SIMPLELOOP_SKIP_UNUSED_ROWS`: no expert rows in the TRT-LLM-gen MoE).

With the side stream (`stage_side_stream`, on by default where these graphs run) the codas, samplings and preludes of a pass run on a second stream beside the next loop pass: a second set of `pre` and `coda` graphs with static inputs, attention tables, a memory pool and a capture stream of its own (the step's first preludes and last codas, beside no pass, replay the main stream's; so do the steps of batches that run on one stream, [by their depths](loop_depth.md#mixed-stage-steps-depth_schedule)). The two streams contend for the SMs: most kernels of both (the GEMMs, the MoE's expert GEMMs, the decode attention) are sized to fill the GPU alone, one large CTA per SM, and wait for the other stream's resident CTAs ([measured](loop_depth.md#mixed-stage-steps-depth_schedule)). `stage_side_sms` captures the side graphs on a green context of that many SMs, which leaves the rest of the GPU to the loop pass, with the same values. By default that is 65% of the SMs. The side graphs' kernels know those SMs: a cooperative launch whose programs would not all fit them at once (the TRT-LLM-gen MoE's fused routing: a program per token, 3 per SM in these graphs) takes the kernels' non-cooperative path instead (three launches), with the same values (on 8 or 16 SMs the side stream's step otherwise never ended).

## Prefill graphs

Eager prefill of a short prompt is bound by the host launching layers × loops visits of kernels. A prefill is replayed from a graph when all of these hold:

- it is a single request;
- the prompt is fresh (no cached prefix) and fits in one chunk;
- the prompt is at most 4096 tokens.

The prompt is padded to the next bucket (every 64 tokens up to 1024, then 1536, 2048, 3072 or 4096 tokens), with one graph per (bucket, depth). Until round 9 the buckets below 1024 were 64, 128, 256, 384, 512, 640, 768 and 896: with prompts of 256–1024 tokens 9.2% of the tokens the prompts' graphs computed were padding, 5.3% with a bucket every 64 tokens (H200, Nanbeige4.2-3B, 512 prompts at 16 per second with mixed steps: TTFT p99 64.9–67.4 → 63.8–64.6 ms, ITL p99 22.8–23.5 → 22.1 ms, end to end −1 to −2%; Dory TTFT p99 65.7 → 63.1 ms). Inkling 2 Mini keeps those coarser buckets (`coarse_graph_buckets`): each of its graphs costs about 0.25 s to capture, and the 35 more graphs took its B200 start-up from 57 to 66 s for a level TTFT. The buckets a one-chunk prompt can reach (up to `chunked_prefill_size` and the context length) are captured at start-up for the default depth, and for every other depth a request may run where `cuda_graph_other_depths` holds ([decode graphs](#decode-graphs)); other depths on first use: a capture during serving stalls every running request (Inkling 2 Mini, 1024 tokens: 0.4–0.5 s). The padding tokens come after the prompt, so causal attention keeps them invisible to it, and they write KV only into the dummy slot. Only the last prompt token reaches the LM head, which runs outside the graph.

While requests decode, a prompt that arrives is prefilled on its own, also in a burst ([prompts that arrive while requests decode](kv_cache.md#chunked-prefill-and-retraction)), so each replays a graph instead of sharing an eager batch (B200, Inkling 2 Mini, 1024 tokens: 25 ms per replay, 64 ms for an eager batch of two).

**Side stream.** With `prefill_side_stream` (by default on for compute capability 10.0 or newer such as B200, off for older GPUs such as H200; [why](kv_cache.md#chunked-prefill-and-retraction)) such a prefill graph is replayed on a CUDA stream of its own while decode graphs replay on the main one. For that, the prefill graphs are captured on that stream and into their own memory pool (their intermediate tensors, and the cuBLAS workspace their GEMMs were captured with, are then not the decode graphs'), their attention kernels get scratch memory of their own (FlashInfer's workspace buffer; for the trtllm-gen kernels the workspace and the split-KV semaphores), and the batch of a side-stream prefill is assembled inside that stream's context. A prefill graph beside decode graphs gives the logits it gives alone, bit for bit: the GPU suite checks it for both attention backends, also with 32 decoding requests at contexts of 3000-4000 keys beside a 3000-4000-token prompt, where the kernels split the keys and use that scratch memory.

The `flashinfer`, `trtllm` and `rel_bias` backends support prefill graphs. Turn them off with `disable_prefill_graph=True`.

**Image rows.** For a model that takes images (Inkling 2 Mini) the prefill, mixed and chunk graphs read their image rows from a static buffer in the embedding step, `where(mask, image rows, embeddings)`: a replay whose prompt has images runs the vision encoder first (its own graphs, [Image inputs](multimodal.md#what-the-engine-does-with-an-image)) and writes the rows there; the first replay without images clears the mask. A text prompt's rows are its embeddings, bit for bit. A prompt with images behind a prefix-cache hit, whose prefill graph cannot take it, replays the mixed graph of its tokens with no decode rows instead of running eagerly ([mixed graphs](#mixed-graphs): so does a text prompt of a model whose eager prefill is launch-bound).

## Mixed graphs

A mixed graph replays a decode step that carries a prompt: the prompt's tokens padded to a prefill bucket, then one token of every decoding request, padded to a decode size, in one forward ([mixed steps](kv_cache.md#chunked-prefill-and-retraction): where they are used and what they cost).

- **Shapes.** One graph per (prefill bucket up to 1024 tokens, decode size 8 / 16 / 24 / 32 / 48 / 64 / 96 / 128 up to `prefill_mixed_max_running` (128 for a model that takes images) and `cuda_graph_max_bs`, depth); the decode sizes above `prefill_mixed_max_running`, which only prompts with images and a launch-bound model's prompts behind a cache hit ride beside, take the coarser buckets 64, 128, 256, 384, 512, 640, 768, 896 and 1024 only: 64 graphs at the default bounds (72 for Inkling 2 Mini with its vision tower, all on the coarser buckets), captured at start-up into the decode graphs' pool where mixed steps can be used (`prefill_mixed_step`). 56 graphs took 12 s on H200 for Dory and 19 s on B200 for Inkling 2 Mini. The LM head runs inside the graph, on the prompt's last token and the decode rows, into one logits buffer shared by all mixed graphs.
- **The prompt's rows read a prefix.** Positions, index tables and the bucket's padding sit behind whatever the prompt already has in the KV cache, so a prompt can ride in several consecutive steps, a chunk in each. With no decoding request left, the graph of the smallest decode size replays with every decode row padded: the prompt goes on in the pipeline instead of through an eager prefill behind a prefix.
- **A prompt behind a prefix-cache hit** in a forward of its own (a slot) replays the mixed graph of its tokens the same way, with every decode row padded, where its eager forward would wait for the host: a prompt with images, and every prompt of a model whose eager prefill is launch-bound (`prefill_launch_bound`: Inkling 2 Mini, about 60 ms of launches on B200 whatever the prompt). Every chat prompt hits the cache on the chat template's opening (14 tokens for Inkling), so without this a chat prompt took that eager forward; such prompts also ride in mixed steps as fresh prompts do, beside as many decoding requests as the mixed graphs take and while the mixed step costs no more than the slot and the decode step it replaces ([mixed steps](kv_cache.md#chunked-prefill-and-retraction)). The graph's kernels are not the eager forward's (its prompt rows are a bucket's, its decode rows padding), so the outputs are within the bf16 envelope, not bit for bit.
- **Attention.** Two ways, the faster one per backend and GPU (`SIMPLELOOP_MIXED_ATTN` overrides it): `split` runs the prefill kernel on the prompt's rows and the decode kernel on the others; `ragged` runs one prefill-kernel call over 1 + m sequences. What the prompt pays for the decode rows, Dory with 600-token contexts, ms:

    | Backend, GPU | 8 rows | 24 rows | 64 rows | 96 rows | default |
    |---|---|---|---|---|---|
    | `trtllm`, B200: split / ragged | 0.8–1.7 / 0.5–2.0 | 1.4–1.8 / 1.6–3.0 | 2.4–3.4 / 3.8–8.3 | 3.4–4.4 / 6.0–11.4 | split |
    | `flashinfer`, B200: split / ragged | 1.4–1.7 / 0.2–1.0 | 2.0–2.5 / 0.9–1.3 | – / 2.6–3.2 | | ragged |
    | `flashinfer`, H200: split / ragged | | 2.3–3.9 / 4.2–5.8 | 4.9–6.5 (72 rows) / 17.3–19.8 | 5.3–7.4 / 23.6–26.8 | split |

    The trtllm-gen context kernel pays per one-token sequence, and so does FlashInfer's prefill kernel on H200 (at 72–96 rows the one-call step is slower than the prefill and the decode step together). The `rel_bias` backend (Inkling 2 Mini) runs split.
- **Capture.** Each mixed graph's warm-up forward runs on the current stream, not on the capture stream (as do those of every other graph, also one captured on first use while serving, such as a decode graph of another depth). On H200 one eager kernel launched on a stream other than the default one, once the decode and prefill graphs exist, puts the CUDA context into a state in which every later kernel launch starts about 0.2 µs later, on every stream and inside graphs too, for the rest of the process: about 800 launches make a Dory decode step 0.25–0.3 ms (3–5%) slower. Warm-ups on the capture stream did that, and so did the first-use timing of the [small-M GEMMs](#small-m-gemms) of the LM head's new row counts, which now warms up on the current stream as well. That is what capturing mixed graphs used to cost the decode steps on H200 (decode graph of 64 rows on dummy rows: 5.50 ms without mixed graphs, 5.76–5.81 with them before, 5.53 now).
- **Timing.** Where mixed steps or the side stream are used, every decode size, prefill bucket and mixed graph is replayed three times on dummy rows at start-up (`timed N graphs` in the log; under 4 s). The scheduler decides from these times, and from the decode steps it measures while serving, whether a prompt rides, in how many chunks, and when a decode step waits for a side-stream prefill.
- **Memory.** FlashInfer keeps a planning workspace per captured shape (8 MB on the device and 8 MB of pinned host memory for each mixed graph and KV group).
- `prefill_mixed_step=False` captures none of them; speculative decoding, `disable_overlap_schedule` and `enable_mixed_chunk` do not use them either. With a layer split or tensor parallelism they are captured only with `prefill_mixed_step=True`: a mixed graph is then a chain of graphs over the devices, or a graph per rank, as the other graphs are ([Multiple GPUs](multi_gpu.md)).

## Chunk graphs

A chunk graph replays a prefill forward of several requests, or of one request behind KV already in the cache (a later chunk of a long prompt, a prefix-cache hit): the forwards that would otherwise run eagerly, kernel by kernel. `prefill_chunk_graph` turns them on. By default they are on:

- with tensor parallelism over more than two ranks, where an eager forward waits for the host ([Multiple GPUs](multi_gpu.md#tensor-parallelism)): one process launches every rank's kernels, the ranks taking turns at each all-reduce, and IQuest-40B's eager prefill of 16 prompts of 1024 tokens spent 85% (TP=8) and 90% (TP=4) of its forwards' time in the rank threads' host work;
- on one GPU for a model whose eager prefill is bound by its own launches (`LoopCausalLM.prefill_launch_bound`): Inkling 2 Mini launches about 25 kernels per layer visit over 48 visits, and an eager forward of up to a few thousand tokens takes 63–78 ms on B200 whatever its size (57–62 ms up to 1024 tokens on H200). An offline batch of several short prompts, or a slot of several prompts behind a cache hit, is such a forward. B200, the same process, eager → chunk graph: 2 prompts of 128 tokens 67.6 → 10.7 ms, 8 × 256 73.9 → 29.4 ms, 4 × 1024 77.7 → 50.1 ms, 8 COCO photos' chat prompts (with the vision encoder) 77.0 → 40.4 ms.

- **Shapes.** One graph per (token bucket, request bucket, depth): tokens 1024, 2048, 4096, 8192 and 16384 up to `chunked_prefill_size` (which is always a bucket), requests 1, 4, 16 and 64 up to `max_running_requests`. A batch of t tokens and k requests replays the smallest graph with at least t tokens and k requests: its tokens first, then padding tokens, then requests without tokens. The LM head runs inside the graph, on each request's last token, into one logits buffer shared by all chunk graphs.
- **A launch-bound model** gets smaller token buckets (256 and 512 too), and only as large as the GPU computes in less time than an eager forward's launches take: 4096 tokens on B200 (compute capability 10), 1024 elsewhere (H200). Beyond that an eager forward waits for the device, not for the host, and a graph only adds its bucket's padding: on B200, 8 × 1024 tokens took 93.2 ms as a graph against 93.6 eagerly, and 6000 tokens padded to 8192 took 94.2 ms against 71.5; on H200 an eager forward takes 57–62 ms up to 1024 tokens (graphs 18.3 ms at 256 tokens, 43.9 at 1024), and 2048 tokens took 73.5 ms as a graph against 75.8 eagerly, 1600 padded to 2048 75.3 against 65.0. Its request buckets include the running bound below 64 (32 prompts at a bound of 32).
- **Padding.** On the `trtllm` backend the padding tokens sit at position 0 in the reserved KV slot and no request's query covers them. On the `rel_bias` backend (Inkling 2 Mini) they form one more request on the reserved request row (positions 0, 1, …, KV and conv states in the reserved slot), so that every row of the forward is a query of some request and holds finite values: Inkling's MoE routes every row.
- **Attention.** The backend's prefill kernels over static tables whose request count and query bound the capture fixes, rewritten before every replay. trtllm: the context kernel at the graph's request count and query bound; the larger grid's extra CTAs have no work, and they cost about 15 µs per call at IQuest's TP=4 heads for 8 requests of 1024 tokens (37 against 52 µs; 240 calls per forward). rel_bias: each window's index table holds the bucket's tokens and 16384 more rows (what the requests have cached: a prefix-cache hit, earlier chunks of a long prompt); the kernels copy only the rows in use (and 128 zero rows after them, what a key block reads past the last request's keys) and take their programs from a map of (request, query block) pairs, the longest first. A grid of every request × the bucket's query blocks was mostly programs without work: 8 × 1024 tokens in an 8192-token graph of 16 requests took 100.8 ms against 92.8 eagerly, 64 × 128 tokens 120.6 against 93.3 (93.2 and 92.1 with the map).
- **State slots** (Inkling's short convolutions) read the inputs of the same forward's earlier tokens from its rows, by each token's index within its request: a static buffer, rewritten before every replay (`ForwardBatch.ext_offsets`).
- **Exactness.** Where a batch fills its token bucket the outputs are the eager engine's, bit for bit: tested on one GPU and on two tensor-parallel ranks (trtllm), and for Inkling 2 Mini on one GPU (the tests' small checkpoint in fp32, two expert precisions; the released checkpoint in bf16 on B200 and H200: 2 to 64 requests in buckets of 256 to 8192 tokens, every logit equal). A padded batch runs its kernels at the bucket's token count, and some choose by it (cuBLAS's GEMM algorithms, Inkling's fused conv + AttnRes kernel from 512 tokens, the MoE's tiles): within the engine's bf16 envelope. On the released Inkling checkpoint (B200, prompts of random tokens) five of eight padded batches moved the first token's logits, by up to 0.1–1.1 (any last-bit change moves this model's outputs as much: [Checkpoint-precision experts](expert_precision.md#accuracy)), three left them equal; the same batches padded eagerly with a filler request up to the bucket's size gave the graph's logits in two of three cases on B200 (the third 0.095 apart) and in all three on H200: what differs is the token count the kernels see.
- **Capture.** At start-up for the default depth, after every other graph, into the decode graphs' pool, with one eager warm-up per token bucket: 16 graphs for IQuest-40B (chunks of 8192 tokens), captured in 6.5 s at TP=4 and 14.2 s at TP=8 (of start-ups of about 86 and 143 s, against 80 and 124 s without them); 20 graphs for Inkling 2 Mini on B200 (5 token buckets × 4 request buckets) in 2.1 s, which hold 2.0 GB more of the pool (the start-up 63.6–64.6 s against 62.6 s without them; the KV pool, sized before the captures, is the same). Seven request buckets (28 graphs) took 10.1 and 21.6 s for IQuest's prefill: an empty request costs the context kernel only a few CTAs without work. Capturing on first use would move those seconds from the start-up into a running server, as a stall per new shape (an eager forward and a capture each; not measured).
- With the `trtllm` and `rel_bias` backends; not with a layer split (its graphs are chains over the devices) or speculative decoding. Batches of mixed depths and batches that want every token's logits run eagerly.

## Overlap scheduling

Decode step N+1 is built and launched before step N is read back:

- The sampled ids stay on the device.
- A stop token is noticed one step late, and the extra step is discarded. Finishing by length is known in advance.
- Every host-to-device copy on this path is pinned and non-blocking (`utils/device.py`); `torch.tensor(..., device="cuda")` would synchronize the stream.
- Prefill, retraction and speculative steps use the serial path, with two exceptions. An [interleaved prefill](kv_cache.md#chunked-prefill-and-retraction) is launched behind the decode step in flight, and the next decode step behind it, each before the other is read back. A backlog's prefill forwards (an offline batch, a refill larger than one forward) are launched back to back, each before the previous one is read back: batch assembly and the launch of a forward's kernels then overlap the previous forward on the device. A [mixed step](#mixed-graphs) is a step of the pipeline like any other.
- **Late commit** (`decode_late_commit`, default on). Launching step N+1 as soon as step N-1 is read back means two steps are committed whenever a prompt arrives. With a caller that hands over arrivals while a step is waited for (`Scheduler.arrival_hook`), step N+1 is launched only when step N is about to end: the scheduler keeps each graph size's measured step time and launches that long after the step started, less the host time of a launch (measured, times 1.5), 0.2 ms and 3% of the step. Until then it polls the hook every 20 µs. A step that ends before its successor is launched leaves the device idle for the launch; its estimate then shrinks by 10% (B200, Dory, real text: 2 of 19386 held commits).

Turn it off with `disable_overlap_schedule=True`.

## Fused kernels and PDL

On CUDA, norms, RoPE, activations, KV writes and model-specific ops run as fused FlashInfer and Triton kernels that reproduce the reference's intermediate roundings. `disable_fused_kernels=True` switches back to the PyTorch reference ops. Training and CPU always use the reference ops.

A model with sandwich norms (Ouro: a norm after every attention and every MLP, then the residual add and the next
norm) runs "RMSNorm, add, RMSNorm" twice per layer visit. For up to 32 rows that is one Triton kernel
(`kernels/triton_ops.rms_add_rms`) instead of FlashInfer's two, with their operations and roundings (the row sums are
taken in another order). At decode sizes a launch costs about as much as the norm itself: B200, Ouro-2.6B, a
verification graph over 16 rows 7.95 → 7.61 ms and a decode graph of 16 rows 8.08 → 7.71 ms. From 64 rows on
FlashInfer's kernels, which take four rows per CTA, are faster (256 rows: 12.5 against 14.1 ms), so bigger batches keep
them. `SIMPLELOOP_SANDWICH_NORM=0` turns the kernel off.

On sm_90 and newer, the kernels are chained with programmatic dependent launch (PDL):

- Our Triton kernels wait on the previous grid and release the next one early.
- FlashInfer's norms, activations and attention use PDL by default.

## Small-M GEMMs

For decode-size bf16 GEMMs (M ≤ 32), the engine uses the fastest accurate one of cuBLAS and FlashInfer's PDL low-M kernels:

- on Blackwell: CuTe DSL direct and split-K, and TGV;
- on Hopper: TinyGEMM.

Each candidate is timed once per (M, N, K) inside a CUDA graph, captured on a stream kept for the timings after two eager runs on the current stream (eager kernels on another stream would slow every later kernel launch on H200, see [mixed graphs](#mixed-graphs)). A one-device engine with CUDA graphs times shapes in the warm-up runs before a capture only, not in the eager forwards of serving (below; speculative decoding's eager verifications do time theirs); the other engines time a shape when they first meet it. A candidate must also match the fp32 product as closely as cuBLAS does; split-K over a long K can lose accuracy, as with IQuest's K = 27648 at M ≥ 16. In measurements the low-M kernels were up to 6× faster than cuBLAS at M = 1 for narrow layers but slower for wide ones at M ≥ 16, which is why the choice is made per shape. They are not timed from 24 rows for layers of 5120 or more outputs, nor from 16 rows for 32768 or more (LM heads): in the kernel cache's records of every benchmarked model on B200 and H200 none was faster than the best cuBLAS kernel there, while they won at 16 rows up to 27648 outputs and at 24–32 rows up to 4096; timing one builds a CuTe DSL kernel for the shape (about 0.5 s on B200). `SIMPLELOOP_SMALL_M_GEMM=0` keeps every GEMM on cuBLAS.

cuBLAS has more than one algorithm per shape, and its default heuristic does not always pick the fastest at decode sizes with weights read from HBM. On compute capability 10.0 or newer (B200), GEMMs of 16 to 256 rows therefore get one more candidate, held to cuBLAS's default's accuracy (`SIMPLELOOP_CUBLASLT_ALGOS=1` / `0`: on every GPU / never): PyTorch's TunableOp times cuBLASLt's heuristic candidates for the shape (with a rotating buffer, so the operands come from HBM; 20 timed calls each after its screening passes, which pick as fast a kernel as its default 100 in a third of the time), and its pick competes with the others (a pick that is cuBLAS's own algorithm is the cuBLAS candidate itself and is not timed again). Every candidate is then timed with the weight read from HBM, from several copies in turn, as a decode step reads it. TunableOp is switched on only around these calls and writes no results file (the kernel cache hands it its saved picks, below), and prefill GEMMs keep cuBLAS's default (with every GEMM tuned, TunableOp's picks made B200 prefill 2–5% slower: at the power cap other kernels win than in its timing loop). On B200 (cold weights, µs per call): Nanbeige's LM head at M = 64 175 → 156, IQuest-40B's gate_up at M = 16 96 → 82. In the engine: Nanbeige decode +3–4% at batch 1, 16 and 64 and +4.6% offline with real text (decode at 255 running), Dory +2.5% at 64. The timing added 3–6 s to the first start of an engine with graphs up to batch 64 and 8–9 s up to batch 256 (B200: 36–37 s against 28–29 s before it), until round 5 took out what was timed for nothing: TunableOp's tuning cut to 20 timed calls per candidate, FlashInfer's low-M kernels not timed for wide layers (above), the LM-head warm-up's 25 row counts that no decode graph has (below), and a bare graph capture for each timing (`torch.cuda.graph` empties the allocator's caches before every capture). B200, same node, graphs up to batch 256: Nanbeige's first start 25.2–26.0 s, Dory's 25.6–28.1 s (36.1–37.6 and 36.2–36.5 before, 27.7 and 28.9–29.8 before the cuBLASLt candidate), later starts and decode at batch 16 and 64 level; the kernel cache below keeps the picks, with TunableOp's result row for each, and a later start hands those rows back to TunableOp instead of timing again (TunableOp itself keeps its picks in memory only): on B200 with graphs up to batch 64, Nanbeige's later starts 14.1 s instead of 20.5 (31 shapes no longer timed again), Dory's 14.5 instead of 16.4, and every start of a machine runs the same cuBLASLt algorithms (timed again at each start, four of Dory's eight picks changed algorithm from one start to the next). On H200 the same rule made Nanbeige's decode 2.6% slower at batch 1 and 16 and IQuest's no faster than the choice timed with the weight in L2, so it is off there by default. A process with a multi-device engine (layer split, tensor parallelism) keeps the choice without it, and times new shapes at first use, as the multi-GPU paths were validated (the listed algorithms below, which give cuBLAS's bits, still apply).

Where the per-shape choice is cuBLAS, a few decode shapes run another cuBLASLt algorithm measured faster for them with
the weight read from HBM (`kernels/gemm.DECODE_ALGOS`, per GPU model and cuBLASLt version): on H200, IQuest-40B's
gate_up at 16 rows (140.6 → 136.0 µs; a 128 × 16 tile against the default's 256 × 16, neither splitting K, so the
bits are the default's), Nanbeige4.2-3B's gate_up and down at 16 rows (37.2 → 34.3 and 22.5 → 21.8 µs; the
Triton decode GEMM below takes these three first); on B200, Nanbeige4.2-3B's gate_up at 64 rows (23.1 → 22.7 µs, 80 × 64 against 168 × 64),
whose cuBLASLt candidate above wins or loses the 5% margin from one timing to the next; on B200, 40 shapes of
Nanbeige4.2-3B's and Dory-4B's products at 48–256 rows (built by hand as below, each timed against cuBLAS's default
and against TunableOp's pick, which keeps the default where the heuristic's best misses its 5% margin, then kept
only where the decode step gained: Nanbeige's gate_up at 96–128 rows 24.9–26.6 → 23.7–23.9 µs, its qkv at 152–208
rows 11.5–13.6 → 11.1–11.8, Dory's g_proj at 200 9.1 → 7.0; same node: Nanbeige decode at batch 96–200 +1.2–1.4%,
level at 64 and 256 and offline, Dory's at batch 168–256 +0.8–1.0% and offline +0.3–0.6%; Dory's o_proj, 5–15% faster
alone at 56–192 rows, made batch 104–160 0.2–0.9% slower and is left out there; it is listed at 200–224 rows); these and Nanbeige's 64-row gate_up take their entry without the per-shape timing (`gemm.UNTIMED`),
the other entries only where that timing keeps cuBLAS; on B200, IQuest-40B's rank
shapes with tensor parallelism (TP=2 and TP=4, 111 shapes at the decode graphs' row counts: gate_up at TP=2 46.4 →
42.6 µs at 32 rows, 58.1 → 49.7 at 128, 67.1 → 54.6 at 192); and 16 TP=2 entries built by hand beyond the heuristic's eight candidates (every tile, custom option and cluster shape of cuBLASLt's algorithm 66 for the shape, about 9000, each compared with cuBLAS's product bit for bit): gate_up at 256 rows 69.0 → 57.0 µs (the default's own 192 × 128 tile with a 1 × 2 cluster instead of 2 × 1), at 80–128 rows 48–51 → 46–47 (192 × 64), down at 96–128 rows 31–32 → 29–30 (splitting K by 2 as the default does there) and at 208–224 rows 37–40 → 33–35; IQuest TP=2 decode at batch 128 / 256 +2.4 / +5.5% (two jobs on one node, alternating twice in each). The first product of each shape is compared with cuBLAS's
and the default kept where they differ; `SIMPLELOOP_DECODE_ALGOS=0` keeps the default. A process with a multi-device
engine takes these too, at every row count up to 256 (its other GEMMs above 32 rows run cuBLAS's default): the bits
are cuBLAS's. Where cuBLAS's default splits K at a decode size (IQuest TP=2: `down_proj` below 168 rows), no
algorithm without split K gives its bits; those that split K by the same factor and reduce fp32 partials after it do,
whatever their tile, and are listed where faster (a few shapes; they need the workspace, so not where a device's
streams overlap).

On H200 every cuBLASLt plan takes a 4-byte workspace, which cuBLASLt clears with a memset before each product: in a
decode step that ate most of what faster algorithms gained (IQuest's qkv, o_proj and down and Nanbeige's 64-row
shapes, 2-5% faster alone, left the step level or slower). There the decode products run a Triton GEMM instead
(`kernels/decode_gemm.py`, the shapes and configurations in `decode_gemm.TABLE`): each output accumulates over K in
one fp32 chain of Hopper's tensor-core steps (wgmma), K in order, as cuBLAS's kernels do, which gave cuBLAS's bits
in every configuration measured; where cuBLAS's default splits K (Nanbeige's o_proj and down: 2, IQuest-40B's down:
3) the kernel splits K by the same factor and the last program of each column block sums the fp32 partials in split
order, as cuBLAS's reduction does (without the default's factor the bits differ in 0.4-3% of the outputs). It is
launched with PDL: its programs start while the norm or SiLU before them still runs, prefetch the first 256 columns
of their weight rows into the L2 (weights are static) and only then wait for that kernel's output. A shape runs it
only once its first product (the eager warm-up before a capture) equals cuBLAS's bit for bit, and a split-K
configuration (which needs a workspace) not where a device's streams overlap. Decode step on H200 (ms, same node):
Nanbeige4.2-3B 5.87 → 5.37 at batch 16, 8.87 → 8.68 at 64; IQuest-40B 47.5 → 46.1 at 16, 53.1 → 51.2 at 32 (with
round 15's sm_90 PDL ports of the norm, rope and SiLU kernels). `SIMPLELOOP_TRITON_DECODE_GEMM=0` keeps cuBLAS.

The decode graphs' batch sizes are timed at start-up, in the eager warm-up before each capture. In a one-device engine with CUDA graphs, a GEMM shape still new in an eager prefill forward, or in an eager decode or stage step (a batch past the graphs), runs cuBLAS instead of being timed (`ModelRunner.eager_gemms`; an engine without graphs times every shape at first use, as before: its decode steps are eager). A batch of mixed depths past `cuda_graph_max_bs` meets row counts of any size: timed while serving, 512 requests at depths 1–5 ran a B200 out of memory (TML). A prefill forward computes the logits of M = its request count, any value up to 32, and timing a shape takes 0.1–0.2 s on B200 while every running request waits. A prompt behind a prefix-cache hit has as many rows in its layers' GEMMs as it has new tokens, and those timings (the candidates time copies of the weight) beside the KV pool ran engines out of memory: Inkling 2 Mini with chat prompts at 4 requests/s before its [chunk graphs](#chunk-graphs) and mixed graphs took such prompts, Dory after 250 prompts behind cached prefixes (B200; untimed, such a prompt takes 0.05 s instead of 0.2–1.4). An offline run with variable lengths met five new request counts in its refills that way (B200, Dory, 1024 requests: 0.76 s of a 16.4 s run, the run 3.4% slower), and one GEMM per forward of thousands of tokens gains nothing measurable from a faster kernel. Engines whose eager forwards do time new shapes (without CUDA graphs, on several devices, or with speculative decoding's eager verification) choose the LM head's kernel for every M from 1 to 32 before the captures instead.

The choices are kept across starts in the [kernel cache](../design/autotuning.md#the-kernel-cache) (`SIMPLELOOP_CACHE_DIR`), per GPU, driver and library versions: the timing costs 0.05–0.5 s per shape on B200 (most of it building CuTe DSL kernels below 33 rows), 175–210 shapes per start-up with graphs up to batch 256 (13 s), and a later start takes the kernels from the file.

## Prefill GEMM algorithms

Prefill-sized GEMMs (4096 rows or more, `SIMPLELOOP_PREFILL_ALGOS_MIN_M`) run cuBLAS's default algorithm, except for
weight shapes where another cuBLASLt algorithm was measured faster on the GPU (`kernels/gemm.PREFILL_ALGOS`, per GPU
model and cuBLASLt version). Each product of a model's prefill was timed in loops of a second at the GPU's power cap
(the state a long prefill runs in), every candidate of cuBLASLt's heuristic (for Dory-4B every tile and cluster
shape cuBLASLt builds without splitting K, 504 per product) against the default in one process (µs per product of
the model's prefill forward: 8192 rows; B200 Nanbeige4.2-3B 16384):

| GPU | Model | Product (N × K) | Default | Taken |
|---|---|---|---|---|
| H200 | Nanbeige4.2-3B | qkv 8192 × 3072 | 696 | 650 |
| H200 | Nanbeige4.2-3B | gate_up 21504 × 3072 | 1784 | 1701 |
| H200 | Nanbeige4.2-3B | down 3072 × 10752 | 878 | 868 |
| H200 | IQuest-40B | o_proj 5120 × 5120 | 706 | 698 |
| H200 | IQuest-40B | gate_up 55296 × 5120 | 7483 | 7419 |
| H200 | IQuest-40B | down 5120 × 27648 | 3752 | 3681 |
| B200 | Nanbeige4.2-3B | o_proj 3072 × 6144 | 465 | 457 |
| B200 | Nanbeige4.2-3B | down 3072 × 10752 | 824 | 790 |
| B200 | Dory-4B | o_proj 2560 × 4096 | 136 | 132 |
| B200 | Dory-4B | down 2560 × 7168 | 244 | 232 |

On B200 cuBLAS's default was the fastest for IQuest-40B's products of 8192 rows (within 3% of every hand-built
configuration). None of these algorithms splits K: every
algorithm that does not accumulates each output over K in the same order, so its bits are the default's (all 128
candidates of those sweeps, and the 504 hand-built configurations of each Dory product, were bit-identical to it).
The engine still compares the first product of each shape with cuBLAS's and keeps the default where they differ.

Products of a single prompt's forward, between the decode sizes and 4096 rows, are listed per row count instead
(`kernels/gemm.BUCKET_ALGOS`): the row count of a prefill graph's bucket, which every prompt padded to it runs. In
that range cuBLAS's default changes its tile with the row count and, below about 1000 rows, splits K, so an algorithm
is listed only at the row counts where it was measured faster with the default's bits (sweep over 256-6144 rows):

| GPU | Model | Rows | Product (N × K) | Default | Taken |
|---|---|---|---|---|---|
| B200 | IQuest-40B | 1024 | qkv 7168 × 5120 | 63.8 | 60.7 |
| B200 | IQuest-40B | 1024 | o_proj 5120 × 5120 | 42.7 | 41.4 |
| B200 | IQuest-40B | 1024 | gate_up 55296 × 5120 | 441.6 | 434.3 |
| B200 | IQuest-40B | 1024 | down 5120 × 27648 | 239.8 | 229.4 |
| B200 | Nanbeige4.2-3B | 1024 / 2048 | down 3072 × 10752 | 58.6 / 118.8 | 55.5 / 112.3 |
| B200 | Nanbeige4.2-3B | 1024 / 2048 | o_proj 3072 × 6144 | 31.3 / 62.0 | 28.0 / 58.9 |
| B200 | Nanbeige4.2-3B | 832 / 896 | gate_up 21504 × 3072 | 116.2 / 117.4 | 100.0 / 103.5 |
| B200 | Nanbeige4.2-3B | 384 / 704 / 768 | gate_up 21504 × 3072 | 53.1 / 88.7 / 89.9 | 46.5 / 81.1 / 84.1 |
| B200 | Nanbeige4.2-3B | 576 / 896 | qkv 8192 × 3072 | 25.1 / 38.0 | 23.2 / 36.7 |
| B200 | Nanbeige4.2-3B | 512 | down 3072 × 10752 | 31.5 | 30.4 |
| B200 | Dory-4B | 512 / 1024 | qkv 6144 × 2560 | 13.7 / 25.9 | 12.9 / 23.9 |
| B200 | Dory-4B | 384 / 512 / 576 / 768 / 832 | gate_up 14336 × 2560 | 28.3 / 32.6 / 39.8 / 48.0 / 55.9 | 25.9 / 31.8 / 36.2 / 46.5 / 53.8 |
| B200 | Dory-4B | 448 | down 2560 × 7168 | 20.5 | 18.1 |
| B200 | Dory-4B | 448 | o_proj 2560 × 4096 | 12.5 | 11.1 |
| B200 | Dory-4B | 576 / 704 / 768 | g_proj 4096 × 2560 | 11.6 / 13.7 / 14.0 | 11.1 / 12.8 / 12.9 |
| H200 | IQuest-40B | 1024 | qkv 7168 × 5120 | 135.5 | 130.3 |
| H200 | IQuest-40B | 1024 | o_proj 5120 × 5120 | 90.1 | 87.8 |
| H200 | IQuest-40B | 1024 | gate_up 55296 × 5120 | 994.6 | 955.2 |
| H200 | IQuest-40B | 1024 | down 5120 × 27648 | 473.3 | 459.6 |

These timings at the power cap do not always hold in a prompt's graph, where the GPU is not throttled: each B200
entry for Nanbeige and Dory was kept only where the graph of its bucket got faster on its critical path (per kernel,
two rounds against the tree without them, same node). Round 16, at 512–2048 rows: Nanbeige 11.48 → 11.37 ms at 1024
rows, 22.1–22.6 → 21.9 at 2048, 10.70 → 10.56 at 832, 10.88 → 10.72 at 896; Dory 10.72 → 10.65 at 1024, 6.79 → 6.70
at 512. Round 17, every other bucket of 256–1024 rows: Nanbeige 6.03 → 5.91 at 384, 6.96 → 6.93 at 512, 7.30 → 7.23
at 576, 8.89 → 8.68 at 704, 9.07 → 8.96 at 768, 10.66–10.76 → 10.64–10.69 at 896; Dory 6.03 → 5.80 at 384,
6.72 → 6.55 at 448, 6.70 → 6.53 at 512 (gate_up beside round 16's qkv), 7.35 → 7.16 at 576, 8.57 → 8.48 at 704,
8.75 → 8.60 at 768, 9.60 → 9.33 at 832. Not listed: the gate_up winners at 1024 rows (2% faster at the power cap, 12%
slower in the graph), Nanbeige's o_proj winners at 320 and 832 rows, its products at 448 rows and down at 704 / 768,
and Dory's qkv at 320 / 640 rows and gate_up at 448 (level or slower in the graph). At 832 and 896 rows Nanbeige's
gate_up is 4% slower in the graph but the kernels around it run faster.

On H200 such timings at the power cap depend on their order (a second sweep ranked three of the four slower than the
default); the engine decided: IQuest-40B's one-prompt prefill of 1024 tokens (one graph of that bucket) 3,616 →
3,724 tok/s with them (two runs each, same node; vLLM 0.34 3,610).

H200's entries for Nanbeige4.2-3B and Dory-4B (round 18) were chosen in the graph itself, at every bucket of a single
prompt's prefill graph (320–1024 rows) and, for Nanbeige, every mixed graph (a prompt's bucket plus 8–32 decoding
requests, the steps H200 runs instead of a side stream). Single-product timings, unthrottled or at the power cap, did
not predict a graph's time (they moved by about 5% between jobs, and most of their winners were level or slower in
the graph), so every bit-equal candidate they ranked near the top (cuBLASLt's heuristic and hand-built configurations
from each tile it offers, several per product and row count) was timed in its graph: one engine captures the graph
again with the candidate listed and replays it in turn with the start-up graph and a control (the start-up graph
captured again), isolated and back to back. That found the winners but flattered some of them: replayed back to
back on its own, near the power cap, a graph can be slower with an algorithm that won among other graphs. A graph's
winners are listed only where the tree's start-up graph beat the tree without them in separate engines, alternating
four times, in every round, isolated and back to back (ms, isolated):

| Model | Graph (rows) | Products listed | Without | With |
|---|---|---|---|---|
| Nanbeige4.2-3B | prefill 320 | o_proj, down | 8.71 | 8.25 |
| Nanbeige4.2-3B | prefill 576 | gate_up | 14.08 | 13.63 |
| Nanbeige4.2-3B | mixed 384 + 8 (392) | down | 10.21 | 9.96 |
| Nanbeige4.2-3B | mixed 384 + 16 (400) | o_proj, down | 10.41 | 10.11 |
| Nanbeige4.2-3B | mixed 384 + 32 (416) | o_proj | 11.48 | 10.87 |
| Dory-4B | prefill 320 | qkv, o_proj, down | 8.76 | 8.39 |
| Dory-4B | prefill 448 | qkv, gate_up, down | 11.86 | 11.47 |

Not listed: Nanbeige's winners at 768 rows (all four products; 2% faster among other graphs, 3.5–5.6% slower on
their own), at 832 (1.2% faster isolated, 1.7% slower back to back), at 448, 896 and 1024 + 32 (faster isolated, not
in every back-to-back round), at 640 + 32 and 768 + 32, and Dory's at 512, 640, 832 and 1024 (level). At the other
row counts no candidate made its graph faster, among them all of Nanbeige's mixed graphs of 16 and 24 decoding
requests but 384 + 16: there cuBLAS's default was the best of the configurations tried. In serving, the entries
left every cell of both models within its run-to-run spread of the tree without them (same node, alternating;
offline within 0.3%). Nanbeige's online variable-length TTFT p99 was 66.0 ms with them and 66.8 without (mean of
four rounds; SGLang 0.5.23 69.1).

Each is taken for its row count after its first product (the eager warm-up before the bucket's graph capture) equals
cuBLAS's bit for bit. `SIMPLELOOP_PREFILL_ALGOS=0` keeps the default everywhere.
The cuBLASLt products (these, the listed decode shapes and final-layer pruning) share one workspace per device. On a
device whose engine replays prefill graphs on a side stream beside its decode graphs (`prefill_side_stream`, on by
default on B200), an algorithm that needs a workspace is not taken there, so two streams never use it at once; B200's
listed algorithms need none (H200's take 4 bytes, and H200 runs no side stream by default).

## Final-layer pruning

A prefill forward needs the logits of one row per request, its last token. The last layer of the final loop
computes its output projection, MLP and residual for every token, and nothing reads those rows: the K/V they would
feed were written by that layer's attention. So in prefill forwards of at least 2048 tokens
(`SIMPLELOOP_PRUNE_MIN_TOKENS`) that compute last-token logits only, the engine runs that layer's attention on every
token and the rest on the kept rows only (`model_executor/prune.py`):

| Model | Run on the kept rows only | Prefill GEMM work skipped |
|---|---|---|
| Nanbeige4.2-3B | last layer's o_proj, post-attention norm, MLP, residual; final norm | ~1.9% (two passes of 22 layers) |
| Dory-4B | last attention block's output gate, gated norm, o_proj, slerp residual; the MLP blocks after it | ~1.5% |
| IQuest-40B | last layer's o_proj, post-attention norm, MLP, residual; final norm | ~0.6% (two passes of 80 layers) |

The kept rows get the bits of the full forward. cuBLAS does not split K at prefill sizes, so the rows of its product
are those of any tiled cuBLASLt algorithm that does not split K either; the kept rows' products run the tiled
algorithm cuBLASLt's heuristic picks for 4096 rows (`kernels/cublaslt.py`). Not the heuristic's pick for the kept
row count: at one row it picks a GEMV-like algorithm that sums over K in another order. FlashInfer's norms and
activation, and Dory's Triton kernels, compute each row the same way at any row count. The engine checks all of
this for the model's shapes at start-up (GEMMs in forwards of `SIMPLELOOP_PRUNE_MIN_TOKENS`, `chunked_prefill_size`, 8192 and 16384 tokens with 1, 7,
40 and 129 kept rows; norms and row kernels on 7 rows;
`Engine.settings["prune_final_layer"]`) and prunes only where every comparison is bit-equal. Forwards with
multimodal rows, per-row exits or requests of different depths keep the full layer, as do prefill graphs and
multi-device engines. `SIMPLELOOP_PRUNE_FINAL=0` turns it off.

Both measured in the engine against the tree without them, same node, prefill of 16 and 64 requests × 1024 tokens:
H200 Nanbeige4.2-3B +3.3–5.7% (about 1.7 points of it the pruning, the rest the algorithm table), Dory-4B +1.2–1.4%
at 64, IQuest-40B +2.1–2.5%; B200 Nanbeige +2.0–2.9%, Dory +1.2–1.7%, IQuest +0.3–0.8%. Batch-1 prefill (under 2048
tokens) and decode are unchanged.

**The pruned layer's attention.** On the trtllm backend (B200) Nanbeige's pruned layer also attends for the kept rows
alone (`LoopCausalLM.prunes_final_attention`; IQuest's last layer is 1 of 160 attention calls): it writes every row's
K/V, then runs the context kernel on each request's last block of 256 queries (counted from the request's first query:
the rows one CTA of the whole forward's call takes; `CONTEXT_Q_STEP`), with the same page tables and KV lengths, and
keeps the block's last row (`TrtllmAttnBackend.forward_kept`). A query row's output does not depend on the other
queries of the call: at start-up the engine compares the last rows of such calls with the whole call's on random data
(requests with and without cached prefixes, lengths that are not multiples of 256 or of a page;
`Engine.settings["prune_final_attention"]`) and attends for every row where they differ. `SIMPLELOOP_PRUNE_ATTN=0`
turns it off. This skips one attention call of the forward's 44 (Nanbeige4.2-3B), which is what a long context costs:
a 16,384-token chunk behind 114,688 cached tokens takes 39.0 ms per call on B200, its last block 2.0 ms. Nanbeige on
B200, one prompt, against the tree without it (same node, two runs each): TTFT at 32k 761 → 752 ms, at 128k 8358 →
8199 ms, at 256k 30.80 → 30.14 s.
