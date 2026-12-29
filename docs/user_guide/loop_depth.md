# Loop depth

A request's depth (`num_loops`) is the number of times the model's looped block runs for each of its tokens. SimpleLoop treats depth as a property of the request, not of the loaded model.

## What a checkpoint declares

Every model class reads a `LoopSpec` (`simpleloop/loop/spec.py`) from the checkpoint's config:

| Field | Meaning |
|---|---|
| `default_loops` | the depth used when neither the server nor the request sets one |
| `min_loops`, `max_loops` | the depth range the checkpoint was trained or validated with |
| `kv_policies` | the KV policies it supports; the first is the default ([KV cache and memory](kv_cache.md)) |
| `has_exit_gate` | whether it has an exit gate (Ouro) |

| Model | Default depth (config field) | Trained range | KV policies |
|---|---|---|---|
| Ouro | `total_ut_steps` (4 for Ouro-1.4B) | 1 to the default | `per_loop`, then `last_loop` (the paper's lossy decode-time sharing, [KV cache and memory](kv_cache.md#ouro-with-last_loop)) |
| Dory | `n_recurrent_loops` (2 for Dory1.0-4B) | 1–4 | the policy it was trained with (`recurrent_kv_cache_mode`) first, then the other of `per_loop` / `last_loop` |
| Inkling 2 Mini | passes of the core (3) | fixed; the `TML-d24-varloop-research` checkpoint: 1–5 | `per_loop` |
| IQuest-Coder-Loop | `loop_num` (2) | fixed | `loop0_global+local_window` |
| Nanbeige4.2 | `num_loops` (2) | fixed | `per_loop` |
| SenseNova-Loop-9B | 2 | fixed | `per_loop` |

The engine refuses a depth outside the trained range, or a KV policy the checkpoint does not declare. A shallower depth is not a free knob: halving Ouro's depth, for example, raises harmful compliance about 5×. Running deeper than trained usually degrades quality. For research, `allow_untrained_loop_config=True` lifts the check.

## Setting the depth

| Where | Field | Effect |
|---|---|---|
| engine | `num_loops` | default depth for requests; `None` uses the checkpoint's default |
| engine | `max_loops` | the deepest any request may run; defaults to `num_loops`. It sizes the per-loop KV slots, so it costs memory even when requests run shallower |
| engine | `kv_policy` | the KV policy for every request; must be declared by the checkpoint |
| engine | `allow_untrained_loop_config` | accept depths and policies the checkpoint does not declare |
| request | `num_loops` in the sampling parameters | this request's depth, at most `max_loops` |

```python
engine = Engine(model_path="ByteDance/Ouro-1.4B")                 # default depth 4, max_loops 4
fast = engine.generate("2 + 2 =", {"num_loops": 2, "max_new_tokens": 4})
```

## Mixed-depth batches

A batch is sorted by non-increasing depth. The requests still running at loop r are therefore always a prefix of the batch, with contiguous tokens. Eagerly, `LoopRunner` runs loop r on that prefix only, so shallow requests stop early without gathers or scatters.

A decode step of such a batch replays a [depth graph](cuda_graphs.md#depth-graphs): every loop over every row, the rows of requests that have stopped masked (their state kept, their KV writes sent to a dummy slot, their attention cut to one key). On B200 and H200 a batch of depths 1–4 in equal shares then decodes in 0.7–0.98× the time of the same requests all at depth 4, and 1.5–23× faster than eagerly. Prefill forwards of several depths, and every mixed-depth batch with a layer split or tensor parallelism, run eagerly. A fresh prompt rides in a decode step ([mixed steps](kv_cache.md#chunked-prefill-and-retraction)) only beside requests of its own depth.

### Mixed-stage steps (`depth_schedule`)

In a depth graph a depth-1 request gets one token per step of the batch's deepest depth: it waits through the passes of the deeper requests. With `depth_schedule="carry"` (one GPU, `Inkling2LoopForConditionalGeneration` / TML-d24-varloop-research) a decode step of such a batch is a *stage step* (`loop/stage.py`): loop passes in which every request runs a pass of its own.

- **A pass** is one forward of three parts: embed + prelude on the requests that start a token there, one loop pass over every request with a token in progress at its own pass index, then coda + LM head + sampling on the requests whose token ends there. A request that ends a token starts its next one from the token it just sampled, on the device. The loop pass runs its GEMMs over every request once; each request's K/V and convolution states go to the slots of its own pass, because the KV pool keeps the slots of a looped layer's passes stacked in one tensor and a request's pass is an offset in the rows it reads and writes. Requests past their first pass mix in messages from their previous pass (the message gates); the others take the inputs a first pass takes. Their q / k / v in sliding layers are not bit for bit those of a pass without messages: a mixed pass runs three split GEMMs (6552 / 1024 / 1024 columns) for every request where such a pass runs one packed GEMM (8600), and at decode sizes the two pick different kernels (B200: k / v differ in the last bits up to 32 requests, equal from 40). Running the packed GEMM for those requests too (bit-equal) cost 2.3–2.6% of tokens/s at 16 requests with mixed depths on TML (about 1% by the extra kernels' own time; between the split GEMMs they also break the kernels' overlap), so it is not done; uniform batches, which run sync steps, are unaffected.
- **Token boundaries.** The codas, LM head and sampling of the tokens that end and the preludes of those that start form a *token boundary*. On TML it costs about a loop pass at every batch size (the prelude and coda are 12 layers, as a pass), and every request in the step waits for it. So a deep request pays for the shallow requests' tokens: the more boundaries its token spans, the slower it gets.
- **`carry`**: a request's pass counter carries over to the next step (its loop state stays on the device between steps), and boundaries follow only some passes: `stage_boundaries` (N, default 2) per D passes, evenly spaced (`cycle_segments`: 5 passes and N = 2 give segments of 2 and 3 passes). A token ends only at a boundary (a request whose passes are done earlier idles until it) and starts after one. Repeated, the cycle gives a request of depth D exactly D passes and N boundaries per token, whatever boundary it starts at (a sync step: 1); a shallower request ends at most one token per segment. The batch's depths decide whether a cycle has them (next point). N = 1 is the sync schedule (`depth_schedule` becomes `"sync"` at start-up), `None` a boundary after every pass. Requests join after their prefill and leave at token boundaries; a request retracted or aborted in the middle of a token gives back that token's KV rows. A request that the server stops (its client gone, a stop string matched) ends at its next token, as with sync steps: in the middle of a token, the one in progress, which later steps finish.
- **Which cycle a batch runs** follows from its depths (`choose_cycle`): N boundaries beside the side stream, N on one stream, or a single one, whichever gives its requests the lowest mean time per token (one request of each depth; a boundary counts as a loop pass, half of one beside a pass). More boundaries do not pay for every mix. Depths {2, 3}, {3, 4}, {3, 5}, {4, 5} and 3–5 end one token each per cycle with two boundaries as with one; on {1, 2} and {2, 3, 4} the deeper requests lose what the shallow ones gain. These mixes run one boundary per cycle: a sync step's tokens, within about 2% of its speed (up to 4% slower at 2–8 requests). {2, 4}, {1, 2, 4} and 1–4 run on one stream, because with the side stream a request idles a pass after a boundary inside a step (below), which leaves depth 2 one token per cycle there. The other mixes of depths 1–5 use the side stream. The costs are constants, so a mix runs the same cycle on every machine; the cycle changes only when a depth joins or leaves the batch. With a number N, how many requests have each depth does not count (`"auto"`, next point, counts them): a single shallow request among 31 or 63 deep ones costs those 4–7% of their time per token ({1, 3}, {1, 4}, {1, 5}, {2, 5}) or 12% ({2, 4}), the batch 2–9% of its tokens/s.
- **`stage_boundaries="auto"`** lets the batch decide how many boundaries its cycle has (`_auto_cycle`): the number that takes its requests the least time for the tokens they get now, so that each depth counts by its requests and the tokens they got in the last cycle. A batch of mostly shallow requests runs three or more, one of few shallow requests among many deep ones a sync step's single one, most others two. More than two have to save a tenth, because they cost more than the constants say, and no request's time per token may grow by more than a quarter over a sync step's as counted in passes. (Measured it grows by more in batches of mostly shallow requests, whose sync steps are cheap: with four of five at depth 1, depth 5 takes 1.2 / 1.3 / 1.4× sync's time per token with two boundaries at 16 / 64 / 256 requests, 1.4 / 1.6 / 1.7× with three.) The choice changes at the end of a cycle, and a batch that stays the same settles on one. An idle engine's next batch starts afresh, as a new engine's does (no last cycle to weigh by).

    TML-d24-varloop-research on one B200, against sync: the median end-to-end time of each depth's requests, averaged over the depths by their share of the requests, which arrive at 8 / 14 / 22 per second, and the tokens/s of 1024 requests in one call (prompts of 64–1024 tokens, 32–512 output tokens, `batch_order="given"`; the last column adds `batch_order="longest"`):

    | depths | end to end, 2 boundaries | end to end, `"auto"` | one call, 2 boundaries | one call, `"auto"` and `"longest"` |
    |---|---|---|---|---|
    | 1–5, evenly | 0.87 / 0.85 / 0.87× | 0.87 / 0.86 / 0.87× | 1.06× | 1.19× |
    | four of five at 1, the others at 5 | 0.69 / 0.67 / 0.68× | 0.58 / 0.56 / 0.55× | 1.19× | 1.41× |
    | one of five at 1, the others at 5 | 0.94 / 0.94 / 0.96× | 0.93 / 0.94 / 0.96× | 1.01× | 1.13× |
    | all at 3 | | | 1.00× | 1.07× |

    The shallow requests gain and the deep ones pay: with four of five at depth 1 and `"auto"`, depth 1 ends in 0.39–0.43× of sync's time and depth 5 in 1.13–1.17×; with depths 1–5 evenly, depth 1 in 0.54–0.59× and depth 5 in 1.04–1.07×.
- **Choosing them by measurement.** A [settings search](profiling.md#loads-of-several-depths) with `--depths` (the load's depths in their proportions) measures `depth_schedule="carry"` and `stage_boundaries="auto"` against sync steps for a model on this machine, and engines started without these arguments then take what it confirmed.
- **Steps.** Without the side stream a `carry` step runs one segment, so each request gets at most one token per step and it reaches the caller as soon as it is sampled, and a prompt that arrives waits for one segment at most. A prefill slot can follow any step, so a deep request's token, which spans several steps, may wait for more than one prompt: its longest gaps grow (numbers below). Short steps cost no throughput: the host's work for the next step (about 1.5–2 ms at 16 requests, 4.5 ms at 256) overlaps the device's current one, and steps of a whole cycle were 0–7% slower.
- **Side stream** (`stage_side_stream`; by default on where the [stage graphs](cuda_graphs.md#stage-graphs) run, that is with CUDA graphs on a GPU, unless `stage_boundaries=1` leaves only sync steps; off otherwise). The codas, sampling and preludes of a boundary run on a second CUDA stream beside the next loop pass, and a request whose token ends at a boundary inside a step idles that pass (a step's first preludes and last codas run before and after its passes, without one: depths 1–5 with N = 2 take 2.5 / 2.5 / 5 / 5 / 5 passes per token). The second stream overlaps only the boundaries inside a step, so a step then runs the rest of the cycle, and a request may get up to N tokens at once. A prompt that a slot or the [side-stream prefill](kv_cache.md#chunked-prefill-and-retraction) takes ends such a step at its next boundary once the decoding requests have run a cycle's passes since the last prefill, as a sync step gives them; the steps owed behind or between a slot's forwards always run to the cycle's end. Where requests arrive while steps run (a server, or any caller with an arrival hook; with `decode_late_commit`, no side-stream prefill in flight), the launch of a step stops at the first boundary where it may end until the step ahead of it ends, and goes on only if no prompt arrived meanwhile. So a prompt waits for a segment rather than the cycle (numbers below). It is what lets the deepest requests stop paying for the shallow ones' tokens (numbers below); `stage_side_stream=False` turns it off. The two streams contend for the SMs (B200, TML at 16 requests: a loop pass beside a boundary of 4 requests takes 1.83 ms against 1.35 alone, the boundary alone 1.06; neither stream priorities, separate hardware work queues nor PDL change that), so its graphs run on 65% of the SMs by default, in whole groups of 8 (`stage_side_sms`, 96 of a B200's 148: measured with a boundary after every pass, `stage_boundaries=None`, on depths 1–5: +6.4 / +3.5 / +2.3% tokens/s at 16 / 64 / 256 requests against every SM, the same tokens bit for bit; 112–136 SMs gained less, 48 lost).
- A batch of one depth whose requests are all at a token boundary runs a sync step (the decode graphs, bit for bit as with `"sync"`), and only such a batch carries a fresh prompt in a [mixed step](kv_cache.md#chunked-prefill-and-retraction). A `carry` step of one depth starts only tokens that end in it, so its requests come back to token boundaries within a few steps, and from then on run sync steps.
- **Refills.** An offline batch (requests submitted while nothing decodes) is prefilled first, in full forwards, and so are the slots that finished requests free (`prefill_refill_min` of them at a time, see [chunked prefill](kv_cache.md#chunked-prefill-and-retraction)). Beside stage steps the requests of different depths end at different times, also with equal output lengths, so those refills fall in the middle of the deeper requests' outputs. Each refill forward then takes a slot of its own, and with overlap scheduling (the default) one that no graph serves (every prefill of mixed depths: the graphs are captured per depth) runs a loop at a time, the decoding requests' step between its pieces (`ModelRunner.prefill_pieces`): they wait for one loop of a prefill at a time, not for a refill's forwards back to back. The prefill's values are the same bit for bit; its first tokens come a few steps later. So do the refills of requests that decode alone in sync steps once their shallower neighbours are gone; prompts of one depth refilled beside requests of that depth at token boundaries keep the refills of `"sync"`.
- **Commits.** A step commits several tokens per request when it spans several boundaries (with the side stream), as speculative decoding does: a stop token or EOS ends a request's commit early and the tokens after it are dropped, their KV rows given back; a request never ends more tokens than its `max_new_tokens` and the context leave. KV rows are reserved for every token a step starts.
- **Sampling** (`temperature > 0`) draws once per boundary, over the requests that end a token there, in batch order: deterministic for a seed and a schedule, but not the draws of a sync step.
- Each part of a pass replays a [stage graph](cuda_graphs.md#stage-graphs) of its padded row count.

**What it buys** (TML-d24-varloop-research, B200, against sync steps on the same GPU; fixed batches of random 1024-token prompts, 512 at 256 requests, 60 steps, two rounds; a request of the deepest depth gets one token per cycle, so its inter-token latency is the cycle's time; N = 3 without the side stream):

| depths, requests | N = 2, no side stream | N = 3 | N = 2 with the side stream (default) |
|---|---|---|---|
| 1–5, 16 | tok/s 1.17×, depth 5 1.22×, depths 1–2 0.61× | 1.22×, 1.46× | 1.27×, 1.13×, 0.56× |
| 1–5, 64 | 1.25×, 1.12×, 0.56× | 1.30×, 1.31× | 1.31×, 1.07×, 0.54× |
| 1–5, 256 | 1.16×, 1.20×, 0.60× | 1.20×, 1.42× | 1.19×, 1.18×, 0.59× |
| {1, 5}, 16 | 1.26×, 1.19×, 0.60× | 1.43×, 1.40× | 1.37×, 1.10×, 0.55× |
| {1, 5}, 64 | 1.34×, 1.12×, 0.56× | 1.52×, 1.31× | 1.43×, 1.04×, 0.52× |
| {1, 5}, 256 | 1.24×, 1.21×, 0.60× | 1.40×, 1.43× | 1.29×, 1.17×, 0.58× |

Other mixes with the defaults (512-token prompts, 16 / 64 requests in equal shares, two rounds; the cycle each runs):

| depths | tok/s | the shallowest requests' ms per token | the deepest requests' |
|---|---|---|---|
| {2, 4}, one stream | 1.17× / 1.21× | 0.64× / 0.62× | 1.28× / 1.24× |
| 1–4, one stream | 1.19× / 1.25× | 0.63× / 0.60× | 1.26× / 1.20× |
| {1, 3}, side stream | 1.31× / 1.30× | 0.57× / 0.58× | 1.15× / 1.15× |
| {1, 4}, side stream | 1.35× / 1.38× | 0.55× / 0.54× | 1.11× / 1.09× |
| 1–3, side stream | 1.20× / 1.19× | 0.57× / 0.57× | 1.15× / 1.13× |
| {1, 2, 5}, side stream | 1.48× / 1.44× | 0.57× / 0.58× | 1.14× / 1.16× |
| 2–5, side stream | 1.14× / 1.17× | 0.55× / 0.53× | 1.09× / 1.07× |
| {1, 2}, {2, 3}, {3, 4}, {3, 5}, {4, 5}, {2, 3, 4}, 3–5: one boundary | 0.98–1.00× / 0.99–1.01× | 1.00–1.02× / 0.99–1.01× | the same |

Requests that come and go (256 prompts of 256–512 tokens at 24 requests/s, 96–192 output tokens, equal shares unless said, two rounds), as a fraction of sync:

| depths | ms per token, by depth | over all requests | end-to-end latency | time to first token |
|---|---|---|---|---|
| 1–5 | 0.51 / 0.51 / 0.99 / 1.00 / 1.00 | 0.80× | 0.80× | 1.13× |
| 2–5 | 0.52 / 1.01 / 1.01 / 1.01 | 0.88× | 0.89× | 1.12× |
| 1–3 | 0.55 / 1.07 / 1.07 | 0.89× | 0.90× | 1.19× |
| {1, 3} | 0.56 / 1.08 | 0.82× | 0.83× | 1.21× |
| {1, 2, 4}, one stream | 0.65 / 0.65 / 1.25 | 0.85× | 0.85× | 0.91× |
| 1–4, one stream | 0.65 / 0.65 / 1.26 / 1.25 | 0.95× | 0.95× | 0.91× |
| {2, 4}, one stream | 0.65 / 1.27 | 0.96× | 0.96× | 0.89× |
| {1, 5}, 90% at depth 1 | 0.50 / 0.96 | 0.54× | 0.55× | 1.18× |
| {1, 5}, 10% at depth 1 | 0.53 / 1.04 | 0.99× | 0.99× | 1.14× |
| {4, 5}, one boundary | 1.01 / 1.01 | 1.01× | 1.01× | 1.06× |
| {1, 2}, one boundary | 1.01 / 1.02 | 1.01× | 1.02× | 1.11× |
| {2, 3, 4}, one boundary | 0.98 / 0.98 / 0.98 | 0.98× | 0.98× | 1.08× |

All at depth 3: unchanged (sync steps, bit for bit with the side stream on too). A boundary after every pass (`stage_boundaries=None`) on one stream gave 1.3–1.8× the tokens/s, but the deepest requests 1.7–1.9× the time per token, more in the mean over the depths than with sync: 1–5 and {1, 5} run it beside the side stream only. Each boundary beyond the first adds about a pass to the deepest requests' tokens (2–5 ms): a cheaper boundary is what would let N grow at the same slow-down.

**Serving**: 512 requests of depths 1–5 with random 1024-token prompts at 16 per second (about 80 decoding), N = 2:

| | sync | no side stream | side stream (default) |
|---|---|---|---|
| ms per token, depth 5 / depths 1–2 | 1× / 1× | 1.12× / 0.57× | 0.94× / 0.48× |
| gap p99 of the deepest requests, ms | 40 | 59 (a prompt can follow any step) | 39 |
| TTFT p50 / p99, ms | 33 / 107 | 29 / 82 | 36 / 108 (a step is the rest of the cycle) |
| tokens per delivery, at most | 1 | 1 | 2 |

With real-text prompts (about 31 tokens), without the side stream: depth 5 1.18×, depths 1–2 0.60×, TTFT 17 / 52 against 19 / 69 ms.

A step beside the side stream ending at its next boundary for a waiting prompt (above, **Side stream**; B200, TML, `stage_boundaries="auto"`, 1024-token prompts and 256-token answers arriving for 20 s, two engines each): TTFT p50 against sync went from 1.29 / 1.26 / 1.12× to 0.91 / 0.89 / 0.81× at 8 / 14 / 22 requests/s with four of five requests at depth 1 and the others at 5, and from 1.14 / 1.11× to 1.00 / 1.00× at 14 / 22 requests/s with depths 1–5 evenly. The per-depth end to end and time per token moved by -0.4 to +1.9%, offline tokens/s not at all. A prompt had waited for the step being launched as well as the one in flight: the host takes 4–5 ms to launch a step of a whole cycle, and a prompt that arrived meanwhile went behind it. Slots one segment apart, without the cycle's passes between two prefills, had TTFT p50 at 0.65–0.70× of before but end to end 3–6% longer at 22 requests/s and with depths 1–5.

**Offline**: 512 requests of 1024 + 256 tokens at once, or both lengths uniform in 0.25–1× of those; N = 2 with the side stream, against sync:

| lengths | output tok/s | ms per token, depth 5 | depth 1 | gap p99 of the deepest requests, ms (sync) |
|---|---|---|---|---|
| equal | 1.10–1.13× (mostly deep 1.03×) | 1.18–1.22× | 0.62–0.69× | 52–59 (21–26) |
| uniform | 1.00–1.09× | 1.05–1.06× | | 60–72 (265–277) |

- With equal lengths every request of a sync wave ends in the same step, and the next wave's prefills run with nothing decoding. `carry` refills the shallow requests' places in the middle of the deeper ones' outputs (refills above), so the deepest requests wait for them. With uniform lengths sync's refills stall its own deep requests.
- The longest gap with equal lengths is 55–60 ms: a refill runs a loop at a time. It was 1.8–2.9 s (gap p99 126–151 ms) with the refills' forwards back to back. On the mostly deep mix it is still 0.75 s: prompts of depth 5 alone refill a batch of depth 5 as with sync.
- **A closed loop of a few clients with equal, short outputs is slower with `carry`** (the usual fixed-length benchmark at a fixed concurrency): 16 or 32 clients, each with one request at a time, got 0.71–0.93× sync's tokens/s with 64 to 256 output tokens each, the deepest requests 1.2–1.8× the latency. Sync's requests all end together, so the next ones prefill as one batch with nothing decoding (6 prefill forwards in the run); with `carry` something always decodes, and they are interleaved one by one (75–144). With varied lengths, where sync interleaves them too, the same loads got 1.02–1.11×.
- Cutting a refill does not shorten it: the prefill time inside the deep requests' outputs is the same. Without refills (256 requests, one wave) depth 5 is still 1.16×.

## Prefix caching across depths

KV written at different depths differs: the coda layers, and the shared or last-loop slots, depend on the total depth. The radix cache is therefore namespaced by `(kv_policy, num_loops)`, and only requests of the same depth reuse a cached prefix.

## The loop schedule record

Every result carries `meta_info["loop_schedule"]`: the depth and KV policy that produced its tokens. An RL learner needs this record to recompute a rollout's log-probabilities at the same depth. With per-token exit, it would become a per-token list.

## Automatic depth (`num_loops="auto"`)

With a depth head, a request can leave its depth to the engine: `num_loops="auto"` in its sampling parameters
(or `num_loops="auto"` for the engine, which makes it the default of requests that set none). The head is a
small request-level classifier trained on the frozen model (`simpleloop/loop/depth_head.py`,
[training it](training.md#a-depth-head-for-num_loopsauto)):

- its input is the looped block's output after the first pass over the prompt, pooled as the mean of the rows
  concatenated with the last row;
- it gives one continue-score per depth, `c_t = sigmoid(u_t · pool(z) + b_t)` for t = `k_min` … K−1;
- the request runs at the first depth t whose score is below the threshold `tau`, otherwise at K. A higher
  `tau` stops earlier and gives a shallower mean depth.

| Where | Field | Effect |
|---|---|---|
| checkpoint | `depth_head.*` tensors, `loop_config.depth_head` in `config.json` (`input`, `pooling`, `tau`, `k_min`, `max_loops`, optional `window`) | the head the engine loads with the model |
| engine | `depth_head` | a head file (`depth_head.safetensors`, a directory holding one, or a checkpoint exported with its head) in place of the checkpoint's |
| engine | `depth_head_tau` | the threshold in place of the head's own |
| engine / request | `num_loops="auto"` | let the head choose the depth (a request's explicit depth always wins) |

```python
engine = Engine(model_path="/models/Ouro-1.4B", depth_head="/heads/ouro-1.4b/depth_head.safetensors")
out = engine.generate("2 + 2 =", {"num_loops": "auto", "max_new_tokens": 4})
out["meta_info"]["loop_schedule"]   # {"num_loops": 3, "kv_policy": "per_loop", "auto": {"scores": [0.91, 0.62, 0.31]}}
```

**How a request runs.** Its prefill runs the prelude and the first pass over the prompt. The head then
decides, and the same forward continues with the remaining passes up to the chosen depth k\*, then the coda.
Requests decided in one forward are sorted by depth, as every mixed-depth batch is. The request then decodes at
k\* like any request of that depth, in [depth graphs](cuda_graphs.md#depth-graphs) beside fixed-depth requests.
KV of the passes beyond k\* is never written. The decision is final, and is kept when the request is retracted.

**Details:**

- *Long prompts.* The head reads the first chunk of a chunked prefill (`chunked_prefill_size` tokens). A head
  fitted by `simpleloop.train.depth_head` records the decision window of its table (`window`); serve it with
  `--chunked-prefill-size` equal to that window, or prompts longer than the shorter of the two are scored on
  other rows than in training (the engine logs a warning at start-up).
- *Prefix cache.* The cache is namespaced by depth, so a prompt whose prefix is cached at some depth is
  *probed* first: the prelude and pass 1 over its first chunk run only to decide. The request is then admitted
  at k\* and reuses the cache of that depth. The probe's rows are freed.
- *Repeated prompts.* A prompt asked again while its decision is remembered (the last 4096 decisions) takes
  that depth without a forward. So do `n > 1` samples, and other copies of a prompt, that wait for the first
  copy's prefill through the prefix cache. Copies admitted in the same forward are each scored there: copies of
  a short prompt (at most 32 tokens, more with a `page_size` above 32), which the in-batch prefix sharing does not
  hold back, and every copy with `disable_radix_cache=True`. The head reads each copy's own rows, which hold the
  same tokens: the copies got the same scores and depth in every case we checked, but each is a decision of its own.
- *What shares the forward.* The head reads only the request's own rows. Those rows come from pass 1's GEMM
  and attention kernels, which may round differently with the size of the batch, so the scores can differ in
  the last bits from one batch to another. A score within float noise of `tau` can then choose another
  depth. A remembered prompt keeps its first decision.
- *The record.* The decision and the head's scores are in the [loop schedule record](#the-loop-schedule-record)
  (`loop_schedule.auto.scores`).

**What to expect.** No checkpoint ships a head, and `"auto"` is off unless you load one. Heads trained as
described (frozen model; labels from the loss of a gold continuation) were measured on Ouro-1.4B and
Dory1.0-4B (GSM8K, ARC-Challenge, HellaSwag). At the same mean depth they did not beat a random mixture of
fixed depths, and on GSM8K and ARC they lost by 1–5 points of accuracy.

- The loss of a gold continuation barely changes past depth 2, while generation accuracy still rises, so
  such heads send math prompts shallow.
- A fixed shallower depth can be the better saving. Ouro-1.4B at depth 3 matches depth 4 on all three tasks.
- Train and check a head on your own traffic, against fixed depths, before relying on it.
- On throughput: a batch decodes at about the cost of its deepest request, so mixed depths save less than
  their mean suggests once several requests run together.

**Limits.**

- The fused prefill runs eagerly (no prefill graph or side stream), and the decode pipeline is flushed before
  it.
- A layer split, tensor parallelism and prompts with images refuse `"auto"`.
- The engine refuses at start-up a head it cannot run:
    - one on a model that does not expose its loop block's output (Inkling 2);
    - one whose input width is not twice the model's hidden size;
    - one whose `k_min` exceeds `max_loops`;
    - a checkpoint's head under `load_format="dummy"` (pass a head file with `depth_head` instead).

  A head whose deepest choice exceeds `max_loops` is capped there.
- The decision is per request. Per-token exit is not implemented (see [below](#per-token-exit)).
- Without a head, `"auto"` is refused.

## Per-token exit

Ouro's exit gate is loaded (`exit_gate_logits`) but not used for serving yet. A token that exits early never writes the KV of the deeper loops, so a fill policy for that KV has to be defined first.
