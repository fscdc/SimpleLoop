from __future__ import annotations

from dataclasses import dataclass

# ``depth_schedule``'s values (loop/stage.py)
SYNC, CARRY = "sync", "carry"


@dataclass
class ServerArgs:
    model_path: str
    tokenizer_path: str | None = None
    # "auto": safetensors in model_path; "dummy": random weights (tests / benchmarks).
    load_format: str = "auto"
    dtype: str = "auto"
    device: str = "auto"
    seed: int = 0
    skip_tokenizer_init: bool = False

    # ---- memory ----
    # KV pool capacity in tokens. None -> derived from mem_fraction_static on CUDA.
    max_total_tokens: int | None = None
    mem_fraction_static: float = 0.85
    max_running_requests: int = 256
    max_context_len: int | None = None
    # Tokens per KV page. None -> 1 (token-granular), or 64 for backends that need pages
    # (trtllm). Paged allocation is page-aligned in the prefix cache as well.
    page_size: int | None = None
    # Windowed KV families (sliding-window KV, short-conv state) keep rows only for the
    # positions a later query reads, in pools of their own. None: each windowed pool holds
    # max_running_requests full windows plus two prefill chunks, capped at 60% of the KV
    # memory; a float: each windowed pool has this fraction of the full-KV pool's tokens. Never fewer
    # rows than one long prompt needs (``ModelRunner.least_window_rows``).
    windowed_kv_ratio: float | None = None
    # Allocate windowed slots for every token, like full-attention ones (A/B checks).
    disable_windowed_kv: bool = False
    # Checkpointed state rows (state-only windowed families: Inkling's short-convolution inputs). A
    # prefill forward of more than state_dense_tokens tokens writes their rows only at each request's
    # last `window` positions in the forward and at the last `window` positions of every
    # state_checkpoint_stride-token block (where the prefix cache can then resume); shorter forwards
    # write every row. Their pools are then sized for that, not for two forwards' tokens. 0: every row.
    state_checkpoint_stride: int = 32
    state_dense_tokens: int = 8192

    # ---- scheduling ----
    # Tokens of one prefill forward (longer prompts are chunked). None: 16384 on compute capability
    # 10.0 or newer for KV layouts without windowed families, 8192 otherwise, or the model's own
    # size where its state rows are checkpointed (config/settings.py resolve_chunked_prefill_size).
    chunked_prefill_size: int | None = None
    # A prefill forward admits one more prompt only while the prompts it computes whole (its first token waits
    # for the forward) hold fewer tokens than this; the last one admitted may fill it up to chunked_prefill_size,
    # and a long prompt's last chunk does not count. Not for the prompts of one Engine.generate call with several
    # requests (Req.returns_together: no first token is handed out early), which past it join only whole (a prompt
    # the bound computes whole is never split). None: chunked_prefill_size, or 8192 where
    # the model's own size raised it.
    prefill_pack_tokens: int | None = None
    schedule_policy: str = "fcfs"
    # Admission reserves KV for the tokens running requests are still expected to generate:
    # remaining max_new_tokens x a ratio that starts at 0.7 and decays to 0.1 while nothing
    # is retracted (SGLang's scheme). Larger values admit fewer requests and retract less.
    schedule_conservativeness: float = 1.0
    disable_radix_cache: bool = False
    # Overlap scheduling: launch decode step N+1 before reading back step N (see Scheduler).
    disable_overlap_schedule: bool = False
    # Mixed steps: a prefill step also advances every decoding request by one token (one
    # forward), so prefills do not stall decoding (SGLang's mixed chunk, vLLM's default).
    enable_mixed_chunk: bool = False
    # Interleaved prefill. A prefill step stalls every decoding request. While requests
    # decode and at most this many wait, a prefill step takes one request (what a prefill
    # graph replays) and the next step is a decode step: an inter-token gap spans one prompt
    # and one decode step, not a chain of prefills. 0: prefill always has priority (SGLang's
    # behaviour). An offline backlog keeps prefill's priority and its whole chunk budget.
    # None (the default): by GPU, resolved once at start-up (ModelRunner): 2 on compute
    # capability 9 (H200), 4 otherwise (see ``prefill_drain_tokens``).
    prefill_interleave_waiting: int | None = None
    # With more requests waiting than that while requests decode (a burst), the prefill slot
    # between two decode steps takes requests up to this many tokens, one forward each and
    # launched back to back: the queue drains at prefill speed and the decoding requests
    # wait for one slot at a time. 0: such a queue is prefilled first, in full batches.
    # None (the default): 4096 (2048 on compute capability 9 until round 5; KV cache page).
    prefill_drain_tokens: int | None = None
    # Side-stream prefill. While requests decode, a fresh prompt that a prefill graph takes
    # runs on a CUDA stream of its own, beside the decode steps: it starts at once instead of
    # behind the decode step in flight, and the decoding requests keep stepping (more
    # slowly) instead of waiting for it. Needs overlap scheduling and prefill graphs; other
    # prompts (cache hits, long ones) take the slots above. Models with state slots use it only
    # when asked for (True), else the slots: there it trades first tokens for the end-to-end
    # time (docs/user_guide/kv_cache.md).
    # None (the default): by GPU, resolved once at start-up (ModelRunner): on for compute
    # capability 10.0 or newer (B200: every measured cell gains), off otherwise (H200: it buys
    # first tokens and the longest gaps for 2-3% of the decoding requests' speed with short
    # prompts). True / False: as given, on any GPU.
    prefill_side_stream: bool | None = None
    # ... while at most this many requests decode. A larger decode step is bound by
    # computation, and so is a long prefill: beside each other the two only take turns, and
    # with prompts arriving faster than they finish every decode step is slowed (H200, 70
    # decoding requests, 1024-token prompts at 16 requests/s: TTFT p50 44.0 against 40.9 ms
    # through slots, ITL p50 11.0 against 10.0, ITL p99 44.8 against 36.7).
    prefill_side_max_running: int = 32
    # The decode step that waits for a side-stream prefill also decodes that prefill's
    # request, from its first token on the device. Off: the request joins the step launched
    # after its prefill has been committed, one or two steps later (its longest gap).
    prefill_side_join: bool = True
    # A decode step waits for a side-stream prefill once the prompt has at most this many
    # decode steps of work left (by the graphs' timing); until then the decode steps run
    # beside it, so the decoding requests' longest gap behind a long prompt is about this
    # many steps and one more, for a later first token of that prompt. None: every prompt
    # holds back the first decode step launched after it.
    prefill_side_gate: float | None = 1.5
    # Loop-split prefill slots, where no side stream takes fresh prompts. A fresh prompt whose prefill bucket is 512
    # tokens or more (449 tokens on, with the default buckets) that a prefill graph takes, alone in its slot with
    # nothing else waiting, runs as two CUDA graphs cut at the loop boundary half way through its depth, and the decode
    # step the running requests are owed runs between them: their longest gap is about half the prefill and a step
    # instead of all of it and a step, and that prompt's first token comes one decode step later. Every forward holds
    # the same requests and tokens as without it, stop tokens and EOS included (managers/scheduler.py _riding), so the
    # outputs are the same bit for bit. None (the default): on with tensor parallelism, off on one GPU (config/settings.py
    # resolve_split_loops); off wherever the split cannot apply (a layer split, no CUDA or prefill graphs, speculative
    # decoding, no overlap scheduling, enable_mixed_chunk, one loop, a model that takes images, the side stream),
    # also when asked for. True / False: as given otherwise. Split graphs are captured only when on.
    prefill_split_loops: bool | None = None
    # Mixed steps. While requests decode, a fresh prompt that a mixed CUDA graph covers (up to
    # 1024 tokens beside up to 128 decoding requests of the server's depth) rides in the next
    # decode step: one forward for the prompt and one token of every decoding request, so the
    # decoding requests wait for that forward and not for a prefill and a decode step. None
    # (the default): on GPUs of compute capability 9 or newer where the side stream is not
    # used: on H200-class GPUs for every model, on B200-class GPUs for models that keep the side
    # stream off unless asked for (state slots: Inkling 2 Mini); Dory- or Nanbeige-like models keep the
    # side stream there, which gives first tokens sooner. True: on any GPU, also in place of
    # the side stream; False: never. Mixed graphs are captured only where used.
    prefill_mixed_step: bool | None = None
    # Where mixed steps carry single prompts (at most ``prefill_mixed_max_running`` decoding
    # requests), this many or more waiting prompts (a burst) are drained in a slot instead
    # (``prefill_drain_tokens``: their prefill graphs back to back, then the decode step), as a
    # prefill-first engine would: the last of them gets its first token sooner, and the
    # decoding requests wait once, longer. 0: one mixed step each. None (the default): 2 on
    # compute capability 9 (H200), 0 otherwise.
    prefill_mixed_burst: int | None = None
    # ... while at most this many requests decode. Beyond, decode rows cost computation in a
    # mixed step as they do in a decode step, so riding saves a queue little: H200, 1024-token
    # prompts at 16 requests/s (60-90 decoding requests), bounds of 64 and 96 left TTFT p99 at
    # 136-140 ms and added 1.5 ms to TTFT p50.
    prefill_mixed_max_running: int = 32
    # ... while carrying the decoding requests costs the prompt at most this share of a decode
    # step (the mixed step's time less the prefill's, by measured step times). With many
    # decoding requests their rows cost computation in either step: a mixed step then saves
    # them little, and the prompt waits for it.
    prefill_mixed_share: float = 0.6
    # A long prompt may ride in several consecutive mixed steps, in equal chunks, each behind
    # the chunks before it: a step of fewer tokens is a shorter gap for the decoding requests,
    # and every further step delays the prompt's first token (a forward's fixed cost and the
    # decode rows once more). A prompt is split further while that shortens the gap by at
    # least this many times the delay (by the same step times), and (1 + n) times that while
    # n requests wait behind it. None or 0 (the default): a prompt rides in one step, or in the
    # chunks ``prefill_mixed_tokens`` sets (measured: Inkling 2 Mini on B200 gained nothing from
    # 2.0; on H200 1.5 split Nanbeige's prompts above ~700 tokens and cost its first tokens
    # 4-5 ms, see the KV cache page).
    prefill_mixed_split: float | None = None
    # ... or in chunks of at most this many prompt tokens, whatever the step times say, except in
    # a burst: with two or more other prompts waiting behind it or ahead of it in the pipeline it
    # rides whole (each further chunk would delay them by a forward and the decode rows once more).
    # 0: no limit. None (the default): by GPU, 896 on compute capability 9 (H200: a prompt of
    # 897-1024 tokens rides in two chunks outside a burst, so no such mixed step is longer than one
    # of 896 tokens), 0 otherwise.
    prefill_mixed_tokens: int | None = None
    # Late commit. With overlap scheduling and a caller that hands over arrivals while a step
    # waits (Scheduler.arrival_hook), the next decode step is launched only when the one in
    # flight is about to end (by measured step times), so a prompt that arrives during a
    # decode step goes right behind it instead of behind the next one as well.
    decode_late_commit: bool = True
    # Refills. With prefill first while requests decode (a backlog, a burst), a prefill step
    # waits until it can take at least this many requests (or every waiting one, or for a bounded
    # time: ``scheduler._RefillGate``): requests
    # that end one by one (variable lengths, stop tokens) then free slots that are refilled
    # in batches, not by one small prefill step each, which would stall every decoding
    # request. None: max_running_requests // 8 from a bound of 128, else 1; 1: refill at once.
    prefill_refill_min: int | None = None
    # The order in which the requests of one ``Engine.generate`` call are queued. "given": the call's. "longest": the most
    # decode work first (max_new_tokens times one more than the depth's passes: Engine._queue_order), as its outputs return together: the last requests of a
    # batch then end at about the same time, where long ones admitted late decode on in a nearly empty batch. Where outputs
    # end at a stop token long before max_new_tokens, only the depths tell the requests apart.
    batch_order: str = "given"

    # ---- loops ----
    # Server default depth; None -> checkpoint default. Requests may override within
    # the checkpoint-declared [min_loops, max_loops] range. "auto": requests that do not set
    # a depth have it chosen by the depth head (docs/user_guide/loop_depth.md#automatic-depth).
    num_loops: int | str | None = None
    # Largest depth any request may use; sizes the per-loop KV slots. None: num_loops (with
    # num_loops="auto", the depth head's deepest choice).
    max_loops: int | None = None
    # A depth head file (depth_head.safetensors, or a directory holding one) to load in place of
    # the checkpoint's (loop_config.depth_head); it lets requests ask for num_loops="auto".
    depth_head: str | None = None
    # The depth head's threshold tau in place of the one it declares: a request stops at the first
    # depth whose continue-score is below it (higher: shallower on average).
    depth_head_tau: float | None = None
    # KV policy override; must be one the checkpoint declares (see LoopSpec.kv_policies).
    kv_policy: str | None = None
    # Research escape hatch: allow depths/policies the checkpoint was not trained with.
    allow_untrained_loop_config: bool = False
    # Decode steps of batches that mix depths (loop/stage.py). "sync": every row runs to the batch's deepest
    # depth, the shallower ones masked (depth graphs). "carry": each row runs passes of its own, its pass counter
    # carried over from step to step, and a row that ends its token starts its next one (token boundaries:
    # stage_boundaries). One GPU, models with mixed-stage loop passes (Inkling 2 / TML-d24-varloop), no speculative
    # decoding. The four options are checked and resolved together at start-up (config/settings.py
    # resolve_depth_schedule); what each buys: docs/user_guide/loop_depth.md.
    depth_schedule: str = SYNC
    # With "carry": each token boundary's codas, sampling and next preludes run on a second CUDA stream beside the
    # next loop pass, and a request whose token ends at a boundary inside a step idles that pass (loop/stage.py
    # plan_step's lag); a step then runs the rest of the boundaries' cycle. Batches whose depths gain more on one stream
    # run there (choose_cycle). None (the default): on with "carry" where the stage graphs run (CUDA graphs on a CUDA
    # device), else off. True: on (a stage step that no stage graph serves runs the same plan eagerly, on one stream; a
    # warning where none can); False: off.
    stage_side_stream: bool | None = None
    # With "carry": token boundaries (the codas, LM head and sampling of the tokens that end, the preludes of those
    # that start) per D loop passes, D the batch's deepest depth, evenly spaced (loop/stage.py cycle_segments). A
    # request of depth D passes that many per token (each costs about a loop pass) and a shallower one ends at most
    # that many tokens per D passes; a batch whose depths gain nothing from them runs one (choose_cycle). "auto": as many
    # as make the mean time per token of the batch's requests the shortest (more for a batch of mostly shallow ones). 1:
    # sync steps only (depth_schedule becomes "sync"); None: a boundary after every pass.
    stage_boundaries: int | str | None = 2
    # With stage_side_stream: the side stream's graphs on a green context of this many SMs (CUDA 12.8+ driver and the
    # cuda-bindings package), so that the loop pass beside them keeps the other SMs: both streams' kernels are sized to
    # fill the GPU alone. The same values, and the same kernels but where a cooperative launch does not fit those SMs
    # (the TRT-LLM-gen MoE's fused routing of more tokens than they hold at once: its three launches instead). None:
    # 65% of the SMs in whole groups of 8 (every SM where green contexts are not available); 0:
    # every SM. A count needs the side stream on, at most the device's, and one that green contexts give exactly (they
    # come in groups of SMs: 8 on a B200). With stage_boundaries=1 (sync steps only) both side-stream options do
    # nothing (a warning).
    stage_side_sms: int | None = None

    # ---- kernels ----
    # "auto": flashinfer on CUDA fp16/bf16 when installed, else torch_native (reference).
    attention_backend: str = "auto"
    # Fused norm/rope/activation kernels on CUDA (FlashInfer, Triton); off = reference ops.
    disable_fused_kernels: bool = False
    # Decode-step CUDA graphs (needs a backend with supports_cuda_graph).
    disable_cuda_graph: bool = False
    cuda_graph_max_bs: int | None = None  # default: max_running_requests (256 at most with speculative decoding)
    # Single-request prefill graphs (fresh prompts up to 4096 tokens, see CudaGraphRunner).
    disable_prefill_graph: bool = False
    # Where requests may run several depths on one device, start-up captures the prefill and depth graphs of every depth
    # they may run (depth_graph.startup_other_depths). None (the default): for a checkpoint's trained range of at most 4
    # depths (Ouro, Dory with max_loops 4), not with allow_untrained_loop_config, for more depths or for a model whose
    # graphs are costly to capture (Inkling's coarse_graph_buckets); True / False: as given. Off: a prompt of another
    # depth captures its prefill graph on first use while serving, and a decode batch without its graph replays a
    # deeper depth graph of its size until its own capture pays (DepthGraphs.stand_in). Does nothing with a layer split, tensor parallelism,
    # SIMPLELOOP_DEPTH_GRAPHS=0 or speculative decoding (a warning says so where it is set).
    cuda_graph_other_depths: bool | None = None
    # This captures their decode graphs too (and implies cuda_graph_other_depths): nothing is captured while serving
    # requests of other depths, for a longer start-up (CudaGraphRunner). Off: a batch of one other depth replays the
    # depth graph of its size, or a deeper one until its own decode graph pays (DepthGraphs.stand_in). Does nothing where
    # cuda_graph_other_depths cannot apply (a warning says so).
    cuda_graph_all_depths: bool = False
    # Chunk graphs: a prefill forward of several requests, or of one behind KV already cached, padded to a
    # token and a request bucket and replayed as a CUDA graph (model_executor/chunk_graph.py). None (the
    # default): on with tensor parallelism over more than two ranks, where one process launching every
    # rank's kernels eagerly leaves the GPUs waiting, and on one GPU for a model whose eager prefill is
    # bound by its kernel launches (Inkling 2 Mini); True / False: as given.
    prefill_chunk_graph: bool | None = None
    # Block-quantized experts (Inkling's NVFP4 / MXFP8): "checkpoint" runs the numerics the
    # checkpoint declares (packed weights, quantized activations, see layers/block_quant.py);
    # "dequantized" expands the weights to the model dtype at load and keeps activations
    # unquantized (HF transformers' numerics, ~2.3x the expert memory).
    expert_precision: str = "checkpoint"
    # A checkpoint's vision tower (Inkling 2 Mini) is not built: text-only serving, without the tower's
    # memory (0.63 GB); requests with images are refused.
    disable_vision: bool = False
    # The experts' softcapped SwiGLU at checkpoint precision (GPU kernels): "exact" rounds the tanh, the
    # exponential and the reciprocal correctly, the reference's values; "approx" takes the GPU's approximate
    # instructions (as vLLM), faster, with outputs that move as under any last-bit change
    # (docs/user_guide/expert_precision.md); "auto": "approx" on B200 and H200, else "exact".
    swiglu_math: str = "auto"

    # ---- parallelism ----
    # Tensor parallelism: ``tp_size`` ranks in this process, each on a device of its own with
    # its share of the attention heads and MLP columns and the K/V of its heads
    # (distributed/tensor_parallel.py). ``tp_devices``: the ranks' devices ("cuda:0,cuda:1");
    # default: the first ``tp_size`` CUDA devices.
    tp_size: int = 1
    tp_devices: str | None = None
    # Layer split: one model on several devices of one node, contiguous groups of layers per
    # device (more memory, not more speed; distributed/layer_split.py). "auto" / "auto:N": the
    # first N CUDA devices (all), layers balanced for the largest KV pool; "cuda:0,cuda:1":
    # these devices, balanced; "cuda:0=0-23,cuda:1=24-47": these layer ranges. The first
    # device is the home device (embeddings, LM head, sampling); ``device`` is ignored.
    device_map: str | None = None

    # ---- speculative decoding ----
    speculative_algorithm: str | None = None
    speculative_num_draft_tokens: int = 4
    speculative_ngram_max_n: int = 4
    speculative_ngram_min_n: int = 1
    # LFlash ("lflash": hierarchical verification, "lflash_single": one block per round): the
    # directory with the drafter's ``drafter.safetensors`` and ``metadata.json``
    speculative_draft_model_path: str | None = None
    # "lflash": draft candidates the first loop must confirm before another block is drafted
    speculative_lflash_min_match: int = 8
    # "lflash": most blocks one verified window spans (0: no limit)
    speculative_lflash_max_blocks: int = 16
    # "lflash", batches: a pass grows windows only when at least this fraction of the round's
    # requests would extend theirs (0: when any would); a window that stops keeps its last block
    speculative_lflash_min_active: float = 0.75
    # "lflash": choose hierarchical or single-block rounds by their measured throughput
    # (per batch-size bucket); False: every round is hierarchical
    speculative_lflash_adaptive: bool = True
    # "lflash": the chooser decides for decode batches of up to this many requests; bigger ones
    # (up to speculative_lflash_hierarchy_max_batch) run hierarchical rounds
    speculative_lflash_adaptive_max_batch: int = 1
    # "lflash": decode batches of more requests than this run single-block rounds (measured
    # on H200 and B200: windows pay for a lone request; for two, on short answers only); 0: never
    speculative_lflash_hierarchy_max_batch: int = 1
    # LFlash: the prompt of a request admitted while others decode rides in the next round's
    # verification forward (as 16-token slots) instead of a prefill forward of its own
    speculative_lflash_fold_prefill: bool = True

    def __post_init__(self) -> None:
        if self.tokenizer_path is None:
            self.tokenizer_path = self.model_path
        if isinstance(self.num_loops, str) and self.num_loops != "auto":  # (a command-line flag arrives as text)
            try:
                self.num_loops = int(self.num_loops)
            except ValueError:
                raise ValueError(f"num_loops must be an integer or 'auto', got {self.num_loops!r}") from None
        if self.depth_head_tau is not None and not 0.0 <= self.depth_head_tau <= 1.0:
            raise ValueError(f"depth_head_tau must lie in [0, 1], got {self.depth_head_tau}")
        if self.tp_size < 1 or self.tp_size > 8:
            raise ValueError(f"tp_size must be 1 to 8, got {self.tp_size}")
        if self.expert_precision not in ("checkpoint", "dequantized"):
            raise ValueError(f"expert_precision must be 'checkpoint' or 'dequantized', got {self.expert_precision!r}")
        if self.swiglu_math not in ("auto", "exact", "approx"):
            raise ValueError(f"swiglu_math must be 'auto', 'exact' or 'approx', got {self.swiglu_math!r}")
        if self.prefill_pack_tokens is not None and self.prefill_pack_tokens <= 0:
            raise ValueError("prefill_pack_tokens must be positive")
        # (each option's own values; how they combine, and with the engine: config/settings.py resolve_depth_schedule)
        if self.batch_order not in ("given", "longest"):
            raise ValueError(f"batch_order must be 'given' or 'longest', got {self.batch_order!r}")
        if self.depth_schedule not in (SYNC, CARRY):
            raise ValueError(f"depth_schedule must be {SYNC!r} or {CARRY!r}, got {self.depth_schedule!r}")
        if isinstance(self.stage_boundaries, str) and self.stage_boundaries.isdecimal():  # (a flag arrives as text)
            self.stage_boundaries = int(self.stage_boundaries)
        if self.stage_boundaries not in (None, "auto") and (
                type(self.stage_boundaries) is not int or self.stage_boundaries < 1):
            raise ValueError(f"stage_boundaries must be an integer >= 1, 'auto' or None, got {self.stage_boundaries!r}")
        if self.stage_side_stream not in (None, True, False):
            raise ValueError(f"stage_side_stream must be True, False or None, got {self.stage_side_stream!r}")
        if self.stage_side_sms is not None and (type(self.stage_side_sms) is not int or self.stage_side_sms < 0):
            raise ValueError(f"stage_side_sms is a count of SMs (an integer; 0: every SM), got {self.stage_side_sms!r}")
        if self.state_checkpoint_stride < 0 or self.state_dense_tokens < 0:
            raise ValueError("state_checkpoint_stride and state_dense_tokens must be >= 0")
