"""Multi-request prefill graphs ("chunk graphs").

An eager prefill forward launches the kernels of ``layers x loops`` layer visits from the host. On one GPU a
forward of thousands of tokens hides that behind its computation. With tensor parallelism one process launches
every rank's kernels, the ranks taking turns at each all-reduce (``distributed/tensor_parallel.py``), and from
four ranks on the GPUs wait for the host: IQuest-40B's eager prefill at TP=4 left its ranks idle 83-250 ms of
875, and at TP=8 it ran at 9.2k tok/s against vLLM's 34.7k (round 4). A model whose layer visits launch many
kernels waits for the host on one GPU too (``LoopCausalLM.prefill_launch_bound``): Inkling 2 Mini's eager
forward costs about 60 ms of launches on B200 whatever its size (8 photos' prompts, 1600 tokens: 77-84 ms
eagerly, 40 ms as a graph). A chunk graph is a prefill forward of up to ``b`` requests and ``n`` tokens in all, any of them behind
KV already in the cache (a later chunk of a long prompt, a prefix-cache hit), captured once per (n, b) and
replayed: one launch per rank instead of thousands.

* Buckets: ``n`` from ``CHUNK_TOKENS`` (``CHUNK_TOKENS_LAUNCH_BOUND`` for a launch-bound model on one device)
  up to the engine's chunk size, ``b`` from ``CHUNK_REQS``. A batch of t tokens and k requests replays the
  smallest captured (n >= t, b >= k): its tokens first, then padding tokens, then requests without tokens.
  Padding tokens write KV and states only into the reserved slot. On the trtllm backend they sit at position
  0 and no request's query covers them; with the backend's ``chunk_graph_pad_request`` they form one more
  request on the reserved row (positions 0, 1, ...), so that every row of the forward is a real query and
  holds finite values (Inkling's MoE routes every row).
* Attention: the backend's prefill kernels over static tables whose request count (b) and query bound (n) the
  capture fixes; ``init_forward_metadata_replay_chunk_graph`` rewrites the tables before every replay. The
  kernels' outputs are those of the exact call, bit for bit (the larger grid's extra programs have no work).
* State slots (Inkling's short-convolution windows) read the inputs of earlier tokens of the same forward
  from the forward's rows: each token's index within its request comes from a static buffer
  (``ForwardBatch.ext_offsets``), written before every replay.
* Images (a model that takes images): a static overlay as in the prefill and mixed graphs
  (``CudaGraphRunner._write_images``).
* The LM head runs inside the graph on each request's last token (``last``), into one logits buffer.
* Captured at start-up for the server's depth, on the decode graphs' stream and pool, after the other graphs.
  Batches of another depth or of mixed depths and batches that want every token's logits run eagerly.

``prefill_chunk_graph``: None (the default) turns them on for tensor parallelism over more than two ranks and
for a one-device engine whose model's eager prefill is launch-bound; True / False as given.
"""

from __future__ import annotations

import bisect
import logging
import time

import numpy as np
import torch

from simpleloop.model_executor.forward_batch import ForwardBatch, ForwardMode

logger = logging.getLogger(__name__)

# token buckets up to the engine's chunk size (which is always one), and request buckets
CHUNK_TOKENS = (1024, 2048, 4096, 8192, 16384)
# a model whose eager prefill is bound by its kernel launches (``LoopCausalLM.prefill_launch_bound``): its
# forwards of a few hundred tokens are what the graphs save most on (Inkling 2 Mini on B200: about 60 ms of
# launches against 10-15 ms of kernels at 256-512 tokens)
CHUNK_TOKENS_LAUNCH_BOUND = (256, 512, 1024, 2048, 4096, 8192, 16384)
# ... up to the largest forward the device computes in less time than an eager forward's launches take: beyond it
# an eager forward waits for the device anyway, and a graph only adds its bucket's padding. Inkling 2 Mini, eager
# against graph: B200 eager 63-78 ms up to 4096 tokens, graphs 10.7 ms at 256 to
# 50.1 at 4096, 93.2 against 93.6 at 8192 (6000 tokens padded to 8192: 94.2 against 71.5); H200 eager 57-62 ms up to
# 1024 tokens, graphs 18.3 at 256 to 43.9 at 1024, but 73.5 against 75.8 at 2048 (1600 tokens padded to 2048: 75.3
# against 65.0). By compute capability major; other GPUs as the smaller one.
CHUNK_MAX_TOKENS_LAUNCH_BOUND = {10: 4096, 9: 1024}
# (four request buckets: an empty request costs the context kernel a few CTAs without work. IQuest-40B TP=8:
# 1 / 2 / 4 / ... / 64 took 28 graphs and 21.6 s of the start-up, these 16 graphs and 14.2 s, for the same prefill)
CHUNK_REQS = (1, 4, 16, 64)


def launch_bound(runner) -> bool:
    """A one-device engine whose model's eager prefill waits for the host (``prefill_launch_bound``)."""
    return (bool(getattr(getattr(runner, "model", None), "prefill_launch_bound", False))
            and getattr(runner, "tp", None) is None and getattr(runner, "split", None) is None)


def max_tokens_launch_bound(device: torch.device) -> int:
    """The largest chunk graph of a launch-bound model on one ``device`` (``CHUNK_MAX_TOKENS_LAUNCH_BOUND``)."""
    major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 0
    return CHUNK_MAX_TOKENS_LAUNCH_BOUND.get(major, min(CHUNK_MAX_TOKENS_LAUNCH_BOUND.values()))


def chunk_graph_blocker(runner, backend) -> str | None:
    """Why this engine cannot have chunk graphs (None: it can)."""
    args = runner.args
    if not getattr(backend, "supports_chunk_graph", False):
        return f"not with the {runner.attn_backend_name} attention backend"
    if getattr(runner, "split", None) is not None:
        return "not with a layer split (its outputs are the one-device engine's, bit for bit)"
    if args.speculative_algorithm:
        return "not with speculative decoding"
    return None


def resolve_chunk_graphs(runner, backend) -> bool:
    """``prefill_chunk_graph`` of one engine, recorded on ``runner.settings``."""
    want = runner.args.prefill_chunk_graph
    tp = getattr(runner, "tp", None)
    if want is None:
        many = tp is not None and tp.size > 2
        model = launch_bound(runner)
        want = many or model
        src = "rule"
        why = ("tensor parallelism over more than two ranks: eager forwards wait for the host" if many
               else "the model's eager prefill is bound by launching its kernels" if model
               else "on with tensor parallelism over more than two ranks, or for a model whose eager prefill is "
                    "launch-bound, only")
    else:
        src, why = "argument", ""
    blocker = chunk_graph_blocker(runner, backend) if want else None
    if blocker is not None:
        src, why = "fixed", blocker + (" (asked for)" if src == "argument" else "")
    on = bool(want) and blocker is None
    runner.settings.record("prefill_chunk_graph", on, src, why)
    return on


class ChunkGraphs:
    """The chunk graphs of a ``CudaGraphRunner`` (its ``chunk``), captured here."""

    def __init__(self, gr):
        from simpleloop.model_executor.cuda_graph_runner import _gc_frozen

        self._gc_frozen = _gc_frozen
        self.gr = gr
        r = self.runner = gr.runner
        chunk = r.args.chunked_prefill_size
        bound = launch_bound(r)
        buckets = CHUNK_TOKENS_LAUNCH_BOUND if bound else CHUNK_TOKENS
        self.tokens = [t for t in buckets if t < chunk] + [chunk]
        if bound:  # (beyond the cap an eager forward waits for the device, not for the host)
            top = max_tokens_launch_bound(r.device)
            self.tokens = [t for t in self.tokens if t <= top] or [min(chunk, top)]
        self.reqs = [b for b in CHUNK_REQS if b <= r.args.max_running_requests]
        cap = min(r.args.max_running_requests, CHUNK_REQS[-1])
        if bound and cap not in self.reqs:  # (a running bound between two buckets is one: 32 prompts of a bound of 32)
            self.reqs.append(cap)
        # padding tokens as one more request on the reserved row (see the module docstring): its positions, and
        # the row's entries its index tables read, stay within the context length
        self.pad_req = bool(getattr(gr.backend, "chunk_graph_pad_request", False))
        if self.pad_req:
            ctx = r.max_context_len
            self.tokens = [t for t in self.tokens if t <= ctx] or [min(chunk, ctx)]
        self.states = bool(r.state_family)  # conv windows: each token's index within its request
        dev = r.device
        n, b = self.tokens[-1], self.reqs[-1]
        self.input_ids = torch.zeros(n, dtype=torch.int64, device=dev)
        self.positions = torch.zeros(n, dtype=torch.int64, device=dev)
        self.out_cache_locs = [torch.zeros(n, dtype=torch.int64, device=dev) for _ in range(gr.n_fam)]
        self.token_rows = torch.full((n,), gr.dummy_row, dtype=torch.int64, device=dev)
        self.ext_off = torch.zeros(n, dtype=torch.int32, device=dev) if self.states else None
        self.arange = torch.arange(n, dtype=torch.int64, device=dev)
        self.last = torch.zeros(b, dtype=torch.int64, device=dev)  # row of each request's last token
        # one logits buffer for every chunk graph (an output per graph would keep b x vocabulary floats each)
        self.logits = torch.empty(b, r.vocab_size, dtype=torch.float32, device=dev)
        self.overlay = gr._overlay(n, getattr(r.model, "image_spec", None))
        gr.backend.init_chunk_graph_state(n, b)
        self.graphs: dict[tuple[int, int, int], object] = {}
        self.replays = 0
        t0 = time.perf_counter()
        for n in reversed(self.tokens):  # largest first, so that the smaller ones reuse its memory
            # one eager run per token bucket before its first capture (its GEMM shapes, lazily loaded kernels); the request
            # buckets of a token bucket differ in the attention tables and in the LM head's rows, which that run covers
            for i, b in enumerate([b for b in reversed(self.reqs) if b <= n]):
                self._capture(n, b, r.default_loops, warm=i == 0)
        logger.info("captured %d chunk graphs (depth %d; %s tokens x up to %d requests) in %.1fs", len(self.graphs),
                    r.default_loops, "/".join(map(str, self.tokens)), self.reqs[-1], time.perf_counter() - t0)

    # ---------------------------------------------------------------- capture
    def _reset(self) -> None:
        self.input_ids.zero_()
        self.positions.zero_()
        for t in self.out_cache_locs:
            t.zero_()
        self.token_rows.fill_(self.gr.dummy_row)
        self.last.zero_()
        if self.ext_off is not None:
            self.ext_off.zero_()
        if self.overlay is not None:
            self.overlay.mask.zero_()
            self.overlay.dirty = False

    def _batch(self, n: int, b: int, depth: int) -> ForwardBatch:
        r, gr = self.runner, self.gr
        lens = [n // b] * b
        lens[-1] += n - sum(lens)
        rows = [gr.dummy_row] * (b + self.pad_req)
        lens = lens + [0] * self.pad_req  # (the padding request: empty at capture)
        if self.ext_off is not None:  # (positions stay 0: the capture's tokens read no conv states)
            self.ext_off[:n].copy_(torch.cat([self.arange[:m] for m in lens]))
        return ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            input_ids=self.input_ids[:n],
            positions=self.positions[:n],
            out_cache_loc=self.out_cache_locs[0][:n],
            out_cache_locs=None if r.kv_map is None else [t[:n] for t in self.out_cache_locs],
            kv_map=r.kv_map,
            req_pool_indices=rows,
            seq_lens=list(lens),
            extend_lens=list(lens),
            num_loops=[depth] * len(rows),
            req_to_token_pool=r.req_to_token_pool,
            kv_pool=r.kv_pool,
            attn_backend=gr.backend,
            cache_layout=r.cache_layout,
            logits_mode="all",
            token_rows=self.token_rows[:n],
            mm=self.overlay,
            ext_offsets=None if self.ext_off is None else self.ext_off[:n],
        )

    def _run(self, fb: ForwardBatch, b: int) -> None:
        """The graph's body: the loop program, then the LM head on the requests' last tokens."""
        r = self.runner
        hidden = r.loop_runner.run(r.model, fb)
        self.logits[:b].copy_(r.model.compute_logits(hidden.index_select(0, self.last[:b])))

    @torch.no_grad()
    def _capture(self, n: int, b: int, depth: int, warm: bool) -> None:
        gr = self.gr
        self._reset()
        fb = self._batch(n, b, depth)
        gr.backend.init_forward_metadata_capture_chunk_graph(fb)
        torch.cuda.synchronize()
        if warm:  # (on the current stream: see CudaGraphRunner._capture_mixed)
            hidden = self.runner.loop_runner.run(self.runner.model, fb)
            for rows in self.reqs:
                if rows <= n:
                    self.runner.model.compute_logits(hidden.index_select(0, self.last[:rows]))
            torch.cuda.synchronize()
        fb.scratch.clear()
        graph = gr._new_graph()  # (tensor parallelism: a graph per rank)
        with self._gc_frozen(), gr._capturing(graph, gr.pool, gr.stream):
            self._run(fb, b)
        gr.pool = graph.pool()
        self.graphs[(n, b, depth)] = graph

    # ----------------------------------------------------------------- replay
    def _key(self, tokens: int, reqs: int, depth: int) -> tuple[int, int, int] | None:
        i, j = bisect.bisect_left(self.tokens, tokens), bisect.bisect_left(self.reqs, reqs)
        if i == len(self.tokens) or j == len(self.reqs):
            return None
        key = (self.tokens[i], self.reqs[j], depth)
        return key if key in self.graphs else None

    def can_run(self, fb: ForwardBatch) -> bool:
        if not (fb.forward_mode == ForwardMode.EXTEND and fb.logits_mode == "last" and fb.mixed_split is None
                and fb.token_rows is not None and fb.num_loops[0] == fb.num_loops[-1]
                and self.gr._images_ok(fb, self.overlay)):
            return False
        key = self._key(fb.num_tokens, fb.batch_size, fb.num_loops[0])
        return key is not None and self.gr.backend.chunk_graph_fits(fb.seq_lens, fb.extend_lens, key[0])

    def replay(self, fb: ForwardBatch) -> torch.Tensor:
        """Logits [k, V] of the k requests' last tokens: a view of the graphs' shared buffer, valid until the next
        chunk-graph replay."""
        from simpleloop.utils.device import copy_h2d, h2d

        t, k = fb.num_tokens, fb.batch_size
        n, b, depth = self._key(t, k, fb.num_loops[0])
        ids = self.gr._write_images(self.overlay, fb)  # (the batch's ids, image placeholders mapped to 0)
        self.input_ids[:t].copy_(ids)
        self.positions[:t].copy_(fb.positions)
        for g, dst in enumerate(self.out_cache_locs):
            dst[:t].copy_(fb.out_cache_loc if fb.out_cache_locs is None else fb.out_cache_locs[g])
        self.token_rows[:t].copy_(fb.token_rows)
        pad = n - t
        if self.ext_off is not None:  # each token's index within its request (the padding request's too)
            off = np.concatenate([np.arange(m, dtype=np.int32) for m in fb.extend_lens] + [np.arange(pad, dtype=np.int32)])
            copy_h2d(self.ext_off[:n], torch.from_numpy(off), torch.int32)
        if pad:  # padding tokens: the reserved slot (position 0, or the padding request's positions 0, 1, ...)
            self.input_ids[t:n].zero_()
            if self.pad_req:
                self.positions[t:n].copy_(self.arange[:pad])
            else:
                self.positions[t:n].zero_()
            for dst in self.out_cache_locs:
                dst[t:n].zero_()
            self.token_rows[t:n].fill_(self.gr.dummy_row)
        last = [s + m - 1 for s, m in zip(fb.extend_start_loc, fb.extend_lens)]
        self.last[:b].copy_(h2d(last + [0] * (b - k), torch.int64, self.last.device))
        self.gr.backend.init_forward_metadata_replay_chunk_graph(n, b, fb.req_pool_indices, fb.seq_lens, fb.extend_lens)
        self.graphs[(n, b, depth)].replay()
        self.replays += 1
        return self.logits[:k]
