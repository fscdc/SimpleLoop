"""This engine's adapters, driven in process. ``Engine`` is looked up when an adapter is built (``from
simpleloop import Engine``), so a wrapper installed on the package (``tuning/measure.py``) is the one used."""

from __future__ import annotations

import functools
import os
import random
import statistics
import sys
import time

from ..common import OURS, apply_sets
from ..workloads import lengths_ok

_PKG = __package__.split(".")[0]  # this project's package (simpleloop)


def _sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _on_engine_device(fn):
    """Run an adapter's method with the thread on its engine's GPU. ``Engine`` gives the caller its own device back once
    it is built and after each ``generate``; a method that steps the scheduler or calls the model runner itself, or
    synchronizes the device, would otherwise launch the kernels of an engine on ``cuda:1`` on GPU 0."""

    @functools.wraps(fn)
    def run(self, *args, **kwargs):
        with self.engine.runner.device_scope():
            return fn(self, *args, **kwargs)

    return run


# ---------------------------------------------------------------------------------------------- fixed batches
class Throughput:
    """Fixed batches (``text/throughput.py``): ``run(prompts, out_len)`` -> seconds of one ``Engine.generate``."""

    name = OURS

    def __init__(self, a):
        from simpleloop import Engine

        kw = dict(model_path=a.model, dtype=a.dtype, skip_tokenizer_init=True, disable_radix_cache=True,
                  attention_backend=a.attention_backend, disable_cuda_graph=a.disable_cuda_graph,
                  cuda_graph_max_bs=max(a.batch_sizes))
        if a.num_loops:
            kw.update(num_loops=a.num_loops, max_loops=a.num_loops)
        if a.max_total_tokens:
            kw["max_total_tokens"] = a.max_total_tokens
        if a.device_map:
            kw["device_map"] = a.device_map
        if a.tp_size > 1:
            kw.update(tp_size=a.tp_size, tp_devices=a.tp_devices)
        apply_sets(kw, a.set)  # any other ServerArgs field
        self.engine = Engine(**kw)
        r = self.engine.runner
        self.vocab = r.vocab_size
        self.info = (f"{r.cache_layout.summary()}  kv_tokens={r.max_total_tokens}  depth={r.default_loops}  "
                     f"attn={r.attn_backend_name}  cuda_graph={r.graph_runner is not None}"
                     + (f"  split=[{r.split.describe()}]" if getattr(r, "split", None) else "")
                     + (f"  tp=[{r.tp.describe()}]" if getattr(r, "tp", None) else ""))
        self.last = None  # output ids of the latest run (--save-outputs)

    @_on_engine_device
    def run(self, prompts, out_len):
        import torch

        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        sp = {"max_new_tokens": out_len, "temperature": 0.0, "ignore_eos": True}
        sync()
        t = time.perf_counter()
        outs = self.engine.generate(input_ids=prompts, sampling_params=sp)
        sync()
        assert all(len(o["output_ids"]) == out_len for o in outs)
        self.last = [o["output_ids"] for o in outs]
        return time.perf_counter() - t


# ---------------------------------------------------------------------------------------------- serving
class Serving:
    """Many requests through the scheduler (``text/serving.py``): ``offline`` (all submitted at once) and
    ``online`` (Poisson arrivals, every token timed when the scheduler hands it back)."""

    name = OURS

    def __init__(self, a):
        from simpleloop import Engine

        kw = dict(model_path=a.model, dtype=a.dtype, skip_tokenizer_init=True,
                  disable_radix_cache=a.mode != "prefix", attention_backend=a.attention_backend,
                  max_running_requests=a.max_running, cuda_graph_max_bs=a.cuda_graph_max_bs or a.max_running,
                  mem_fraction_static=a.mem_fraction)
        if a.num_loops:
            kw.update(num_loops=a.num_loops, max_loops=a.num_loops)
        self.depth_mix = a.depth_mix
        if a.depth_mix:  # per-request depths (only this engine serves them): KV slots for the deepest
            kw["max_loops"] = max(a.depth_mix + ([a.num_loops] if a.num_loops else []))
        for k in ("kv_policy", "chunked_prefill_size", "max_total_tokens", "page_size", "load_format", "device",
                  "prefill_interleave_waiting", "prefill_refill_min"):
            if getattr(a, k) is not None:
                kw[k] = getattr(a, k)
        apply_sets(kw, a.set)  # any other ServerArgs field
        for flag in ("disable_cuda_graph", "enable_mixed_chunk", "disable_windowed_kv"):
            if getattr(a, flag):
                kw[flag] = True
        if a.schedule_conservativeness is not None:
            kw["schedule_conservativeness"] = a.schedule_conservativeness
        if a.device_map:
            kw["device_map"] = a.device_map
        if a.tp_size > 1:
            kw.update(tp_size=a.tp_size, tp_devices=a.tp_devices)
        self.engine = Engine(**kw)
        self.stop_ids = a.stop_ids
        self.slow_steps = a.slow_steps
        self.trace_gc = a.trace_gc
        self.arrival_hook = not a.no_arrival_hook
        r = self.engine.runner
        self.vocab = r.vocab_size
        self.kv_tokens = r.max_total_tokens
        gr = r.graph_runner
        windows = "".join(f" w{f.window}={n}" for f, n in zip(r.families[1:], r.family_capacity[1:]))
        self.info = (f"{r.cache_layout.summary()}  kv_tokens={r.max_total_tokens}{windows}  depth={r.default_loops}  "
                     f"policy={r.runtime.kv_policy}  attn={r.attn_backend_name}  graph_max_bs={gr.max_bs if gr else 0}  "
                     f"mixed={a.enable_mixed_chunk}  src={os.path.dirname(os.path.dirname(sys.modules[_PKG].__file__))}")

    def _reqs(self, prompts, out_lens, temperature, depths=None):
        """The requests of a run; ``depths``: each one's depth (default: ``--depth-mix`` drawn uniformly, the same for
        every run of the same prompts, else the checkpoint's default depth)."""
        from simpleloop.managers.io_struct import SamplingParams
        from simpleloop.managers.schedule_batch import Req

        r = self.engine.runner
        if depths is None:
            depths = [r.default_loops] * len(prompts)
            if self.depth_mix:
                rng = random.Random(len(prompts) * 7919 + sum(map(len, prompts)))
                depths = [rng.choice(self.depth_mix) for _ in prompts]
        return [Req(rid=f"b{i}", origin_input_ids=list(p),
                    sampling_params=SamplingParams(max_new_tokens=n, temperature=temperature,
                                                   ignore_eos=self.stop_ids is None, stop_token_ids=self.stop_ids),
                    num_loops=d, kv_policy=r.runtime.kv_policy)
                for i, (p, n, d) in enumerate(zip(prompts, out_lens, depths))]

    def _sync(self):
        _sync()

    def _log_prefills(self, sch) -> list[tuple]:
        """Record (seconds, requests, tokens) of every prefill from here on: wrappers on this scheduler instance (a mixed
        step that falls back to a plain prefill counts once; a slot's prefill, which runs beside decode steps, counts
        from its launch until its tokens are committed). ``_stop_log`` takes them off."""
        log, depth, slots = [], [0], []

        def wrap(fn):
            def run(reqs, chunks, **kw):
                depth[0] += 1
                t = time.perf_counter()
                try:
                    return fn(reqs, chunks, **kw)
                finally:
                    depth[0] -= 1
                    if not depth[0]:
                        log.append((time.perf_counter() - t, len(reqs), sum(chunks)))
            return run

        sch._run_prefill, sch._run_mixed = wrap(sch._run_prefill), wrap(sch._run_mixed)
        if hasattr(sch, "_advance_backlog_prefill"):
            # a pipelined backlog forward is read back (and the next one launched) by a step of
            # its own: one entry per forward, timed from that step
            advance = sch._advance_backlog_prefill

            def run_backlog():
                p = sch._inflight_backlog
                t = time.perf_counter()
                try:
                    return advance()
                finally:
                    log.append((time.perf_counter() - t, len(p.reqs), sum(p.chunks)))

            sch._advance_backlog_prefill = run_backlog
        if hasattr(sch, "_launch_slot"):
            launch, finish = sch._launch_slot, sch._finish_prefill

            def run_slot(reqs, chunks, *args):
                slots.append((time.perf_counter(), reqs[0], len(reqs), sum(chunks)))
                return launch(reqs, chunks, *args)

            def finish_slot(p):
                out = finish(p)
                if slots and any(q is slots[0][1] for q in p.reqs):  # (a forward's requests are sorted by depth)
                    t, _, n, tokens = slots.pop(0)
                    log.append((time.perf_counter() - t, n, tokens))
                return out

            sch._launch_slot, sch._finish_prefill = run_slot, finish_slot
        return log

    @staticmethod
    def _stop_log(sch) -> None:
        """The scheduler class's methods again."""
        for name in ("_run_prefill", "_run_mixed", "_advance_backlog_prefill", "_launch_slot", "_finish_prefill"):
            sch.__dict__.pop(name, None)

    @_on_engine_device
    def offline(self, prompts, out_lens, temperature):
        from simpleloop.managers.schedule_batch import Unfinished

        sch = self.engine.scheduler
        reqs = self._reqs(prompts, out_lens, temperature)
        retract0 = sch.num_retractions
        piped0 = getattr(sch, "num_pipelined_prefills", 0)
        sizes = []
        prefills = self._log_prefills(sch)
        self._sync()
        t = time.perf_counter()
        for q in reqs:
            sch.add_request(q)
        left = Unfinished(reqs)
        while left:
            sizes.append(len(sch.running))
            sch.step()
        sch.flush()
        self._sync()
        dt = time.perf_counter() - t
        self._stop_log(sch)
        got = [len(q.output_ids) for q in reqs]
        assert lengths_ok(got, out_lens, self.stop_ids)
        busy = [s for s in sizes if s]
        n = max(len(prefills), 1)
        return dt, dict(retractions=sch.num_retractions - retract0, steps=len(sizes),
                        pipelined=getattr(sch, "num_pipelined_prefills", 0) - piped0,
                        peak_running=max(sizes, default=0), mean_running=statistics.fmean(busy) if busy else 0.0,
                        cached_tokens=sum(q.cached_prefix_len for q in reqs), out_tokens=got,
                        # prefill steps stall the decoding requests: how many, how long, how full
                        prefill_steps=len(prefills), prefill_s=sum(x[0] for x in prefills),
                        prefill_reqs_per_step=sum(x[1] for x in prefills) / n,
                        prefill_tok_per_step=sum(x[2] for x in prefills) / n,
                        prefill_tok_max=max((x[2] for x in prefills), default=0))

    @_on_engine_device
    def online(self, prompts, out_lens, temperature, arrivals, depths=None):
        sch = self.engine.scheduler
        reqs = self._reqs(prompts, out_lens, temperature, depths)
        times = [[] for _ in reqs]
        steps: list[tuple] = []  # (seconds, start, running, waiting, running after, waiting after)
        gcs: list[tuple] = []
        if self.trace_gc:
            import gc

            def on_gc(phase, info, _t=[0.0]):
                if phase == "start":
                    _t[0] = time.perf_counter()
                elif time.perf_counter() - _t[0] > 0.02:
                    gcs.append((time.perf_counter() - _t[0], _t[0] - t0, info["generation"], info["collected"]))

        from simpleloop.entrypoints.engine_loop import burst_queue_of, mark_burst
        from simpleloop.managers.schedule_batch import RowsTaken

        rows = RowsTaken(reqs)  # (the requests that took a request row and have not ended: only they produce tokens)
        active = rows.active
        burst = burst_queue_of(self.engine.args)  # (an arrival that finds a deep queue joins a backlog, as the server has it)
        jits: list[tuple] = []
        if self.slow_steps:  # Triton kernels compiled or loaded during the run
            import torch
            from triton.runtime import jit as tjit

            compile0 = tjit.JITFunction._do_compile

            def timed_compile(fn, key, signature, device, constexprs, options, attrs, warmup):
                t = time.perf_counter()
                try:
                    return compile0(fn, key, signature, device, constexprs, options, attrs, warmup)
                finally:
                    spec = {k: v for k, v in attrs.items() if v} if isinstance(attrs, dict) else attrs
                    jits.append((time.perf_counter() - t, t - t0, f"{fn.__name__} {constexprs} {spec}"))

            tjit.JITFunction._do_compile = timed_compile
        self._sync()
        if self.slow_steps:
            print(f"  online run starts {time.strftime('%H:%M:%S')}  torch threads {torch.get_num_threads()}"
                  f"  cpus {os.cpu_count()} (affinity {len(os.sched_getaffinity(0))})", flush=True)
        t0 = time.perf_counter()
        if self.trace_gc:
            gc.callbacks.append(on_gc)
        nxt = [0]

        def feed() -> int:
            """Hand over the requests that have arrived. Also the scheduler's arrival hook: it
            calls this while a decode step is in flight (late commit), as a server's queue of
            incoming requests would be read."""
            now, n = time.perf_counter() - t0, 0
            while nxt[0] < len(reqs) and arrivals[nxt[0]] <= now:
                sch.add_request(reqs[nxt[0]])
                mark_burst(sch, reqs[nxt[0]], burst)
                nxt[0] += 1
                n += 1
            return n

        if self.arrival_hook and hasattr(sch, "arrival_hook"):
            sch.arrival_hook = feed
        sch.admit_hook = rows.add
        while nxt[0] < len(reqs) or sch.has_work():
            feed()
            now = time.perf_counter() - t0
            if not sch.has_work():
                time.sleep(max(0.0, arrivals[nxt[0]] - (time.perf_counter() - t0)))
                continue
            before = (now, len(sch.running), len(sch.waiting))
            sch.step()
            now = time.perf_counter() - t0
            steps.append((now - before[0], before[0], *before[1:], len(sch.running), len(sch.waiting)))
            keep = []
            for j in active:
                n = len(reqs[j].output_ids)
                if n > len(times[j]):
                    times[j].extend([now] * (n - len(times[j])))
                if not reqs[j].finished:
                    keep.append(j)
            active[:] = keep
        sch.flush()
        if hasattr(sch, "arrival_hook"):
            sch.arrival_hook = None
        sch.admit_hook = None
        dt = time.perf_counter() - t0
        assert lengths_ok([len(q.output_ids) for q in reqs], out_lens, self.stop_ids)
        if self.trace_gc:
            gc.callbacks.remove(on_gc)
        if self.slow_steps:
            tjit.JITFunction._do_compile = compile0
            print(f"  JIT {len(jits)} kernels compiled or loaded, {sum(j[0] for j in jits):.2f}s", flush=True)
            for d, start, name in sorted(jits, key=lambda j: j[1])[:40]:
                print(f"  JIT {1000 * d:.0f} ms at {start:.2f}s {name}"[:1500], flush=True)
            for d, start, r0, w0, r1, w1 in sorted(sorted(steps, reverse=True)[: self.slow_steps], key=lambda x: x[1]):
                print(f"  SLOW step {1000 * d:.0f} ms at {start:.2f}s  running {r0} -> {r1}  waiting {w0} -> {w1}", flush=True)
            for d, start, gen, n in gcs:
                print(f"  GC gen {gen} {1000 * d:.0f} ms at {start:.2f}s ({n} collected)", flush=True)
        return dt, times


# ---------------------------------------------------------------------------------------------- image batches
class Images:
    """Fixed batches of image prompts (``multimodal/images.py``): images handed over decoded (uint8 arrays)."""

    name = OURS

    def __init__(self, a):
        from simpleloop import Engine

        kw = dict(model_path=a.model, dtype="bfloat16", skip_tokenizer_init=True, disable_radix_cache=True,
                  cuda_graph_max_bs=max(a.batch_sizes), max_running_requests=max(max(a.batch_sizes), 8))
        if a.max_total_tokens:
            kw["max_total_tokens"] = a.max_total_tokens
        apply_sets(kw, getattr(a, "set", None) or [])
        self.engine = Engine(**kw)
        r = self.engine.runner
        self.info = f"kv_tokens={r.max_total_tokens} cuda_graph={r.graph_runner is not None} attn={r.attn_backend_name}"

    @_on_engine_device
    def run(self, ids, images, out_len):
        import torch

        sp = {"max_new_tokens": out_len, "temperature": 0.0, "ignore_eos": True}
        torch.cuda.synchronize()
        t = time.perf_counter()
        outs = self.engine.generate(input_ids=ids, image_data=[[im] for im in images], sampling_params=sp)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        assert all(len(o["output_ids"]) == out_len for o in outs)
        return dt, [o["meta_info"]["prompt_tokens"] for o in outs]


# ---------------------------------------------------------------------------------------------- accuracy
class Scorer:
    """Batched prefill log-likelihoods through the engine's model runner (the serving kernels), each
    request at the depth being evaluated.

    The requests do not pass the scheduler, so the scorer applies its limits itself: a depth must pass the checks
    of ``Scheduler.add_request`` (the checkpoint's trained range, the engine's ``max_loops``), a sequence must fit
    the context window, and a batch takes at most the request rows that are free (``--max-running`` sizes the
    request table) and the KV pool's tokens. A sequence longer than ``max_tokens`` runs in a batch of its own."""

    def __init__(self, engine, max_tokens: int = 12288, max_seqs: int = 128):
        self.engine, self.runner, self.max_tokens, self.max_seqs = engine, engine.runner, max_tokens, max_seqs

    def check(self, seqs, depth) -> None:
        """Refuse what the engine would refuse of these requests, before anything is allocated."""
        r = self.runner
        if isinstance(depth, bool) or not isinstance(depth, int):
            raise ValueError(f"a scoring depth is an integer, got {depth!r}")
        allow = bool(getattr(getattr(self.engine, "args", None), "allow_untrained_loop_config", False))
        r.loop_spec.check_loops(depth, allow)
        if depth > r.max_loops:
            raise ValueError(f"num_loops={depth} exceeds the engine's max_loops={r.max_loops}")
        for s in seqs:
            if not len(s):
                raise ValueError("an empty scoring sequence")
            if len(s) >= r.max_context_len:
                raise ValueError(f"a scoring sequence of {len(s)} tokens does not fit the context window "
                                 f"(max_context_len={r.max_context_len})")

    def _limits(self) -> tuple[int, int]:
        """(sequences, tokens) of one batch: at most the request rows free now and the KV pool's size."""
        seqs = min(self.max_seqs, self.runner.req_to_token_pool.available_size())
        if seqs < 1:
            raise RuntimeError("no free request row for a scoring batch")
        return seqs, min(self.max_tokens, self.runner.max_total_tokens)

    @_on_engine_device
    def _forward(self, seqs, depth, rows_of):
        import torch

        from simpleloop.managers.io_struct import SamplingParams
        from simpleloop.managers.schedule_batch import Req, build_forward_batch, kv_needs
        from simpleloop.model_executor.forward_batch import ForwardMode

        self.check(seqs, depth)
        r = self.runner
        reqs = []
        try:
            for i, ids in enumerate(seqs):
                req = Req(rid=f"s{i}", origin_input_ids=list(ids), sampling_params=SamplingParams(), num_loops=depth,
                          kv_policy=r.runtime.kv_policy)
                req.req_pool_idx = r.req_to_token_pool.alloc()
                if req.req_pool_idx is None:
                    raise RuntimeError(f"no free request row for a scoring batch of {len(seqs)} sequences")
                reqs.append(req)
            # every KV family's rows first, as the scheduler does (a windowed family that ran short inside
            # build_forward_batch would raise with family 0's rows taken): what the prefix cache holds of earlier
            # tasks / depths is evicted as far as needed
            fb = None
            if self.engine.scheduler._ensure(kv_needs(r, reqs, [len(s) for s in seqs])):
                fb = build_forward_batch(r, ForwardMode.EXTEND, reqs, [list(s) for s in seqs], logits_mode="all")
            if fb is None:
                raise RuntimeError(f"no KV room for a scoring batch of {sum(map(len, seqs))} tokens")
        except BaseException:  # (the request rows taken so far go back with any failure before the forward)
            for req in reqs:
                r.req_to_token_pool.free(req.req_pool_idx)
            raise
        starts, rows = [], []
        off = 0
        for ids, want in zip(seqs, rows_of):
            starts.append(len(rows))
            rows.extend(off + j for j in want)
            off += len(ids)
        try:
            logits = r.forward(fb, logits_rows=torch.tensor(rows, dtype=torch.int64, device=r.device))
            logp = torch.log_softmax(logits.float(), -1)
        finally:
            self._release(reqs, fb)
            for req in reqs:
                r.req_to_token_pool.free(req.req_pool_idx)
        return logp, starts

    def _release(self, reqs, fb):
        from simpleloop.managers.schedule_batch import release_req_kv

        off = 0
        for req, n in zip(reqs, fb.extend_lens):
            release_req_kv(self.runner, req, fb.out_cache_loc[off : off + n], fb)
            off += n

    def batches(self, items):
        max_seqs, max_tokens = self._limits()
        cur, n = [], 0
        for it in items:
            if cur and (n + len(it[0]) > max_tokens or len(cur) >= max_seqs):
                yield cur
                cur, n = [], 0
            cur.append(it)
            n += len(it[0])
        if cur:
            yield cur

    def continuation_logprobs(self, pairs, depth):
        """[(context ids, continuation ids)] -> sum log p(continuation | context) per pair."""
        import torch

        out = []
        items = [(c + x, len(c), x) for c, x in pairs]
        for c, x in pairs:
            if not len(c) or not len(x):
                raise ValueError("a scored continuation needs a context token and a continuation token")
        self.check([it[0] for it in items], depth)  # (all of them before the first batch runs)
        for batch in self.batches(items):
            seqs = [b[0] for b in batch]
            rows_of = [list(range(b[1] - 1, b[1] - 1 + len(b[2]))) for b in batch]
            logp, starts = self._forward(seqs, depth, rows_of)
            for (_, _, cont), s in zip(batch, starts):
                idx = torch.arange(s, s + len(cont), device=logp.device)
                out.append(float(logp[idx, torch.tensor(cont, device=logp.device)].sum()))
        return out

    def last_logprobs(self, prompts, depth, candidates):
        """[prompt ids] -> log p(candidate token) at the last position, for each candidate token."""
        import torch

        out = []
        items = [(p,) for p in prompts]
        self.check(prompts, depth)  # (all of them before the first batch runs)
        for batch in self.batches(items):
            seqs = [b[0] for b in batch]
            logp, starts = self._forward(seqs, depth, [[len(s) - 1] for s in seqs])
            sel = logp[:, torch.tensor(candidates, device=logp.device)]
            out.extend(sel[s].tolist() for s in starts)
        return out


def loop_spec(model: str):
    """The checkpoint's loop spec (its model class's): default depth and trained range."""
    from simpleloop.models.registry import get_model_class
    from simpleloop.utils.hf_config import load_hf_config

    cfg = load_hf_config(model)
    return get_model_class(cfg.get("architectures")).get_loop_spec(cfg)


def default_depth(model: str) -> int:
    """The checkpoint's default loop depth (its model class's loop spec)."""
    return loop_spec(model).default_loops


class Accuracy:
    """The accuracy tasks' view of this engine: ``generate`` (``Engine.generate``: text prompts through the
    engine's tokenizer, or token ids with images), ``tokenizer`` and ``scorer`` (log-likelihoods), at any depth
    up to ``max(depths)``."""

    name = OURS

    def __init__(self, model: str, depths=None, max_running: int = 256, sets=(), **_):
        from simpleloop import Engine, ServerArgs

        spec = loop_spec(model)
        self.default_depth = spec.default_loops
        depths = list(depths or [self.default_depth])
        for d in depths:
            if isinstance(d, bool) or not isinstance(d, int):
                raise ValueError(f"a loop depth is an integer, got {d!r}")
        kw = dict(model_path=model, device="cuda", dtype="bfloat16", max_loops=max(depths + [self.default_depth]),
                  max_running_requests=max_running)
        apply_sets(kw, list(sets))
        args = ServerArgs(**kw)
        # every depth by the scheduler's rules for a request (Scheduler.add_request), before the weights load: the
        # scoring tasks' requests do not pass the scheduler, and a depth one task refuses must not run in another
        for d in depths:
            spec.check_loops(d, args.allow_untrained_loop_config)
            if args.max_loops and d > args.max_loops:
                raise ValueError(f"num_loops={d} exceeds max_loops={args.max_loops}")
        self.engine = Engine(args)
        self.tokenizer = self.engine.tokenizer
        self.scorer = Scorer(self.engine)
        self.info = f"depth={self.default_depth} max_loops={kw['max_loops']}"

    def generate(self, prompts, sampling_params):
        """``Engine.generate(prompts, sampling_params)``: text in, ``{"text", "output_ids", "meta_info"}`` out."""
        return self.engine.generate(prompts, sampling_params)

    def generate_ids(self, ids: list[list[int]], sampling_params: list[dict], images: list[list[bytes]] | None = None):
        """Token prompts (with an image placeholder per image) -> output token ids per prompt. ``last_prompt_lens``:
        the prompts' lengths as the engine ran them (each image's tokens included)."""
        outs = self.engine.generate(input_ids=ids, sampling_params=sampling_params,
                                    image_data=None if images is None else [list(x) or None for x in images])
        self.last_prompt_lens = [o["meta_info"]["prompt_tokens"] for o in outs]
        return [list(o["output_ids"]) for o in outs]
