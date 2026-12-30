"""Offline engine: tokenizer + ModelRunner + Scheduler in one process.

SGLang splits these into TokenizerManager / Scheduler / Detokenizer processes
talking over ZMQ; the Scheduler here keeps the same request-in / result-out shape so
it can move behind a process boundary (and an HTTP server) without changes.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import itertools
import logging
import threading
import time
import weakref
from typing import Any

import torch

from simpleloop.config.server_args import ServerArgs
from simpleloop.kernels import cublaslt, gemm, jit_variants, zero_lane_scratch
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.managers.schedule_batch import Req, Unfinished, request_depth
from simpleloop.managers.scheduler import Scheduler
from simpleloop.model_executor.model_runner import ModelRunner, engine_devices
from simpleloop.multimodal import expand_prompt, make_items
from simpleloop.utils.device import device_turns
from simpleloop.utils.hf_config import HFConfig, resolve_model_path
from simpleloop.utils.tokenizer import load_tokenizer

logger = logging.getLogger(__name__)


# engines are built one at a time (PyTorch's default dtype, which a build sets, is the process's)
_BUILDING = threading.RLock()
_LAST_ON: dict = {}  # device -> the engine that ran there last (a weak reference: ``Engine._take_over``)


@contextlib.contextmanager
def _caller_device():
    """Restore the thread's current CUDA device on exit (the engine binds its own while it is built)."""
    prev = torch.cuda.current_device() if torch.cuda.is_initialized() else 0
    try:
        yield
    finally:
        if torch.cuda.is_initialized() and torch.cuda.current_device() != prev:
            torch.cuda.set_device(prev)


class Engine:
    _started = False  # its start-up has ended

    def __init__(self, server_args: ServerArgs | None = None, hf_config: HFConfig | None = None, **kwargs: Any):
        # (an engine on another GPU binds it while it is built, ``ModelRunner.bind_device``: the caller's thread
        # gets its own current device back)
        with _caller_device():
            self._build(server_args, hf_config, **kwargs)

    def _build(self, server_args: ServerArgs | None, hf_config: HFConfig | None, **kwargs: Any) -> None:
        from simpleloop.tuning import tuned

        self.tuning = None
        if server_args is None:
            # a tuning profile (SIMPLELOOP_TUNING_PROFILE) fills the arguments the caller left unset
            from simpleloop.tuning.profile import fill_kwargs

            kwargs, self.tuning = fill_kwargs(kwargs)
            # then the settings a search chose for this machine and model (python -m simpleloop.profile MODEL)
            kwargs, self.tuned = tuned.fill_kwargs(kwargs, hf_config)
        else:
            # (a copy: start-up resolves arguments in place, and the caller's may describe another engine next)
            server_args = copy.copy(server_args)
            self.tuned = tuned.fill_args(server_args, hf_config)
        self.args = server_args or ServerArgs(**kwargs)
        self._devices = engine_devices(self.args)
        self._turns = device_turns(self._devices)
        self._on_devices(lambda: self._start(hf_config))

    def _start(self, hf_config: HFConfig | None) -> None:
        """Build the runner and the scheduler of ``args``, and run what start-up runs: one engine at a time, once it has its
        devices (one that waits for a busy GPU keeps no other from theirs)."""
        with _BUILDING:
            self._start_up(hf_config)
        self._started = True

    def _start_up(self, hf_config: HFConfig | None) -> None:
        from simpleloop.tuning import tuned

        # the Triton kernel variants the start-up's runs miss are compiled at its end, not while serving
        # (kernels/jit_variants.py)
        with jit_variants.recording() as jit_rec:
            self.runner = ModelRunner(self.args, hf_config=hf_config)
            if self.tuning is not None and self.tuning["profile"]:
                from simpleloop.tuning.profile import check

                check(self.runner, self.tuning)
            self.tokenizer = None
            if not self.args.skip_tokenizer_init:
                self.tokenizer = load_tokenizer(resolve_model_path(self.args.tokenizer_path))
            self.scheduler = Scheduler(self.args, self.runner, self._eos_ids())
            # kernels whose configuration (not only their integer classes) follows a forward's tokens: the model
            # runs them for forwards up to the chunk size (Inkling2.warm_up_prefill_kernels)
            warm = getattr(getattr(self.runner, "model", None), "warm_up_prefill_kernels", None)
            if jit_rec is not None and warm is not None:
                warm(int(self.args.chunked_prefill_size))
        n, secs = jit_variants.compile_recorded(jit_rec)
        if jit_rec is not None:
            # the sampler's greedy kernels (layers/sampler.py ``_argmax``): their launch follows a batch's row count,
            # and no start-up run samples
            from simpleloop.layers.sampler import warm_up_argmax

            t = time.perf_counter()
            n += warm_up_argmax(self.runner.device, self.runner.vocab_size)
            secs += time.perf_counter() - t
        self.runner.startup.update(jit_variants=n, jit_variants_seconds=secs)
        if jit_rec is not None:
            logger.info("start-up: %d Triton kernel variants compiled ahead of serving (%.1fs)", n, secs)
        # the kernels cuBLAS picks by an eager forward's rows, loaded now: a first use while serving waits for the
        # device's queue (kernels/gemm.py warm_up_rows)
        products = getattr(getattr(self.runner, "model", None), "prefill_products", None)
        if products is not None and gemm.WARM_ROWS_STEP > 0 and len(self._devices) == 1:
            with self.runner.eager_gemms():
                rows, secs = gemm.warm_up_rows(products(int(self.args.chunked_prefill_size)))
            self.runner.startup.update(prefill_products=rows, prefill_products_seconds=round(secs, 3))
        # what start-up left behind, collected now: Python collects its oldest generation once it has grown by a
        # quarter of what survived the last full collection (the graph captures', ``cuda_graph_runner``), and the
        # objects made after that collection otherwise tipped it within the first large load (TML: one 0.24 s pause
        # over 0.7 M objects in its first offline load, none in a repeat)
        t = time.perf_counter()
        gc.collect()
        self.runner.startup["gc_collect_seconds"] = round(time.perf_counter() - t, 3)
        self._rid = itertools.count()
        self._serving = threading.Lock()  # one ``generate`` call at a time (calls from several threads take turns)
        self._server: int | None = None  # the thread of the call that runs
        self._call: list[Req] = []  # the requests of the ``generate`` call that runs, or did not return (``release_call``)
        # the machine-dependent settings and who decided each (config/settings.py)
        for name in (self.tuning or {}).get("args_applied") or {}:
            d = self.runner.settings.decisions.get(name)
            if d is not None and d.source == "argument":
                d.source = "profile"
        tuned.record_decisions(self.runner.settings, self.tuned)
        logger.info("%s", self.runner.settings.report())

    @property
    def settings(self):
        """The resolved machine-dependent settings: ``{name: Decision(value, source, reason)}``."""
        return self.runner.settings.decisions

    def _eos_ids(self) -> set[int]:
        ids: set[int] = set()
        eos = self.runner.hf_config.get("eos_token_id")
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, list):
            ids.update(eos)
        if self.tokenizer is not None and self.tokenizer.eos_token_id is not None:
            ids.add(self.tokenizer.eos_token_id)
        return ids

    @property
    def image_spec(self):
        """What image inputs need (``multimodal.ImageSpec``), or None: the model takes no images
        (or its vision tower is off, ``disable_vision``)."""
        return self.runner.model.image_spec

    def generate(
        self,
        prompt: str | list[str] | None = None,
        sampling_params: dict | SamplingParams | list | None = None,
        input_ids: list[int] | list[list[int]] | None = None,
        image_data: Any = None,
    ) -> dict | list[dict]:
        """``image_data``: the images of a prompt with images (Inkling 2 Mini): for one prompt an
        image or a list of images, for a list of prompts a list with an entry per prompt (an
        image, a list, or None). An image is encoded bytes, a data URL, base64 text, a local
        path, a PIL image or a uint8 array; the prompt holds one image placeholder per image
        (the image token, ``image_spec.image_token_id``, as the chat template writes it), in
        order."""
        with self.runner.device_scope():  # (the engine's device, whichever thread calls; the caller's after)
            return self._generate(prompt, sampling_params, input_ids, image_data)

    def _generate(self, prompt, sampling_params, input_ids, image_data) -> dict | list[dict]:
        single = isinstance(prompt, str) or (input_ids is not None and input_ids and isinstance(input_ids[0], int))
        if input_ids is None:
            if self.tokenizer is None:
                raise ValueError("pass input_ids when skip_tokenizer_init=True")
            if prompt is None:
                raise ValueError("pass prompt or input_ids")
            prompts = [prompt] if isinstance(prompt, str) else list(prompt)
            input_ids = [self.tokenizer.encode(p) for p in prompts]
        elif single:
            input_ids = [input_ids]
        input_ids = [list(ids) for ids in input_ids]
        vocab = self.runner.input_vocab_size
        for ids in input_ids:
            # every prompt before any is queued; as the HTTP front checks them (``protocol._token_ids``): an id outside
            # the embedding table is read past its end on the device (``kernels/triton_ops.embed_rows`` does not check)
            if ids and (min(ids) < 0 or max(ids) >= vocab):
                raise ValueError(f"input_ids holds a token id outside [0, {vocab})")
            if not ids:  # (also a text prompt that tokenizes to nothing)
                raise ValueError("a prompt is empty: a request needs at least one input token")
        if isinstance(sampling_params, list):
            # one entry per prompt: a shorter or longer list dropped prompts (or entries) without a word
            if len(sampling_params) != len(input_ids):
                raise ValueError(f"sampling_params has {len(sampling_params)} entries for {len(input_ids)} prompts: "
                                 "pass one per prompt, or one dict / SamplingParams for all")
            params = sampling_params
        else:
            params = [sampling_params] * len(input_ids)
        params = [p if isinstance(p, SamplingParams) else SamplingParams.from_dict(p) for p in params]
        images = self._images(image_data, len(input_ids), single)
        if any(images):  # decoded and hashed together (on threads), placed per prompt below
            flat = make_items([x for imgs in images for x in imgs], self.image_spec)
            it = iter(flat)
            images = [[next(it) for _ in imgs] for imgs in images]

        # Every request is checked before any is queued: a call that raises leaves nothing behind (a request
        # left waiting ran in the next call, took its admission and its random draws)
        prepared = []
        for ids, p, imgs in zip(input_ids, params, images):
            items = imgs or None
            if items:
                ids = expand_prompt(list(ids), items, self.image_spec)
            depth, auto = request_depth(self.runner, p.num_loops)
            self.scheduler.check_request(Req(rid="", origin_input_ids=ids, sampling_params=p, num_loops=depth,
                                             kv_policy=self.runner.runtime.kv_policy, mm_items=items, auto_depth=auto))
            prepared.append((ids, p, items, depth, auto))

        # n > 1: n requests per prompt, kept together so the scheduler admits the first
        # one and lets the others reuse its prompt KV through the prefix cache
        reqs = []
        # every output is returned when the last request ends: no first token is waited for alone, so the
        # call's prompts fill each prefill forward (``Req.returns_together``, ``prefill_pack_tokens``)
        together = sum(p.n for p in params) > 1
        for ids, p, items, depth, auto in prepared:
            rid = str(next(self._rid))
            for j in range(p.n):
                reqs.append(Req(
                    rid=rid if p.n == 1 else f"{rid}.{j}",
                    origin_input_ids=list(ids),
                    sampling_params=p,
                    num_loops=depth,
                    kv_policy=self.runner.runtime.kv_policy,
                    mm_items=items,
                    auto_depth=auto,
                    returns_together=together,
                ))
        me = threading.get_ident()  # (before the lock: no call in between where a signal handler could run)
        if self._serving.locked() and self._server == me:
            raise RuntimeError("generate was called inside a generate call of the same thread (a signal handler?)")
        self._on_devices(lambda: self._serve(reqs, me))
        outs = [self._output(r) for r in reqs]
        # one output per request, prompt-major (all samples of prompt 0, then prompt 1, ...)
        return outs[0] if single and len(outs) == 1 else outs

    def _queue_order(self, reqs: list[Req]) -> list[Req]:
        """A call's requests as they are queued (``batch_order``). (The samples of a prompt stay together: equal work.)"""
        if self.args.batch_order == "given":
            return reqs
        # (a token takes its depth's passes, and the layers outside the loop, LM head and sampling: about one more)
        return sorted(reqs, key=lambda r: -r.sampling_params.max_new_tokens * (r.num_loops + 1))

    def _run(self, reqs: list[Req]) -> None:
        """Serve a call's requests until all have ended."""
        self.release_call()  # (the cleanup of an interrupted call was interrupted too)
        self._call = reqs
        try:
            for req in self._queue_order(reqs):
                self.scheduler.add_request(req)
            left = Unfinished(reqs)
            while left:
                self.scheduler.step()
            self.scheduler.flush()  # release requests whose last (discarded) step was still in flight
        except BaseException:
            # (a request that can never be admitted, an error or an interrupt inside a step): the call's requests leave
            # the scheduler and give their memory back, so the engine serves the next call
            try:
                self.release_call()
            except Exception:
                logger.exception("could not release the requests of a failed generate call")
            raise
        self._call = []

    def _serve(self, reqs: list[Req], me: int) -> None:
        """``_run`` for the thread ``me``, one call at a time. (Inside the devices' turn: every thread takes the two in this
        order, also one that serves another engine there and calls this one.)"""
        with self._serving:
            self._server = me
            try:
                self._run(reqs)
            finally:
                self._server = None  # (before the lock is free: the next owner has not put its own yet)

    def _on_devices(self, call, turns: list | None = None):
        """``call()`` once no other engine of the process runs on this one's GPUs, which are its own until it returns
        (``device_turns``): a build, or a ``generate`` call. The locks' own ``with`` statements, nested: an interrupt between
        a lock and the code that notes it (a context manager of ours, ``hold_devices``) would leave it locked for good."""
        turns = self._turns if turns is None else turns
        if turns:
            with turns[0]:
                return self._on_devices(call, turns[1:])
        self._take_over()
        return call()

    def hold_devices(self) -> contextlib.ExitStack:
        """``_on_devices`` for an ``EngineLoop``, which keeps the GPUs while it has requests: until the returned context
        closes. (On a thread of its own, where no signal handler runs.)"""
        with contextlib.ExitStack() as held:
            for turn in self._turns:
                held.enter_context(turn)
            self._take_over()
            return held.pop_all()

    def _take_over(self) -> None:
        """Zero the kernels' scratch on this engine's devices where the engine that ran there last stopped half-way (in its
        start-up, or in a step it has not recovered from): kernels leave their counters zeroed for the next launch, and a
        count left half-way sends the next MoE forward to addresses of nothing. And what the device's kernels go by is this
        engine's again: whether its streams overlap (``cublaslt.streams_overlap``)."""
        for device in self._devices:
            last = _LAST_ON.get(device)
            before = None if last is None else last()
            if before is not self and (before is None or not before._started or before.scheduler._torn):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                zero_lane_scratch([device])
            if before is not self and self._started and device.type == "cuda" and device == self.runner.device:
                cublaslt.streams_overlap(device.index or 0, self.runner.streams_overlap)
            _LAST_ON[device] = weakref.ref(self)

    def release_call(self) -> None:
        """Take what is left of the last ``generate`` call out of the scheduler, where it did not return: its requests
        and the step in flight behind them (after a step that raised or was interrupted: ``Scheduler.recover``)."""
        if self._call:
            self.scheduler.abort(self._call)
            self.scheduler.flush()
        else:
            self.scheduler.recover()
        self._call = []

    def _images(self, image_data: Any, n: int, single: bool) -> list:
        """``image_data`` as one list of images (possibly empty) per prompt."""
        if image_data is None:
            return [[]] * n
        if self.image_spec is None:
            raise ValueError("this model takes no images" + (" (its vision tower is off: disable_vision)"
                                                             if self.args.disable_vision else ""))
        if single:
            return [list(image_data) if isinstance(image_data, (list, tuple)) else [image_data]]
        if not isinstance(image_data, (list, tuple)) or len(image_data) != n:
            raise ValueError(f"image_data needs one entry per prompt ({n})")
        return [[] if x is None else list(x) if isinstance(x, (list, tuple)) else [x] for x in image_data]

    def _output(self, req: Req) -> dict:
        meta = {
            "id": req.rid,
            "prompt_tokens": len(req.origin_input_ids),
            "completion_tokens": len(req.output_ids),
            "cached_tokens": req.cached_prefix_len,
            "finish_reason": req.finished_reason,
            # Loop schedule record: what depth/KV layout produced these tokens. With
            # per-token exit this becomes a per-token list (see docs/user_guide/loop_depth.md).
            "loop_schedule": req.loop_schedule(),
        }
        if req.sampling_params.return_logprob:
            meta["output_token_logprobs"] = list(req.output_logprobs)
        if req.spec_verify_steps:
            meta["spec_verify_steps"] = req.spec_verify_steps
            meta["spec_accepted_tokens"] = req.spec_accepted_tokens
        text = self.tokenizer.decode(req.output_ids) if self.tokenizer is not None else None
        return {"text": text, "output_ids": list(req.output_ids), "meta_info": meta}
