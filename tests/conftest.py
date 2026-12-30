"""Tiny random configs for every supported architecture + a full-recompute oracle."""

from __future__ import annotations

import contextlib
import linecache
import os
import sys
import tempfile

# Tests keep their own kernel cache and measured settings (tuning/cache.py): a fresh directory per
# session unless the caller chose one, so a test never reads choices or settings another run measured.
os.environ.setdefault("SIMPLELOOP_CACHE_DIR", tempfile.mkdtemp(prefix="simpleloop-test-cache-"))

import pytest
import torch

import simpleloop
from simpleloop import Engine, ServerArgs
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.managers.schedule_batch import Req, build_forward_batch, release_req_kv
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.utils.hf_config import HFConfig

VOCAB = 96

_COMMON = dict(
    vocab_size=VOCAB,
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    rms_norm_eps=1e-6,
    rope_theta=10000.0,
    max_position_embeddings=512,
    tie_word_embeddings=False,
    eos_token_id=VOCAB + 1,  # unreachable: generations run to max_new_tokens
)



@pytest.fixture(autouse=True)
def _cublaslt_streams_apart():
    """Each test starts with no device marked as running two streams at once (``cublaslt.streams_overlap``: an engine
    with side-stream prefill sets it for its device; tests without an engine would see the last one's)."""
    from simpleloop.kernels import cublaslt

    cublaslt._OVERLAP.clear()
    yield

def ouro_config(**kw) -> dict:
    return {**_COMMON, "architectures": ["OuroForCausalLM"], "num_hidden_layers": 2, "total_ut_steps": 3, **kw}


def nanbeige_config(**kw) -> dict:
    return {**_COMMON, "architectures": ["NanbeigeForCausalLM"], "num_hidden_layers": 2, "num_loops": 2, **kw}


def iquest_config(**kw) -> dict:
    return {
        **_COMMON,
        "architectures": ["IQuestLoopCoderForCausalLM"],
        "num_hidden_layers": 2,
        "loop_num": 2,
        "loop_window_size": 4,
        **kw,
    }


def dory_config(**kw) -> dict:
    """Checkpoint-format Dory config (attention and MLP blocks as separate layers)."""
    from transformers import DoryConfig

    hf = DoryConfig(
        vocab_size=VOCAB,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        n_input_layers=2,
        n_output_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=6,
        max_position_embeddings=512,
        initializer_range=0.02,
        n_recurrent_loops=2,
        eos_token_id=VOCAB + 1,
    )
    d = hf.to_dict()
    d.update(architectures=["DoryForCausalLM"], **kw)
    return d


CONFIGS = {
    "ouro": ouro_config,
    "nanbeige": nanbeige_config,
    "iquest": iquest_config,
    "dory": dory_config,
}


def hf_dory(cfg: dict, policy: str = "per_loop", seed: int = 0):
    """HF transformers Dory with weights perturbed enough that KV policies differ."""
    from transformers import DoryConfig, DoryForCausalLM

    torch.manual_seed(seed)
    model = DoryForCausalLM(DoryConfig.from_dict({**cfg, "recurrent_kv_cache_mode": policy})).eval().float()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for name, w in model.named_parameters():
            if "lambda" in name:
                w.copy_(0.05 + 0.1 * torch.rand(w.shape, generator=g))
            else:
                w.add_(torch.randn(w.shape, generator=g) * 0.05)
    return model


def hf_dory_to_checkpoint(sd: dict) -> dict:
    """HF transformers Dory names -> released checkpoint names (the inverse of its
    conversion mapping: LayerPairCollapse + renames)."""
    out = {}
    for name, t in sd.items():
        if name.startswith("model.layers."):
            _, _, idx, rest = name.split(".", 3)
            i = int(idx)
            if rest.startswith("self_attn."):
                sub = rest[len("self_attn.") :].replace("gate_proj.", "g_proj.")
                out[f"backbone.layers.{2 * i}.mixer.{sub}"] = t
            elif rest.startswith("mlp."):
                out[f"backbone.layers.{2 * i + 1}.mixer.{rest[4:]}"] = t
            elif rest == "lambda_1":
                out[f"backbone.layers.{2 * i}.attn_alpha"] = t
            elif rest == "lambda_2":
                out[f"backbone.layers.{2 * i + 1}.mlp_alpha"] = t
            else:
                raise KeyError(name)
        elif name == "model.embed_tokens.weight":
            out["backbone.embeddings.weight"] = t
        else:
            out[name] = t
    return out


def checkpoint_for(arch: str, cfg: dict, seed: int = 0) -> dict:
    """Random checkpoint in the released naming, strong enough to be discriminative."""
    if arch == "dory":
        return hf_dory_to_checkpoint(hf_dory(cfg, seed=seed).state_dict())
    from reference_models import random_hf_state_dict

    return random_hf_state_dict(cfg, arch, seed)


def strong_engine(arch: str, cfg: dict | None = None, seed: int = 0, **server_kw) -> Engine:
    cfg = cfg or CONFIGS[arch]()
    engine = make_engine(cfg, **server_kw)
    engine.runner.model.load_weights(checkpoint_for(arch, cfg, seed).items())
    return engine


def make_engine(config: dict, **server_kw) -> Engine:
    kw = dict(
        model_path="dummy",
        load_format="dummy",
        skip_tokenizer_init=True,
        device=os.environ.get("SIMPLELOOP_TEST_DEVICE", "cpu"),
        dtype="float32",
        max_total_tokens=4096,
        max_running_requests=16,
        seed=0,
        # the online queue's rules pinned to one set on every device (tests of a code path; the
        # by-GPU choice has its own test: test_engine.py, test_queue_rules_are_chosen_by_gpu)
        prefill_interleave_waiting=4,
        prefill_drain_tokens=4096,
        prefill_mixed_burst=0,
        prefill_mixed_tokens=0,
    )
    kw.update(server_kw)
    return Engine(ServerArgs(**kw), hf_config=HFConfig(config))


def full_logits(engine: Engine, token_ids: list[int], num_loops: int | None = None) -> torch.Tensor:
    """Logits at every position from one uncached prefill (the recompute oracle)."""
    runner = engine.runner
    req = Req(
        rid="oracle",
        origin_input_ids=list(token_ids),
        sampling_params=SamplingParams(),
        num_loops=num_loops or runner.default_loops,
        kv_policy=runner.runtime.kv_policy,
    )
    req.req_pool_idx = runner.req_to_token_pool.alloc()
    # one unchunked forward: make room in the windowed pools as the scheduler would
    for g in range(1, len(runner.allocators)):
        short = len(token_ids) - runner.allocators[g].available_size()
        if short > 0:
            engine.scheduler.tree_cache.evict_window(g, short)
    fb = build_forward_batch(runner, ForwardMode.EXTEND, [req], [list(token_ids)], logits_mode="all")
    try:
        return runner.forward(fb).cpu()
    finally:
        release_req_kv(runner, req, fb.out_cache_loc, fb)
        runner.req_to_token_pool.free(req.req_pool_idx)


def random_prompts(n: int, lo: int, hi: int, seed: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    lens = torch.randint(lo, hi + 1, (n,), generator=g).tolist()
    return [torch.randint(0, VOCAB, (L,), generator=g).tolist() for L in lens]


def poison(engine, monkeypatch) -> None:
    """Rows given back are overwritten with NaN, so that a row read after its release (or held by two owners) shows in
    the outputs instead of being stale but right (the free lists would not hand it out again in a test): in every
    family, every KV and state slot of it (in a stacked pool each slot's buffer is its own pass's block, the pass-0
    slot's buffer starting with its own block); request-pool rows given back: their rows of the stage runner's
    loop-state store."""
    r = engine.runner
    for g, alloc in enumerate(r.allocators):
        kv = [s for s, f in r.slot_family.items() if f == g]
        st = [s for s, f in r.state_family.items() if f == g]
        free = alloc.free

        def poisoned(idx, free=free, kv=kv, st=st):
            if idx.numel():
                for s in kv:
                    r.kv_pool.k_buffers[s][idx] = float("nan")
                    r.kv_pool.v_buffers[s][idx] = float("nan")
                for s in st:
                    r.kv_pool.state_buffers[s][idx] = float("nan")
            free(idx)

        monkeypatch.setattr(alloc, "free", poisoned)
    pool, stage = r.req_to_token_pool, r.stage
    if stage is not None:
        free_row = pool.free

        def poisoned_row(idx, free_row=free_row):
            for t in stage.store.values():
                t[idx] = float("nan")
            free_row(idx)

        monkeypatch.setattr(pool, "free", poisoned_row)


@pytest.fixture(params=sorted(CONFIGS))
def arch(request):
    return request.param


@contextlib.contextmanager
def interrupts(line: int, cleanup: int | None = None, within: str | None = None, cleanup_within: str | None = None):
    """Within the block, a KeyboardInterrupt at the ``line``-th line of the package that runs on this thread, and with
    ``cleanup`` another at the ``cleanup``-th line of the ``Scheduler.abort`` that follows: a Ctrl-C at any point of a
    step, and one in the cleanup of the first. ``within`` / ``cleanup_within``: count the lines of the functions of this
    name only. Not at a ``with`` line: Python reports it once more on the way out, before ``__exit__``, where no signal
    is handled (a lock would stay held). Yields the list of the places interrupted."""
    from simpleloop.managers.scheduler import Scheduler

    root = os.path.dirname(simpleloop.__file__)
    left, hit = [line] + ([] if cleanup is None else [cleanup]), []

    def trace(frame, event, arg):
        if not left or not frame.f_code.co_filename.startswith(root):
            return None
        if (event == "line" and (cleanup_within if hit else within) in (None, frame.f_code.co_name)
                and not linecache.getline(frame.f_code.co_filename, frame.f_lineno).lstrip().startswith("with ")):
            left[0] -= 1
            if left[0] <= 0:
                left.pop(0)
                hit.append(f"{os.path.relpath(frame.f_code.co_filename, root)}:{frame.f_lineno}")
                raise KeyboardInterrupt
        return trace

    def abort(self, reqs):
        if hit and left:  # (Python drops a trace function that raised)
            sys.settrace(trace)
        return release(self, reqs)

    before, release = sys.gettrace(), Scheduler.abort
    Scheduler.abort = abort
    sys.settrace(trace)
    try:
        yield hit
    finally:
        sys.settrace(before)
        Scheduler.abort = release


def asked_cycles(monkeypatch) -> None:
    """``depth_schedule="carry"`` with the boundaries and the stream its arguments ask for, whatever depths a batch mixes
    (``loop/stage.py choose_cycle`` takes another cycle for many mixes): for a test of what may happen inside a step."""
    from simpleloop.loop import stage

    chosen = stage.choose_cycle
    monkeypatch.setattr(stage, "choose_cycle", lambda depths, boundaries, side, *batch: (
        chosen(depths, boundaries, side, *batch) if boundaries == stage.AUTO  # (it asks for none)
        else (tuple(stage.cycle_segments(depths[-1], boundaries)), side)))


def admission_bounds(monkeypatch) -> dict:
    """Within the test, every admission checks the bounds the scheduler decides by without laying out the steps ahead
    (``scheduler._FutureRows``): the one it keeps across rounds (``Scheduler._bound``) is at least the peak of the steps
    ahead of every request that holds rows (laid out afresh: ``exact``), and ``upper`` (with the request weighed and
    without it) at least the peak of the layout of the admission's set (on a copy: the engine decides as it would). Returns
    how many of each it checked."""
    import copy
    import math

    import numpy as np

    from simpleloop.managers import scheduler as sm

    seen = {"kept": 0, "weighed": 0}
    init, make_room = sm._FutureRows.__init__, sm.Scheduler._make_room

    def checked_init(self, sch, reqs, track=False):
        if track and sch._bound is not None:
            peak = sch._future([*sch.running, *sch._ahead()]).exact()  # (not tracked: the scheduler's bound stays)
            assert all(math.ceil(k) >= p for k, p in zip(sch._bound, peak)), (sch._bound, peak)  # (as ``upper`` rounds)
            seen["kept"] += 1
        init(self, sch, reqs, track)

    def checked_make_room(self, needs, future, req, *rest):
        laid = copy.copy(future)  # (a copy of every field that changes: the engine's set decides as it would)
        for k, x in vars(future).items():
            if isinstance(x, (list, np.ndarray, sm._Columns)):
                setattr(laid, k, copy.deepcopy(x) if isinstance(x, sm._Columns) else x.copy())
        laid._weighed = None
        peak, alone = laid.exact(req), laid.exact()
        up, up_alone = future.upper(req), future.upper()
        assert all(u >= p for u, p in zip(up, peak)) and all(u >= p for u, p in zip(up_alone, alone)), (up, peak, up_alone, alone)
        seen["weighed"] += 1
        return make_room(self, needs, future, req, *rest)

    monkeypatch.setattr(sm._FutureRows, "__init__", checked_init)
    monkeypatch.setattr(sm.Scheduler, "_make_room", checked_make_room)
    return seen
