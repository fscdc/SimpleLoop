"""The order of launches under PDL (``triton_ops.pdl``): a kernel may load before its wait only what the launch right before
it did not write, or released before it let the kernel start (``triton_ops.release_dependents``).

A kernel launched with PDL can start as soon as the launch before it has let it, or has ended: before the end of that launch
is ordered with its own loads. What it loads before its wait may then be stale, also behind a kernel without PDL of its own
(B200, a second stream loading the memory: 0.2-1.5% of the launches behind a small writer; an idle GPU hides it). Older
writes are safe: the launch in between has waited for them (``inkling_triton.active_rows``). The loads before the wait are the
``PRE`` / ``STACK`` / ``RPRE`` / ``XPRE`` variants' (``triton_ops.preload``), the CuTe norm's residual and the TRT-LLM-gen
expert GEMM's tile metadata, so what matters is which launch comes right before each of them: here the launches of the
engines' graph captures and of eager forwards are recorded, and checked. Not seen: what other C++ kernels load early."""

import importlib
import inspect
import pkgutil
import re

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

pytest.importorskip("transformers.models.inkling2_loop")
from conftest import CONFIGS, strong_engine  # noqa: E402
from test_cuda import ARCHS, BF16, KERNEL_SHAPES, TRTLLM, _arrive_while_decoding  # noqa: E402
from test_inkling import _engine, random_prompts, tiny, tiny_routed, tiny_varloop  # noqa: E402,F401 (fixtures)

prewait_gpu = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (9, 10),
                                 reason="the kernels with loads before the PDL wait run on sm_90 and sm_100")

# kernel -> the pointers it loads before its wait, by the constants that turn the loads on (all of them set, or "NAME=value";
# "": always). A prefetch into L2 changes no value and is not listed
CONV = "Pos Ext Loc W Slots S"
PRELOADS = {
    "_attn_res_row_kernel": {"": "Active", "PRE": "Qry", "PRE WW": "NormW", "STACK": "Blk"},
    "_gate_combine_row_kernel": {"": "Active", "PRE": "NormW Hx Msg"},
    "_conv_res_kernel": {"": "Active", "PRE": CONV, "RPRE": "Res"},
    "_conv_res_tile_kernel": {"": "Active", "PRE": CONV, "RPRE": "Res"},
    "_attn_prologue_kernel": {"": "Active", "PRE": "Pos QScale RScale Ext Wk Wv Sk Sv Slots Loc KvLoc"},
    "_kv_conv_pre": {},  # (``_attn_prologue_kernel``'s)
    "_rel_attn_decode_kernel": {"": "Active KvIndptr", "PF": "KvPos0 QPos0 KvIdx Sinks", "PW": "KvPos0 QPos0 KvIdx Sinks"},
    "_rel_attn_combine_kernel": {"": "Active"},
    "_msg_up_kernel": {"PRE": "Up"},
    "_msg_down_kernel": {},  # (prefetches)
    "_route_place_kernel": {"": "Active WR", "HAS_BIAS": "Bias", "XPRE": "Xw"},
    "_route_count_kernel": {"": "Active"},
    "_router_topk_kernel": {"": "Active"},
    "_topk_quant_kernel": {"": "Active"},
    "_router_gemv_kernel": {"PRE": "RW"},
    "_swiglu_nvfp4_rows_kernel": {"PRE": "WR"},
    "_gemm_split3_kernel": {"": "Active"},
    # the dense models'
    "_rope_qk_store_kernel": {"PRE": "LOC POS CS", "PRE Q_NORM": "SQ"},
    "_rope_qk_store_heads_kernel": {"": "LOC POS CS"},
    "_gated_l2norm_kernel": {"PRE": "s", "PRE=2": "g"},
    "_ngpt_mlp_act_kernel": {"PRE": "sg su"},
    "_slerp_kernel": {"PRE": "alpha", "PRE=2": "a"},
}
# kernel -> what it wrote and released to the launch behind it, which may load it before its wait (``release_dependents``)
RELEASED = {"_route_place_kernel": "Tiles"}
# kernel -> pointers it only reads (a launch right behind it may load them before its wait)
READS = {
    "_attn_res_row_kernel": "Blk Par Qry NormW Active",
    "_attn_prologue_kernel": "Yq Yk Yv Active",
    "_rel_attn_decode_kernel": "Active",
    "_router_gemv_kernel": "X RW",
    "_gemm_split3_kernel": "A W Active",
    "_swiglu_nvfp4_rows_kernel": "GU Dst2Src Gam Tiles WA WR",
    "_swiglu_quant_kernel": "GU Dst2Src Gam Tiles WA WR",
    "_rope_qk_store_kernel": "LOC POS CS SQ",
    "_rope_qk_store_heads_kernel": "LOC POS CS SQ",
    "_gated_l2norm_kernel": "o g s",
    "_ngpt_mlp_act_kernel": "gu sg su",
    "_slerp_kernel": "a b alpha",
}


def _span(t):
    t = getattr(t, "base", None) if type(t).__name__ == "TensorDescriptor" else t
    if not isinstance(t, torch.Tensor) or not t.is_cuda or not t.numel():
        return None
    last = sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
    return t.data_ptr(), t.data_ptr() + (last + 1) * t.element_size()


class Launches(TorchDispatchMode):
    """Records, in launch order, what each launch writes and what it loads before its wait; ``found``: (kernel, pointer,
    the launch right before it) of every load of what that launch wrote. FlashInfer's low-M GEMMs may let their dependent
    start once their weights are requested, before their own wait (TGV and the cluster split-K with few K tiles): behind one
    the launch before it counts too. A synchronization, a copy from the host and a graph's replay order everything behind
    them."""

    NO_LAUNCH = re.compile(r"empty|view|reshape|expand|slice|select\.int|unbind|split|narrow|detach|alias|as_strided|t\.|"
                           r"transpose|permute|unsqueeze|squeeze|_unsafe_view|is_pinned|_pin_memory|resize|set_|_local_scalar")

    def __init__(self, monkeypatch):
        super().__init__()
        from triton.runtime.jit import JITFunction

        import flashinfer
        from simpleloop.kernels import conv_mix, cublaslt, hopper_moe, norm_cute, trtllm_moe

        self.before = ("", [])  # the last launch: (name, what it wrote)
        self.found, self.checked, self.count = set(), set(), 0
        run = JITFunction.run

        def launch(kernel, *args, grid, warmup, **kw):
            if not warmup:
                self.triton(kernel, args, kw)
            return run(kernel, *args, grid=grid, warmup=warmup, **kw)

        monkeypatch.setattr(JITFunction, "run", launch)
        for owner, name in ((flashinfer, "mm_bf16"), (cublaslt._Plan, "run"), (conv_mix, "_run"), (hopper_moe, "gemm"),
                            (hopper_moe, "gemm8"), (hopper_moe, "quantize_sorted")):
            monkeypatch.setattr(owner, name, self.other(getattr(owner, name), name))
        # (C++ kernels with early loads of a forward's data: the tile count and experts; the residual)
        monkeypatch.setattr(trtllm_moe, "_bmm", self.other(trtllm_moe._bmm, "_bmm", early=7))
        monkeypatch.setattr(norm_cute, "fused_add_rmsnorm", self.other(norm_cute.fused_add_rmsnorm, "norm_cute", early=1))
        for owner, name in ((torch.cuda, "synchronize"), (torch.cuda.CUDAGraph, "replay")):
            monkeypatch.setattr(owner, name, self.barrier(getattr(owner, name)))

    def triton(self, kernel, args, kw):
        name, params = kernel.fn.__name__, kernel.signature.parameters
        bound = kernel.signature.bind(*args, **{k: v for k, v in kw.items() if k in params})
        bound.apply_defaults()
        spans = {k: s for k, v in bound.arguments.items() if (s := _span(v))}
        if kw.get("launch_pdl"):
            for on, names in PRELOADS.get(name, {}).items():
                for p in names.split() if self.on(bound.arguments, on) else ():
                    self.early(name, p, spans.get(p))
        safe = f"{READS.get(name, '')} {RELEASED.get(name, '')}".split()
        self.wrote(name, [s for k, s in spans.items() if k not in safe])

    def early(self, name, pointer, span):
        """``name`` loads ``pointer`` before its wait."""
        self.checked.add((name, pointer))
        if span and any(span[0] < hi and lo < span[1] for lo, hi in self.before[1]):
            self.found.add((name, pointer, self.before[0]))

    @staticmethod
    def on(arguments, constants):
        pairs = (c.partition("=") for c in constants.split())
        return all(arguments.get(c) == int(value) if value else arguments.get(c) for c, _, value in pairs)

    def wrote(self, name, spans):
        self.before = (name, spans)
        self.count += 1

    def other(self, fn, name, early=None):
        """``fn`` launches C++ kernels; the first loads the argument ``early`` before its wait."""
        def call(*args, **kw):
            if early is not None:
                self.early(name, early, _span(args[early]))
            out = fn(*args, **kw)
            if name == "mm_bf16":
                self.wrote(name, [_span(out), *self.before[1]])
            else:
                self.wrote(name, [s for t in (out, *args, *kw.values()) if (s := _span(t))])
            return out
        return call

    def barrier(self, fn):
        def call(*args, **kw):
            self.before = ("", [])
            return fn(*args, **kw)
        return call

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        out = fn(*args, **(kwargs or {}))
        name = str(fn).removeprefix("aten.")
        spans = [s for t in (out if isinstance(out, (tuple, list)) else [out]) if (s := _span(t))]
        if spans and not self.NO_LAUNCH.match(name):
            sources = [a for a in args if isinstance(a, torch.Tensor)]
            if name.startswith(("_to_copy", "copy_")) and not sources[-1].is_cuda:
                self.before = ("", [])
            else:
                self.wrote(name, spans)
        return out


def _check(launches, captures: dict, generate, checked: set) -> None:
    """Every capture of ``captures`` (name: (function, arguments)) and then ``generate`` under the recorder; ``checked``:
    loads before a wait that must have come up."""
    found = {}
    with launches:
        for what, (capture, *args) in captures.items():
            launches.found = set()
            capture(*args)
            if launches.found:
                found[what] = launches.found
        launches.found = set()
        generate()
    if launches.found:
        found["generate"] = launches.found
    assert launches.count > 1000 and checked <= launches.checked, (launches.count, checked - launches.checked)
    assert not found, "\n".join(f"{what}: {sorted(f)}" for what, f in found.items())


@prewait_gpu
@pytest.mark.parametrize("model,precision", [("tiny_varloop", "dequantized"), ("tiny_varloop", "checkpoint"),
                                             ("tiny_routed", "checkpoint")])
def test_no_launch_loads_before_its_wait_what_the_launch_before_it_wrote(request, monkeypatch, model, precision):
    from simpleloop.loop.stage import CODA, LOOP_KINDS, PRE

    engine = _engine(request.getfixturevalue(model), device="cuda", dtype="bfloat16", depth_schedule="carry", max_loops=3,
                     max_running_requests=16, max_context_len=512, expert_precision=precision, swiglu_math="auto")
    gr, stage = engine.runner.graph_runner, engine.runner.stage.graphs
    lanes = [stage.main] + ([stage.side] if stage.side is not None else [])
    captures = {f"stage {kind} {bs} lane {lane.lane}": (stage.capture, kind, bs, lane) for bs in (1, 4, 16) for lane in lanes
                for kind in ((PRE, *LOOP_KINDS, CODA) if lane is stage.main else (PRE, CODA))}
    captures |= {f"decode {bs}": (gr._capture_one, bs, 3) for bs in (1, 4, 16)}
    captures |= {f"depth graph {bs}": (gr.depth.capture, bs, 3) for bs in (1, 4, 16)}
    captures |= {f"prefill graph {n}": (gr._capture_prefill, n, 3) for n in gr.prefill_buckets()}
    captures |= {f"mixed graph {k}": (gr._capture_mixed, *k) for k in sorted(gr.mixed_graphs)}
    captures |= {f"chunk graph {k}": (gr.chunk._capture, *k, True) for k in sorted(gr.chunk.graphs)}
    prompts = random_prompts(6, 5, 60)
    sampling = [dict(max_new_tokens=6, temperature=0.0, ignore_eos=True, num_loops=1 + i % 3) for i in range(6)]
    # (eager prefills of several requests, stage steps)
    checked = {("_attn_prologue_kernel", "Ext")}
    if torch.cuda.get_device_capability()[0] == 10:
        checked.add(("_attn_res_row_kernel", "Blk"))
        if model == "tiny_routed":
            checked |= {("_bmm", 7), ("_route_place_kernel", "Xw")}
    _check(Launches(monkeypatch), captures, lambda: engine.generate(input_ids=prompts, sampling_params=sampling), checked)


@prewait_gpu
@pytest.mark.parametrize("backend", ["flashinfer", TRTLLM])
@pytest.mark.parametrize("arch,head_dim", [(arch, 64) for arch in ARCHS] + [("dory", 256)])  # (256: Dory's prefill rope kernel)
def test_no_dense_launch_loads_before_its_wait_what_the_launch_before_it_wrote(monkeypatch, arch, head_dim, backend):
    """The dense models' decode, prefill and mixed graphs, and their eager forwards."""
    from simpleloop.kernels import triton_ops

    monkeypatch.setattr(triton_ops, "ROPE_HEADS_FROM", 64)
    cfg = CONFIGS[arch](**{**KERNEL_SHAPES[arch], "head_dim": head_dim})
    kw = dict(**BF16, attention_backend=backend, max_running_requests=16, disable_radix_cache=True)
    engine, eager = strong_engine(arch, cfg, **kw), strong_engine(arch, cfg, **kw, disable_cuda_graph=True)
    split = strong_engine(arch, cfg, **kw, prefill_split_loops=True, prefill_side_stream=False)
    assert split.runner.graph_runner.split_ok()
    gr, depth = engine.runner.graph_runner, engine.runner.default_loops
    captures = {f"decode {bs}": (gr._capture_one, bs, depth) for bs in (1, 4, 16)}
    captures |= {f"prefill graph {n}": (gr._capture_prefill, n, depth) for n in gr.prefill_buckets()}
    captures |= {f"mixed graph {k}": (gr._capture_mixed, *k) for k in sorted(gr.mixed_graphs)}
    captures |= {f"split graphs {n}": (split.runner.graph_runner._capture_split, n, depth)
                 for n in split.runner.graph_runner.prefill_buckets()}
    prompts = random_prompts(6, 5, 150)
    sampling = dict(max_new_tokens=6, temperature=0.0, ignore_eos=True)
    launches, attention = Launches(monkeypatch), type(engine.runner.attn_backend)
    for name in ("forward", "forward_kept"):  # (kernels launched from C++: the recorder sees them here only)
        monkeypatch.setattr(attention, name, launches.other(getattr(attention, name), "attention"))

    def generate():
        for one in (engine, eager):
            one.generate(input_ids=prompts, sampling_params=sampling)
            _arrive_while_decoding(one, prompts, sampling)

    checked = {("_rope_qk_store_kernel", "LOC")}
    if arch in ("nanbeige", "iquest"):
        checked.add(("norm_cute", 1))
    if arch == "dory":
        checked |= {("_gated_l2norm_kernel", "g"), ("_slerp_kernel", "a")}
        if head_dim == 256 and torch.cuda.get_device_capability()[0] == 10:
            checked.add(("_rope_qk_store_heads_kernel", "LOC"))
    _check(launches, captures, generate, checked)


def test_every_kernel_with_loads_before_its_wait_is_listed():
    """``PRELOADS`` holds every kernel that loads something before its last PDL wait; and a kernel that stores something
    before it lets the next one start releases it (``release_dependents``)."""
    pytest.importorskip("triton")
    from triton.runtime.jit import JITFunction

    import simpleloop.kernels

    missing, unreleased, seen = set(), set(), 0
    for info in pkgutil.iter_modules(simpleloop.kernels.__path__):
        module = importlib.import_module(f"simpleloop.kernels.{info.name}")
        for name, kernel in vars(module).items():
            if isinstance(kernel, JITFunction) and kernel.fn.__module__ == module.__name__:
                source = inspect.getsource(kernel.fn)
                waits = [m.start() for m in re.finditer(r"(_pdl_wait|gdc_wait)\(", source)]
                seen += bool(waits)
                if waits and re.search(r"tl\.load\(|_load\(", source[: waits[-1]]) and name not in PRELOADS:
                    missing.add(name)
                triggers = [m.start() for m in re.finditer(r"(_pdl_wait|gdc_launch_dependents)\(", source)]
                if triggers and re.search(r"tl\.store\(|_store\w*\(|tl\.atomic_", source[source.index("):\n") : triggers[-1]]):
                    unreleased.add(name)
    assert seen > 40 and not missing and not unreleased, (missing, unreleased)
