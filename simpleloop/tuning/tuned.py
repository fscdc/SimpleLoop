"""Settings a search chose for this machine, model and goal, applied by every later engine.

``python -m simpleloop.profile MODEL --goal ...`` (``tuning/search.py``) measures the engine's
machine-dependent settings through the engine itself and keeps what it chose in the cache file of
measured settings (``config/settings.measured_file``: one file per GPU / driver / library versions /
engine source, so a record is never read on another machine or by another build). An engine started
later for the same model, with the same arguments that shape its computation (the record's key),
takes the values the search changed (and confirmed) for every argument its caller left unset; what
the search kept stays with its rule (or an older ``scripts/measure_settings.py`` measurement). The
start-up report and ``Engine.settings`` then say ``measured``, with the numbers behind each choice.

* **An explicit argument always wins.** ``Engine(**kwargs)``: the keys given. A ``ServerArgs``: the
  fields the HTTP launcher saw on its command line (``_explicit``), else the fields whose value
  differs from the dataclass default.
* **Settings that go together are filled together.** A dependent setting (``LINKED``: the decode
  graphs' bound and the refill gate follow the running bound, the page size and the attention
  backend follow each other) is filled only when its driver is filled from the same record; a
  running bound chosen for the search's KV pool is not filled for a caller's own memory fraction.
* **The depth schedule goes with the record.** A record that chose ``depth_schedule`` was measured with it:
  nothing of it is filled for a caller who set ``depth_schedule`` or an argument it depends on (``SCHEDULE_ARGS``),
  unless the search held that argument fixed at the caller's value (``--set page_size=1``: then the record is for
  exactly such engines); ``stage_boundaries`` follows ``depth_schedule`` too.
* **Arguments the search held fixed** (``--set``) are part of the key: the record applies only to an
  engine started with the same values (``fixed``); ``max_total_tokens`` is in the key itself.
* **Which goal.** A record per goal; an engine takes the most recent search's, or the goal named by
  ``SIMPLELOOP_TUNED_GOAL``.
* **Never worse than without it.** No record, another key, ``SIMPLELOOP_MEASURED=0`` or
  ``SIMPLELOOP_TUNED=0``, a malformed record (any value outside its type or range: the whole record
  is ignored, with one warning), or a cache that cannot be read: the rules decide, as before.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time

logger = logging.getLogger(__name__)

GOAL_ENV = "SIMPLELOOP_TUNED_GOAL"
TUNED_ENV = "SIMPLELOOP_TUNED"  # "0": ignore the records of searches (measure_settings.py's still apply)
GOALS = ("throughput", "latency", "balanced")
BACKENDS = ("trtllm", "flashinfer", "fa3", "fa4", "torch_native", "rel_bias")


def _int(lo: int, hi: int):
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def _float(lo: float, hi: float):
    return lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi


# what a search may choose, with the check a stored value must pass
SETTINGS = {
    "prefill_side_stream": lambda v: isinstance(v, bool),
    "prefill_mixed_step": lambda v: isinstance(v, bool),
    "chunked_prefill_size": _int(256, 1 << 20),
    "max_running_requests": _int(1, 4096),
    "cuda_graph_max_bs": _int(1, 4096),
    "mem_fraction_static": _float(0.3, 0.95),
    "prefill_refill_min": _int(1, 4096),
    "prefill_interleave_waiting": _int(0, 4096),
    "prefill_drain_tokens": _int(0, 1 << 20),
    "prefill_mixed_burst": _int(0, 4096),
    "prefill_mixed_tokens": _int(0, 1 << 20),
    "prefill_mixed_max_running": _int(0, 4096),
    "prefill_side_max_running": _int(0, 4096),
    "prefill_side_gate": _float(0.0, 1000.0),
    "attention_backend": lambda v: v in BACKENDS,
    "page_size": lambda v: v in (1, 16, 32, 64, 128),
    "prefill_chunk_graph": lambda v: isinstance(v, bool),
    "depth_schedule": lambda v: v in ("sync", "carry"),
    "stage_boundaries": lambda v: v == "auto" or _int(2, 64)(v),
    "batch_order": lambda v: v in ("given", "longest"),
}
# a setting filled only when every setting it depends on is filled from the same record: decode graphs and the refill
# gate for the chosen bound, a page size for the chosen backend (trtllm refuses 1-token pages) and the other way round
LINKED = {"cuda_graph_max_bs": ("max_running_requests",), "prefill_refill_min": ("max_running_requests",),
          "page_size": ("attention_backend",), "attention_backend": ("page_size",),
          "stage_boundaries": ("depth_schedule",)}
# a record that chose depth_schedule is filled not at all for a caller who set one of these: stage steps run with the
# caller's own options, a combination the search did not measure, and refuse other page sizes or backends (an engine
# that started without the record would not start with it)
SCHEDULE_ARGS = ("depth_schedule", "stage_boundaries", "stage_side_stream", "stage_side_sms", "page_size",
                 "attention_backend")
# a setting not filled when the caller sets these (a running bound was chosen for the search's KV pool)
POOL_BOUND = {"max_running_requests": ("mem_fraction_static",)}
# the arguments that shape an engine's computation and are not searched: a record applies only to
# engines started with the same values (the defaults' rules, and the search, depend on them)
KEY_ARGS = ("dtype", "num_loops", "max_loops", "kv_policy", "allow_untrained_loop_config", "max_context_len",
            "expert_precision", "swiglu_math", "disable_vision", "disable_windowed_kv", "windowed_kv_ratio",
            "speculative_algorithm", "speculative_num_draft_tokens", "disable_cuda_graph", "disable_prefill_graph",
            "disable_overlap_schedule", "enable_mixed_chunk", "disable_fused_kernels", "disable_radix_cache",
            "schedule_policy", "schedule_conservativeness", "tp_size", "device_map", "max_total_tokens")
# (in the key of an engine with stage steps only, so that the records of the others stay valid)
STAGE_ARGS = ("depth_schedule", "stage_boundaries", "stage_side_stream", "stage_side_sms")


def enabled() -> bool:
    from simpleloop.config.settings import measured_enabled

    return measured_enabled() and os.environ.get(TUNED_ENV, "1") != "0"


def explicit_fields(args) -> set[str]:
    """The fields of a ``ServerArgs`` its maker set on purpose (see the module's docstring)."""
    given = getattr(args, "_explicit", None)
    if given is not None:
        return set(given)
    out = set()
    for f in dataclasses.fields(args):
        default = f.default if f.default is not dataclasses.MISSING else None
        if f.default is dataclasses.MISSING or getattr(args, f.name) != default:
            out.add(f.name)
    return out


def _layout(args) -> str:
    """The parallel layout as the key sees it: one device, ``tp<N>`` or ``split:<device map>``."""
    if args.tp_size > 1:
        return f"tp{args.tp_size}"
    if args.device_map:
        return f"split:{args.device_map}"
    return "one"


def key_of(args, hf_config) -> dict:
    from simpleloop.tuning.cache import digest

    cfg = hf_config.to_dict() if hasattr(hf_config, "to_dict") else dict(hf_config)
    from simpleloop.config.server_args import SYNC

    names = KEY_ARGS if args.depth_schedule == SYNC else KEY_ARGS + STAGE_ARGS
    return {"config": digest(cfg), "layout": _layout(args), **{k: getattr(args, k) for k in names}}


def _device_index(args) -> int | None:
    """The CUDA device whose identity names the cache file (the home device), None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    name = args.device
    if args.tp_size > 1 and args.tp_devices:
        name = args.tp_devices.split(",")[0]
    elif args.device_map and not args.device_map.startswith("auto"):
        name = args.device_map.split(",")[0].split("=")[0]
    elif args.device_map or args.tp_size > 1:
        name = "cuda:0"
    if name == "auto":
        return torch.cuda.current_device()
    dev = torch.device(name)
    if dev.type != "cuda":
        return None
    return dev.index if dev.index is not None else torch.cuda.current_device()


def _file(args):
    from simpleloop.config.settings import measured_file

    index = _device_index(args)
    return None if index is None else measured_file(index)


def valid(rec) -> bool:
    if not isinstance(rec, dict) or rec.get("goal") not in GOALS or not isinstance(rec.get("settings"), dict):
        return False
    if not isinstance(rec.get("fixed", {}), dict):
        return False
    return all(name in SETTINGS and SETTINGS[name](v) for name, v in rec["settings"].items())


def lookup(args, hf_config) -> dict | None:
    """The record for an engine with these arguments on this machine (None: none, or not usable)."""
    if not enabled():
        return None
    try:
        f = _file(args)
        if f is None:
            return None
        from simpleloop.tuning.cache import digest

        k = digest(key_of(args, hf_config))
        goal = os.environ.get(GOAL_ENV)
        if goal and goal not in GOALS:
            logger.warning("%s=%r is not a goal (%s): the most recent search's settings apply", GOAL_ENV, goal, GOALS)
            goal = None
        rec = f.get(f"tuned/{k}/{goal}" if goal else f"tuned/{k}")
    except Exception as e:  # noqa: BLE001 - never worse than without a cache: the rules decide
        logger.warning("tuned settings unavailable (%s: %s): the rules decide", type(e).__name__, e)
        return None
    if rec is None:
        return None
    if not valid(rec):
        logger.warning("ignoring a malformed tuned-settings record in the cache: the rules decide")
        return None
    fixed = rec.get("fixed") or {}
    if any(getattr(args, k, None) != v for k, v in fixed.items()):
        return None  # (the search held these fixed: its result is for engines started with the same values)
    return rec


def _fill(rec: dict, explicit: set[str], setter) -> dict:
    settings = rec["settings"]
    fill = {k for k in settings if k not in explicit
            and not any(d in explicit for d in POOL_BOUND.get(k, ()))}
    held = rec.get("fixed") or {}  # (the search's own --set values: ``lookup`` matched them to the caller's)
    if "depth_schedule" in settings and any(k in explicit and k not in held for k in SCHEDULE_ARGS):
        fill = set()  # (every setting of the record was measured with its depth schedule, not the caller's)
    while True:  # (a dependent only with all its drivers; drop until stable)
        drop = {k for k in fill if any(d not in fill for d in LINKED.get(k, ()))}
        if not drop:
            break
        fill -= drop
    applied = {}
    for name in settings:
        if name in fill:
            setter(name, settings[name])
            applied[name] = settings[name]
    return {"record": rec, "applied": applied, "kept_explicit": sorted(k for k in settings if k in explicit),
            "explicit": sorted(explicit)}


def fill_kwargs(kwargs: dict, hf_config=None) -> tuple[dict, dict | None]:
    """``Engine(**kwargs)``: the tuned values for the arguments not given. Returns (kwargs, report)."""
    if not enabled() or "model_path" not in kwargs:
        return kwargs, None
    from simpleloop.config.server_args import ServerArgs
    from simpleloop.utils.hf_config import load_hf_config

    try:
        probe = ServerArgs(**kwargs)
        rec = lookup(probe, hf_config or load_hf_config(probe.model_path))
    except Exception as e:  # noqa: BLE001 - the engine reports its own argument errors; no record then
        logger.debug("no tuned settings: %s", e)
        return kwargs, None
    if rec is None:
        return kwargs, None
    out = dict(kwargs)
    report = _fill(rec, set(kwargs), out.__setitem__)
    return out, report


def fill_args(args, hf_config=None) -> dict | None:
    """A ``ServerArgs`` given to ``Engine``: the tuned values for its fields not set on purpose, in place."""
    if not enabled():
        return None
    from simpleloop.utils.hf_config import load_hf_config

    try:
        rec = lookup(args, hf_config or load_hf_config(args.model_path))
    except Exception as e:  # noqa: BLE001
        logger.debug("no tuned settings: %s", e)
        return None
    if rec is None:
        return None
    return _fill(rec, explicit_fields(args), lambda k, v: setattr(args, k, v))


def evidence_of(rec: dict, name: str) -> str:
    ev = (rec.get("evidence") or {}).get(name)
    return ev if isinstance(ev, str) else ""


QUEUE = ("prefill_interleave_waiting", "prefill_drain_tokens", "prefill_mixed_burst", "prefill_mixed_tokens")


def record_decisions(settings, report: dict | None) -> None:
    """After the runner decided: what the search filled is ``measured``, with its numbers (the queue rules'
    fields in the runner's ``prefill_queue_rules`` entry); a ``settings_search`` entry says which search."""
    if not report:
        return
    rec, applied = report["record"], report["applied"]
    for name, value in applied.items():
        if name in QUEUE or name == "cuda_graph_max_bs" and "cuda_graph_max_bs" not in settings.decisions:
            continue
        why = evidence_of(rec, name) or f"chosen by the {rec['goal']} search"
        d = settings.decisions.get(name)
        if d is None:
            settings.record(name, value, "measured", why)
        elif d.source in ("argument", "rule", "default"):  # (not "fixed": what the engine could not do stays)
            d.source, d.reason = "measured", why
    d = settings.decisions.get("prefill_queue_rules")
    mine = [k for k in QUEUE if k in applied]
    if d is not None and mine:
        parts = [f"{k.replace('prefill_', '')}: {evidence_of(rec, k) or 'chosen by the search'}" for k in mine]
        given = set(report.get("explicit") or ())
        rest = {who: [k.replace("prefill_", "") for k in QUEUE if k not in applied and (k in given) == (who == "the caller")]
                for who in ("the caller", "rule")}
        d.source = "measured"
        d.reason = "; ".join(parts) + "".join(f" ({', '.join(v)}: {who})" for who, v in rest.items() if v)
    summary = (f"{rec.get('mode', '')} search {rec.get('measured_at', '')}, {rec.get('seconds', 0) / 60:.1f} min: "
               f"{rec.get('summary', '')}").strip()
    if report["kept_explicit"]:
        summary += f"; the caller's own: {', '.join(report['kept_explicit'])}"
    settings.record("settings_search", rec["goal"], "measured", summary)


# why the last ``store`` kept nothing: "off" (no cache directory), "unwritable", "locked" (another process held the
# file's lock past its timeout: run again), or None (it was kept)
LAST_STORE_FAILURE: str | None = None


def store(args, hf_config, record: dict) -> str | None:
    """Keep ``record`` (a search's result) for engines with these arguments on this machine: under its goal,
    and as the most recent search. Returns the file, or None (``LAST_STORE_FAILURE`` says why)."""
    global LAST_STORE_FAILURE
    from simpleloop.tuning.cache import digest

    assert valid(record), record
    f = _file(args)
    if f is None or f.path is None:
        LAST_STORE_FAILURE = "off"
        return None
    k = digest(key_of(args, hf_config))
    record = {**record, "key": key_of(args, hf_config), "stored_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    f.put(f"tuned/{k}/{record['goal']}", record, replace=True)
    f.put(f"tuned/{k}", record, replace=True)
    if f.save():
        LAST_STORE_FAILURE = None
        return f.path
    LAST_STORE_FAILURE = "unwritable" if f.path is None else "locked"
    return None
