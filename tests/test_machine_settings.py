"""The kernel cache (tuning/cache.py, kernels/gemm.py) and the settings registry (config/settings.py), on the CPU.

What is checked: where the cache lives and how it is turned off; a record file is named by everything its records
depend on, so another GPU, driver or library version never reads them; a missing, corrupt or unreadable file reads as
empty and is replaced, and an unwritable directory only turns saving off; concurrent saves keep every record; the
GEMM dispatch takes a cached kernel only if this build offers it and its first run works, else times the shape as
before; measured settings replace the rules by GPU type only for the machine, build and model they were measured
for, and SIMPLELOOP_MEASURED=0 ignores them; every engine records who decided each setting.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
import tempfile
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from conftest import CONFIGS
from simpleloop import Engine
from simpleloop.config import settings as ms
from simpleloop.kernels import gemm
from simpleloop.tuning import cache
from simpleloop.utils.hf_config import HFConfig

IDENTITY = {"gpu": "NVIDIA B200", "capability": [10, 0], "sms": 148, "memory_gib": 179, "driver": "595.91.07"}


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cache"
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(d))
    cache._warned.clear()
    return d


def test_cache_directory_default_override_and_off(monkeypatch, tmp_path):
    monkeypatch.delenv(cache.CACHE_DIR_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert cache.cache_dir() == str(tmp_path / "xdg" / "simpleloop")
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert cache.cache_dir() == os.path.join(os.path.expanduser("~"), ".cache", "simpleloop")
    monkeypatch.setenv(cache.CACHE_DIR_ENV, str(tmp_path / "mine"))
    assert cache.cache_dir() == str(tmp_path / "mine")
    for off in ("off", "0", "", "none"):
        monkeypatch.setenv(cache.CACHE_DIR_ENV, off)
        assert cache.cache_dir() is None
        f = cache.RecordFile("gemm", IDENTITY)
        f.put("1,2,3", {"backend": "cublas"})
        assert f.path is None and f.get("1,2,3") is None and f.save() and f.status == "off"


def test_records_are_kept_per_identity(cache_dir):
    f = cache.RecordFile("gemm", IDENTITY)
    assert f.get("1,64,64") is None and f.status == "missing"
    f.put("1,64,64", {"backend": "cute-dsl"})
    assert f.get("1,64,64") == {"backend": "cute-dsl"}  # (pending, before the save)
    assert f.save() and os.path.exists(f.path) and f.saved == 1
    again = cache.RecordFile("gemm", IDENTITY)
    assert again.get("1,64,64") == {"backend": "cute-dsl"} and again.status == "ok"
    # anything the records depend on names another file: a new driver, library or GPU measures again
    for change in ({"driver": "600.1"}, {"gpu": "NVIDIA H20"}, {"sms": 22}, {"torch": "2.16"}):
        other = cache.RecordFile("gemm", {**IDENTITY, **change})
        assert other.path != f.path and other.get("1,64,64") is None, change
    assert cache.RecordFile("settings", IDENTITY).path != f.path
    data = json.load(open(f.path))
    assert data["identity"]["kind"] == "gemm" and data["identity"]["format"] == cache.FORMAT


def test_a_record_on_disk_stays_unless_replaced(cache_dir):
    a, b = cache.RecordFile("gemm", IDENTITY), cache.RecordFile("gemm", IDENTITY)
    a.records(), b.records()
    a.put("k", {"backend": "cublas"})
    b.put("k", {"backend": "tinygemm"})
    b.put("j", {"backend": "tgv"})
    assert a.save() and b.save()
    # the first save's record stays (every later start reads the same one); b's new key is added
    fresh = cache.RecordFile("gemm", IDENTITY)
    assert fresh.get("k") == {"backend": "cublas"} and fresh.get("j") == {"backend": "tgv"}
    b.put("k", {"backend": "tinygemm"}, replace=True)
    assert b.save() and cache.RecordFile("gemm", IDENTITY).get("k") == {"backend": "tinygemm"}


@pytest.mark.parametrize("content", [b'{"identity": {"format": 1', b"\x00\xff garbage", b"[1, 2, 3]",
                                     b'{"identity": {"format": 1, "kind": "gemm"}, "records": {"k": 1}}'])
def test_a_corrupt_file_reads_as_empty_and_is_replaced(cache_dir, content, caplog):
    f = cache.RecordFile("gemm", IDENTITY)
    os.makedirs(os.path.dirname(f.path))
    with open(f.path, "wb") as out:
        out.write(content)
    with caplog.at_level("WARNING"):
        assert f.get("k") is None
    assert f.status in ("corrupt", "unreadable") and "measuring again" in caplog.text
    f.put("k", {"backend": "cublas"})
    assert f.save()
    assert cache.RecordFile("gemm", IDENTITY).get("k") == {"backend": "cublas"}


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs a directory this user cannot write")
def test_an_unwritable_directory_only_turns_saving_off(cache_dir, caplog):
    cache_dir.mkdir()
    cache_dir.chmod(0o500)
    try:
        f = cache.RecordFile("gemm", IDENTITY)
        f.put("k", {"backend": "cublas"})
        with caplog.at_level("WARNING"):
            assert not f.save()
        assert "cannot write the cache directory" in caplog.text and f.path is None
        assert f.get("k") is None or f.get("k") == {"backend": "cublas"}  # (in memory at most)
        f.put("j", {"backend": "cublas"})
        assert f.save()  # saving is off: nothing to do, no error
    finally:
        cache_dir.chmod(0o700)


def _save_many(path: str, worker: int, n: int) -> None:
    os.environ[cache.CACHE_DIR_ENV] = path
    for i in range(n):
        f = cache.RecordFile("gemm", IDENTITY)
        f.put(f"{worker},{i}", {"backend": "cublas", "worker": worker})
        assert f.save()


def test_concurrent_processes_keep_every_record(cache_dir):
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_save_many, args=(str(cache_dir), w, 15)) for w in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    f = cache.RecordFile("gemm", IDENTITY)
    assert f.status == "unread" and len(f.records()) == 60 and f.status == "ok"
    assert not [x for x in os.listdir(cache_dir) if x.endswith(".tmp")]  # no temporary file left behind


# ------------------------------------------------------------------ GEMM dispatch
@pytest.fixture
def fake_gemm(cache_dir, monkeypatch):
    """kernels/gemm.py on the CPU: one candidate kernel ("fake"), timing replaced by a counter."""
    timed = []
    monkeypatch.setattr(gemm, "_CHOICE", {})
    monkeypatch.setattr(gemm, "_FILES", {})
    monkeypatch.setattr(gemm, "STATS", {"timed": 0, "timed_seconds": 0.0, "cached": 0, "rejected": 0})
    monkeypatch.setattr(gemm, "_candidates", lambda index: ("fake",))
    monkeypatch.setattr(gemm, "_run", lambda backend, x, w: F.linear(x, w))
    monkeypatch.setattr(cache, "device_identity", lambda index: IDENTITY)

    def tune(x, w, times=None, lt_rows=None):
        timed.append((x.shape[0], w.shape[0], w.shape[1]))
        if times is not None:
            times.update(cublas=5.0, fake=3.0)
        return "fake"

    monkeypatch.setattr(gemm, "_tune", tune)
    return SimpleNamespace(timed=timed, monkeypatch=monkeypatch)


def _restart(monkeypatch, tunableop=None):
    """What a new process starts from: no choices, no files read yet (and, with ``tunableop``, a TunableOp that
    has no results and has not been set up)."""
    monkeypatch.setattr(gemm, "_CHOICE", {})
    monkeypatch.setattr(gemm, "_FILES", {})
    monkeypatch.setattr(gemm, "STATS", {"timed": 0, "timed_seconds": 0.0, "cached": 0, "rejected": 0})
    monkeypatch.setattr(gemm, "_LT_READY", False)
    monkeypatch.setattr(gemm, "_LT_TRIED", set())
    monkeypatch.setattr(gemm, "_LT_TAKEN", {})
    if tunableop is not None:
        for name in ("set_filename", "set_cublaslt_requested_algo_count", "set_rotating_buffer_size",
                     "set_max_tuning_duration", "set_max_tuning_iterations", "enable", "tuning_enable", "get_results",
                     "get_validators", "read_file"):
            monkeypatch.setattr(torch.cuda.tunable, name, getattr(tunableop, name))


def test_gemm_choices_are_kept_and_reused_by_the_next_start(fake_gemm):
    x, w = torch.randn(3, 16), torch.randn(32, 16)
    with gemm.deferred_saves():
        backend, out = gemm._choose(x, w, 0)
        assert backend == "fake" and out is None and fake_gemm.timed == [(3, 32, 16)]
        assert not os.path.exists(gemm._file(0).path)  # saved at the end of the start-up, not per shape
    assert os.path.exists(gemm._file(0).path) and gemm.cache_files() == [gemm._file(0).path]
    rec = json.load(open(gemm._file(0).path))["records"]["3,32,16"]
    assert rec == {"backend": "fake", "us": {"cublas": 5.0, "fake": 3.0}}
    _restart(fake_gemm.monkeypatch)
    backend, out = gemm._choose(x, w, 0)
    assert backend == "fake" and torch.equal(out, F.linear(x, w)) and fake_gemm.timed == [(3, 32, 16)]
    assert gemm.STATS["cached"] == 1 and gemm.STATS["timed"] == 0
    # another shape is timed (and, outside a start-up, saved at once)
    gemm._choose(torch.randn(5, 16), w, 0)
    assert fake_gemm.timed[-1] == (5, 32, 16) and "5,32,16" in json.load(open(gemm._file(0).path))["records"]


def test_a_timing_that_runs_out_of_memory_does_not_end_the_engine(fake_gemm):
    """Beside a full KV pool a timing may find no memory (its captures cannot take back what earlier ones left cached):
    it is done again with the cached memory released, and if that fails too the shape runs cuBLAS, unrecorded."""
    x, w, tune, fails = torch.randn(3, 16), torch.randn(32, 16), gemm._tune, []

    def short(n):
        def run(*args):
            assert all(copies() is None for copies in fails), "the failed timing's tensors are still held"
            copies = torch.zeros(4)
            fails.append(weakref.ref(copies))
            if len(fails) <= n:
                raise torch.cuda.OutOfMemoryError("no memory")
            return tune(*args)
        return run

    fake_gemm.monkeypatch.setattr(gemm, "_tune", short(1))
    assert gemm._choose(x, w, 0) == ("fake", None) and len(fails) == 2
    fails.clear()
    fake_gemm.monkeypatch.setattr(gemm, "_tune", short(2))
    assert gemm._choose(torch.randn(5, 16), w, 0) == ("cublas", None) and len(fails) == 2
    assert set(json.load(open(gemm._file(0).path))["records"]) == {"3,32,16"} and gemm.STATS["timed"] == 1


def test_a_candidate_that_runs_out_of_memory_is_not_recorded_as_failed(monkeypatch):
    """``_tune``: no memory for a candidate's timing says nothing of the kernel; the caller starts over (``_choose``)."""
    monkeypatch.setattr(gemm, "_candidates", lambda index: ("fake",))
    monkeypatch.setattr(gemm, "_lt", lambda index: False)

    def run(backend, x, w):
        raise error("no")

    monkeypatch.setattr(gemm, "_run", run)
    monkeypatch.setattr(gemm, "_graph_us", lambda fn, *a, **k: 5.0)
    times, error = {}, RuntimeError
    assert gemm._tune(torch.randn(3, 8), torch.randn(16, 8), times) == "cublas" and times["fake"] == "failed"
    error = torch.cuda.OutOfMemoryError
    with pytest.raises(torch.cuda.OutOfMemoryError):
        gemm._tune(torch.randn(3, 8), torch.randn(16, 8), {})


def test_warm_up_runs_before_a_capture():
    """``CudaGraphRunner.warmups_for``: none where a graph of the size ran every kernel of this one, else one (every
    first-use decision is made at the first eager run: a second decided nothing new)."""
    from simpleloop.model_executor.cuda_graph_runner import CAPTURE_WARMUPS, CudaGraphRunner

    rule = CudaGraphRunner.warmups_for
    assert CAPTURE_WARMUPS == 1
    assert [rule(3, c) for c in ([], [1], [2], [1, 2], [4])] == [1, 1, 0, 0, 0]
    assert [rule(1, c) for c in ([], [1], [3])] == [1, 0, 0]


VALIDATORS = (("PT_VERSION", "2.15.0"), ("CUBLASLT_VERSION", "130401"), ("CUDA_DEVICE", "10.0:NVIDIA B200"))
OP, ALGO = "GemmTunableOp_Float_TN", "Gemm_Cublaslt_id_66_tile_47_stages_35_splitk_1_red_0_swizzle_0_custom_0_inner_0_cluster_4"


class FakeTunableOp:
    """``torch.cuda.tunable`` as kernels/gemm.py uses it, on the CPU, as torch 2.15 behaves on B200: results in
    memory, ``read_file`` takes a results file (its CSV) only if it names exactly this process's validators, a row
    for a shape it already has does not replace it, and F.linear (``gemm.F``, see ``fake_lt``) tunes a shape it has
    no result for while tuning is on."""

    def __init__(self, validators=VALIDATORS, algo=ALGO):
        self.validators, self.results, self.reads = tuple(validators), {}, []
        self.filename, self.on, self.tuning = None, False, False
        self.algo = algo  # what tuning a new shape finds fastest ("Default": cuBLAS's own algorithm)

    def set_filename(self, name, insert_device_ordinal=False):
        self.filename = name

    def set_cublaslt_requested_algo_count(self, n):
        pass

    set_rotating_buffer_size = set_max_tuning_duration = set_max_tuning_iterations = set_cublaslt_requested_algo_count

    def enable(self, on=True):
        self.on = on

    def tuning_enable(self, on=True):
        self.tuning = on

    def get_validators(self):
        return self.validators

    def get_results(self):
        assert self.filename == os.devnull  # set up before anything reads results: no file in the working directory
        return tuple((op, params, algo, ms) for (op, params), (algo, ms) in self.results.items())

    def read_file(self, path):
        assert self.filename == os.devnull
        lines = open(path).read().splitlines()
        self.reads.append((path, lines))
        parts = [line.split(",") for line in lines]
        if {p[1]: p[2] for p in parts if p[0] == "Validator"} != dict(self.validators):
            return False
        for op, params, algo, ms in (p for p in parts if p[0] != "Validator"):
            self.results.setdefault((op, params), (algo, float(ms)))
        return True

    def linear(self, x, w, bias=None):  # F.linear: tunes while tuning is on, runs the result's algorithm
        if self.on:
            key = (OP, f"tn_{w.shape[0]}_{x.shape[0]}_{x.shape[1]}_ld_{x.shape[1]}_{x.shape[1]}_{w.shape[0]}")
            if self.tuning and key not in self.results:
                self.results[key] = (self.algo, 0.0123)
            self.ran = self.results.get(key, ("Default",))[0]
        else:
            self.ran = "cuBLAS"
        return F.linear(x, w, bias)


@pytest.fixture
def fake_lt(cache_dir, monkeypatch, tmp_path):
    """kernels/gemm.py's own timing (``_tune``) on the CPU with the cuBLASLt candidate only: TunableOp faked
    (``FakeTunableOp``), and a graph timing that finds a TunableOp algorithm faster than cuBLAS's default."""
    monkeypatch.setattr(cache, "device_identity", lambda index: IDENTITY)
    monkeypatch.setattr(gemm, "_candidates", lambda index: ())
    monkeypatch.setattr(gemm, "_lt", lambda index: True)
    monkeypatch.setattr(gemm, "_BASE_ONLY", False)
    state = SimpleNamespace(op=None, timed=0, monkeypatch=monkeypatch, cwd=tmp_path / "cwd", cache_dir=cache_dir)
    monkeypatch.setattr(gemm, "F", SimpleNamespace(linear=lambda *a, **k: state.op.linear(*a, **k)))

    def graph_us(fn, reps=10, iters=20, weights=None):
        fn() if weights is None else fn(weights[0])
        return 4.0 if state.op.ran.startswith("Gemm_Cublaslt") else 5.0

    monkeypatch.setattr(gemm, "_graph_us", graph_us)
    real_tune = gemm._tune

    def tune(*args):
        state.timed += 1
        return real_tune(*args)

    monkeypatch.setattr(gemm, "_tune", tune)

    def restart(validators=VALIDATORS, algo=ALGO):
        state.op = FakeTunableOp(validators, algo)
        _restart(monkeypatch, state.op)
        return state.op

    state.restart = restart
    restart()
    state.cwd.mkdir()
    monkeypatch.chdir(state.cwd)
    return state


def _lt_record(m, n, k):
    return json.load(open(gemm._file(0).path))["records"][f"{m},{n},{k}"]


def test_a_cublaslt_pick_is_reused_by_the_next_start_through_tunableop(fake_lt):
    """A cuBLASLt pick's record keeps TunableOp's result row and validators; the next process hands TunableOp every
    such row of the file in one results file (a temporary file in the cache directory, removed at once) and runs
    the pick without timing anything; no TunableOp file is left anywhere."""
    xs, w = [torch.randn(16, 32), torch.randn(32, 32)], torch.randn(8, 32)
    with gemm.deferred_saves():
        for x in xs:
            assert gemm._choose(x, w, 0) == ("cublaslt", None)
    assert fake_lt.timed == 2
    rec = _lt_record(16, 8, 32)
    assert rec["backend"] == "cublaslt" and rec["us"] == {"cublas": 5.0, "cublaslt": 4.0}
    assert rec["tunableop"] == {"validators": [list(v) for v in VALIDATORS],
                                "results": [[OP, "tn_8_16_32_ld_32_32_8", ALGO, 0.0123]]}
    op = fake_lt.restart()
    out = []
    for x in xs:
        backend, y = gemm._choose(x, w, 0)
        assert backend == "cublaslt" and torch.equal(y, F.linear(x, w)) and op.ran == ALGO
        out.append(y)
    assert fake_lt.timed == 2 and gemm.STATS == {"timed": 0, "timed_seconds": 0.0, "cached": 2, "rejected": 0}
    [(path, lines)] = op.reads  # one results file for the file's records
    assert os.path.dirname(path) == str(fake_lt.cache_dir) and not os.path.exists(path)
    assert lines[:3] == [f"Validator,{k},{v}" for k, v in VALIDATORS] and len(lines) == 5
    assert os.listdir(fake_lt.cwd) == [] and not [p for p in os.listdir(fake_lt.cache_dir) if p.endswith(".csv")]
    # (the shapes run through TunableOp from then on: what ``linear`` dispatches to)
    assert torch.equal(gemm._run("cublaslt", xs[1], w), out[1]) and op.ran == ALGO


def test_wide_gemms_do_not_time_flashinfers_low_m_kernels(monkeypatch):
    """FlashInfer's low-M kernels are timed up to MAX_M rows, except for wide layers from WIDE_M rows (N >= WIDE_N)
    and LM-head widths from 16 rows (N >= HEAD_N), where they never won: there cuBLAS alone is timed."""
    monkeypatch.setattr(gemm, "_candidates", lambda index: ("fake",))
    monkeypatch.setattr(gemm, "_lt", lambda index: False)
    monkeypatch.setattr(gemm, "_run", lambda backend, x, w: F.linear(x, w))
    timed = []
    monkeypatch.setattr(gemm, "_graph_us", lambda fn, *a, **k: timed.append(fn) or 5.0)
    cases = [(16, gemm.WIDE_N, 2), (gemm.WIDE_M - 8, gemm.WIDE_N, 2), (gemm.WIDE_M, gemm.WIDE_N - 8, 2),
             (gemm.WIDE_M, gemm.WIDE_N, 1), (gemm.MAX_M, 4 * gemm.WIDE_N, 1), (8, gemm.HEAD_N, 2), (16, gemm.HEAD_N, 1)]
    for m, n, want in cases:
        timed.clear()
        times = {}
        gemm._tune(torch.randn(m, 8), torch.randn(n, 8), times)
        assert len(timed) == want and ("fake" in times) == (want == 2), (m, n, times)


def test_a_default_tunableop_pick_is_not_timed_again(fake_lt):
    """TunableOp finds cuBLAS's own algorithm fastest for a shape: the cuBLASLt candidate is the cuBLAS call the
    tuner has timed already, so it is neither run nor timed again, and the record names cuBLAS."""
    fake_lt.restart(algo="Default")
    timed = []
    real = gemm._graph_us
    fake_lt.monkeypatch.setattr(gemm, "_graph_us", lambda fn, *a, **k: timed.append(1) or real(fn, *a, **k))
    x, w = torch.randn(16, 32), torch.randn(8, 32)
    times, rows = {}, {}
    assert gemm._tune(x, w, times, rows) == "cublas"
    assert times == {"cublas": 5.0, "cublaslt": "default"} and len(timed) == 1  # (cuBLAS's timing only)
    assert rows["results"] == [[OP, "tn_8_16_32_ld_32_32_8", "Default", 0.0123]]


@pytest.mark.parametrize("case", ["other versions", "no rows", "malformed rows", "read fails"])
def test_a_cublaslt_pick_tunableop_does_not_take_is_timed_again_and_replaced(fake_lt, case):
    """TunableOp refuses rows tuned under other validators (PyTorch, cuBLASLt, GPU); a record without rows (as round
    4 wrote them) or with malformed ones is never handed to it; a results file it cannot read is a warning. Each
    such shape is timed again (counted as rejected) and its new record, with this process's rows, replaces the old."""
    x, w = torch.randn(16, 32), torch.randn(8, 32)
    gemm._choose(x, w, 0)
    good = _lt_record(16, 8, 32)
    validators = VALIDATORS
    f = gemm._file(0)
    if case == "other versions":
        validators = (VALIDATORS[0], ("CUBLASLT_VERSION", "130500"), VALIDATORS[2])
    elif case == "no rows":
        f.put("16,8,32", {"backend": "cublaslt", "us": good["us"]}, replace=True)
    elif case == "malformed rows":
        f.put("16,8,32", {**good, "tunableop": {"validators": good["tunableop"]["validators"],
                                                "results": [[OP, "tn_8_16_32_ld_32_32_8", ALGO + ",x", 0.01]]}},
              replace=True)
    f.save()
    op = fake_lt.restart(validators)
    if case == "read fails":
        def broken(path):
            raise RuntimeError("cannot parse")
        fake_lt.monkeypatch.setattr(torch.cuda.tunable, "read_file", broken)
    assert gemm._choose(x, w, 0) == ("cublaslt", None)
    assert fake_lt.timed == 2 and gemm.STATS["rejected"] == 1 and gemm.STATS["cached"] == 0
    assert len(op.reads) == (1 if case == "other versions" else 0)
    gemm.save_choices()
    assert _lt_record(16, 8, 32)["tunableop"] == {"validators": [list(v) for v in validators],
                                                  "results": [[OP, "tn_8_16_32_ld_32_32_8", ALGO, 0.0123]]}
    assert not [p for p in os.listdir(fake_lt.cache_dir) if p.endswith(".csv")] and os.listdir(fake_lt.cwd) == []
    fake_lt.restart(validators)  # the start after takes the new record
    assert gemm._choose(x, w, 0)[0] == "cublaslt" and fake_lt.timed == 2 and gemm.STATS["cached"] == 1


def test_a_cublaslt_pick_is_handed_over_through_the_system_temp_directory_when_the_cache_is_read_only(fake_lt):
    x, w = torch.randn(16, 32), torch.randn(8, 32)
    gemm._choose(x, w, 0)
    op = fake_lt.restart()
    real = tempfile.mkstemp

    def mkstemp(*args, dir=None, **kw):
        if dir == str(fake_lt.cache_dir):
            raise PermissionError(13, "read-only", dir)
        return real(*args, dir=dir, **kw)

    fake_lt.monkeypatch.setattr(tempfile, "mkstemp", mkstemp)
    assert gemm._choose(x, w, 0)[0] == "cublaslt" and fake_lt.timed == 1 and gemm.STATS["cached"] == 1
    [(path, _)] = op.reads
    assert os.path.dirname(path) == tempfile.gettempdir() and not os.path.exists(path)


def test_a_cublaslt_pick_is_taken_only_with_its_own_algorithm(fake_lt):
    """A process whose TunableOp already has the shape with another algorithm (tuned for another device of the
    process) does not take the record: it times the shape, and its pick, which has no row of its own (TunableOp
    tuned the shape before this timing), leaves the record on disk as it was."""
    x, w = torch.randn(16, 32), torch.randn(8, 32)
    gemm._choose(x, w, 0)
    good = _lt_record(16, 8, 32)
    op = fake_lt.restart()
    op.results[(OP, "tn_8_16_32_ld_32_32_8")] = (ALGO.replace("_id_66_", "_id_67_"), 0.02)
    assert gemm._choose(x, w, 0) == ("cublaslt", None) and fake_lt.timed == 2 and gemm.STATS["rejected"] == 1
    gemm.save_choices()
    assert _lt_record(16, 8, 32) == good and len(op.reads) == 1


def test_a_multi_device_engine_keeps_timing_without_the_cublaslt_pick(fake_lt):
    """A process with a multi-device engine (``base_choices_only``) times such a shape without the cuBLASLt
    candidate, as before; the record stays for the single-device starts."""
    x, w = torch.randn(16, 32), torch.randn(8, 32)
    gemm._choose(x, w, 0)
    good = _lt_record(16, 8, 32)
    op = fake_lt.restart()
    fake_lt.monkeypatch.setattr(gemm, "_BASE_ONLY", True)
    assert gemm._choose(x, w, 0) == ("cublas", None) and fake_lt.timed == 2 and gemm.STATS["rejected"] == 0
    gemm.save_choices()
    assert _lt_record(16, 8, 32) == good and op.reads == []


def test_a_cached_kernel_this_build_does_not_offer_or_that_fails_is_timed_again(fake_gemm):
    x, w = torch.randn(2, 16), torch.randn(8, 16)
    gemm._choose(x, w, 0)
    _restart(fake_gemm.monkeypatch)
    fake_gemm.monkeypatch.setattr(gemm, "_candidates", lambda index: ())  # e.g. FlashInfer missing now
    # (the candidates are part of the file's identity: another file, the shape is timed again)
    assert gemm._choose(x, w, 0)[0] == "fake" and len(fake_gemm.timed) == 2 and gemm.STATS["cached"] == 0
    _restart(fake_gemm.monkeypatch)
    fake_gemm.monkeypatch.setattr(gemm, "_candidates", lambda index: ("fake",))
    f = gemm._file(0)
    f.put("2,8,16", {"backend": "tgv"}, replace=True)  # a kernel this build does not offer
    f.save()
    _restart(fake_gemm.monkeypatch)
    assert gemm._choose(x, w, 0)[1] is None and len(fake_gemm.timed) == 3 and gemm.STATS["rejected"] == 1
    # (the new timing replaces the record that could not be used: the next start takes it)
    assert json.load(open(gemm._file(0).path))["records"]["2,8,16"]["backend"] == "fake"
    _restart(fake_gemm.monkeypatch)

    def broken(backend, x, w):
        if backend == "fake":
            raise RuntimeError("no kernel for this shape")
        return F.linear(x, w)

    fake_gemm.monkeypatch.setattr(gemm, "_run", broken)
    f = gemm._file(0)
    f.put("2,8,16", {"backend": "fake"}, replace=True)
    f.save()
    _restart(fake_gemm.monkeypatch)
    backend, out = gemm._choose(x, w, 0)  # the cached kernel's first run fails: timed again
    assert out is None and len(fake_gemm.timed) == 4 and gemm.STATS["rejected"] == 1
    assert json.load(open(gemm._file(0).path))["records"]["2,8,16"]["us"] == {"cublas": 5.0, "fake": 3.0}
    # a malformed record is ignored the same way
    _restart(fake_gemm.monkeypatch)
    f = gemm._file(0)
    f.put("2,8,16", "cublas", replace=True)
    f.save()
    _restart(fake_gemm.monkeypatch)
    assert gemm._choose(x, w, 0)[1] is None and len(fake_gemm.timed) == 5


def test_gemm_without_a_cache_times_as_before(fake_gemm, monkeypatch):
    monkeypatch.setenv(cache.CACHE_DIR_ENV, "off")
    x, w = torch.randn(4, 16), torch.randn(8, 16)
    assert gemm._choose(x, w, 0) == ("fake", None) and gemm._file(0) is None and gemm.cache_files() == []
    _restart(monkeypatch)
    gemm._choose(x, w, 0)
    assert len(fake_gemm.timed) == 2


# --------------------------------------------------------------- the registry
def _fake_runner(cap=(10, 0), windowed=False, state=False, **args):
    base = dict(prefill_side_stream=None, chunked_prefill_size=None, disable_cuda_graph=False, disable_prefill_graph=False,
                speculative_algorithm=None, disable_overlap_schedule=False, enable_mixed_chunk=False,
                expert_precision="checkpoint")
    families = [SimpleNamespace(state_slots=[1] if state else [])] + ([SimpleNamespace(state_slots=[])] if windowed else [])
    return SimpleNamespace(settings=ms.Settings(), split=None, tp=None, device=torch.device("cuda", 0), families=families,
                           hf_config=HFConfig({"architectures": ["X"], "hidden_size": 8}), dtype=torch.bfloat16,
                           attn_backend_name="trtllm", page_size=64, default_loops=4,
                           runtime=SimpleNamespace(kv_policy="per_loop"), args=SimpleNamespace(**{**base, **args})), cap


@pytest.fixture
def gpu(cache_dir, monkeypatch):
    """A GPU of compute capability ``gpu.cap`` as far as the registry looks."""
    state = SimpleNamespace(cap=(10, 0))
    monkeypatch.setattr(ms, "capability", lambda device: state.cap if device.type == "cuda" else None)
    monkeypatch.setattr(cache, "device_identity", lambda index: {**IDENTITY, "capability": list(state.cap)})
    monkeypatch.setattr(cache, "engine_digest", lambda: "build-1")
    monkeypatch.delenv(ms.MEASURED_ENV, raising=False)
    return state


def test_rules_decide_without_a_measurement(gpu):
    for cap, side, chunk in (((10, 0), True, 16384), ((9, 0), False, 8192), ((12, 1), True, 16384), ((8, 9), False, 8192)):
        gpu.cap = cap
        r, _ = _fake_runner()
        assert ms.resolve_side_stream(r, r.args) is side
        assert ms.resolve_chunked_prefill_size(r, r.args, windowed=False) == chunk
        assert r.settings["prefill_side_stream"].source == "rule" and r.settings["chunked_prefill_size"].source == "rule"
        assert f"compute capability {cap[0]}.{cap[1]}" in r.settings["prefill_side_stream"].reason
        assert ms.resolve_chunked_prefill_size(r, r.args, windowed=True) == 8192
        assert "windowed" in r.settings["chunked_prefill_size"].reason


def test_windowed_layouts_with_checkpointed_state_rows_take_the_models_chunk(gpu):
    """A windowed layout keeps 8192-token forwards, except a model's own size (``windowed_chunk_tokens``) on compute
    capability 9.0 or newer when a state-only family's rows are checkpointed (``state_rows``)."""
    conv = SimpleNamespace(state_slots=[1], kv_slots=[], window=4)
    for cap, stride, own, chunk in (((10, 0), 32, 16384, 16384), ((9, 0), 32, 16384, 16384), ((8, 0), 32, 16384, 8192),
                                    ((10, 0), 0, 16384, 8192), ((9, 0), 0, 16384, 8192),
                                    ((10, 0), 32, None, 8192), ((10, 0), 4, 16384, 8192)):
        gpu.cap = cap
        r, _ = _fake_runner(state_checkpoint_stride=stride)
        r.families = r.families + [conv]
        r.model = SimpleNamespace(windowed_chunk_tokens=own)
        assert ms.resolve_chunked_prefill_size(r, r.args, windowed=True) == chunk
        assert r.settings["chunked_prefill_size"].source == "rule"
        assert ("checkpointed" in r.settings["chunked_prefill_size"].reason) == (chunk == 16384)


def test_split_loops_rule(gpu):
    """``prefill_split_loops``: None is on with tensor parallelism and off on one device; True / False win where the
    split can apply; every feature it cannot work with turns it off, also when asked for, and says which."""
    def runner(tp=True, **args):
        r, _ = _fake_runner(**{"prefill_split_loops": None, **args})
        r.tp = object() if tp else None
        return r

    r = runner()
    assert ms.resolve_split_loops(r, r.args) is True and r.settings["prefill_split_loops"].source == "rule"
    r = runner(tp=False)
    assert ms.resolve_split_loops(r, r.args) is False and r.settings["prefill_split_loops"].reason == "one device"
    for tp, asked in ((True, False), (False, True)):
        r = runner(tp=tp, prefill_split_loops=asked)
        assert ms.resolve_split_loops(r, r.args) is asked and r.settings["prefill_split_loops"].source == "argument"
    r = runner(state=True)
    assert ms.resolve_split_loops(r, r.args) is False and "state slots" in r.settings["prefill_split_loops"].reason
    r = runner(tp=False, state=True, prefill_split_loops=True)  # (the side stream is on by rule, and never used: state slots)
    r.prefill_side_stream = True
    assert ms.resolve_split_loops(r, r.args) is True
    blockers = [(dict(disable_cuda_graph=True), "no CUDA graphs"), (dict(disable_prefill_graph=True), "no prefill graphs"),
                (dict(speculative_algorithm="lflash"), "speculative decoding"),
                (dict(disable_overlap_schedule=True), "no overlap scheduling"),
                (dict(enable_mixed_chunk=True), "enable_mixed_chunk")]
    for asked in (None, True):
        for kw, why in blockers:
            r = runner(prefill_split_loops=asked, **kw)
            assert ms.resolve_split_loops(r, r.args) is False
            d = r.settings["prefill_split_loops"]
            assert d.source == "fixed" and d.reason == why + (" (asked for)" if asked else ""), (kw, d)
        for setup, why in ((lambda r: setattr(r, "split", object()), "layer split"),
                           (lambda r: setattr(r, "default_loops", 1), "one loop: no boundary to cut at"),
                           (lambda r: setattr(r, "model", SimpleNamespace(image_spec=object())), "a model that takes images"),
                           (lambda r: setattr(r, "prefill_side_stream", True), "the side stream takes fresh prompts"),
                           (lambda r: setattr(r, "device", torch.device("cpu")), "no CUDA graphs")):
            r = runner(prefill_split_loops=asked)
            setup(r)
            assert ms.resolve_split_loops(r, r.args) is False and r.settings["prefill_split_loops"].reason.startswith(why)


def test_explicit_arguments_and_several_devices_win(gpu):
    r, _ = _fake_runner(prefill_side_stream=False, chunked_prefill_size=4096)
    assert ms.resolve_side_stream(r, r.args) is False and ms.resolve_chunked_prefill_size(r, r.args, True) == 4096
    assert r.settings["prefill_side_stream"].source == r.settings["chunked_prefill_size"].source == "argument"
    r, _ = _fake_runner(prefill_side_stream=True)
    r.tp = object()
    assert ms.resolve_side_stream(r, r.args) is False
    assert r.settings["prefill_side_stream"].source == "fixed" and "asked for" in r.settings["prefill_side_stream"].reason


def test_measured_settings_replace_the_rules_for_their_machine_build_and_model(gpu, monkeypatch):
    gpu.cap = (9, 0)  # an H200-class GPU: the rules say off / 8192
    r, _ = _fake_runner()
    assert ms.store_measured(r, "prefill_side_stream", True, "online A/B: on +4%", {"runs": 4})
    assert ms.store_measured(r, "chunked_prefill_size", 16384, "16384 -2.1%")
    r, _ = _fake_runner()
    assert ms.resolve_side_stream(r, r.args) is True and ms.resolve_chunked_prefill_size(r, r.args, False) == 16384
    d = r.settings["prefill_side_stream"]
    assert d.source == "measured" and d.reason == "online A/B: on +4%"
    # a new measurement replaces the old one
    assert ms.store_measured(r, "prefill_side_stream", False, "online A/B: off")
    r, _ = _fake_runner()
    assert ms.resolve_side_stream(r, r.args) is False and r.settings["prefill_side_stream"].source == "measured"
    # ... not for another model, another engine build, another GPU, nor when measured settings are off
    r, _ = _fake_runner()
    r.hf_config = HFConfig({"architectures": ["X"], "hidden_size": 16})
    assert ms.resolve_chunked_prefill_size(r, r.args, False) == 8192 and r.settings["chunked_prefill_size"].source == "rule"
    monkeypatch.setattr(cache, "engine_digest", lambda: "build-2")
    r, _ = _fake_runner()
    assert ms.resolve_chunked_prefill_size(r, r.args, False) == 8192
    monkeypatch.setattr(cache, "engine_digest", lambda: "build-1")
    monkeypatch.setenv(ms.MEASURED_ENV, "0")
    r, _ = _fake_runner()
    assert ms.resolve_chunked_prefill_size(r, r.args, False) == 8192 and ms.resolve_side_stream(r, r.args) is False
    monkeypatch.delenv(ms.MEASURED_ENV)
    gpu.cap = (10, 0)
    r, _ = _fake_runner()
    assert ms.resolve_chunked_prefill_size(r, r.args, False) == 16384 and r.settings["chunked_prefill_size"].source == "rule"
    # where a feature keeps the scheduler from the side stream, a measurement is not looked up
    gpu.cap = (9, 0)
    r, _ = _fake_runner(state=True)
    assert ms.resolve_side_stream(r, r.args) is False and r.settings["prefill_side_stream"].source == "rule"


def test_a_malformed_measured_value_falls_back_to_the_rule(gpu, caplog):
    r, _ = _fake_runner()
    for bad in ("16384", None, 0, True, 1 << 30):
        f = ms.measured_file(0)
        f.put(f"chunked_prefill_size/{cache.digest(ms.model_key(r))}", {"value": bad, "summary": "?"}, replace=True)
        f.put(f"prefill_side_stream/{cache.digest(ms.model_key(r))}", {"value": "yes"}, replace=True)
        assert f.save()
        r, _ = _fake_runner()
        with caplog.at_level("WARNING"):
            assert ms.resolve_chunked_prefill_size(r, r.args, False) == 16384 and ms.resolve_side_stream(r, r.args) is True
        assert r.settings["chunked_prefill_size"].source == "rule" and "malformed" in caplog.text


def test_a_broken_settings_cache_falls_back_to_the_rules(gpu, monkeypatch, caplog):
    def boom():
        raise OSError("no such file system")

    monkeypatch.setattr(cache, "engine_digest", boom)
    r, _ = _fake_runner()
    with caplog.at_level("WARNING"):
        assert ms.resolve_chunked_prefill_size(r, r.args, False) == 16384
    assert r.settings["chunked_prefill_size"].source == "rule" and "the rules decide" in caplog.text


def test_scripts_decision_rules():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import measure_settings as mset

    walls = {8192: [100.0, 101.0, 100.5, 100.2], 16384: [98.0, 98.5, 102.0, 98.1]}
    value, ev = mset.decide_chunk(walls, 0.005)
    assert value == 16384 and ev["rounds_won_by_16384"] == 3
    assert mset.decide_chunk({8192: [100.0, 100.0], 16384: [99.8, 99.9]}, 0.005)[0] == 8192  # inside the margin
    assert mset.decide_chunk({8192: [100.0, 100.0, 100.0], 16384: [90.0, 101.0, 101.0]}, 0.005)[0] == 8192  # one round
    on = {"ttft_p50_ms": 20.0, "ttft_p99_ms": 40.0, "itl_p50_ms": 5.0, "itl_p99_ms": 12.0, "e2e_p50_ms": 1400.0}
    worse = {k: v * 1.04 for k, v in on.items()}
    assert mset.decide_side(True, {True: [on, on], False: [worse, worse]}, 0.02)[0] is True
    assert mset.decide_side(False, {True: [on, on], False: [worse, worse]}, 0.02)[0] is True  # the measurement overrules
    noisy = {k: v * 1.06 for k, v in on.items()}
    assert mset.decide_side(False, {True: [on, noisy], False: [worse, worse]}, 0.02)[0] is False  # inside the spread


@pytest.mark.parametrize("arch", sorted(CONFIGS))
def test_every_engine_records_who_decided_each_setting(arch, cache_dir):
    eng = Engine(hf_config=HFConfig(CONFIGS[arch]()), model_path="dummy", load_format="dummy", skip_tokenizer_init=True,
                 device="cpu", dtype="float32", max_total_tokens=2048, max_running_requests=8, page_size=None)
    names = set(eng.settings)
    assert {"attention_backend", "page_size", "prefill_side_stream", "chunked_prefill_size", "prefill_mixed_step",
            "cuda_graph_max_bs", "max_total_tokens", "prefill_refill_min"} <= names
    assert names <= set(ms.BY_NAME), names - set(ms.BY_NAME)
    for name, d in eng.settings.items():
        assert d.source in ms.SOURCES, (name, d)
    assert eng.settings["max_total_tokens"].source == "argument" and eng.settings["prefill_side_stream"].reason == "no GPU"
    report = eng.runner.settings.report()
    assert all(name in report for name in names) and "who decided" in report


def test_registry_entries_say_how_each_setting_is_decided():
    assert len(ms.BY_NAME) == len(ms.REGISTRY)
    for s in ms.REGISTRY:
        assert s.rule and s.decided_by and s.measurement and s.where and s.scope in ("engine", "kernel"), s.name
    assert {"prefill_side_stream", "chunked_prefill_size", "prefill_mixed_step", "swiglu_math", "attention_backend",
            "page_size", "cuda_graph_max_bs", "tensor_parallel", "small_m_gemm"} <= set(ms.BY_NAME)


def test_fa4_kernel_cache_is_turned_on_beside_ours_unless_the_user_decided(monkeypatch, tmp_path):
    """FlashAttention 4's file cache (FLASH_ATTENTION_CUTE_DSL_CACHE_*, read when flash_attn.cute is imported) in
    ``<cache dir>/fa4``; the user's own FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED wins, so does a directory of theirs;
    SIMPLELOOP_CACHE_DIR=off (also beside a directory of theirs), a directory that cannot be created and a process
    that imported FA4 already leave FA4's default (off)."""
    on, where = cache.FA4_CACHE_ENV, cache.FA4_CACHE_DIR_ENV
    cache._warned.clear()

    monkeypatch.delitem(sys.modules, "flash_attn.cute.cache_utils", raising=False)  # (an earlier GPU test's import)

    def run(**env):
        for k in (on, where, cache.CACHE_DIR_ENV):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return cache.enable_fa4_cache(), os.environ.get(on), os.environ.get(where)

    d = str(tmp_path / "cache")
    assert run(**{cache.CACHE_DIR_ENV: d}) == (os.path.join(d, "fa4"), "1", os.path.join(d, "fa4"))
    assert os.path.isdir(os.path.join(d, "fa4"))
    assert run(**{cache.CACHE_DIR_ENV: d, on: "0"}) == (None, "0", None)
    assert run(**{cache.CACHE_DIR_ENV: d, on: "1", where: "/x"}) == (None, "1", "/x")
    mine = str(tmp_path / "mine")
    assert run(**{cache.CACHE_DIR_ENV: d, where: mine}) == (mine, "1", mine)
    assert run(**{cache.CACHE_DIR_ENV: "off"}) == (None, None, None)
    assert run(**{cache.CACHE_DIR_ENV: "off", where: mine}) == (None, None, mine)  # off wins over a directory alone
    blocked = tmp_path / "file"
    blocked.write_text("")
    assert run(**{cache.CACHE_DIR_ENV: str(blocked)}) == (None, None, None)  # <file>/fa4 cannot be created
    monkeypatch.setitem(sys.modules, "flash_attn.cute.cache_utils", object())  # FA4 imported: its switches are read
    assert run(**{cache.CACHE_DIR_ENV: d}) == (None, None, None)
