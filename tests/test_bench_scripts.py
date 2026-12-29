"""The benchmark scripts' workloads: token-prompt files (scripts/make_prompts_file.py) and the
serving benchmark's --prompts-file / --stop-at-eos path (scripts/bench_serving.py), on a tiny
dummy model on the CPU."""

import importlib.util
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from conftest import ouro_config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_file_workload_measured_and_warm_sets(tmp_path):
    bs = _script("bench_serving")
    prompts = [[1] * n for n in (5, 9, 40, 7, 3, 8, 6)]  # 40 is over --input-len
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"prompts": prompts, "eos_token_ids": [2]}))
    a = SimpleNamespace(prompts_file=str(path), input_len=32, output_len=16, range_ratio=1.0, num_prompts=3, seed=0,
                        mode="offline")
    main, outs = bs.make_workload(a, vocab=96, seed=0)
    warm, _ = bs.make_workload(a, vocab=96, seed=1000)
    assert [len(p) for p in main] == [5, 9, 7] and outs == [16, 16, 16]
    assert [len(p) for p in warm] == [3, 8, 6]  # the prompts after the measured ones
    assert bs.overlap(warm, main) == {"warmup_overlap": 0, "duplicate_prompts": 0}
    a.num_prompts = 5  # more than the file has left: the warm-up never takes a measured prompt, so past the file's
    # end it gets random tokens of the measured prompts' lengths (it wrapped around to the measured ones before)
    main, _ = bs.make_workload(a, 96, 0)
    warm, _ = bs.make_workload(a, 96, 1000)
    assert [len(p) for p in main] == [5, 9, 7, 3, 8] and [len(p) for p in warm] == [6, 9, 7, 3, 8]
    assert warm[0] == [1] * 6 and all(1 not in p for p in warm[1:])
    assert bs.overlap(warm, main) == {"warmup_overlap": 0, "duplicate_prompts": 0}
    a.num_prompts = 8  # more than the file holds: the measured set repeats prompts, and says how many
    main, _ = bs.make_workload(a, 96, 0)
    warm, _ = bs.make_workload(a, 96, 1000)
    assert [len(p) for p in main] == [5, 9, 7, 3, 8, 6, 5, 9] and [len(p) for p in warm] == [5, 9, 7, 3, 8, 6, 5, 9]
    assert bs.overlap(warm, main) == {"warmup_overlap": 0, "duplicate_prompts": 2}
    a.range_ratio = 0.25
    assert all(4 <= n <= 16 for n in bs.make_workload(a, 96, 0)[1])
    a.input_len = 2
    with pytest.raises(SystemExit):
        bs.make_workload(a, 96, 0)


def test_lengths_ok():
    bs = _script("bench_serving")
    assert bs.lengths_ok([4, 8], [4, 8], None) and not bs.lengths_ok([4, 7], [4, 8], None)
    assert bs.lengths_ok([1, 8], [4, 8], [2]) and not bs.lengths_ok([5, 8], [4, 8], [2])
    assert not bs.lengths_ok([0, 8], [4, 8], [2])
    # a request that returned nothing at all fails with or without stop tokens (zip stopped at the shorter list)
    assert not bs.lengths_ok([4], [4, 8], [2]) and not bs.lengths_ok([4], [4, 8], None)
    assert not bs.lengths_ok([4, 8, 1], [4, 8], [2])


def test_prompts_file_templates_and_stop_ids(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    mp = _script("make_prompts_file")
    words = ["<unk>", "</s>", "<|im_start|>", "<|im_end|>", "user", "assistant", "a", "b", "c", "\n"]
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"<\|im_start\|>|<\|im_end\|>|\n|\s+|\w+"),
                                                       behavior="isolated")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="</s>")
    tok.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    assert mp.pick_template(tok, "auto") == "chatml" and mp.pick_template(tok, "raw") == "raw"
    ids = mp.encode(tok, "a b", "chatml")
    assert tok.convert_ids_to_tokens(ids)[:2] == ["<|im_start|>", "user"] and ids.count(3) == 1 and ids[-2] == 5
    model = tmp_path / "m"
    model.mkdir()
    (model / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 3]}))
    (model / "config.json").write_text(json.dumps({"text_config": {"eos_token_id": 1}}))
    assert mp.eos_ids(str(model), tok, []) == [1, 3]
    assert mp.eos_ids(str(model), tok, ["c"]) == [1, 3, 8]
    with pytest.raises(SystemExit):
        mp.eos_ids(str(model), tok, ["nope"])
    texts = tmp_path / "t.jsonl"
    texts.write_text('{"instruction": "a b", "context": ""}\n\n{"instruction": "c", "context": "a"}\n{"other": 1}\n')
    assert mp.read_texts(str(texts), ["instruction", "context"]) == ["a b", "c\n\na"]


@pytest.mark.parametrize("mode", ["offline", "online"])
def test_bench_serving_real_prompts_stop_at_eos(tmp_path, mode):
    """A prompts file and stop tokens through the engine: requests end early, the counted
    output tokens are the produced ones, over-long prompts are skipped."""
    import random

    cfg = ouro_config()
    vocab = cfg["vocab_size"]
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    rng = random.Random(0)
    prompts = [[rng.randint(3, vocab - 1) for _ in range(rng.randint(4, 40))] for _ in range(40)]
    pf = tmp_path / "prompts.json"
    pf.write_text(json.dumps({"prompts": prompts, "eos_token_ids": list(range(3, vocab // 3))}))
    out = tmp_path / "out.jsonl"
    base = [sys.executable, os.path.join(ROOT, "scripts", "bench_serving.py"), str(tmp_path), "--load-format", "dummy",
            "--device", "cpu", "--dtype", "float32", "--mode", mode, "--num-prompts", "12", "--input-len", "32",
            "--output-len", "16", "--max-running", "4", "--max-total-tokens", "4096", "--request-rate", "100",
            "--prompts-file", str(pf), "--json-out", str(out)]
    for extra in (["--stop-at-eos"], []):
        res = subprocess.run(base + extra, capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, res.stderr[-2000:]
    stopped, fixed = (json.loads(line) for line in out.read_text().splitlines())
    assert stopped["num_requests"] == fixed["num_requests"] == 12 and stopped["input_len_max"] <= 32
    assert fixed["output_tokens"] == 12 * 16 and "eos_stopped" not in fixed
    assert 0 < stopped["eos_stopped"] <= 12 and 12 <= stopped["output_tokens"] < 12 * 16
    assert stopped["input_tokens"] == fixed["input_tokens"]
    assert stopped["warmup_overlap"] == stopped["duplicate_prompts"] == 0  # (the warm-up ran other prompts)


def test_bench_serving_counts_pipelined_prefill_forwards(tmp_path):
    """Offline, a backlog's prefill forwards are pipelined (each read back by a scheduler step of
    its own): the prefill statistics count every forward once and every prompt token once."""
    cfg = ouro_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    out = tmp_path / "out.jsonl"
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "bench_serving.py"), str(tmp_path), "--load-format", "dummy",
           "--device", "cpu", "--dtype", "float32", "--mode", "offline", "--num-prompts", "12", "--input-len", "32",
           "--output-len", "4", "--max-running", "12", "--max-total-tokens", "4096", "--chunked-prefill-size", "64",
           "--json-out", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
    row = json.loads(out.read_text().splitlines()[-1])
    assert row["input_tokens"] == 12 * 32
    assert row["prefill_steps"] == 12 * 32 // 64  # six forwards of two prompts
    assert row["prefill_steps"] * row["prefill_tok_per_step"] == row["input_tokens"]



def test_bench_throughput_decode_rates():
    """The default protocol (best of the first two prefill-only runs, the first full run) and the
    best-of-N one, from the walls in the order they ran."""
    bt = _script("bench_throughput")
    # 64 requests, 256 tokens: 255 decode steps of 5 ms after a 0.7 s prefill; the first full
    # run's prefill was 20 ms slower than the best prefill-only run
    pre = [0.72, 0.70, 0.71]
    full = [0.72 + 1.275, 0.70 + 1.275, 0.71 + 1.275]
    default, best = bt.decode_rates(64, 256, pre, full)
    assert abs(best - 64 * 255 / 1.275) < 1e-6
    assert abs(default - 64 * 255 / (0.72 + 1.275 - 0.70)) < 1e-6 and default < best
    # with one prefill-only pair and one full run both rates agree
    assert bt.decode_rates(16, 128, [0.2, 0.21], [1.0]) == (16 * 127 / 0.8, 16 * 127 / 0.8)
    # no decode measured: a full run not slower than the prefill-only one (it gave 1 / 1e-9 s before), or no
    # decode step at all (OUT = 1 divided by zero)
    assert bt.decode_rates(16, 128, [0.2, 0.21], [0.2]) == (None, None)
    assert bt.decode_rates(16, 128, [0.3, 0.3, 0.1], [0.25, 1.0]) == (None, 16 * 127 / (0.25 - 0.1))
    assert bt.decode_rates(16, 1, [0.2, 0.21], [0.5]) == (None, None)


def test_eval_results_name_their_gsm8k_split_and_comparisons_refuse_other_items(monkeypatch):
    """scripts/eval_loop_lm.py records the GSM8K split (and MMLU's seed) in each result; scripts/compare_evals.py
    pairs two results only when they scored the same items, and orders the depths as numbers."""
    ev, ce = _script("eval_loop_lm"), _script("compare_evals")
    train = [{"question": f"q{i}", "answer": f"#### {i}"} for i in range(12)]
    test = [{"question": f"t{i}", "answer": f"#### {i}"} for i in range(3)]
    tasks = sys.modules[ev.gsm8k.__module__]  # (the framework's module behind the script: where gsm8k looks them up)
    monkeypatch.setattr(tasks, "_find", lambda d, *parts: parts[-1])  # (the split)
    monkeypatch.setattr(tasks, "_parquet", lambda split: train if split == "train" else test)

    class Engine:
        def generate(self, prompts, sp):
            return [{"text": " #### 1", "meta_info": {"completion_tokens": 3}} for _ in prompts]

    for split, items in (("test", "010"), ("train", "0000")):  # (train: the problems after the 8 few-shot ones)
        r = ev.gsm8k(Engine(), "data", 1, split=split)
        assert r["split"] == split and r["items"] == items

    def result(items_by_depth, **extra):
        return {"model": "m", "depths": {str(d): {"gsm8k_8shot": {"items": it, **extra}}
                                         for d, it in items_by_depth.items()}}

    a = result({10: "1100", 2: "1010", 1: "0110"}, split="train")
    res = ce.compare(a, result({1: "0101"}, split="train"))
    assert list(res) == ["gsm8k_8shot@d1", "gsm8k_8shot@d2", "gsm8k_8shot@d10"]
    assert res["gsm8k_8shot@d2"]["a_only"] == 2 and res["gsm8k_8shot@d10"]["b_only"] == 1
    # B's first depth by number (2 before 10)
    assert ce.compare(a, result({10: "0000", 2: "1111"}, split="train"))["gsm8k_8shot@d1"]["acc_b"] == 1.0
    for other in (result({1: "0101"}, split="test"), result({1: "0101"})):
        with pytest.raises(ValueError, match="split"):
            ce.compare(a, other)


def test_bench_depth_sched_counts_each_depths_tokens(tmp_path):
    """The depth-sched suite on a tiny dummy model: fixed batches, offline and online with two mixes in one
    engine, one record per cell with every depth's numbers, and the outputs kept for comparisons."""
    cfg = ouro_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    out, outs = tmp_path / "out.jsonl", tmp_path / "outputs.jsonl"
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "bench_depth_sched.py"), str(tmp_path), "--load-format",
           "dummy", "--device", "cpu", "--dtype", "float32", "--modes", "online,fixed,offline",
           "--mix", "m=1:0.5,3:0.5", "--mix", "2", "--mix", "again=1:0.5,3:0.5", "--batch-sizes", "4", "--input-len", "16", "--steps", "3",
           "--warm", "1", "--reps", "2", "--num-prompts", "6", "--output-len", "5", "--request-rate", "200",
           "--max-running", "4",
           "--max-total-tokens", "4096", "--json-out", str(out), "--save-outputs", str(outs)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [(r["mode"], r["mix"]) for r in rows] == [(m, x) for m in ("fixed", "offline", "online")
                                                    for x in ("m", "2", "again")]
    assert all(r["suite"] == "depth_sched" for r in rows)
    fixed = rows[0]
    assert fixed["batch"] == 4 and set(fixed["per_depth"]) == {"1", "3"} and len(fixed["step_ms_runs"]) == 2
    assert all(v["n"] == 2 and v["tokens_min"] == 3 for v in fixed["per_depth"].values())  # one token a step
    assert abs(fixed["tok_s"] - 4e3 / fixed["step_ms"]) < 1e-6 * fixed["tok_s"]
    for r in rows[3:]:
        assert r["num_requests"] == 6 and sum(v["n"] for v in r["per_depth"].values()) == 6
        assert sum(v["tokens"] for v in r["per_depth"].values()) == 30 and r["retractions"] == 0
    assert rows[6]["request_rate"] == 200 and "request_rate" not in rows[3]
    kept = [json.loads(line) for line in outs.read_text().splitlines()]
    assert [k["mix"] for k in kept] == ["m", "2", "again"] and sorted(kept[0]["depths"]) == [1, 1, 3, 3]
    # (a cell's requests are its own, whatever cells ran before it)
    assert all(kept[0][k] == kept[2][k] for k in ("depths", "output_ids")) and kept[0]["output_ids"] != kept[1]["output_ids"]
    assert all(len(ids) == len(lps) >= 7 for ids, lps in zip(kept[0]["output_ids"], kept[0]["logprobs"]))
    assert sum(line.startswith("CELL ") for line in res.stdout.splitlines()) == 9
    # real-text prompts (those that fit --input-len), every mode
    pf = tmp_path / "prompts.json"
    pf.write_text(json.dumps({"prompts": [[5 + i] * (4 + i) for i in range(20)], "eos_token_ids": [1]}))
    res = subprocess.run(cmd + ["--prompts-file", str(pf), "--input-len", "12", "--tag", "text"], capture_output=True,
                         text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-3000:]
    rows = [json.loads(line) for line in out.read_text().splitlines()][9:]
    assert len(rows) == 9 and {r["prompts"] for r in rows} == {"prompts.json"}
    assert all(r["input_tokens"] <= 6 * 12 for r in rows if r["mode"] != "fixed")


def test_schedule_bounds_follow_the_stage_costs():
    """scripts/depth_sched_costs.py's bounds of the schedules from stage costs."""
    costs = _script("depth_sched_costs")
    interp, schedule_bounds = costs.interp, costs.schedule_bounds

    pts = {1: 2.0, 4: 5.0}
    assert interp(pts, 0) == 0.0 and interp(pts, 2) == 3.0 and interp(pts, 8) == 9.0
    assert interp({1: 2.0, 4: 5.0}, 0.5) == 2.0 and interp({8: 4.0}, 16) == 8.0
    flat = dict(pre=1.0, pass0=2.0, coda=1.0, head=1.0, sample=0.5)
    flat["pass"] = 2.0

    def weights(stage, n):  # every stage reads its weights once, whatever its rows
        return flat[stage] if n else 0.0

    b = schedule_bounds(weights, [1, 2])
    assert b["sync"]["step_ms"] == b["sync_free_masked"]["step_ms"] == 7.5 and b["sync"]["itl_ms"] == {1: 7.5, 2: 7.5}
    assert b["period1"]["step_ms"] == 5.5 and abs(b["period1"]["tok_s"] - 1.5e3 / 5.5) < 1e-9
    # one depth: every schedule is sync's (with a period, idle slots: a depth-3 token over 4 slots)
    u = schedule_bounds(weights, [3, 3])
    assert u["sync"]["step_ms"] == 3 * u["period1"]["step_ms"] == 9.5
    assert u["period1"]["itl_ms"] == u["sync"]["itl_ms"] == {3: 9.5} and u["period2"]["itl_ms"] == {3: 9.5}
    # a period of 2 slots: the depth-1 row idles every other slot, the prelude / coda run every other slot
    m = schedule_bounds(weights, [1, 3])
    assert m["period2"]["itl_ms"] == {1: 2 * m["period2"]["step_ms"], 3: 4 * m["period2"]["step_ms"]}
    # slots: both start (pre + pass 0) | the depth-1 row finishes, the other runs pass 1 | the depth-1 row starts
    # again, pass 2 | both finish
    assert m["period2"]["step_ms"] == (1 + 2 + 2 + 2.5 + 1 + 2 + 2.5) / 4
    assert m["period1"]["step_ms"] == 1 + 2 + 2.5  # (every slot: the depth-1 row starts and finishes)

    def rows(stage, n):  # every stage costs its rows
        return {"pre": 1, "pass0": 2, "pass": 2, "coda": 1, "head": 1, "sample": 0}[stage] * n

    m = schedule_bounds(rows, [3, 1])
    assert m["sync"]["step_ms"] == 2 + 4 + 8 + 4 and m["sync_free_masked"]["step_ms"] == 2 + 4 + 2 + 2 + 4
    # the measured masked passes replace sync's later passes
    assert schedule_bounds(rows, [3, 1], {1: 3.0, 2: 3.0})["sync"]["step_ms"] == 2 + 4 + 6 + 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (depth graphs)")
def test_depth_sched_costs_times_the_stages_of_depth_graphs(tmp_path):
    """scripts/depth_sched_costs.py on a tiny dummy model: each stage of the depth graphs it replays (CUDA events
    recorded into them while they are captured, no engine hooks), every row at the deepest depth and with masked
    rows, the sampler, and the bounds of the mixes; the engine's methods are its own again afterwards."""
    cfg = ouro_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    out = tmp_path / "costs.jsonl"
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "depth_sched_costs.py"), str(tmp_path), "--load-format",
           "dummy", "--device", "cuda", "--dtype", "bfloat16", "--mix", "m=1:0.5,3:0.5", "--batch-sizes", "4",
           "--cost-sizes", "2,4", "--cost-steps", "2", "--input-len", "16", "--warm", "1", "--max-running", "4",
           "--max-total-tokens", "4096", "--json-out", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert res.returncode == 0, res.stderr[-3000:]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    cost = {(r["batch"], r["label"]): r for r in rows if r["mode"] == "cost"}
    assert {"all", "k1", "m"} <= {label for b, label in cost if b == 4} and (2, "all") in cost
    st = cost[(4, "all")]["stages"]
    passes = [k for k in st if k.startswith("pass")]
    assert set(st) == {"pre", "coda", "head", "total", *passes} and len(passes) == 3
    assert all(v >= 0 for v in st.values()) and st["total"] >= sum(v for k, v in st.items() if k != "total") * 0.99
    assert [r["mix"] for r in rows if r["mode"] == "bound"] == ["m"]
