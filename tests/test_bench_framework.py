"""The benchmark framework (``simpleloop/bench``): the result schema, the suite and task registry, the report on
fixture records, the multimodal tasks' prompts and scoring rules, dataset preparation, the accuracy runners with
stand-in engines, and the command line. CPU only."""

from __future__ import annotations

import importlib
import json
import os
import random
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from simpleloop.bench import registry, report, schema
from simpleloop.bench.common import OURS
from simpleloop.bench.multimodal import tasks as mt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------ schema
def test_stamp_adds_the_shared_fields_and_keeps_the_row(tmp_path):
    row = dict(engine="vllm", model="Dory1.0-4B-BF16", batch=16, decode_tok_s=4260.0)
    a = SimpleNamespace(model="/m/Dory1.0-4B-BF16", batch_sizes=[16], fn=len)
    r = schema.stamp(row, track="text", kind="speed", suite="throughput", settings=a)
    assert set(schema.SHARED) <= set(r)
    assert r["schema"] == schema.SCHEMA and (r["track"], r["kind"], r["suite"]) == ("text", "speed", "throughput")
    assert r["engine"] == "vllm" and r["model"] == "Dory1.0-4B-BF16" and r["batch"] == 16 and r["decode_tok_s"] == 4260.0
    assert r["settings"]["batch_sizes"] == [16] and isinstance(r["settings"]["fn"], str)  # (not JSON: its repr)
    assert r["tree"] and len(r["tree"]) == 12 and r["time"].endswith("+00:00")
    # a row without model / engine takes the given ones (the model as its directory's name)
    r2 = schema.stamp({"wall_ms": 1.0}, track="text", kind="speed", suite="depth_mix", engine=OURS, model="/x/Ouro-1.4B/")
    assert r2["model"] == "Ouro-1.4B" and r2["engine"] == OURS
    path = tmp_path / "r.jsonl"
    schema.append(str(path), [r, r2])
    schema.append(str(path), r)
    with open(path, "a") as f:
        f.write("\nnot json\n[1, 2]\n")
    assert [x.get("suite") for x in schema.read(str(path))] == ["throughput", "depth_mix", "throughput"]
    schema.append(None, r)  # no path: nothing


def test_the_tree_digest_follows_the_sources(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    (pkg / "sub" / "b.py").write_text("y = 2\n")
    monkeypatch.setattr(schema, "PACKAGE", str(pkg))
    monkeypatch.setattr(schema, "_CACHE", {})
    d1 = schema.tree_digest()
    monkeypatch.setattr(schema, "_CACHE", {})
    (pkg / "sub" / "b.py").write_text("y = 3\n")
    assert schema.tree_digest() != d1


# ------------------------------------------------------------------------------------------------ registry
def test_every_suite_and_task_resolves():
    for (track, kind, name), s in registry.SUITES.items():
        assert (s.track, s.kind, s.name) == (track, kind, name)
        mod = importlib.import_module(f"simpleloop.bench.{s.module}")
        assert callable(mod.main), s
        if s.script:
            assert os.path.exists(os.path.join(ROOT, "scripts", s.script.split()[0])), s.script
        assert s.tables and s.cells, s  # (the report shows every suite: test_report_shows_every_suite)
        assert set(s.higher_is_better) >= {m for m, _, _ in s.tables if not m.endswith("_ms")}, s
    for t in registry.TASKS.values():
        impl = registry.resolve(t.run)
        if t.track == "text":
            assert callable(impl)
        else:
            assert callable(impl.prompt) and callable(impl.score) and t.extra["prepared"]
    assert set(registry.tasks("text")) == {"gsm8k", "mmlu", "hellaswag", "arc"}
    assert {"mmmu", "chartqa"} <= set(registry.tasks("multimodal"))
    with pytest.raises(SystemExit, match="have: images, http"):
        registry.suite("multimodal", "speed", "nope")


def test_rows_written_before_the_schema_find_their_suite():
    of = lambda r: registry.suite_of_record(r).name  # noqa: E731
    assert of(dict(engine="vllm", batch=1, t_prefill=0.1, t_full=1.0, decode_tok_s=1.0)) == "throughput"
    assert of(dict(engine="vllm", mode="online", output_tok_s=1.0)) == "serving"
    assert of(dict(engine="vllm", transport="http", mode="online", output_tok_s=1.0)) == "http"
    assert of(dict(engine="vllm", context=8192, batch=1, ttft_max_ms=1.0)) == "long-context"
    assert of(dict(engine="vllm", batch=8, prefill_prompts_s=1.0)) == "images"
    assert of(dict(batch=16, config="mix", wall_ms=1.0)) == "depth-mix"
    assert registry.suite_of_record({"x": 1}) is None
    r = registry.suite_of_record(dict(track="multimodal", kind="accuracy", suite="tasks"))
    assert (r.track, r.kind) == ("multimodal", "accuracy")


# ------------------------------------------------------------------------------------------------ report
def _rec(suite, engine, gpu="NVIDIA B200", version=None, **kw):
    track, kind, name = suite
    return dict(schema=schema.SCHEMA, track=track, kind=kind, suite=name, engine=engine, engine_version=version, gpu=gpu,
                **kw)


def test_report_tables_ratio_against_the_faster_baseline():
    tp = ("text", "speed", "throughput")
    recs = []
    for b, ours, vllm, sgl in ((1, 308.0, 213.0, 250.0), (64, 10306.0, 8684.0, 10200.0)):
        common = dict(model="Dory", batch=b, input_len=1024, output_len=256)
        recs += [_rec(tp, OURS, decode_tok_s=ours, itl_ms=1000 * b / ours, prefill_tok_s=9e4, output_tok_s=ours, **common),
                 _rec(tp, "vllm", version="0.34.0", decode_tok_s=vllm, itl_ms=1000 * b / vllm, prefill_tok_s=7e4,
                      output_tok_s=vllm, **common),
                 _rec(tp, "sglang", decode_tok_s=sgl, itl_ms=1000 * b / sgl, prefill_tok_s=8e4, output_tok_s=sgl, **common)]
    recs.append(_rec(tp, OURS, gpu="NVIDIA H200", model="Dory", batch=1, input_len=1024, output_len=256,
                     decode_tok_s=198.0, itl_ms=5.05, prefill_tok_s=4.5e4, output_tok_s=190.0))
    md = report.render(recs, ["throughput"])
    lines = md.splitlines()
    assert "| Model | batch | input len | output len | B200 ours | B200 baseline | Ratio | H200 ours | H200 baseline | Ratio |" in md
    b1 = next(ln for ln in lines if ln.startswith("| Dory | 1 |"))
    assert "308 (3.25)" in b1 and "SGLang 250 (4.00)" in b1 and "**1.23**" in b1  # the faster baseline: SGLang
    b64 = next(ln for ln in lines if ln.startswith("|  | 64 |"))
    assert "SGLang 10200" in b64 and "| 1.01 |" in b64  # level: not bold
    assert "198 (5.05)" in b1  # H200 ours, no baseline there
    # one baseline only
    only = report.render(recs, ["throughput"], baseline="vllm")
    assert "vLLM 0.34.0 213" in only and "**1.45**" in only


def test_report_shows_every_suite(tmp_path, capsys):
    """A record of any suite of the registry gives each of the suite's tables, with no other change than its entry."""
    for (track, kind, name), s in registry.SUITES.items():
        rec = _rec((track, kind, s.record_name), OURS, model="m", mode="online", **{m: 0.5 for m, _, _ in s.tables})
        md = report.render([rec], [name], gpu="cpu")
        assert [ln for ln in md.splitlines() if ln.startswith("**")] == [
            f"**{track.capitalize()} {kind}: {name}, {title}**" for _, title, _ in s.tables], s
    path = tmp_path / "r.jsonl"
    schema.append(str(path), rec)
    report.main([str(path)])
    assert "| m |" in capsys.readouterr().out
    assert "| ? |" in report.render([dict(rec, model="m"), {**rec, "model": None}])  # (a record that names no model)
    with pytest.raises(SystemExit, match="none of the 1 records"):
        report.main([str(path), "--suite", "throughput"])


def test_report_keeps_the_engine_switches_of_depth_sched_apart():
    """The depth-sched suite's records of one cell under different schedules, tags and prompts are rows of their own."""
    def rec(value, schedule, prompts="random"):
        return _rec(("text", "speed", "depth_sched"), OURS, model="m", mode="fixed", mix="u1-5", mix_spec="1:1,2:1",
                    batch=16, tok_s=value, step_ms=5.0, tag="", prompts=prompts, steps=60,
                    settings=dict(model="/m", set=[f"depth_schedule={schedule}"], dtype="bfloat16"))

    md = report.render([rec(2200.0, "sync"), rec(3000.0, "carry"), rec(3100.0, "carry"), rec(2000.0, "sync", "text.json")])
    rows = [ln for ln in md.splitlines() if "u1-5" in ln]
    assert "| Model | mode | mix | batch | setup | B200 ours |" in md and len(rows) == 3, md
    (carry,), (random,), (text,) = ([r for r in rows if a in r and b in r] for a, b in (
        ("carry", "random"), ("sync", "random"), ("sync", "text.json")))
    assert "| 3050 (5.00) |" in carry and "| 2200 (5.00) |" in random and "| 2000 (5.00) |" in text
    # (each other condition keeps two runs of one cell apart too)
    a = rec(2200.0, "sync")
    for name, value in (("logprobs", True), ("disable_cuda_graph", True), ("attention_backend", "trtllm"), ("max_running", 8)):
        b = {**a, "tok_s": 1000.0, "settings": {**a["settings"], name: value}}
        assert "| 1600" not in report.render([{**a, "settings": {**a["settings"], name: None}}, b]), name
    tau = [_rec(("text", "speed", "lflash"), OURS, model="m", mode="tau", algo="lflash", set="math", tok_s=v, tau=3.0,
                settings=dict(model="/m", concurrency=[c])) for v, c in ((900.0, 1), (6000.0, 16))]
    assert "| 3450" not in report.render(tau)


def test_serving_logs_every_prefill_under_carry(tmp_path):
    """``serving --mode offline`` on depths 1 to 3, refilled three requests at a time: the prefill records hold every
    prompt token under both schedules (carry's refills run in slots of their own), and the requests run at the depths
    asked for."""
    pytest.importorskip("transformers.models.inkling2_loop")
    from safetensors.torch import save_file
    from test_inkling import TINY, random_checkpoint
    from transformers.models.inkling2_loop import Inkling2LoopTextConfig

    from simpleloop.bench.engines import ours

    cfg = Inkling2LoopTextConfig(**TINY)
    save_file(random_checkpoint(cfg), str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({**cfg.to_dict(), "architectures": ["Inkling2LoopForCausalLM"],
                                                      "loop_config": {"is_varloop": True}}))
    from simpleloop.bench.text import serving

    for schedule in ("sync", "carry"):
        out = tmp_path / f"{schedule}.jsonl"
        serving.main([str(tmp_path), "--mode", "offline", "--device", "cpu", "--dtype", "float32", "--num-prompts", "32",
                      "--input-len", "12", "--output-len", "16", "--range-ratio", "0.25", "--max-running", "8",
                      "--depth-mix", "1,2,3", "--max-total-tokens", "2048", "--json-out", str(out),
                      "--set", f"depth_schedule={schedule}", "--set", "prefill_refill_min=3"])
        (r,) = schema.read(str(out))
        tokens = round(r["prefill_steps"] * r["prefill_tok_per_step"])
        assert tokens + r["cached_tokens"] == r["input_tokens"] and r["prefill_steps"] > 4 and r["prefill_s"] > 0, (schedule, r)
    one = object.__new__(ours.Serving)
    one.engine = SimpleNamespace(runner=SimpleNamespace(default_loops=3, runtime=SimpleNamespace(kv_policy="per_loop")))
    one.depth_mix, one.stop_ids = None, None
    assert [q.num_loops for q in one._reqs([[1], [2], [3]], [4, 4, 4], 0.0, [2, 1, 5])] == [2, 1, 5]


def test_report_latency_ratios_workloads_repeats_and_legacy_rows():
    sv = ("text", "speed", "serving")
    common = dict(model="Nanbeige", input_len=1024, output_len=256, max_running=256)
    recs = [_rec(sv, OURS, mode="offline", range_ratio=0.25, output_tok_s=11682.0, **common),
            _rec(sv, "sglang", mode="offline", range_ratio=0.25, output_tok_s=10156.0, **common),
            _rec(sv, OURS, mode="online", request_rate=16.0, output_tok_s=3000.0, ttft_p50_ms=12.0, ttft_p99_ms=40.0,
                 itl_p50_ms=5.0, itl_p99_ms=9.0, **common),
            _rec(sv, OURS, mode="online", request_rate=16.0, output_tok_s=3000.0, ttft_p50_ms=14.0, ttft_p99_ms=40.0,
                 itl_p50_ms=5.0, itl_p99_ms=9.0, **common),
            _rec(sv, "sglang", mode="online", request_rate=16.0, output_tok_s=2990.0, ttft_p50_ms=26.0, ttft_p99_ms=80.0,
                 itl_p50_ms=6.0, itl_p99_ms=12.0, **common)]
    md = report.render(recs, ["serving"])
    assert "| variable |" in md and "**1.15**" in md  # 11682 / 10156
    ttft = md.split("TTFT p50 ms (p99)**")[1].split("**Text")[0]
    assert "13.0 (40.0)" in ttft and "SGLang 26.0 (80.0)" in ttft and "**2.00**" in ttft  # latency: baseline / ours
    assert "Cells with several records show their mean." in md
    # a row of an older result file: no suite, no GPU (named by --gpu)
    legacy = dict(engine=OURS, model="Ouro", batch=16, input_len=1024, output_len=256, t_prefill=0.2, t_full=2.0,
                  prefill_tok_s=8e4, decode_tok_s=2722.0, output_tok_s=2000.0, itl_ms=5.9)
    assert "| H200 ours |" in report.render([legacy], gpu="NVIDIA H200") and "2722 (5.90)" in report.render([legacy])


def test_report_accuracy_puts_the_baseline_on_the_default_depth():
    ta = ("text", "accuracy", "tasks")
    recs = [_rec(ta, OURS, model="Ouro", task="gsm8k", depth=d, default_depth=4, metric="acc", score=s)
            for d, s in ((1, 0.2), (4, 0.61))]
    recs.append(_rec(ta, "sglang", model="Ouro", task="gsm8k", depth=None, default_depth=None, metric="acc", score=0.58))
    mm = ("multimodal", "accuracy", "tasks")
    recs += [_rec(mm, e, model="Inkling-2-Mini", task="mmmu", subset="max_images=1 n=100", metric="acc", score=s,
                  chat_kwargs=kw, max_new_tokens=n)
             for e, s, kw, n in ((OURS, 0.55, {}, 8192), ("vllm", 0.53, {}, 8192),
                                 (OURS, 0.40, {"reasoning_effort": "none"}, 1024))]
    md = report.render(recs)
    d4 = next(ln for ln in md.splitlines() if ln.startswith("|  | gsm8k | 4 |"))
    assert "| 61.0 | SGLang 58.0 | +3.0 |" in d4
    d1 = next(ln for ln in md.splitlines() if "| gsm8k | 1 |" in ln)
    assert d1.endswith("| 20.0 | — | — |")
    assert "Multimodal accuracy: tasks" in md and "| template defaults, max 8192 new | 55.0 | vLLM 53.0 | +2.0 |" in md
    assert "| reasoning_effort=none, max 1024 new | 40.0 | — | — |" in md  # another setting: its own row


# ------------------------------------------------------------------------------------------------ multimodal tasks
def test_final_answer_drops_the_thinking():
    ink = "<|message_model|><|content_thinking|>Let me see. (A) or (B)?<|end_message|><|message_model|><|content_text|> B <|end_message|><|content_model_end_sampling|>"
    assert mt.final_answer(ink) == ("B", True)
    assert mt.final_answer("<|message_model|><|content_thinking|>still thinking (A)") == ("", False)
    assert mt.final_answer("<|message_model|>") == ("", False)  # cut before the turn's first part
    assert mt.final_answer("<think>hmm</think>\nThe answer is 42.") == ("The answer is 42.", True)
    assert mt.final_answer("<think>hmm") == ("", False)
    assert mt.final_answer("plain 7<|im_end|>") == ("plain 7", True)


def test_mmmu_prompt_and_parsing_follow_the_official_rules():
    item = dict(id="validation_Art_1", question="Which painting? <image 1>", options=["Monet", "Manet", "Degas"],
                answer="B", question_type="multiple-choice")
    assert mt.mmmu_prompt(item) == ("Which painting? <image 1>\n\n(A) Monet\n(B) Manet\n(C) Degas\n\n"
                                    "Answer with the option's letter from the given choices directly.")
    score = lambda ans: mt.mmmu_score(item, ans)  # noqa: E731
    assert score("B")["correct"] and score("(B) Manet")["correct"] and score("The answer is B.")["correct"]
    assert not score("A")["correct"]
    assert score("It is (A), no wait, (B)")["pred"] == "B"  # the last one named
    assert score("I would say the painter here is clearly Manet himself")["pred"] == "B"  # option text, > 5 words
    r = score("no idea")  # nothing parsed: a seeded pick, the same every time
    assert not r["parsed"] and r["pred"] == score("no idea")["pred"] in "ABC"
    open_item = dict(id="validation_Physics_2", question="How far? <image 1>", options=[], answer="1.06",
                     question_type="open")
    assert mt.mmmu_prompt(open_item).endswith("\n\nAnswer the question using a single word or phrase.")
    assert mt.mmmu_score(open_item, "So the deflection is 1.060 in.")["correct"]
    assert mt.mmmu_score(open_item, "1.06")["correct"] and not mt.mmmu_score(open_item, "2.5")["correct"]
    words = dict(open_item, answer=["Neptune", "the eighth planet"])
    assert mt.mmmu_score(words, "Therefore the answer is neptune")["correct"]
    assert mt.parse_open_response("The total is 1,234.5 dollars") and 1234.5 in mt.parse_open_response("so it is 1,234.5")


def test_chartqa_relaxed_accuracy():
    item = dict(question="How many?", answer=["14"], source="human")
    assert mt.chartqa_prompt(item) == "How many?\nAnswer the question with a single word."
    assert mt.chartqa_score(item, "14.")["correct"] and mt.chartqa_score(item, "14.5")["correct"]  # within 5%
    assert not mt.chartqa_score(item, "15")["correct"]
    assert mt.relaxed_correctness("45%", "0.45") and mt.relaxed_correctness("Yes", "yes")
    assert not mt.relaxed_correctness("No", "yes") and mt.relaxed_correctness("0", "0") is True
    r = mt.chartqa_score(item, "14%")  # the official rule: 0.14, wrong; the bare number: right
    assert not r["correct"] and r["also"] == {"relaxed_acc_bare": True}
    assert [mt.bare_number(x) for x in ("37 million", "1,234.5 U.S. dollars", "$5", "Yes", "45%")] == \
        ["37", "1234.5", "$5", "Yes", "45"]


# ------------------------------------------------------------------------------------------------ datasets
def _png(color) -> bytes:
    pytest.importorskip("PIL")
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(buf, "PNG")
    return buf.getvalue()


def test_prepare_mmmu_and_chartqa_from_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from simpleloop.bench.multimodal import data

    png = _png((200, 10, 10))
    src = tmp_path / "MMMU" / "Art"
    src.mkdir(parents=True)
    rows = [dict(id=f"validation_Art_{i}", question=f"q{i} <image 1>", options=str(["a", "b"]) if i else "[]",
                 explanation="", image_1={"bytes": png, "path": "x.png"}, image_2={"bytes": png, "path": "y"} if i == 2 else None,
                 image_3=None, image_4=None, image_5=None, image_6=None, image_7=None, img_type="['Paintings']",
                 answer=["A", "['3', '3.0']", "B"][i], topic_difficulty="Easy",
                 question_type="open" if i == 1 else "multiple-choice", subfield="s") for i in range(3)]
    pq.write_table(pa.Table.from_pylist(rows), str(src / "validation-00000-of-00001.parquet"))
    out = tmp_path / "bench"
    assert data.prepare_mmmu(str(tmp_path / "MMMU"), str(out / "mmmu_validation")) == 3
    items = data.load_items(str(out), "mmmu_validation")
    assert [len(it["image_paths"]) for it in items] == [1, 1, 2] and os.path.exists(items[2]["image_paths"][1])
    assert items[1]["answer"] == ["3", "3.0"] and items[0]["options"] == [] and items[2]["options"] == ["a", "b"]
    assert open(items[0]["image_paths"][0], "rb").read() == png and items[0]["image_paths"][0].endswith(".png")
    from simpleloop.bench.multimodal.accuracy import select

    assert [it["id"] for it in select(items, 1, 0, 0)] == ["validation_Art_0", "validation_Art_1"]
    sub = select(items, 7, 2, seed=5)
    assert len(sub) == 2 and sub == select(items, 7, 2, seed=5)  # seeded, in the data's order
    cq = tmp_path / "ChartQA" / "data"
    cq.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([dict(image={"bytes": png, "path": None}, query="How many?", label=["14"],
                                              human_or_machine=h) for h in (0, 1)]),
                   str(cq / "test-00000-of-00001-abc.parquet"))
    assert data.prepare_chartqa(str(tmp_path / "ChartQA"), str(out / "chartqa_test")) == 2
    c = data.load_items(str(out), "chartqa_test")
    assert [it["source"] for it in c] == ["human", "augmented"] and c[0]["answer"] == ["14"]


# ------------------------------------------------------------------------------------------------ runners
class _Tok:
    """A stand-in tokenizer: one id per character, a chat template that writes the image marker and placeholder."""

    def encode(self, text):
        return [ord(ch) % 1000 for ch in text]

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, return_dict=False, **kw):
        ids = []
        for part in msgs[0]["content"]:
            ids += [200005, 200054] if part["type"] == "image" else self.encode(part["text"])
        return ids + ([7] if kw.get("reasoning_effort") == "none" else [])

    def decode(self, ids):
        return "".join("<|content_text|>" if i == 200004 else chr(i) for i in ids)

    def convert_tokens_to_ids(self, name):
        return 200054


def test_multimodal_runner_scores_a_stand_in_engine(tmp_path, monkeypatch):
    from simpleloop.bench.multimodal import accuracy as ma

    root = tmp_path / "bench" / "chartqa_test"
    (root / "images").mkdir(parents=True)
    with open(root / "items.jsonl", "w") as f:
        for i, ans in enumerate(["14", "Yes", "3"]):
            (root / "images" / f"{i}.png").write_bytes(b"\x89PNG fake " + bytes([i]))
            f.write(json.dumps(dict(id=f"c{i}", question=f"Q{i}?", answer=[ans], source="human" if i else "augmented",
                                    images=[f"images/{i}.png"])) + "\n")
    seen = {}

    class Fake:
        info = "fake"

        def __init__(self, model, **kw):
            seen["kw"] = kw

        def generate_ids(self, ids, sps, images=None):
            seen.update(ids=ids, sps=sps, images=images)
            answers = ["14", "no", "3.1"]  # right, wrong, right (within 5%)
            self.last_prompt_lens = [100 + len(q) for q in ids]
            return [[ord(c) for c in "thinking"] + [200004] + [ord(c) for c in a] for a in answers]

    monkeypatch.setattr(ma, "module", lambda engine: SimpleNamespace(Accuracy=Fake))
    import simpleloop.utils.tokenizer as tk

    monkeypatch.setattr(tk, "load_tokenizer", lambda path: _Tok())
    out, items = tmp_path / "r.jsonl", tmp_path / "items.jsonl"
    model = tmp_path / "Model-X"
    model.mkdir()
    ma.main([str(model), "--data-dir", str(tmp_path / "bench"), "--tasks", "chartqa", "--json-out", str(out),
             "--items-out", str(items), "--per-item", "--chat-kwargs", '{"reasoning_effort": "none"}',
             "--max-new-tokens", "64"])
    (r,) = schema.read(str(out))
    assert (r["track"], r["kind"], r["suite"], r["task"], r["engine"]) == ("multimodal", "accuracy", "tasks", "chartqa", OURS)
    assert r["model"] == "Model-X" and r["n"] == 3 and r["correct"] == 2 and r["items"] == "101"
    assert abs(r["score"] - 2 / 3) < 1e-9 and r["relaxed_acc"] == r["score"] and r["by"] == {"augmented": 1.0, "human": 0.5}
    assert r["relaxed_acc_bare"] == r["score"]
    assert seen["ids"][0][:2] == [200005, 200054] and seen["ids"][0][-1] == 7  # images first; the template's kwargs
    assert seen["images"][1] == [b"\x89PNG fake \x01"] and seen["sps"][0] == {"max_new_tokens": 64, "temperature": 0.0}
    rows = [json.loads(x) for x in open(items)]
    assert [x["correct"] for x in rows] == [True, False, True] and rows[0]["prompt_tokens"] == 100 + len(seen["ids"][0])
    assert r["mean_prompt_tokens"] == sum(100 + len(q) for q in seen["ids"]) / 3


def test_text_runner_writes_both_result_forms_and_compare_reads_them(tmp_path, monkeypatch):
    from simpleloop.bench import compare
    from simpleloop.bench.text import accuracy as ta
    from simpleloop.bench.text import tasks

    train = [{"question": f"q{i}", "answer": f"#### {i}"} for i in range(12)]
    test = [{"question": f"t{i}", "answer": f"#### {i}"} for i in range(4)]
    monkeypatch.setattr(tasks, "_find", lambda d, *parts: parts[1])
    monkeypatch.setattr(tasks, "_parquet", lambda split: train if split == "train" else test)

    class Ev:
        default_depth = 2
        tokenizer = None

        def __init__(self, answer):
            self.answer = answer

        def generate(self, prompts, sp):
            return [{"text": f" #### {self.answer if sp['num_loops'] == 2 else 9}", "meta_info": {"completion_tokens": 3}}
                    for _ in prompts]

    for name, answer in (("a", 1), ("b", 2)):
        monkeypatch.setattr(ta, "adapter", lambda a, depths, _x=answer: Ev(_x))
        ta.main(["/m/Ouro", "--data-dir", "d", "--tasks", "gsm8k", "--depths", "1,2", "--per-item",
                 "--out", str(tmp_path / f"{name}.json"), "--json-out", str(tmp_path / f"{name}.jsonl")])
    old = json.load(open(tmp_path / "a.json"))
    assert old["depths"]["2"]["gsm8k_8shot"]["items"] == "0100" and old["depths"]["1"]["gsm8k_8shot"]["acc"] == 0.0
    recs = schema.read(str(tmp_path / "a.jsonl"))
    assert [(r["depth"], r["score"], r["default_depth"]) for r in recs] == [(1, 0.0, 2), (2, 0.25, 2)]
    assert recs[1]["items"] == "0100" and recs[1]["result_key"] == "gsm8k_8shot"
    assert recs[1]["items_digest"] == tasks.items_digest((x["question"], x["answer"]) for x in test)
    assert old["depths"]["2"]["gsm8k_8shot"]["items_digest"] == recs[1]["items_digest"]
    for fa, fb in (("a.json", "b.json"), ("a.jsonl", "b.jsonl")):
        res = compare.compare(compare.load(str(tmp_path / fa)), compare.load(str(tmp_path / fb)), "2")
        assert res["gsm8k_8shot@d2"]["a_only"] == 1 and res["gsm8k_8shot@d2"]["b_only"] == 1
        assert "note" not in res["gsm8k_8shot@d2"]  # (the digests say the items are the same)
    with pytest.raises(SystemExit):  # a baseline runs the default depth only
        ta.main(["/m/Ouro", "--data-dir", "d", "--engine", "vllm", "--depths", "1"])
    # no --depths: the checkpoint's default depth (it was depth 1, outside a fixed-depth model's range), recorded as it
    ta.main(["/m/Ouro", "--data-dir", "d", "--tasks", "gsm8k", "--json-out", str(tmp_path / "c.jsonl")])
    assert [r["depth"] for r in schema.read(str(tmp_path / "c.jsonl"))] == [2]
    for bad in ("0", "1,0", "x", "-1"):  # depth 0: generation read it as the default depth, scoring as no loop
        with pytest.raises(SystemExit):
            ta.main(["/m/Ouro", "--data-dir", "d", "--tasks", "gsm8k", "--depths", bad])


def test_baseline_log_likelihoods_from_prompt_log_probabilities():
    from simpleloop.bench.engines.vllm import _Loglik

    class Eng:
        def prompt_logprobs(self, seqs, start):
            return [[-0.5 * t for t in s[max(k, 1):]] for s, k in zip(seqs, start)]

    sc = _Loglik(Eng())
    assert sc.continuation_logprobs([([1, 2], [3, 4]), ([5], [6])]) == [-3.5, -3.0]
    assert sc.last_logprobs([[1, 2], [3]], None, [10, 20]) == [[-5.0, -10.0], [-5.0, -10.0]]


# ------------------------------------------------------------------------------------------------ command line
def test_cli_lists_and_dispatches(capsys):
    from simpleloop.bench import cli

    cli.main(["list"])
    out = capsys.readouterr().out
    assert "speed throughput" in out and "mmmu" in out and "scripts/bench_images.py" in out
    cli.main([])
    assert "python -m simpleloop.bench" in capsys.readouterr().out
    for bad in (["nope"], ["text"], ["text", "speed"], ["text", "speed", "nope"], ["text", "fast", "x"]):
        with pytest.raises(SystemExit):
            cli.main(bad)


def test_the_framework_imports_no_engine():
    """A baseline's environment imports the framework (the scripts, ``python -m``): nothing of our engine,
    torch or the baselines comes with it."""
    code = ("import sys; import simpleloop.bench.cli, simpleloop.bench.text.serving, simpleloop.bench.text.accuracy, "
            "simpleloop.bench.multimodal.accuracy, simpleloop.bench.report; "
            "print(sorted(m for m in ('torch', 'vllm', 'sglang', 'transformers', 'simpleloop.entrypoints.engine') "
            "if m in sys.modules))")
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.strip() == "[]"
    import simpleloop

    assert simpleloop.Engine.__name__ == "Engine" and "Engine" in dir(simpleloop)
    with pytest.raises(AttributeError):
        simpleloop.nope  # noqa: B018


def test_cli_serving_run_writes_a_stamped_record(tmp_path):
    from conftest import ouro_config

    (tmp_path / "config.json").write_text(json.dumps(ouro_config()))
    out = tmp_path / "out.jsonl"
    cmd = [sys.executable, "-m", "simpleloop.bench", "text", "speed", "serving", str(tmp_path), "--load-format", "dummy",
           "--device", "cpu", "--dtype", "float32", "--mode", "offline", "--num-prompts", "6", "--input-len", "16",
           "--output-len", "4", "--max-running", "4", "--max-total-tokens", "2048", "--json-out", str(out)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=ROOT,
                         env=dict(os.environ, OMP_NUM_THREADS="4"))
    assert res.returncode == 0, res.stderr[-2000:]
    assert "  RESULT num_requests=6" in res.stdout
    (r,) = schema.read(str(out))
    assert (r["suite"], r["engine"], r["output_tokens"], r["settings"]["num_prompts"]) == ("serving", OURS, 24, 6)
    assert "| fixed |" in report.render([r], gpu="cpu")


def test_stamped_settings_carry_no_credentials():
    import argparse

    a = argparse.Namespace(api_key="sk-secret", base_url="https://user:pw@gw.example/prefix", hf_token=None, n=3)
    d = schema.jsonable(a)
    assert d["api_key"] == "<redacted>" and d["base_url"] == "https://gw.example/prefix" and d["n"] == 3
    assert d["hf_token"] is None  # (unset stays visible as unset)
    assert "sk-secret" not in json.dumps(schema.stamp({"x": 1}, track="text", kind="speed", suite="http", settings=a))


def test_http_client_speaks_to_the_url_it_is_given():
    """https gets TLS and a path prefix (a reverse proxy) is kept; another scheme is refused before any
    request (the probes take the whole URL, so the timed requests must go to the same place)."""
    from simpleloop.bench.text import http as H

    assert H.split_base_url("http://127.0.0.1:30000") == ("127.0.0.1", 30000, False, "")
    assert H.split_base_url("https://gw.example/serve/v2/") == ("gw.example", 443, True, "/serve/v2")
    for bad in ("ftp://x", "127.0.0.1:30000", "http://"):
        with pytest.raises(ValueError):
            H.split_base_url(bad)
    a = H.parser().parse_args(["--base-url", "https://gw.example/serve", "--api-key", "k"])
    a.images = None
    c = H.Client(a)
    assert c.head.startswith("POST /serve/v1/completions HTTP/1.1\r\nHost: gw.example:443\r\n") and c.ssl is not None
    assert H.Client(H.parser().parse_args([])).ssl is None
    with pytest.raises(SystemExit):
        H.main(["--base-url", "ftp://x"])


def _touch(root, *paths):
    for p in paths:
        f = root / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"")


def test_eval_data_is_found_by_layout_not_by_substrings(tmp_path):
    """A split's shards are matched below --data-dir as <dataset>/<config>/<split>-*.parquet, all of them;
    a 'train' in --data-dir's own path selects nothing, and two copies are refused."""
    from simpleloop.bench.text.tasks import _find

    d = tmp_path / "train" / "data" / "eval"  # (the old substring match took any gsm8k file for "train" here)
    _touch(d, "openai__gsm8k/main/test-00000-of-00001.parquet", "openai__gsm8k/main/train-00001-of-00002.parquet",
           "openai__gsm8k/main/train-00000-of-00002.parquet", "openai__gsm8k/socratic/test-00000-of-00001.parquet",
           "cais__mmlu/all/test-00000-of-00001.parquet", "cais__mmlu/abstract_algebra/test-00000-of-00001.parquet",
           "haonan-li__cmmlu/all/test-00000-of-00001.parquet",
           "Rowan__hellaswag/default/validation/0000.parquet", "allenai__ai2_arc/ARC-Easy/test-00000-of-00001.parquet",
           "allenai__ai2_arc/ARC-Challenge/test-00000-of-00001.parquet")
    rel = lambda ps: [os.path.relpath(p, d) for p in ps]  # noqa: E731
    assert rel(_find(str(d), "gsm8k", "main", "test")) == ["openai__gsm8k/main/test-00000-of-00001.parquet"]
    assert rel(_find(str(d), "gsm8k", "main", "train")) == ["openai__gsm8k/main/train-00000-of-00002.parquet",
                                                           "openai__gsm8k/main/train-00001-of-00002.parquet"]
    assert rel(_find(str(d), "mmlu", "all", "test")) == ["cais__mmlu/all/test-00000-of-00001.parquet"]
    assert rel(_find(str(d), "hellaswag", ("data", "default"), "validation")) == [
        "Rowan__hellaswag/default/validation/0000.parquet"]
    assert rel(_find(str(d), "ai2_arc", "ARC-Challenge", "test")) == [
        "allenai__ai2_arc/ARC-Challenge/test-00000-of-00001.parquet"]
    assert len(_find(str(d / "openai__gsm8k"), "gsm8k", "main", "test")) == 1  # (--data-dir: the dataset itself)
    with pytest.raises(FileNotFoundError):
        _find(str(d), "gsm8k", "main", "validation")
    _touch(d, "hub/datasets--openai--gsm8k/snapshots/abc/main/test-00000-of-00001.parquet")
    with pytest.raises(ValueError, match="copies"):
        _find(str(d), "gsm8k", "main", "test")


def test_eval_shards_are_read_in_order(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    import pyarrow as pa

    from simpleloop.bench.text.tasks import _parquet

    paths = []
    for i in range(2):
        paths.append(str(tmp_path / f"test-0000{i}-of-00002.parquet"))
        pq.write_table(pa.table({"q": [f"{i}a", f"{i}b"]}), paths[-1])
    assert [r["q"] for r in _parquet(paths)] == ["0a", "0b", "1a", "1b"]
    assert [r["q"] for r in _parquet(paths[1])] == ["1a", "1b"]


# ------------------------------------------------------------------------------------------------ review fixes
class _WordTok:
    """A stand-in tokenizer: a word with its leading space is one token. ``bos`` / ``eos``: special tokens it adds by
    itself (Nanbeige's adds ``<|im_start|>``); ``word_start``: a SentencePiece-like extra piece before a text that
    starts with a space (encoded alone, " the" is "▁" "▁the"); ``merge``: pieces it joins into one token across a
    word boundary; ``same``: pieces that all get one id; ``split_space``: a space is a token of its own."""

    def __init__(self, bos=None, eos=None, word_start=False, merge=(), same=(), split_space=False):
        self.bos, self.eos, self.word_start, self.merge, self.same = bos, eos, word_start, set(merge), set(same)
        self.split_space = split_space
        self.vocab = {}

    def id(self, piece):
        return 3 if piece in self.same else self.vocab.setdefault(piece, 10 + len(self.vocab))

    def pieces(self, ids):
        inv = {i: p for p, i in self.vocab.items()} | {self.bos: "<bos>", self.eos: "<eos>"}
        return [inv.get(i, "?") for i in ids]

    def encode(self, text, add_special_tokens=True):
        pieces = re.findall(r"\s|\w+|[^\w\s]" if self.split_space else r" ?\w+| ?[^\w\s]|\s", text)
        if self.word_start and text.startswith(" "):
            pieces = ["▁"] + pieces
        out = []
        for p in pieces:
            if out and out[-1] + p in self.merge:
                out[-1] += p
            else:
                out.append(p)
        ids = [self.id(p) for p in out]
        if add_special_tokens:
            ids = ([self.bos] if self.bos is not None else []) + ids + ([self.eos] if self.eos is not None else [])
        return ids


def test_continuations_are_split_as_lm_eval_splits_them():
    """B04: a continuation is what follows the context's own encoding inside the whole text's, with no special token
    added: encoded alone, an ending started with the tokenizer's BOS (Nanbeige) or an extra word-start piece (IQuest),
    and those tokens were scored as part of the answer. A token merged across the boundary is scored with the
    continuation, so the model still reads the whole text's tokens."""
    from simpleloop.bench.text import tasks

    ctx, end = "Question: why?\nAnswer:", " because it is"
    want_ctx, want_end = ["Question", ":", " why", "?", "\n", "Answer", ":"], [" because", " it", " is"]
    for tok in (_WordTok(), _WordTok(bos=1), _WordTok(bos=1, eos=2), _WordTok(word_start=True)):
        c, x = tasks.continuation_pair(tok, ctx, end)
        assert tok.pieces(c) == want_ctx and tok.pieces(x) == want_end
    assert _WordTok(bos=1).pieces(_WordTok(bos=1).encode(end))[0] == "<bos>"  # (the old split's first scored token)
    tok = _WordTok(word_start=True)
    assert tok.pieces(tok.encode(end))[:2] == ["▁", " because"]
    tok = _WordTok()  # the context's trailing space moves to the continuation
    c, x = tasks.continuation_pair(tok, "Answer: ", "yes")
    assert tok.pieces(c) == ["Answer", ":"] and tok.pieces(x) == [" yes"]
    tok = _WordTok(merge={": A"})  # ":" and " A" merge: the merged token is scored, after the context's other tokens
    c, x = tasks.continuation_pair(tok, "Answer:", " A")
    assert tok.pieces(c) == ["Answer"] and tok.pieces(x) == [": A"] and c + x == tok.encode("Answer: A", False)
    with pytest.raises(ValueError, match="no token of its own"):
        tasks.continuation_pair(_WordTok(), "Answer:", "")

    # the tasks' pairs (a stand-in scorer sees them): no special token in an ending, and the right one wins
    tok = _WordTok(bos=1)
    seen = {}

    class Sc:
        def continuation_logprobs(self, pairs, depth):
            seen["pairs"] = pairs
            return [-2.0 * len(x) if tok.pieces(x)[0] != " right" else -0.5 for _, x in pairs]

    items = [("Q1?", [" wrong one", " right", " wrong"], 1), ("Q2?", [" right one", " no"], 0)]
    r = tasks.multiple_choice(SimpleNamespace(tokenizer=tok), Sc(), 2, items)
    assert r["acc_norm"] == 1.0 and r["items"] == "11" and r["items_digest"] == tasks.items_digest(items)
    assert all(1 not in c + x for c, x in seen["pairs"]) and tok.pieces(seen["pairs"][1][1]) == [" right"]


def test_mmlu_needs_one_distinct_token_per_letter(monkeypatch):
    """B04: MMLU reads one next-token distribution, so each answer letter must be one token of its own after the
    prompt; a tokenizer that splits, merges or confuses them, or appends a token to the prompt, is refused (an EOS
    appended to " A" ... made the four candidates one token, and a tie always picked A)."""
    from simpleloop.bench.text import tasks

    dev = [dict(subject="art", question=f"d{i}", choices=["w", "x", "y", "z"], answer=i % 4) for i in range(5)]
    test = [dict(subject="art", question=f"t{i}", choices=["w", "x", "y", "z"], answer=i % 4) for i in range(6)]
    monkeypatch.setattr(tasks, "_find", lambda d, dataset, configs, split: split)
    monkeypatch.setattr(tasks, "_parquet", lambda split: [dict(x) for x in (dev if split == "dev" else test)])
    seen = {}

    class Sc:
        def last_logprobs(self, prompts, depth, cands):
            seen.update(prompts=prompts, cands=cands)
            return [[-1.0 - (i != j % 4) for i in range(4)] for j in range(len(prompts))]  # (the gold letter of item j)

    tok = _WordTok(bos=1)
    r = tasks.mmlu(SimpleNamespace(tokenizer=tok), Sc(), "d", 2, n=6)
    assert tok.pieces(seen["cands"]) == [" A", " B", " C", " D"] and seen["prompts"][0][0] == 1  # (the prompt's BOS)
    assert r["n"] == 6 and r["items_digest"] and len(r["items"]) == 6
    for bad, why in ((_WordTok(merge={": A", ": B", ": C", ": D"}), "tokens"), (_WordTok(split_space=True), "tokens"),
                     (_WordTok(same={" A", " B", " C", " D"}), "different token"), (_WordTok(eos=2), "appends")):
        with pytest.raises(ValueError, match=why):
            tasks.mmlu(SimpleNamespace(tokenizer=bad), Sc(), "d", 2, n=6)


def test_compare_pairs_only_the_same_items_of_one_run(tmp_path):
    """B02: two results are paired only when their items are the same in the same order (a digest of the items;
    equal counts, splits and seeds do not show it), and a file of records must hold one run of one model on one
    engine (several models were paired under the first one's name, a later run replaced an earlier one, and a
    multimodal record raised KeyError)."""
    from simpleloop.bench import compare
    from simpleloop.bench.text import tasks

    q = [("q1", "1"), ("q2", "2"), ("q3", "3"), ("q4", "4")]
    d, rev, other = tasks.items_digest(q), tasks.items_digest(q[::-1]), tasks.items_digest(q[:3] + [("q5", "5")])
    assert len({d, rev, other}) == 3

    def res(items, digest, **kw):
        return {"model": "m", "depths": {"1": {"gsm8k_8shot": {"items": items, "items_digest": digest, **kw}}}}

    for b in (res("0011", rev, split="test"), res("1101", other, split="test")):  # the same length and split
        with pytest.raises(ValueError, match="different items"):
            compare.compare(res("1100", d, split="test"), b)
    r = compare.compare(res("1101", d), res("0111", d))["gsm8k_8shot@d1"]  # aligned: one each way, by hand
    assert (r["n"], r["a_only"], r["b_only"], r["acc_a"], r["acc_b"]) == (4, 1, 1, 0.75, 0.75) and "note" not in r
    r = compare.compare(res("1100", None, split="test"), res("0011", None, split="test"))["gsm8k_8shot@d1"]
    assert r["note"] == compare.UNVERIFIED  # (older results: the old checks, and the table says so)
    with pytest.raises(ValueError, match="no depth 3"):
        compare.compare(res("1100", d), res("1100", d), "3")

    def rec(model, items, engine=OURS, depth=1, **kw):
        return dict(schema=schema.SCHEMA, track="text", kind="accuracy", suite="tasks", task="gsm8k", model=model,
                    engine=engine, result_key="gsm8k_8shot", depth=depth, items=items, items_digest=d, **kw)

    def write(name, *recs):
        path = tmp_path / name
        path.write_text("".join(json.dumps(x) + "\n" for x in recs))
        return str(path)

    mixed = write("mixed.jsonl", rec("Ouro", "1100"), rec("Dory", "0011"),
                  rec("Ouro", "1111", engine="vllm", depth="default"))
    with pytest.raises(ValueError, match="several models or engines"):
        compare.load(mixed)
    assert compare.load(mixed, model="Dory")["depths"]["1"]["gsm8k_8shot"]["items"] == "0011"
    ouro = compare.load(mixed, model="Ouro", engine=OURS)
    assert ouro["model"] == "Ouro" and ouro["depths"]["1"]["gsm8k_8shot"]["items"] == "1100"
    with pytest.raises(ValueError, match="two records of gsm8k_8shot at depth 1"):
        compare.load(write("twice.jsonl", rec("Ouro", "1100"), rec("Ouro", "1110")))
    mm = dict(schema=schema.SCHEMA, track="multimodal", kind="accuracy", suite="tasks", task="mmmu", model="Ink",
              engine=OURS, result_key="mmmu_val", items="101")
    with pytest.raises(ValueError, match="no depth"):
        compare.load(write("mm.jsonl", rec("Ouro", "1100"), mm))
    with pytest.raises(ValueError, match="no accuracy results of the selected"):
        compare.load(mixed, model="nope")
    # the command line picks a run per side, and refuses what it cannot pair
    out = tmp_path / "c.json"
    compare.main([mixed, mixed, "--a-model", "Ouro", "--a-engine", OURS, "--b-model", "Dory", "--json", str(out)])
    assert json.load(open(out))["gsm8k_8shot@d1"]["a_only"] == 2
    with pytest.raises(SystemExit):
        compare.main([mixed, mixed])


def test_report_keeps_conditions_apart():
    """B03: records are averaged and compared only within one condition: a GSM8K train run is not averaged with a
    test run, TP=2 with TP=1, two checkpoints that share a directory name, or two GPUs that share a short name; the
    conditions show in a setup column."""
    ta, tp = ("text", "accuracy", "tasks"), ("text", "speed", "throughput")
    common = dict(model="Ouro", task="gsm8k", depth=4, default_depth=4, metric="acc")
    recs = [_rec(ta, OURS, score=0.60, split="test", n=1319, settings={"model": "/m/Ouro"}, **common),
            _rec(ta, OURS, score=0.80, split="train", n=7465, settings={"model": "/m/Ouro"}, **common),
            _rec(ta, "sglang", model="Ouro", task="gsm8k", depth="default", default_depth=None, metric="acc",
                 score=0.58, split="test", n=1319, settings={"model": "/m/Ouro"})]
    md = report.render(recs, ["tasks"])
    assert "| Model | task | depth | setup |" in md and "several records" not in md
    test_row = next(ln for ln in md.splitlines() if "split=test" in ln)
    train_row = next(ln for ln in md.splitlines() if "split=train" in ln)
    assert "| 60.0 | SGLang 58.0 | +2.0 |" in test_row and train_row.endswith("| 80.0 | — | — |")

    cell = dict(batch=16, input_len=1024, output_len=256)
    recs = [_rec(tp, OURS, model="Dory", decode_tok_s=100.0, settings={"model": "/m/Dory", "tp_size": 1}, **cell),
            _rec(tp, OURS, model="Dory", decode_tok_s=180.0, settings={"model": "/m/Dory", "tp_size": 2}, **cell),
            _rec(tp, "vllm", model="Dory", decode_tok_s=90.0, settings={"model": "/m/Dory", "tp_size": 1}, **cell),
            _rec(tp, OURS, model="hf", decode_tok_s=50.0, settings={"model": "/runs/a/hf"}, **cell),
            _rec(tp, OURS, model="hf", decode_tok_s=70.0, settings={"model": "/runs/b/hf/"}, **cell),
            _rec(tp, OURS, model="Dory", gpu="NVIDIA H100 PCIe", decode_tok_s=60.0,
                 settings={"model": "/m/Dory", "tp_size": 1}, **cell),
            _rec(tp, OURS, model="Dory", gpu="NVIDIA H100 80GB HBM3", decode_tok_s=80.0,
                 settings={"model": "/m/Dory", "tp_size": 1}, **cell)]
    md = report.render(recs, ["throughput"]).split("**Text speed: throughput, Prefill")[0]
    lines = md.splitlines()
    tp1 = next(ln for ln in lines if "tp_size=1" in ln)
    tp2 = next(ln for ln in lines if "tp_size=2" in ln)
    assert "| 100 | vLLM 90.0 | **1.11** |" in tp1 and "| 180 | — | — |" in tp2  # (not 140 against 90)
    assert any(ln.startswith("| a/hf |") and "| 50.0 |" in ln for ln in lines)
    assert any(ln.startswith("| b/hf |") and "| 70.0 |" in ln for ln in lines)
    assert "H100 PCIe ours" in md and "H100 80GB HBM3 ours" in md and "several records" not in md
    # records that agree on every condition are averaged as before, with no setup column
    same = [_rec(tp, OURS, model="Dory", decode_tok_s=v, settings={"model": "/m/Dory", "tp_size": 1}, **cell)
            for v in (100.0, 120.0)]
    md = report.render(same, ["throughput"])
    assert "setup" not in md and "| 110 |" in md and "Cells with several records show their mean." in md


def _engine(cfg, **kw):
    from conftest import make_engine

    return make_engine(cfg, **kw)


def test_online_arrivals_that_find_a_deep_queue_join_a_backlog_in_the_benchmarks_driver():
    """The benchmarks' in-process online driver (``Serving.online``: ``bench_serving``, ``text/depth_sched.py``) queues its
    arrivals as the server does (``engine_loop.mark_burst``): one that finds more than ``burst_queue`` requests waiting (a
    quarter of the running bound) is part of a backlog, prefilled first in full batches. Without it a run near or past
    capacity measured interleaved prefills the server never runs."""
    from conftest import CONFIGS

    from simpleloop.bench.engines.ours import Serving
    from simpleloop.entrypoints import engine_loop

    e = _engine(CONFIGS["ouro"]())
    sch, burst = e.scheduler, engine_loop.burst_queue_of(e.args)
    assert burst == e.args.max_running_requests // 4 == 4
    serving = Serving.__new__(Serving)
    serving.engine, serving.stop_ids, serving.depth_mix = e, None, None
    serving.slow_steps, serving.trace_gc, serving.arrival_hook = 0, False, True
    (first,) = serving._reqs([[5, 6, 7]], [64], 0.0)
    sch.add_request(first)
    sch.step()
    assert sch.running and not first.finished  # (requests decode when the load's arrivals come)
    seen, add = [], sch.add_request
    sch.add_request = lambda q: (add(q), seen.append(q))[0]
    try:
        serving.online([[9, 10, 11]] * 10, [4] * 10, 0.0, [0.0] * 10)
    finally:
        del sch.add_request
    # the first ``burst`` find at most that many waiting: arrivals, interleaved; the rest found a deep queue
    assert [q.backlog for q in seen] == [False] * burst + [True] * (10 - burst)
    assert all(q.finished for q in seen)


def test_scorer_respects_the_engines_request_rows_and_context(monkeypatch):
    """B05: the scorer's batches take at most the request rows that are free (--max-running 4: 5 rows; it asked for
    128 and failed on a None row), a sequence that does not fit the context window is refused before anything is
    allocated, and a failure while a batch is built gives its rows back. Batched scores equal one-by-one scores, and
    a continuation's score is the sum of the oracle's log-probabilities at its rows and tokens."""
    import torch
    from conftest import full_logits, ouro_config

    from simpleloop.bench.engines.ours import Scorer
    from simpleloop.managers import schedule_batch

    engine = _engine(ouro_config(), max_running_requests=4)
    r, sc = engine.runner, Scorer(engine)
    rng = random.Random(0)
    prompts = [[rng.randrange(3, 96) for _ in range(rng.randint(5, 12))] for _ in range(10)]
    depth = r.default_loops
    rows, kv = r.req_to_token_pool.available_size(), r.token_allocator.available_size()
    assert rows == 5 and sc._limits()[0] == 5
    batched = sc.last_logprobs(prompts, depth, [5, 7])
    single = [sc.last_logprobs([p], depth, [5, 7])[0] for p in prompts]
    assert max(abs(x - y) for a, b in zip(batched, single) for x, y in zip(a, b)) < 1e-4
    pairs = [(p[:3], p[3:]) for p in prompts]
    for (c, x), got in zip(pairs, sc.continuation_logprobs(pairs, depth)):
        lp = torch.log_softmax(full_logits(engine, c + x).float(), -1)
        assert abs(got - sum(float(lp[len(c) - 1 + j, t]) for j, t in enumerate(x))) < 1e-3
    assert (r.req_to_token_pool.available_size(), r.token_allocator.available_size()) == (rows, kv)
    with pytest.raises(ValueError, match="context window"):
        sc.last_logprobs([prompts[0], [5] * r.max_context_len], depth, [5])

    def broken(*a, **kw):
        raise RuntimeError("build failed")

    monkeypatch.setattr(schedule_batch, "build_forward_batch", broken)
    with pytest.raises(RuntimeError, match="build failed"):
        sc.last_logprobs(prompts, depth, [5])
    monkeypatch.undo()
    assert (r.req_to_token_pool.available_size(), r.token_allocator.available_size()) == (rows, kv)
    # B10: a depth as the scheduler checks a request's (the scorer's requests do not pass it)
    for bad, why in ((0, ">= 1"), (4, "trained range"), (True, "integer")):
        with pytest.raises(ValueError, match=why):
            sc.last_logprobs(prompts[:1], bad, [5])
    engine.args.allow_untrained_loop_config = True
    with pytest.raises(ValueError, match="max_loops"):
        sc.last_logprobs(prompts[:1], 4, [5])
    assert (r.req_to_token_pool.available_size(), r.token_allocator.available_size()) == (rows, kv)


def test_accuracy_depths_are_checked_before_the_engine_loads(tmp_path, monkeypatch):
    """B10: every depth of a text accuracy run is checked against the checkpoint's trained range and max_loops
    before the engine is built, whichever tasks run: Nanbeige runs two loops only, and depth 1 reached its scoring
    tasks unchecked (its generation requests were refused); no --depths means the checkpoint's default depth."""
    import simpleloop
    from conftest import nanbeige_config, ouro_config

    from simpleloop.bench.engines import ours

    built = []
    monkeypatch.setattr(simpleloop, "Engine",
                        lambda args: built.append(args) or SimpleNamespace(tokenizer=None, runner=None))
    for name, cfg in (("Nanbeige-tiny", nanbeige_config()), ("Ouro-tiny", ouro_config())):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text(json.dumps(cfg))
    nb, ouro = str(tmp_path / "Nanbeige-tiny"), str(tmp_path / "Ouro-tiny")
    for depths, why in (([1], "trained range"), ([2, 3], "trained range"), ([0], ">= 1"), (["2"], "integer")):
        with pytest.raises(ValueError, match=why):
            ours.Accuracy(nb, depths=depths)
    assert not built
    ev = ours.Accuracy(nb)
    assert ev.default_depth == 2 and built[-1].max_loops == 2
    ours.Accuracy(ouro, depths=[1, 3])
    assert built[-1].max_loops == 3
    with pytest.raises(ValueError, match="trained range"):
        ours.Accuracy(ouro, depths=[4])
    ours.Accuracy(ouro, depths=[4], sets=["allow_untrained_loop_config=True"])
    assert built[-1].max_loops == 4
    with pytest.raises(ValueError, match="exceeds max_loops"):
        ours.Accuracy(ouro, depths=[4], sets=["allow_untrained_loop_config=True", "max_loops=3"])


def test_image_variants_keep_the_files(tmp_path):
    """B06: images of one ``seed`` and other variants are the same files in the same order (the same sizes) in new
    pixels; without a variant they are the images of before."""
    pytest.importorskip("PIL")
    from PIL import Image

    from simpleloop.bench import workloads

    for i, (w, h) in enumerate([(40, 30), (64, 48), (20, 20)]):
        Image.new("RGB", (w, h), (60 * i, 10, 10)).save(tmp_path / f"{i}.png")
    a = workloads.load_images(str(tmp_path), None, 5, seed=2, variant=1)
    b = workloads.load_images(str(tmp_path), None, 5, seed=2, variant=2)
    assert [x.shape for x in a] == [x.shape for x in b] and all((x != y).any() for x, y in zip(a, b))
    old = workloads.load_images(str(tmp_path), None, 5, seed=2)
    assert all((x == y).all() for x, y in zip(old, b))


def test_image_runs_of_one_batch_size_have_the_same_tokens(tmp_path, monkeypatch):
    """B06: the prefill-only and full runs of a batch size take the same image files (new pixels each run), so a
    folder of photos of different sizes gives both the same image tokens (each run started at another photo
    before); a decode rate is reported only when the full run was slower than the prefill-only one and decoded
    something (null otherwise; 1 / 1e-9 s or a division by zero before)."""
    np = pytest.importorskip("numpy")
    import transformers

    from simpleloop.bench.multimodal import images as mi

    sizes = [(30, 40), (48, 64), (20, 20)]  # (a folder of three photos stored at different sizes)
    calls = []

    def load_images(folder, size, n, seed=0, variant=None):
        calls.append((n, seed, variant))
        return [np.full(sizes[(i + seed) % 3] + (3,), variant or 0, dtype=np.uint8) for i in range(n)]

    class Fake:
        info = "fake"

        def __init__(self, args):
            pass

        def run(self, ids, ims, out_len):
            lens = [len(q) + im.shape[0] * im.shape[1] // 100 for q, im in zip(ids, ims)]
            full = {1: 0.4, 2: 1.5}.get(len(ids), 1.0)  # batch 1: a full run faster than the prefill-only one
            return (0.5 if out_len == 1 else full), lens

    monkeypatch.setitem(mi.RUNNERS, OURS, Fake)
    monkeypatch.setattr(mi, "load_images", load_images)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: _Tok())
    out, folder = tmp_path / "r.jsonl", str(tmp_path / "photos")
    mi.main([str(tmp_path / "M"), "--images", folder, "--batch-sizes", "1,2,3", "--output-len", "5",
             "--json-out", str(out)])
    rows = schema.read(str(out))
    for b in (1, 2, 3):  # warm-up, two prefill-only runs, the full run: one start, four variants
        runs = [c for c in calls if c[0] == b][-4:]
        assert len({c[1] for c in runs}) == 1 and len({c[2] for c in runs}) == 4
    assert all(r["prompt_tokens"] == r["prompt_tokens_full"] for r in rows)
    assert [r["decode_tok_s"] is None for r in rows] == [True, False, False] and rows[0]["itl_ms"] is None
    assert abs(rows[1]["decode_tok_s"] - 2 * 4 / 1.0) < 1e-9 and abs(rows[1]["itl_ms"] - 1000 / 4) < 1e-9
    mi.main([str(tmp_path / "M"), "--images", folder, "--batch-sizes", "2", "--output-len", "1",
             "--json-out", str(out)])
    assert schema.read(str(out))[-1]["decode_tok_s"] is None  # (one token: no decode step)


def test_reprepared_images_belong_to_their_items(tmp_path, monkeypatch):
    """B08: preparing a dataset again into the same directory pairs every item with this preparation's image (an
    image file named after the item alone was kept from the earlier one, so a ChartQA row index that now held
    another chart read the old picture)."""
    from simpleloop.bench.multimodal import data

    src = tmp_path / "ChartQA" / "data"
    src.mkdir(parents=True)
    (src / "test-00000-of-00001.parquet").write_bytes(b"")  # (rows come from the stand-in below)
    red, blue = b"\x89PNG\r\n\x1a\n red chart", b"\x89PNG\r\n\x1a\n blue chart"
    for order in ((red, blue), (blue, red)):
        rows = [dict(image={"bytes": im}, query=f"q{k}", label=["1"], human_or_machine=0) for k, im in enumerate(order)]
        monkeypatch.setattr(data, "_rows", lambda paths, _r=rows: iter(_r))
        assert data.prepare_chartqa(str(tmp_path / "ChartQA"), str(tmp_path / "bench" / "chartqa_test")) == 2
        items = data.load_items(str(tmp_path / "bench"), "chartqa_test")
        assert [open(it["image_paths"][0], "rb").read() for it in items] == list(order)
    assert not [f for f in os.listdir(tmp_path / "bench" / "chartqa_test" / "images") if f.endswith(".tmp")]


def test_long_context_decode_rate_needs_the_whole_burst_decoding():
    """B09: B / itl_steady is the burst's decode rate only when all B requests decode together; two requests one
    after the other give no such rate (it was multiplied by 2 all the same), only the tokens and seconds observed
    after the last first token, and a burst with no gap to measure gives none either."""
    from simpleloop.bench.stats import cell_stats

    s = cell_stats([[1.0, 1.1, 1.2, 1.3], [1.0, 1.1, 1.2, 1.3]], 4)
    assert s["concurrent"] == 2 and abs(s["decode_tok_s"] - 20.0) < 1e-9 and s["window_tokens"] == 6
    s = cell_stats([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]], 4)
    assert s["concurrent"] == 1 and s["decode_tok_s"] is None
    assert s["window_tokens"] == 3 and abs(s["window_s"] - 0.3) < 1e-9
    s = cell_stats([[0.5], [0.6]], 1)
    assert s["decode_tok_s"] is None and s["itl_steady_ms"] != s["itl_steady_ms"]  # (no gap: NaN, as before)


# ------------------------------------------------------------------------------------------------ depth-sched
def test_depth_mixes_are_apportioned_exactly_and_the_same_every_run():
    from simpleloop.bench.workloads import assign_depths, depth_counts, mix_name, parse_depth_mix

    assert parse_depth_mix("1,2,3,4,5") == [(d, 0.2) for d in range(1, 6)]
    assert parse_depth_mix("shallow=5:0.4,1:0.6") == [(1, 0.6), (5, 0.4)]
    assert parse_depth_mix("2:3,4:1") == [(2, 0.75), (4, 0.25)]
    assert mix_name("shallow=1:0.6,5:0.4") == "shallow" and mix_name("1,5") == "1,5"
    for bad in ("", "0,1", "1,1", "1:0", "1:-2"):
        with pytest.raises(ValueError):
            parse_depth_mix(bad)
    assert depth_counts(16, parse_depth_mix("1,2,3,4,5")) == {1: 4, 2: 3, 3: 3, 4: 3, 5: 3}  # (ties: shallower first)
    assert depth_counts(64, parse_depth_mix("1:0.6,5:0.4")) == {1: 38, 5: 26}
    assert depth_counts(7, parse_depth_mix("3")) == {3: 7}
    for n in (1, 5, 16, 63, 256):
        mix = parse_depth_mix("1:0.2,3:0.3,5:0.5")
        got = assign_depths(n, mix, seed=4)
        want = {d: c for d, c in depth_counts(n, mix).items() if c}
        assert len(got) == n and {d: got.count(d) for d in set(got)} == want
        assert got == assign_depths(n, mix, seed=4)
    assert assign_depths(64, parse_depth_mix("1,5"), 1) != assign_depths(64, parse_depth_mix("1,5"), 2)


def test_depth_sched_statistics_per_depth():
    from simpleloop.bench.text.depth_sched import depth_latency, fixed_stats

    s = fixed_stats([1, 5, 1, 5], [10, 2, 8, 2], seconds=0.5, steps=10)
    assert s["step_ms"] == 50.0 and s["tok_s"] == 44.0
    assert s["per_depth"][1] == dict(n=2, tok_s_req=18.0, itl_ms=1e3 / 18.0, tokens_min=8, tokens_max=10)
    assert s["per_depth"][5]["itl_ms"] == 250.0
    # two depth-1 requests (tokens two at a time), one depth-3 request arriving late
    times = [[0.1, 0.2, 0.2, 0.3, 0.3], [0.1, 0.1, 0.3], [1.0, 1.3, 1.6]]
    per = depth_latency([1, 1, 3], [0.0, 0.0, 0.9], times)
    assert per[1]["n"] == 2 and per[1]["tokens"] == 8 and per[1]["done_s"] == 0.3
    assert abs(per[1]["decode_tok_s_req"] - (4 / 0.2 + 2 / 0.2) / 2) < 1e-9
    assert per[1]["itl_p50_ms"] == 0.0  # (tokens of one step arrive together)
    # (deliveries after the first token's: 2, 2 and 1 tokens, 100, 100 and 200 ms apart)
    assert abs(per[1]["burst_mean"] - 5 / 3) < 1e-9 and per[1]["burst_max"] == 2 and per[3]["burst_max"] == 1
    assert abs(per[1]["gap_p50_ms"] - 100.0) < 1e-9 and abs(per[1]["gap_p99_ms"] - 200.0) < 1e-9
    assert abs(per[3]["ttft_p50_ms"] - 100.0) < 1e-9 and abs(per[3]["e2e_p50_ms"] - 700.0) < 1e-9
