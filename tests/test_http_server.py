"""The HTTP server on the tiny models, through an in-process ASGI client (no socket), plus one
test over a real socket when uvicorn is installed."""

from __future__ import annotations

import asyncio
import dataclasses
import gc
import json
import threading
import time

import pytest

from conftest import ouro_config, random_prompts, strong_engine
from simpleloop import ServerArgs
from simpleloop.entrypoints.engine_loop import EngineLoop, GenerateRequest
from simpleloop.entrypoints.http_server import HttpArgs, Server
from simpleloop.launch_server import build_parser, parse_args
from simpleloop.managers.io_struct import SamplingParams
from simpleloop.managers.schedule_batch import Req

V = 128  # the tiny tokenizer's vocabulary: 95 printable characters, 32 longer pieces, <eos>
EOS = V - 1
PIECES = ["th", "he", "in", "er", "an", " t", "on", "re", " a", "en", "at", "or", "es", " s", "nd", "is",
          "ing", "the", " th", "and", "ion", "ent", " to", "tio", "\n\n", "é", "ü", "→", "ß", "ø", "¿", "ñ"]


def tiny_tokenizer():
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {chr(32 + i): i for i in range(95)}
    vocab.update({p: 95 + i for i, p in enumerate(PIECES)})
    vocab["<eos>"] = EOS
    assert len(vocab) == V
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="?"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Split(tokenizers.Regex(r"<eos>|[\s\S]"), "isolated")
    tk.decoder = tokenizers.decoders.Fuse()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<eos>")
    tok.chat_template = ("{% for m in messages %}<{{ m['role'][0] }}>{{ m['content'] }}|{% endfor %}"
                         "{% if add_generation_prompt %}<a>{% endif %}")
    return tok


def tiny_engine(**kw):
    cfg = ouro_config(vocab_size=V, eos_token_id=EOS)
    return strong_engine("ouro", cfg, max_loops=3, **kw)


class Conn:
    """One request against the ASGI app: what uvicorn's cycle does, in process."""

    def __init__(self, app, method: str, path: str, body=None, headers: dict | None = None):
        self.sent: asyncio.Queue = asyncio.Queue()
        self.gone = asyncio.Event()
        self._body = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        self._asked = False
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "path": path,
                 "raw_path": path.encode(), "query_string": b"", "scheme": "http", "client": ("test", 1), "server": ("test", 80),
                 "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]}
        self.task = asyncio.ensure_future(app(scope, self._receive, self._send))
        self.task.add_done_callback(lambda _t: self.sent.put_nowait(None))
        self.status = None
        self.headers: dict = {}

    async def _receive(self):
        if not self._asked:
            self._asked = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def _send(self, msg):
        self.sent.put_nowait(msg)

    async def start(self):
        msg = await self.sent.get()
        assert msg is not None and msg["type"] == "http.response.start", msg
        self.status = msg["status"]
        self.headers = {k.decode(): v.decode() for k, v in msg["headers"]}
        return self

    async def chunks(self):
        while True:
            msg = await self.sent.get()
            if msg is None:
                return
            yield msg.get("body", b"")
            if not msg.get("more_body"):
                return

    async def body(self) -> bytes:
        return b"".join([c async for c in self.chunks()])

    async def events(self):
        """Server-sent events as they arrive: parsed JSON objects, then "[DONE]"."""
        buf = b""
        async for chunk in self.chunks():
            buf += chunk
            while b"\n\n" in buf:
                ev, buf = buf.split(b"\n\n", 1)
                assert ev.startswith(b"data: "), ev
                data = ev[6:]
                yield "[DONE]" if data == b"[DONE]" else json.loads(data)

    def disconnect(self):
        self.gone.set()


async def call(app, method: str, path: str, body=None, headers=None):
    c = await Conn(app, method, path, body, headers).start()
    raw = await c.body()
    await c.task
    return c.status, (json.loads(raw) if c.headers.get("content-type", "").startswith("application/json") else raw), c.headers


async def sse(app, path: str, body: dict):
    c = await Conn(app, "POST", path, body).start()
    assert c.status == 200 and c.headers["content-type"].startswith("text/event-stream"), (c.status, await c.body())
    events = [e async for e in c.events()]
    await c.task
    assert events[-1] == "[DONE]"
    return events[:-1]


async def idle(app, engine, timeout: float = 20.0):
    """Wait until nothing runs, waits or is in flight (the engine's thread then blocks on its inbox)."""
    sch = engine.scheduler
    for _ in range(int(timeout / 0.005)):
        if not app.streams and not sch.has_work() and app.engine._inbox.empty():
            await asyncio.sleep(0.02)
            if not app.streams and not sch.has_work() and app.engine._inbox.empty():
                return
        await asyncio.sleep(0.005)
    raise AssertionError("the engine did not become idle")


def assert_no_leak(engine):
    sch, runner = engine.scheduler, engine.runner
    assert sch._inflight is None and not sch.running and not sch.waiting and sch.chunked_req is None
    assert runner.req_to_token_pool.available_size() == runner.req_to_token_pool.size
    cached = sch.tree_cache.total_size() if hasattr(sch.tree_cache, "total_size") else 0
    assert runner.token_allocator.available_size() + cached == runner.max_total_tokens


def serve_tiny(test, http: HttpArgs | None = None, **engine_kw):
    """Run ``await test(app, engine, tokenizer)`` against a started server on a tiny Ouro."""
    async def main():
        engine = tiny_engine(**engine_kw)
        tok = tiny_tokenizer()
        app = Server(EngineLoop(engine), tok, http or HttpArgs(), model_path="tiny-ouro")
        await app.startup()
        try:
            assert app.engine.ready.wait(30)
            await test(app, engine, tok)
            await idle(app, engine)
            assert_no_leak(engine)
        finally:
            await app.shutdown()

    asyncio.run(main())


GREEDY = {"temperature": 0, "max_tokens": 24, "ignore_eos": True}
MSG = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "the loop ends where it began"}]


def _text(events, index=0, key="chat"):
    out = []
    for e in events:
        for c in e.get("choices", []):
            if c["index"] == index:
                out.append((c["delta"].get("content") or "") if key == "chat" else c["text"])
    return "".join(out)


def test_chat_and_completion_match_the_engine():
    async def test(app, engine, tok):
        ids = tok.apply_chat_template(MSG, tokenize=True, add_generation_prompt=True, return_dict=False)
        status, r, _ = await call(app, "POST", "/v1/chat/completions", {"model": "tiny-ouro", "messages": MSG, **GREEDY})
        assert status == 200 and r["object"] == "chat.completion" and r["id"].startswith("chatcmpl-")
        c = r["choices"][0]
        assert c["index"] == 0 and c["message"]["role"] == "assistant" and c["finish_reason"] == "length"
        assert r["usage"] == {"prompt_tokens": len(ids), "completion_tokens": 24, "total_tokens": len(ids) + 24,
                              "prompt_tokens_details": {"cached_tokens": 0}}
        assert r["loop_schedule"] == {"num_loops": engine.runner.default_loops, "kv_policy": engine.runner.runtime.kv_policy}
        # the same prompt as token ids through /v1/completions and /generate: the same tokens
        status, r2, _ = await call(app, "POST", "/v1/completions", {"prompt": list(ids), **GREEDY})
        assert status == 200 and r2["object"] == "text_completion" and r2["choices"][0]["text"] == c["message"]["content"]
        assert r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0  # the first request cached the prompt
        status, r3, _ = await call(app, "POST", "/generate", {"input_ids": list(ids), "sampling_params": {
            "temperature": 0, "max_new_tokens": 24, "ignore_eos": True}})
        assert status == 200 and r3["text"] == c["message"]["content"] and len(r3["output_ids"]) == 24
        assert r3["meta_info"]["finish_reason"] == {"type": "length", "length": 24}
        assert r3["meta_info"]["loop_schedule"]["num_loops"] == engine.runner.default_loops
        assert tok.decode(r3["output_ids"], skip_special_tokens=True) == r3["text"]
        await idle(app, engine)
        # ... and the in-process engine gives those tokens for that prompt
        direct = engine.generate(input_ids=list(ids), sampling_params={"temperature": 0.0, "max_new_tokens": 24, "ignore_eos": True})
        assert direct["output_ids"] == r3["output_ids"]
        # text prompts: one string, several strings
        status, r4, _ = await call(app, "POST", "/v1/completions", {"prompt": ["the", "loop ends"], **GREEDY, "max_tokens": 5})
        assert status == 200 and [c["index"] for c in r4["choices"]] == [0, 1]
        assert r4["usage"]["prompt_tokens"] == 3 + 9 and r4["usage"]["completion_tokens"] == 10
        status, r5, _ = await call(app, "POST", "/v1/completions", {"prompt": "the"})  # OpenAI's default budget
        assert status == 200 and r5["usage"]["completion_tokens"] <= 16

    serve_tiny(test)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_streaming_equals_non_streaming(path):
    async def test(app, engine, tok):
        chat = path.endswith("chat/completions")
        body = {"messages": MSG, **GREEDY} if chat else {"prompt": "the loop ends where it began", **GREEDY}
        status, r, _ = await call(app, "POST", path, body)
        whole = r["choices"][0]["message"]["content"] if chat else r["choices"][0]["text"]
        events = await sse(app, path, {**body, "stream": True, "stream_options": {"include_usage": True}})
        key = "chat" if chat else "text"
        assert _text(events, 0, key) == whole and whole
        assert all(e["object"] == ("chat.completion.chunk" if chat else "text_completion") for e in events)
        token_events = [e for e in events if e["choices"] and (not chat or "role" not in e["choices"][0]["delta"])]
        assert len(token_events) == 24  # one event per decode step
        if chat:
            assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
        finals = [e["choices"][0]["finish_reason"] for e in events if e["choices"]]
        assert finals[-1] == "length" and all(f is None for f in finals[:-1])
        assert events[-1]["choices"] == [] and events[-1]["usage"] == r["usage"] | {
            "prompt_tokens_details": events[-1]["usage"]["prompt_tokens_details"]}
        assert all(e["usage"] is None for e in events[:-1])
        # continuous usage: every token event counts the choice's tokens so far
        events = await sse(app, path, {**body, "stream": True, "stream_options": {"continuous_usage_stats": True}})
        counts = [e["usage"]["completion_tokens"] for e in events if e["choices"] and e.get("usage")]
        assert counts == list(range(1, 25))

    serve_tiny(test)


def test_stop_strings_span_token_boundaries():
    async def test(app, engine, tok):
        body = {"prompt": "the loop ends where it began", "temperature": 0, "max_tokens": 40, "ignore_eos": True}
        _, r, _ = await call(app, "POST", "/v1/completions", body)
        whole = r["choices"][0]["text"]
        assert len(whole) >= 24
        for at in (5, 11, 17):
            stop = whole[at:at + 4]  # four characters: at least two tokens (the longest piece has three)
            first = whole.index(stop)
            _, r, _ = await call(app, "POST", "/v1/completions", {**body, "stop": [stop, "\x00never"]})
            c = r["choices"][0]
            assert c["text"] == whole[:first] and c["finish_reason"] == "stop" and c["stop_reason"] == stop
            assert r["usage"]["completion_tokens"] < 40
            events = await sse(app, "/v1/completions", {**body, "stop": stop, "stream": True})
            pieces = [e["choices"][0]["text"] for e in events]
            assert "".join(pieces) == whole[:first]
            # nothing of the stop string was ever shown, not even its first characters
            shown = ""
            for piece in pieces:
                shown += piece
                assert whole[:first].startswith(shown)
            assert events[-1]["choices"][0]["finish_reason"] == "stop"
            # the same through chat and the native endpoint
            _, g, _ = await call(app, "POST", "/generate", {"text": body["prompt"], "sampling_params": {
                "temperature": 0, "max_new_tokens": 40, "ignore_eos": True, "stop": stop}})
            assert g["text"] == whole[:first] and g["meta_info"]["finish_reason"] == {"type": "stop", "matched": stop}
        # a stop string that only begins to match: its beginning is held back, then released
        probe = whole[9:11] + "\x00"
        events = await sse(app, "/v1/completions", {**body, "stop": probe, "stream": True})
        assert "".join(e["choices"][0]["text"] for e in events) == whole
        assert events[-1]["choices"][0]["finish_reason"] == "length"
        await idle(app, engine)
        assert app.engine.stats()["aborted"] >= 9  # every stop-string match aborted its request in the engine

    serve_tiny(test)


def test_n_samples_and_logprobs():
    async def test(app, engine, tok):
        body = {"messages": MSG, "max_tokens": 12, "n": 3, "temperature": 1.0, "ignore_eos": True, "logprobs": True}
        status, r, _ = await call(app, "POST", "/v1/chat/completions", body)
        assert status == 200 and [c["index"] for c in r["choices"]] == [0, 1, 2]
        assert len({c["message"]["content"] for c in r["choices"]}) > 1  # sampled
        assert r["usage"]["completion_tokens"] == 36 and r["usage"]["prompt_tokens"] == r["usage"]["total_tokens"] - 36
        # the prompt counts once, and so do its cached tokens: on a cold cache it was computed (two samples reused its
        # KV, which is no cache hit of the prompt's)
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        for c in r["choices"]:
            lp = c["logprobs"]["content"]
            assert len(lp) == 12 and all(x["logprob"] <= 0 and x["top_logprobs"] == [] for x in lp)
            assert "".join(x["token"] for x in lp) == c["message"]["content"]  # (a skipped <eos> is "")
        events = await sse(app, "/v1/chat/completions", {**body, "stream": True})
        for i in range(3):
            assert len([e for e in events if e["choices"] and e["choices"][0]["index"] == i
                        and e["choices"][0]["logprobs"]]) == 12
        status, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 6, "logprobs": 0, "n": 2})
        lp = r["choices"][1]["logprobs"]
        assert status == 200 and len(lp["tokens"]) == len(lp["token_logprobs"]) == len(lp["text_offset"]) == \
            r["usage"]["completion_tokens"] - len(r["choices"][0]["logprobs"]["tokens"])
        status, g, _ = await call(app, "POST", "/generate", {"text": ["ab", "cd"], "sampling_params": {
            "max_new_tokens": 4, "n": 2, "return_logprob": True, "ignore_eos": True}})
        assert status == 200 and len(g) == 4 and all(len(o["meta_info"]["output_token_logprobs"]) == 4 for o in g)

    serve_tiny(test)


def test_native_stream_and_eos():
    async def test(app, engine, tok):
        # the model may emit <eos>: the request then stops there and the text skips the token
        body = {"text": "the loop", "sampling_params": {"temperature": 1.0, "max_new_tokens": 200}}
        stopped = None
        for _ in range(40):
            _, g, _ = await call(app, "POST", "/generate", body)
            if g["meta_info"]["finish_reason"]["type"] == "stop":
                stopped = g
                break
        assert stopped is not None, "no sample ended at <eos> in 40 tries"
        assert stopped["output_ids"][-1] == EOS and stopped["meta_info"]["finish_reason"]["matched"] == EOS
        assert "<eos>" not in stopped["text"] and stopped["meta_info"]["completion_tokens"] == len(stopped["output_ids"])
        greedy = {"text": "the loop", "sampling_params": {
            "temperature": 0, "max_new_tokens": 8, "ignore_eos": True, "skip_special_tokens": False}}
        _, raw, _ = await call(app, "POST", "/generate", greedy)
        events = await sse(app, "/generate", {**greedy, "stream": True})
        # The writer can frame several steps together. IDs are incremental, text and counts cumulative.
        ids = []
        for event in events:
            assert event["output_ids"]
            ids.extend(event["output_ids"])
            assert event["meta_info"]["completion_tokens"] == len(ids)
            assert event["text"] == tok.decode(ids, skip_special_tokens=False)
        assert len(ids) == 8 and ids == raw["output_ids"]
        assert events[-1]["text"] == raw["text"]
        assert events[-1]["meta_info"]["finish_reason"] == {"type": "length", "length": 8}
        assert all(e["meta_info"]["finish_reason"] is None for e in events[:-1])

    serve_tiny(test)


def test_loop_fields():
    async def test(app, engine, tok):
        r = engine.runner
        assert r.default_loops == 3
        body = {"prompt": "the loop ends where it began", **GREEDY}
        outs = {}
        for loops in (1, 2, 3):
            status, o, _ = await call(app, "POST", "/v1/completions", {**body, "num_loops": loops})
            assert status == 200 and o["loop_schedule"] == {"num_loops": loops, "kv_policy": r.runtime.kv_policy}
            outs[loops] = o["choices"][0]["text"]
        _, o, _ = await call(app, "POST", "/v1/completions", body)
        assert o["choices"][0]["text"] == outs[3] and len(set(outs.values())) > 1  # depth changes the output
        status, o, _ = await call(app, "POST", "/v1/completions", {**body, "num_loops": 9})
        assert status == 400 and o["error"]["param"] == "num_loops" and "trained range" in o["error"]["message"]
        status, o, _ = await call(app, "POST", "/v1/completions", {**body, "kv_policy": r.runtime.kv_policy})
        assert status == 200
        status, o, _ = await call(app, "POST", "/v1/completions", {**body, "kv_policy": "no_such_policy"})
        assert status == 400 and o["error"]["param"] == "kv_policy"
        _, g, _ = await call(app, "POST", "/generate", {"text": body["prompt"], "sampling_params": {
            "temperature": 0, "max_new_tokens": 24, "ignore_eos": True, "num_loops": 1}})
        assert g["text"] == outs[1] and g["meta_info"]["loop_schedule"]["num_loops"] == 1

    serve_tiny(test)


def test_cancellation_frees_kv_and_request_slots():
    async def test(app, engine, tok):
        sch = engine.scheduler
        long = {"prompt": "the loop ends where it began", "max_tokens": 400, "ignore_eos": True, "stream": True}
        # a stream that is read for three events, then dropped
        c = await Conn(app, "POST", "/v1/completions", long).start()
        seen = 0
        async for _ in c.events():
            seen += 1
            if seen == 3:
                c.disconnect()
                break
        await c.task
        await idle(app, engine)
        assert_no_leak(engine)
        assert app.engine.stats()["aborted"] == 1 and app.http["disconnects"] == 1
        # one request decoding, one waiting behind the bound of 1, one answered without a stream: all dropped
        first = await Conn(app, "POST", "/v1/completions", long).start()
        async for _ in first.events():
            break
        second = Conn(app, "POST", "/v1/completions", {**long, "stream": False})
        third = Conn(app, "POST", "/v1/chat/completions", {"messages": MSG, "max_tokens": 300, "ignore_eos": True})
        for _ in range(200):
            await asyncio.sleep(0.005)
            if len(sch.waiting) == 2:
                break
        assert len(sch.waiting) == 2 and len(sch.running) == 1
        second.disconnect()
        await second.task
        for _ in range(200):
            await asyncio.sleep(0.005)
            if len(sch.waiting) == 1:
                break
        assert len(sch.waiting) == 1  # the waiting request left the queue
        first.disconnect()
        third.disconnect()
        await asyncio.gather(first.task, third.task)
        await idle(app, engine)
        assert_no_leak(engine)
        assert app.engine.stats()["aborted"] == 4
        # the server still answers
        status, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 4})
        assert status == 200

    serve_tiny(test, max_running_requests=1)


def test_many_concurrent_requests():
    async def test(app, engine, tok):
        prompts = [f"prompt number {i} of the loop" for i in range(48)]

        async def one(i):
            if i % 2:
                events = await sse(app, "/v1/completions", {"prompt": prompts[i], "temperature": 0, "max_tokens": 6 + i % 7,
                                                            "ignore_eos": True, "stream": True})
                return "".join(e["choices"][0]["text"] for e in events), len(events)
            _, r, _ = await call(app, "POST", "/v1/completions", {"prompt": prompts[i], "temperature": 0,
                                                                   "max_tokens": 6 + i % 7, "ignore_eos": True})
            return r["choices"][0]["text"], r["usage"]["completion_tokens"]

        got = await asyncio.gather(*(one(i) for i in range(48)))
        assert [n for _, n in got] == [6 + i % 7 for i in range(48)]
        await idle(app, engine)
        peak = app.engine.stats()
        assert peak["finished"] == 48 and peak["completion_tokens"] == sum(6 + i % 7 for i in range(48))
        # each prompt alone gives the text it gave in the crowd
        for i in (0, 7, 31):
            _, r, _ = await call(app, "POST", "/v1/completions", {"prompt": prompts[i], "temperature": 0,
                                                                   "max_tokens": 6 + i % 7, "ignore_eos": True})
            assert r["choices"][0]["text"] == got[i][0]

    serve_tiny(test, max_running_requests=16)


def test_unsupported_and_malformed_requests_are_refused():
    async def test(app, engine, tok):
        chat = {"messages": MSG, "max_tokens": 4}

        async def refused(path, body, status=400, param=None, code=None, raw=None):
            s, r, _ = await call(app, "POST", path, raw if raw is not None else body)
            assert s == status and set(r["error"]) == {"message", "type", "param", "code"}, (s, r)
            if param is not None:
                assert r["error"]["param"] == param, r
            if code is not None:
                assert r["error"]["code"] == code, r
            return r["error"]["message"]

        await refused("/v1/chat/completions", None, raw=b"{not json")
        await refused("/v1/chat/completions", None, raw=b"[1, 2]")
        # fields the engine does not implement: refused by name, unless they carry their neutral value
        for key, value in [("seed", 7), ("tools", [{"type": "function"}]), ("response_format", {"type": "json_object"}),
                           ("frequency_penalty", 0.5), ("presence_penalty", -1), ("logit_bias", {"5": 10}),
                           ("top_logprobs", 3), ("tool_choice", "required"), ("no_such_field", 1), ("audio", {"voice": "x"})]:
            msg = await refused("/v1/chat/completions", {**chat, key: value}, param=key)
            assert key in msg
        for key, value in [("seed", None), ("tools", []), ("response_format", {"type": "text"}), ("frequency_penalty", 0),
                           ("presence_penalty", 0.0), ("logit_bias", {}), ("top_logprobs", 0), ("tool_choice", "none"),
                           ("user", "someone"), ("parallel_tool_calls", True)]:
            s, _, _ = await call(app, "POST", "/v1/chat/completions", {**chat, key: value})
            assert s == 200, (key, value)
        for key, value in [("echo", True), ("suffix", "x"), ("best_of", 3), ("logprobs", 2), ("repetition_penalty", 1.2)]:
            await refused("/v1/completions", {"prompt": "abc", "max_tokens": 4, key: value}, param=key)
        await refused("/generate", {"text": "abc", "sampling_params": {"json_schema": "{}"}}, param="sampling_params.json_schema")
        await refused("/generate", {"text": "abc", "input_ids": [1]})
        await refused("/generate", {"text": "abc", "rid": "mine"}, param="rid")
        # malformed values
        for body in [{**chat, "temperature": -1}, {**chat, "top_p": 0}, {**chat, "n": 0}, {**chat, "n": 1000},
                     {**chat, "max_tokens": 0}, {**chat, "max_tokens": "4"}, {**chat, "stop": ["a", ""]},
                     {**chat, "stop": 3}, {**chat, "stream": "yes"}, {**chat, "stream_options": {"include_usage": True}},
                     {**chat, "max_tokens": 4, "max_completion_tokens": 5}, {**chat, "stop_token_ids": [V + 5]},
                     {**chat, "messages": []}, {**chat, "messages": [{"role": "user"}]},
                     {**chat, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
                     {**chat, "messages": [{"role": "assistant", "content": "x", "tool_calls": []}]}]:
            await refused("/v1/chat/completions", body)
        await refused("/v1/completions", {"prompt": [], "max_tokens": 4}, param="prompt")
        await refused("/v1/completions", {"prompt": [1, V + 1], "max_tokens": 4}, param="prompt")
        for ids in ([1, "a"], [True, 2], [1, 2.5], [3, -1], [1, None], [[1, 2], [3, "b"]], [[1], [V]]):
            await refused("/v1/completions", {"prompt": ids, "max_tokens": 4}, param="prompt")
            await refused("/generate", {"input_ids": ids, "sampling_params": {"max_new_tokens": 4}}, param="input_ids")
        await refused("/v1/completions", {"prompt": "x" * 600, "max_tokens": 4}, code="context_length_exceeded")
        await refused("/v1/chat/completions", {**chat, "model": "another"}, status=404, param="model", code="model_not_found")
        s, r, _ = await call(app, "POST", "/v1/nothing", {})
        assert s == 404
        s, r, _ = await call(app, "GET", "/v1/chat/completions")
        assert s == 405
        # content parts of type text are joined; the budget is cut to the context
        s, r, _ = await call(app, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": [
            {"type": "text", "text": "the "}, {"type": "text", "text": "loop"}]}], "max_tokens": 4})
        assert s == 200
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "x" * 500, "max_tokens": 4000, "ignore_eos": True})
        assert s == 200 and r["choices"][0]["finish_reason"] == "length" and r["usage"]["total_tokens"] == 512
        assert app.http["errors_4xx"] >= 30 and app.http["errors_5xx"] == 0

    serve_tiny(test)


def test_queue_bound_api_key_and_info_endpoints():
    async def test(app, engine, tok):
        key = {"Authorization": "Bearer secret"}
        s, r, _ = await call(app, "GET", "/v1/models")
        assert s == 401 and r["error"]["code"] == "invalid_api_key"
        s, r, _ = await call(app, "GET", "/health")
        assert s == 200 and r == {"status": "ok"}
        s, r, _ = await call(app, "GET", "/v1/models", headers=key)
        assert s == 200 and r["data"][0]["id"] == "served" and r["data"][0]["max_model_len"] == 512
        assert app.engine.stats()["kv_free_tokens"] == engine.runner.max_total_tokens  # (before the first step too)
        s, r, _ = await call(app, "POST", "/v1/completions", {"model": "served", "prompt": "abc", "max_tokens": 3}, headers=key)
        assert s == 200 and r["model"] == "served"
        # bound: one running, one waiting; the third is refused with 429 and may retry
        long = {"prompt": "the loop", "max_tokens": 300, "ignore_eos": True, "stream": True}
        a = await Conn(app, "POST", "/v1/completions", long, key).start()
        b = await Conn(app, "POST", "/v1/completions", long, key).start()
        s, r, h = await call(app, "POST", "/v1/completions", long, headers=key)
        assert s == 429 and r["error"]["code"] == "queue_full" and h["retry-after"] == "1"
        s, r, _ = await call(app, "POST", "/v1/completions", {**long, "n": 2}, headers=key)
        assert s == 429
        a.disconnect(), b.disconnect()
        await asyncio.gather(a.task, b.task)
        await idle(app, engine)
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 3}, headers=key)
        assert s == 200
        s, info, _ = await call(app, "GET", "/get_model_info", headers=key)
        assert s == 200 and info["loops"] == {"default": 3, "max": 3, "trained": info["loops"]["trained"]}
        assert info["has_chat_template"] and info["kv_policy"] == engine.runner.runtime.kv_policy and EOS in info["eos_token_ids"]
        s, info, _ = await call(app, "GET", "/get_server_info", headers=key)
        assert s == 200 and info["http_args"]["api_key"] == "***" and info["engine"]["max_running_requests"] == 1
        assert info["stats"]["finished"] == 2 and info["stats"]["aborted"] == 2 and info["http"]["refused_429"] == 2
        s, text, _ = await call(app, "GET", "/metrics", headers=key)
        metrics = dict(line.split() for line in text.decode().splitlines() if not line.startswith("#"))
        assert s == 200 and metrics["simpleloop_finished_total"] == "2" and metrics["simpleloop_http_refused_429_total"] == "2"
        # every counter the user guide's Metrics table names is served (the pipe's exist with an engine process)
        import os
        import re

        guide = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "user_guide",
                                  "http_server.md")).read()
        table = guide[guide.index("## Metrics"):guide.index("## How it runs")]
        named = [n for row in table.splitlines() if row.startswith("| `") for n in re.findall(r"`(\w+)`", row.split("|")[1])]
        assert len(named) > 30
        for n in named:
            assert n.startswith("pipe_") or f"simpleloop_{n}" in metrics or f"simpleloop_{n}_total" in metrics, n
        # time spent in garbage collections, of the engine's process and of the front's
        assert float(metrics["simpleloop_gc_seconds_total"]) >= 0 and "simpleloop_gc_longest_pause_seconds" in metrics
        assert info["stats"]["gc_seconds"] >= info["stats"]["gc_longest_pause_seconds"] >= 0
        assert info["http"]["front_gc_seconds"] >= 0 and info["http_args"]["gc_freeze"] is True
        # stalls and hand-over delays: the longest step, requests on their way to the loop, steps on their way back
        st = info["stats"]
        assert 0 < st["longest_step_seconds"] <= st["busy_seconds"] and 1 <= st["longest_step_at"] <= st["steps"]
        assert 0 <= st["intake_delay_seconds"] < 5 and st["longest_handover_seconds"] >= 0
        assert info["http"]["front_steps"] > 0 and 0 <= info["http"]["front_handover_seconds"] < 5
        assert float(metrics["simpleloop_completion_tokens_total"]) >= 6 and metrics["simpleloop_running"] == "0"

    serve_tiny(test, HttpArgs(api_key="secret", served_model_name="served", max_queued_requests=1), max_running_requests=1)


def test_health_reports_starting_and_a_dead_engine():
    async def main():
        gate = threading.Event()
        built = {}

        def build():
            gate.wait(20)
            built["engine"] = tiny_engine()
            return built["engine"]

        app = Server(EngineLoop(build), tiny_tokenizer(), HttpArgs(), model_path="tiny-ouro")
        await app.startup()
        s, r, h = await call(app, "GET", "/health")
        assert s == 503 and r == {"status": "starting"} and h["retry-after"] if "retry-after" in h else True
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc"})
        assert s == 503 and r["error"]["code"] == "starting"
        gate.set()
        assert await asyncio.get_running_loop().run_in_executor(None, app.engine.ready.wait, 30)
        s, r, _ = await call(app, "GET", "/health")
        assert s == 200
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 3})
        assert s == 200
        # a request is running when the server shuts down: it is answered, not left hanging
        c = await Conn(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 400, "ignore_eos": True, "stream": True}).start()
        async for _ in c.events():
            break
        await app.shutdown()
        rest = [e async for e in c.events()]
        await c.task
        assert rest[-1] == "[DONE]" and "error" in rest[-2] and rest[-2]["error"]["type"] == "server_error"
        s, r, _ = await call(app, "GET", "/health")
        assert s == 503
        assert_no_leak(built["engine"])

        def broken():
            raise RuntimeError("no such checkpoint")

        app = Server(EngineLoop(broken), tiny_tokenizer(), HttpArgs(), model_path="tiny-ouro")
        await app.startup()
        app.engine.ready.wait(10)
        s, r, _ = await call(app, "GET", "/health")
        assert s == 503 and r == {"status": "down"}
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc"})
        assert s == 503 and "no such checkpoint" in r["error"]["message"]

    asyncio.run(main())


def test_gc_watch_times_collections_and_freezes():
    """GcWatch in a fresh interpreter (freezing is process-wide: not something to do to the test run)."""
    import os
    import subprocess
    import sys

    code = """
import gc, sys
from simpleloop.entrypoints.engine_loop import GcWatch
w = GcWatch.get()
assert GcWatch.get() is w
junk = []
for i in range(20000):
    a = []; a.append(a); junk.append(a)
gc.collect()
assert w.seconds > 0 and w.longest > 0 and w.seconds >= w.longest
before = len(gc.get_objects())
w.freeze()
assert w.frozen >= before // 2 and gc.get_freeze_count() == w.frozen and w.seconds == 0.0
assert len(gc.get_objects()) < before // 10      # what a collection walks from now on
del junk
gc.collect()
assert 0 < w.seconds < w.startup_collect_seconds + 1.0
print("ok", w.frozen)
"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {**os.environ, "PYTHONPATH": root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=root, env=env)
    assert out.returncode == 0 and out.stdout.startswith("ok"), out.stderr[-2000:]


def test_launcher_flags_come_from_the_dataclasses():
    parser = build_parser()
    flags = {a.dest for a in parser._actions}
    assert {f.name for f in dataclasses.fields(ServerArgs)} | {f.name for f in dataclasses.fields(HttpArgs)} <= flags
    server, http = parse_args(["--model-path", "m", "--port", "1234", "--max-running-requests", "8", "--disable-radix-cache",
                               "--no-speculative-lflash-adaptive", "--prefill-side-stream", "--num-loops", "2",
                               "--mem-fraction-static", "0.5", "--served-model-name", "x"])
    assert (server.model_path, server.max_running_requests, server.disable_radix_cache, server.num_loops) == ("m", 8, True, 2)
    assert server.speculative_lflash_adaptive is False and server.prefill_side_stream is True and server.mem_fraction_static == 0.5
    assert (http.port, http.served_model_name, http.host) == (1234, "x", "127.0.0.1")
    defaults, _ = parse_args(["--model-path", "m"])
    assert defaults == ServerArgs(model_path="m")  # a flag that is not given keeps the dataclass default
    # a field that may be None takes the word None (one whose default is another value: only so)
    nones, _ = parse_args(["--model-path", "m", "--stage-boundaries", "None", "--prefill-side-gate", "None",
                           "--num-loops", "None"])
    assert (nones.stage_boundaries, nones.prefill_side_gate, nones.num_loops) == (None, None, None)
    assert parse_args(["--model-path", "m", "--stage-boundaries", "3"])[0].stage_boundaries == 3
    assert parse_args(["--model-path", "m", "--stage-boundaries", "auto"])[0].stage_boundaries == "auto"
    with pytest.raises(SystemExit):
        parse_args(["--model-path", "m", "--max-running-requests", "None"])  # (not a field that may be None)
    with pytest.raises(SystemExit):
        parse_args([])


def _reqs(engine, prompts, n=40):
    r = engine.runner
    return [Req(rid=f"r{i}", origin_input_ids=list(p), sampling_params=SamplingParams(max_new_tokens=n, temperature=0.0, ignore_eos=True),
                num_loops=r.default_loops, kv_policy=r.runtime.kv_policy) for i, p in enumerate(prompts)]


@pytest.mark.parametrize("overlap", [True, False])
@pytest.mark.parametrize("radix", [True, False])
def test_scheduler_abort_in_every_state(overlap, radix):
    """Waiting, mid-way through a chunked prefill, in flight and decoding: an aborted request
    releases what it holds, and the others' outputs are what they are without it."""
    from conftest import random_prompts

    kw = dict(disable_overlap_schedule=not overlap, disable_radix_cache=not radix, chunked_prefill_size=32, max_running_requests=3)
    prompts = random_prompts(5, 20, 28, seed=3) + random_prompts(1, 100, 100, seed=4)  # the last one is chunked
    engine = tiny_engine(**kw)
    want = [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": 40, "temperature": 0.0, "ignore_eos": True})]
    for victims, steps in [((0,), 0), ((1, 4), 3), ((5,), 0), ((5,), 2), ((0, 1, 2), 7), ((3,), 12), ((0, 1, 2, 3, 4, 5), 5)]:
        engine = tiny_engine(**kw)
        sch = engine.scheduler
        reqs = _reqs(engine, prompts)
        for q in ([reqs[5]] + reqs[:5]) if victims == (5,) else reqs:  # the long prompt first: it is chunked at once
            sch.add_request(q)
        for _ in range(steps):
            sch.step()
        if victims == (5,) and steps:
            assert sch.chunked_req is reqs[5]
        sch.abort([reqs[i] for i in victims])
        assert all(reqs[i].finished for i in victims)
        while sch.has_work():
            sch.step()
        for i, q in enumerate(reqs):
            if i in victims:
                assert q.finished_reason in ("abort", "length") and q.output_ids == want[i][: len(q.output_ids)]
            else:
                assert q.finished_reason == "length" and q.output_ids == want[i], i
        assert_no_leak(engine)
        sch.abort(reqs)  # finished requests: nothing happens
        assert_no_leak(engine)


@pytest.mark.parametrize("overlap", [True, False])
def test_engine_loop_abort_does_not_break_the_overlap(overlap):
    """Aborting running requests: with overlapping steps nothing is flushed (the requests end at
    their next step through a cut budget); the others' tokens are unchanged, nothing leaks."""
    from conftest import random_prompts

    prompts = random_prompts(6, 20, 28, seed=3)
    want = [o["output_ids"] for o in tiny_engine().generate(input_ids=prompts, sampling_params={"max_new_tokens": 60, "temperature": 0.0, "ignore_eos": True})]
    engine = tiny_engine(disable_overlap_schedule=not overlap, max_running_requests=4)
    sch = engine.scheduler
    hard = []
    abort = sch.abort
    sch.abort = lambda reqs: hard.append(len(reqs)) or abort(reqs)  # Scheduler.abort flushes what is in flight
    got: dict = {}
    progress, ended = threading.Event(), threading.Event()

    def sink(batch):
        for rid, ids, lps, finish in batch:
            entry = got.setdefault(rid, [[], None])
            entry[0] += ids
            entry[1] = finish or entry[1]
        if len(got.get("r0", [[]])[0]) >= 5:
            progress.set()
        if sum(v[1] is not None for v in got.values()) == 6:
            ended.set()

    loop = EngineLoop(engine, sink).start()
    assert loop.ready.wait(30)
    loop.submit([GenerateRequest(f"r{i}", p, {"max_new_tokens": 60, "temperature": 0.0, "ignore_eos": True}) for i, p in enumerate(prompts)])
    assert progress.wait(30)
    loop.abort(["r0", "r2", "r5", "r5", "no-such-request"])  # two decoding, one waiting behind the bound of 4
    assert ended.wait(30)
    for i in (0, 2, 5):
        ids, finish = got[f"r{i}"]
        assert finish[0] == "abort" and len(ids) < 60 and ids == want[i][: len(ids)]
    assert got["r5"][0] == []  # it never ran
    for i in (1, 3, 4):
        assert got[f"r{i}"][1][0] == "length" and got[f"r{i}"][0] == want[i]
    # overlapping steps: no flush for the decoding requests; serial decoding: Scheduler.abort for the two of them
    assert hard == ([] if overlap else [2])
    loop.shutdown()
    st = loop.stats()
    assert st["aborted"] == 3 and st["finished"] == 3
    assert_no_leak(engine)


@pytest.mark.parametrize("overlap", [True, False])
def test_the_loop_hands_over_every_token_while_it_looks_at_requests_with_rows_only(overlap):
    """``EngineLoop`` looks for outputs only at requests that took a request row (``Scheduler.admit_hook``) or that it
    ended itself. After every hand-over no request it holds has a token or an end left to hand over: a deep queue,
    requests that end with their first token, stop tokens, retractions in a small KV pool, chunked prompts, aborts of
    waiting, decoding and never-admitted requests; then every request has ended, with the engine's own tokens."""
    import random

    from conftest import random_prompts

    rng = random.Random(4)
    prompts = random_prompts(40, 5, 60, seed=21)
    params = [{"max_new_tokens": rng.choice([1, 3, 30, 60]), "temperature": 0.0,
               **({"stop_token_ids": [rng.randrange(V)]} if rng.random() < 0.3 else {"ignore_eos": True})} for _ in prompts]
    kw = dict(disable_overlap_schedule=not overlap, max_running_requests=6, max_total_tokens=256, chunked_prefill_size=32,
              schedule_conservativeness=0.0)
    want = tiny_engine(**kw).generate(input_ids=prompts, sampling_params=params)
    engine = tiny_engine(**kw)
    got: dict = {}
    left: list = []

    def sink(batch):
        for rid, ids, _, finish in batch:
            entry = got.setdefault(rid, [[], None])
            entry[0] += ids
            entry[1] = finish or entry[1]
        left.extend(rid for rid, (req, sent) in loop._active.items()
                    if len(req.output_ids) != sent or req.finished_reason is not None)

    loop = EngineLoop(engine, sink, burst_queue=0).start()
    assert loop.ready.wait(60)
    loop.submit([GenerateRequest(f"r{i}", p, sp) for i, (p, sp) in enumerate(zip(prompts, params))])
    assert _until(lambda: len(got) >= 8)
    gone = ["r1", "r7", "r30", "r39", "r39"]  # (decoding or done, and waiting at the back of the queue)
    loop.abort(gone)
    assert _until(lambda: sum(v[1] is not None for v in got.values()) == 40)
    loop.shutdown()
    assert left == []  # nothing was left behind by a hand-over
    for i, w in enumerate(want):
        ids, finish = got[f"r{i}"]
        if f"r{i}" in gone and finish[0] == "abort":
            assert ids == w["output_ids"][: len(ids)]
        else:
            assert (ids, finish[0]) == (w["output_ids"], w["meta_info"]["finish_reason"]), i
    assert engine.scheduler.num_retractions > 0  # (the small pool retracted some)
    assert_no_leak(engine)


def test_a_stopped_loop_ends_the_requests_that_wait_too():
    """``EngineLoop.shutdown`` aborts every request it holds: the decoding ones and those still waiting in the queue,
    which never took a request row (it looks at those only for outputs otherwise), each handed over with its end."""
    prompts = [[1 + i, 2, 3, 4] for i in range(12)]
    engine = tiny_engine(max_running_requests=2)
    got: dict = {}

    def sink(batch):
        for rid, ids, _, finish in batch:
            entry = got.setdefault(rid, [[], None])
            entry[0] += ids
            entry[1] = finish or entry[1]

    loop = EngineLoop(engine, sink, burst_queue=0).start()
    assert loop.ready.wait(60)
    loop.submit([GenerateRequest(f"r{i}", p, {"max_new_tokens": 400, "temperature": 0.0, "ignore_eos": True})
                 for i, p in enumerate(prompts)])
    assert _until(lambda: sum(len(v[0]) for v in got.values()) >= 4)
    assert len(engine.scheduler.waiting) >= 8  # (most wait behind a bound of 2)
    loop.shutdown()
    assert sorted(got) == sorted(f"r{i}" for i in range(12)) and all(v[1] is not None for v in got.values()), got
    assert sum(v[1][0] == "abort" for v in got.values()) >= 10
    assert_no_leak(engine)


def _until(cond, timeout: float = 120.0) -> bool:
    """Wait for ``cond()`` (no fixed sleeps: a loaded machine only makes it take longer)."""
    import time

    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.005)
    return True


def test_arrival_hook_takes_requests_during_a_step():
    """A scheduler with ``arrival_hook`` (fork mixed) calls it while a decode step is in flight;
    the loop installs its intake there. Simulated without timing: while steps run, each step
    first lets the next request arrive, then calls the hook, which must hand that request over.
    An abort taken meanwhile waits for the loop; the tokens are the engine's own."""
    engine = tiny_engine(max_running_requests=8)
    sch = engine.scheduler
    sch.arrival_hook = None  # the attribute a scheduler with the hook has
    prompts = random_prompts(12, 5, 30, seed=11)
    greedy = {"max_new_tokens": 20, "temperature": 0.0, "ignore_eos": True}
    want = [o["output_ids"] for o in tiny_engine(max_running_requests=8).generate(input_ids=prompts, sampling_params=greedy)]
    pending = [GenerateRequest(f"r{i}", prompts[i], greedy) for i in range(1, 12)]
    pending.append(GenerateRequest("late", prompts[0], {**greedy, "max_new_tokens": 500}))
    taken: list[int] = []
    step0 = sch.step

    def step():  # a decode step in flight: a request arrives, the scheduler polls the hook
        if sch.arrival_hook is not None and sch.running and pending:
            loop.submit([pending.pop(0)])
            if not pending:
                loop.abort(["late"])  # arrives with it: kept for the loop, not taken by the hook
            taken.append(sch.arrival_hook())
        return step0()

    sch.step = step
    got: dict = {}

    def sink(batch):
        for rid, ids, _, finish in batch:
            got.setdefault(rid, []).extend(ids)

    loop = EngineLoop(engine, sink=sink, burst_queue=0).start()
    assert loop.ready.wait(60) and _until(lambda: sch.arrival_hook == loop._arrivals)
    loop.submit([GenerateRequest("r0", prompts[0], greedy)])
    assert _until(lambda: loop.stats()["finished"] == 12 and loop.stats()["aborted"] == 1)
    loop.shutdown()
    st = loop.stats()
    assert st["finished"] == 12 and st["aborted"] == 1 and st["running"] == 0 and st["requests"] == 13, st
    assert taken == [1] * 12, taken  # every request that arrived during a step joined through the hook
    assert [got[f"r{i}"] for i in range(12)] == want
    assert len(got.get("late", [])) < 500  # aborted at the loop's next turn


def test_a_burst_is_scheduled_as_a_backlog():
    """Requests that find a deep queue are flagged as a backlog (prefill first, full batches); a
    few arrivals while others decode are not."""
    from conftest import random_prompts

    prompts = random_prompts(40, 20, 28, seed=6)
    for burst_queue, flagged in ((4, True), (0, False)):
        engine = tiny_engine(max_running_requests=8)
        sch = engine.scheduler
        seen = []
        add = sch.add_request
        sch.add_request = lambda req: (add(req), seen.append(req))[0]
        ended = threading.Event()
        got = {}

        def sink(batch):
            for rid, ids, lps, finish in batch:
                if finish is not None:
                    got[rid] = finish[0]
            if len(got) == 40:
                ended.set()

        loop = EngineLoop(engine, sink, burst_queue=burst_queue).start()
        assert loop.ready.wait(30)
        for i, p in enumerate(prompts):  # one message per request, as HTTP requests arrive
            loop.submit([GenerateRequest(f"r{i}", p, {"max_new_tokens": 30, "temperature": 0.0, "ignore_eos": True})])
        assert ended.wait(60)
        loop.shutdown()
        assert set(got.values()) == {"length"} and len(seen) == 40
        # the loop marks those that found four or more waiting (the scheduler itself marks what is queued while
        # nothing decodes, so every marked request is a backlog request, not the other way round)
        marked = loop.stats()["burst_requests"]
        assert (20 <= marked <= 36 and sum(r.backlog for r in seen) >= marked) if flagged else marked == 0
        assert_no_leak(engine)


def test_engine_loop_reports_requests_that_cannot_run():
    """A request the scheduler rejects, and one that can never be admitted, are answered with an
    error and the loop goes on."""
    engine = tiny_engine(max_total_tokens=96)
    got, seen = [], threading.Event()

    def sink(batch):
        got.extend(batch)
        if any(o[3] is not None and o[0] == "ok" for o in batch):
            seen.set()

    loop = EngineLoop(engine, sink).start()
    assert loop.ready.wait(30)
    loop.submit([GenerateRequest("deep", [1, 2, 3], {"num_loops": 7}),
                 GenerateRequest("huge", list(range(100)) * 2, {"max_new_tokens": 4}),
                 GenerateRequest("typo", [1, 2, 3], {"max_tokens": 4}),
                 GenerateRequest("ok", [1, 2, 3], {"max_new_tokens": 4, "ignore_eos": True})])
    assert seen.wait(30)
    loop.shutdown()
    by = {}
    for rid, ids, lps, finish in got:
        by.setdefault(rid, [[], None])
        by[rid][0] += ids
        by[rid][1] = finish or by[rid][1]
    assert by["deep"][1][0] == "error" and "num_loops" in by["deep"][1][1]["message"]
    assert by["huge"][1][0] == "error" and "KV pool" in by["huge"][1][1]["message"]
    assert by["typo"][1][0] == "error" and {by[k][1][1]["kind"] for k in ("deep", "huge", "typo")} == {"invalid_request"}
    assert by["ok"][1][0] == "length" and len(by["ok"][0]) == 4 and by["ok"][1][1]["completion_tokens"] == 4
    assert loop.stats()["errors"] == 3 and loop.stats()["finished"] == 1
    assert loop.stats()["kv_free_tokens"] == engine.runner.token_allocator.available_size()
    assert_no_leak(engine)


def test_engine_loop_answers_a_request_the_pool_never_has_room_for():
    """A request that nothing can make room for (``CannotSchedule``; here rows somebody else holds) is answered with an
    error, and the loop serves the next one."""
    engine = tiny_engine(max_total_tokens=96)
    alloc = engine.runner.token_allocator
    taken, got, seen = alloc.alloc(80), {}, threading.Event()

    def sink(batch):
        got.update({rid: finish for rid, _, _, finish in batch if finish is not None})
        if len(got) == 2:
            seen.set()

    loop = EngineLoop(engine, sink).start()
    assert loop.ready.wait(30)
    loop.submit([GenerateRequest("blocked", list(range(1, 31)), {"max_new_tokens": 4}),
                 GenerateRequest("ok", [1, 2, 3], {"max_new_tokens": 4, "ignore_eos": True})])
    assert seen.wait(30) and loop.error is None, (got, loop.error)
    loop.shutdown()
    assert got["blocked"][0] == "error" and "cannot schedule" in got["blocked"][1]["message"]
    assert got["ok"][0] == "length" and loop.stats()["errors"] == 1
    alloc.free(taken)
    assert_no_leak(engine)


def test_an_engine_loop_after_a_failed_one_starts_afresh():
    """A loop on an engine whose last loop died in the middle of a step: prompts that go on from the dead loop's requests
    get their own tokens (its prefix cache may hold rows that no forward wrote), and a client that leaves ends only its
    own request."""
    greedy = lambda n: {"max_new_tokens": n, "temperature": 0.0, "ignore_eos": True}  # noqa: E731
    engine = tiny_engine(max_running_requests=4, chunked_prefill_size=32)
    prompts = random_prompts(5, 6, 12, seed=1)
    full = [o["output_ids"] for o in engine.generate(input_ids=prompts, sampling_params=greedy(24))]
    longer = [p + o[:20] for p, o in zip(prompts, full)]
    want = [o["output_ids"] for o in tiny_engine(disable_radix_cache=True).generate(
        input_ids=longer, sampling_params=greedy(6))]
    engine.scheduler.tree_cache.clear()

    def serve(prompts, n, leaves=None):
        got, ends, ended = {i: [] for i in range(len(prompts))}, {}, threading.Event()

        def sink(batch):
            for rid, ids, _, finish in batch:
                got[int(rid)] += ids
                if finish is not None:
                    ends[int(rid)] = finish[0]
                if leaves is not None and int(rid) == 0 and ids:
                    loop.abort([str(leaves)])
            if len(ends) == len(prompts):
                ended.set()

        loop = EngineLoop(engine, sink).start()
        loop.submit([GenerateRequest(str(i), p, greedy(n)) for i, p in enumerate(prompts)])
        assert ended.wait(60), ends
        loop.shutdown()
        return [got[i] for i in range(len(prompts))], ends, loop

    for k in (3, 9, 14):
        forward, left = engine.runner.forward, [k]

        def failing(*args, **kw):
            left[0] -= 1
            if left[0] == 0:
                raise RuntimeError("out of memory")
            return forward(*args, **kw)

        engine.runner.forward = failing
        _, ends, loop = serve(prompts, 24)
        engine.runner.forward = forward
        assert "error" in ends.values() and isinstance(loop.error, RuntimeError)
        outs, ends, loop = serve(longer, 6)
        assert outs == want and set(ends.values()) == {"length"} and loop.error is None, k
        long = random_prompts(1, 200, 201, seed=5)
        _, ends, loop = serve([*prompts[:3], *long], 24, leaves=3)
        assert [ends[i] for i in range(3)] == ["length"] * 3 and loop.error is None, ends
        assert_no_leak(engine)


def test_a_refused_request_is_answered_by_a_loop_that_is_told_to_stop():
    """An idle loop takes a request it refuses and the stop behind it in one intake: the request's error is handed over before
    the loop ends."""
    engine = tiny_engine()
    for _ in range(5):
        got = []
        loop = EngineLoop(engine, got.extend).start()
        assert loop.ready.wait(30) and _until(lambda: engine.scheduler.arrival_hook is not None)
        loop.submit([GenerateRequest("r", [5, 6, 7], {"max_new_tokens": -3})])
        loop.shutdown(30)
        assert [(rid, finish[0]) for rid, _, _, finish in got] == [("r", "error")]


def test_a_loop_that_dies_between_steps_leaves_no_request_behind():
    """The sink raises (its event loop has closed): the scheduler is whole then, and still held the loop's requests, which
    ran on beside the next loop's; the dead loop's arrival hook stayed too."""
    engine = tiny_engine(max_running_requests=2)
    prompts = random_prompts(4, 6, 12, seed=2)

    def closed(batch):
        raise RuntimeError("the event loop is closed")

    loop = EngineLoop(engine, closed).start()
    loop.submit([GenerateRequest(str(i), p, {"max_new_tokens": 200, "ignore_eos": True}) for i, p in enumerate(prompts)])
    loop._thread.join(30)
    assert isinstance(loop.error, RuntimeError) and not engine.scheduler.has_work() and engine.scheduler.arrival_hook is None
    assert_no_leak(engine)


def test_the_free_rows_gauge_follows_the_last_step():
    """Requests that end on a stop token leave a step in flight whose tokens are dropped: it hands over nothing, and its
    rows are free (or cached) once it is read back."""
    engine = tiny_engine(max_total_tokens=512)
    prompts = random_prompts(3, 6, 12, seed=2)
    outs = engine.generate(input_ids=prompts, sampling_params={"max_new_tokens": 12, "temperature": 0.0, "ignore_eos": True})
    ended = threading.Event()
    for i, (p, o) in enumerate(zip(prompts, outs)):
        ended.clear()
        loop = EngineLoop(engine, lambda batch: any(x[3] is not None for x in batch) and ended.set()).start()
        loop.submit([GenerateRequest(str(i), p, {"max_new_tokens": 12, "temperature": 0.0, "stop_token_ids": [o["output_ids"][3 + i]]})])
        assert ended.wait(30)
        loop.shutdown()
        assert loop.stats()["kv_free_tokens"] == engine.runner.token_allocator.available_size()


@pytest.mark.parametrize("slow_reader", ["", "stops", "resumes"])
def test_a_shutdown_past_the_graceful_time_ends_streams_properly(slow_reader):
    """uvicorn cancels the handlers that still run when the graceful time is up, and only then tells the app to shut down:
    an open stream still ends with an ``error`` event and ``[DONE]``, every event before it whole and sent once (also those
    that waited for a slow reader), and a unary request gets its 503."""
    class Reader(Conn):
        """A client whose connection takes no more once ``slow`` is set: uvicorn's ``send`` waits before it writes."""
        slow, stalled = False, None

        async def _send(self, msg):
            if self.slow:
                self.slow = False
                self.stalled.set()
                await asyncio.sleep(0.05 if slow_reader == "resumes" else 60)  # (more steps' events come meanwhile)
            await super()._send(msg)

    async def test(app, engine, tok):
        body = {"prompt": "abc", "max_tokens": 450, "ignore_eos": True}
        stream = await Reader(app, "POST", "/generate", {"input_ids": [5, 6, 7], "stream": True, "sampling_params": {
            "max_new_tokens": 450, "ignore_eos": True, "temperature": 0}}).start()
        unary = Conn(app, "POST", "/v1/completions", body)
        events = stream.events()
        first = [await anext(events) for _ in range(3)]
        if slow_reader:
            stream.stalled, stream.slow = asyncio.Event(), True
            await stream.stalled.wait()
            await asyncio.sleep(0.1)
        stream.task.cancel()
        unary.task.cancel()
        rest = [e async for e in events]
        await stream.task
        assert rest[-1] == "[DONE]" and rest[-2]["error"]["message"] == "the server is shutting down"
        ids = [t for e in first + rest[:-2] for t in e["output_ids"]]
        want = engine_tokens(engine, len(ids))
        assert ids == want
        await unary.start()
        assert unary.status == 503 and "shutting down" in json.loads(await unary.body())["error"]["message"]
        await unary.task

    def engine_tokens(engine, n):
        return tiny_engine().generate(input_ids=[5, 6, 7], sampling_params={
            "max_new_tokens": n, "ignore_eos": True, "temperature": 0.0})["output_ids"]

    serve_tiny(test)


def _tiny_checkpoint(tmp_path) -> ServerArgs:
    """A directory a fresh process can build the tiny engine from (random weights)."""
    import os

    tiny_tokenizer().save_pretrained(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps(ouro_config(vocab_size=V, eos_token_id=EOS)))
    return ServerArgs(model_path=str(tmp_path), load_format="dummy", dtype="float32", max_total_tokens=4096,
                      max_running_requests=4, max_loops=3, skip_tokenizer_init=True,
                      device=os.environ.get("SIMPLELOOP_TEST_DEVICE", "cpu"))


def test_engine_in_a_process_of_its_own(tmp_path):
    """RemoteEngine: the same messages over a pipe. Requests, an abort, the counters, the HTTP
    front on top of it, and an engine process that dies under a running request."""
    from simpleloop.entrypoints.engine_loop import RemoteEngine

    args = _tiny_checkpoint(tmp_path)

    async def main():
        app = Server(RemoteEngine(args), tiny_tokenizer(), HttpArgs(), model_path=str(tmp_path))
        await app.startup()
        try:
            assert await asyncio.get_running_loop().run_in_executor(None, app.engine.ready.wait, 120)
            assert app.engine.error is None and app.engine.info["max_running_requests"] == 4
            # a server that has run nothing yet has all its counters
            st = app.engine.stats()
            assert st["kv_free_tokens"] == 4096 and st["running"] == st["finished"] == 0
            # the engine process froze its heap after start-up: collections walk only what requests allocate
            assert app.engine.info["gc_frozen_objects"] > 10_000 and app.engine.info["gc_startup_collect_seconds"] >= 0
            # the LM head's small-batch GEMMs are picked at start-up (bf16 on CUDA; nothing to pick otherwise)
            assert app.engine.info["logits_kernels_tuned"] >= 0 and app.engine.info["logits_warm_seconds"] >= 0
            s, r, _ = await call(app, "GET", "/health")
            assert s == 200
            body = {"prompt": "the loop ends where it began", **GREEDY}
            s, r, _ = await call(app, "POST", "/v1/completions", body)
            assert s == 200 and r["usage"]["completion_tokens"] == 24 and r["loop_schedule"]["num_loops"] == 3
            events = await sse(app, "/v1/completions", {**body, "stream": True})
            assert "".join(e["choices"][0]["text"] for e in events) == r["choices"][0]["text"]
            s, e, _ = await call(app, "POST", "/v1/completions", {**body, "num_loops": 9})
            assert s == 400 and e["error"]["param"] == "num_loops"
            # a dropped stream is aborted over the pipe
            c = await Conn(app, "POST", "/v1/completions", {**body, "max_tokens": 400, "stream": True}).start()
            async for _ in c.events():
                break
            c.disconnect()
            await c.task
            for _ in range(400):
                await asyncio.sleep(0.01)
                st = app.engine.stats()
                if st.get("aborted") == 1 and st["running"] == 0 and not app.streams:
                    break
            assert st["aborted"] == 1 and st["finished"] == 2 and st["kv_free_tokens"] + st["kv_cached_tokens"] == 4096
            for _ in range(100):  # (the counters travel with the outputs: wait for the idle message)
                if st["running"] == 0 and st["waiting"] == 0:
                    break
                await asyncio.sleep(0.01)
                st = app.engine.stats()
            # concurrent requests through the pipe
            outs = await asyncio.gather(*(call(app, "POST", "/v1/completions", {**body, "max_tokens": 2}) for _ in range(40)))
            assert all(o[0] == 200 and o[1]["usage"]["completion_tokens"] == 2 for o in outs)
            # the pipe's own delays are counted: requests to the loop, steps' outputs back
            assert st["pipe_messages"] > 20 and 0 < st["pipe_delay_seconds"] < 5 and 0 < st["intake_delay_seconds"] < 5
            assert 0 < st["pipe_longest_delay_seconds"] <= st["pipe_delay_seconds"]
            # the engine process dies under a running request: the request is answered, /health says so
            c = await Conn(app, "POST", "/v1/completions", {**body, "max_tokens": 400, "stream": True}).start()
            async for _ in c.events():
                break
            app.engine._proc.kill()
            rest = [e async for e in c.events()]
            await c.task
            assert rest[-1] == "[DONE]" and rest[-2]["error"]["type"] == "server_error"
            s, r, _ = await call(app, "GET", "/health")
            assert s == 503 and r == {"status": "down"}
            s, r, _ = await call(app, "POST", "/v1/completions", body)
            assert s == 503
        finally:
            await app.shutdown()
        assert not app.engine._proc.is_alive()

    asyncio.run(main())


def test_engine_process_start_failure_idle_counters_and_a_failing_loop(tmp_path):
    from simpleloop.entrypoints.engine_loop import GenerateRequest, RemoteEngine

    # an engine that cannot start: the cause reaches the front
    args = dataclasses.replace(_tiny_checkpoint(tmp_path), num_loops=7)  # outside the trained range: the Engine refuses
    engine = RemoteEngine(args).start()
    assert engine.ready.wait(120) and engine.error is not None and "num_loops" in str(engine.error)
    assert not engine.alive
    engine.shutdown()

    # stopped while it starts: it leaves by itself (exit code 0), it is not killed after the join's timeout
    hasty = RemoteEngine(_tiny_checkpoint(tmp_path)).start()
    hasty.shutdown(timeout=120)
    assert not hasty._proc.is_alive() and hasty._proc.exitcode == 0

    # a clean one: the counters it sends when it goes idle are its final ones
    got: list = []
    clean = RemoteEngine(_tiny_checkpoint(tmp_path), sink=got.extend).start()
    assert clean.ready.wait(120) and clean.error is None and clean.alive
    greedy = {"max_new_tokens": 12, "temperature": 0.0, "ignore_eos": True}
    idles = clean.idles
    clean.submit([GenerateRequest("a", [5, 6, 7], greedy)])
    assert _until(lambda: clean.idles > idles)  # its idle message: read after the request's outputs (one pipe)
    idle = clean.stats()
    assert idle["finished"] == 1 and idle["running"] == 0 and idle["waiting"] == 0 and idle["completion_tokens"] == 12
    assert [t for rid, ids, _, _ in got for t in ids if rid == "a"] and got[-1][3][0] == "length"
    clean.shutdown(timeout=120)
    final = clean.stats()
    assert not clean._proc.is_alive() and clean._proc.exitcode == 0 and clean.error is None
    # Requests, tokens, steps, queues and KV are final at idle. The engine process's own timers can still grow
    # while it handles the stop (a garbage collection, that turn's hand-over), so they may only grow.
    timers = {"gc_seconds", "gc_longest_pause_seconds", "longest_handover_seconds"}
    assert {k: v for k, v in final.items() if k not in timers | {"uptime_seconds"}} == \
        {k: v for k, v in idle.items() if k not in timers | {"uptime_seconds"}}
    assert all(final[k] >= idle[k] for k in timers)

    # a scheduler loop that fails: its requests are answered, the process says why and ends by itself
    got = []
    sick = RemoteEngine(_tiny_checkpoint(tmp_path), sink=got.extend).start()
    assert sick.ready.wait(120) and sick.error is None
    sick.submit([GenerateRequest("b", [5, 6, 7], {**greedy, "max_new_tokens": 3000})])
    sick._write(("generate", [42]))  # not a request: the loop fails on it
    sick._proc.join(120)
    sick._thread.join(120)
    assert not sick._proc.is_alive() and not sick.alive and "AttributeError" in str(sick.error)
    assert got[-1][0] == "b" and got[-1][3][0] == "error" and got[-1][3][1]["kind"] == "engine"
    sick.submit([GenerateRequest("c", [5], greedy)])  # no exception: the front's watchdog answers such requests
    sick.shutdown()


class _Live:
    """The app behind a real socket: uvicorn on a thread, as ``launch_server`` runs it."""

    def __init__(self, graceful: int | None = None, **engine_kw):
        import socket

        import uvicorn

        self.engine = tiny_engine(**engine_kw)
        self.app = Server(EngineLoop(self.engine), tiny_tokenizer(), HttpArgs(), model_path="tiny-ouro")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="on",
                                                  timeout_graceful_shutdown=graceful))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        import http.client
        import time

        self.thread.start()
        for _ in range(400):
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
                c.request("GET", "/health")
                if c.getresponse().read() == b'{"status":"ok"}':
                    c.close()
                    return self
            except OSError:
                pass
            time.sleep(0.025)
        raise AssertionError("the server did not come up")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(20)
        assert not self.thread.is_alive() and not self.app.engine.alive
        if exc[0] is None:
            assert_no_leak(self.engine)


def test_a_late_shutdown_over_a_socket_ends_the_stream():
    """uvicorn told to stop while a stream runs on past the graceful time: the client reads the ``error`` event and
    ``[DONE]``, not a connection cut in the middle (what uvicorn cancels, and when, is its own)."""
    pytest.importorskip("uvicorn")
    import http.client
    import time

    with _Live(graceful=1) as live:
        sch, step = live.engine.scheduler, live.engine.scheduler.step
        sch.step = lambda: (time.sleep(0.01), step())[1]  # (450 tokens take longer than the graceful second)
        c = http.client.HTTPConnection("127.0.0.1", live.port, timeout=20)
        c.request("POST", "/generate", json.dumps({"input_ids": [5, 6, 7], "stream": True, "sampling_params": {
            "max_new_tokens": 450, "ignore_eos": True, "temperature": 0}}))
        r = c.getresponse()
        assert r.status == 200 and r.read1(64)
        live.server.should_exit = True
        rest = r.read()
        assert rest.endswith(b"data: [DONE]\n\n") and b"the server is shutting down" in rest.split(b"\n\n")[-3]
        c.close()


def test_over_a_socket_with_uvicorn():
    """The real stack: uvicorn, HTTP/1.1 keep-alive, a streamed response, a dropped connection."""
    pytest.importorskip("uvicorn")
    import http.client
    import time

    with _Live() as live:
        app, engine, port = live.app, live.engine, live.port
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        body = {"messages": MSG, **GREEDY}
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        whole = json.loads(r.read())
        assert r.status == 200 and whole["usage"]["completion_tokens"] == 24
        c.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}))  # the same connection
        r = c.getresponse()
        assert r.status == 200 and r.getheader("content-type").startswith("text/event-stream")
        events = [json.loads(e[6:]) for e in r.read().decode().split("\n\n") if e and e != "data: [DONE]"]
        assert _text(events) == whole["choices"][0]["message"]["content"]
        c.request("POST", "/v1/completions", json.dumps({"prompt": "abc", "seed": 1}))
        r = c.getresponse()
        assert r.status == 400 and json.loads(r.read())["error"]["param"] == "seed"
        # a client that goes away mid-stream: its request is aborted in the engine
        d = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        d.request("POST", "/v1/completions", json.dumps({"prompt": "abc", "max_tokens": 450, "ignore_eos": True, "stream": True}))
        r = d.getresponse()
        r.read1(64)
        d.close()
        for _ in range(400):
            if app.engine.stats()["aborted"] == 1 and not engine.scheduler.has_work():
                break
            time.sleep(0.025)
        assert app.engine.stats()["aborted"] == 1 and app.http["disconnects"] == 1
        c.close()


def test_bench_http_client_times_every_token():
    """scripts/bench_http.py: its client reads the streams of a live server and gets a time per token."""
    pytest.importorskip("uvicorn")
    import importlib.util
    import os
    from types import SimpleNamespace

    from conftest import random_prompts

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("bench_http", os.path.join(root, "scripts", "bench_http.py"))
    bh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bh)
    with _Live(max_running_requests=8) as live:
        url = f"http://127.0.0.1:{live.port}"
        assert bh.get_json(url + "/v1/models")["data"][0]["id"] == "tiny-ouro"
        a = SimpleNamespace(base_url=url, api_key=None, model="tiny-ouro", stop_ids=None, extra={})
        prompts = random_prompts(24, 10, 40, seed=5)
        out_lens = [3 + i % 9 for i in range(24)]
        client = bh.Client(a)
        dt, times = asyncio.run(client.run(prompts, out_lens, 0.0, [0.01 * i for i in range(24)]))
        assert not client.errors and [len(t) for t in times] == out_lens
        assert len(client.connect) == 24 and 0 < max(client.connect) < 0.5
        assert all(0 < t[0] and list(t) == sorted(t) and t[-1] <= dt for t in times)
        stats = bh.B.latency_stats([0.01 * i for i in range(24)], times)
        assert stats["ttft_p50_ms"] > 0 and stats["itl_p50_ms"] >= 0
        # with stop tokens a request may end early; an unsupported field is reported, not hidden
        a.stop_ids = [EOS]
        dt, times = asyncio.run(bh.Client(a).run(prompts[:4], [50] * 4, 1.0, [0.0] * 4))
        assert all(1 <= len(t) <= 50 for t in times)
        a.extra = {"seed": 3}
        bad = bh.Client(a)
        asyncio.run(bad.run(prompts[:2], [4, 4], 0.0, [0.0, 0.0]))
        assert len(bad.errors) == 2 and "400" in bad.errors[0] and "seed" in bad.errors[0]


def test_detok_goes_on_after_a_stray_byte_piece():
    """A stray UTF-8 continuation byte after a byte-fallback piece turns the run's earlier bytes into U+FFFD, so the
    text no longer starts with what was sent and tokenizers' DecodeStream refuses the next token (Nanbeige sampled at
    temperature 1 over HTTP failed requests so); the stream keeps the text sent and goes on from that token."""
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    from simpleloop.entrypoints import http_server

    if http_server.DecodeStream is None:
        pytest.skip("tokenizers without DecodeStream")
    vocab = {f"<0x{i:02X}>": i for i in range(256)}
    vocab.update({"安保": 256, "ok": 257, "<unk>": 258})
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    tk.decoder = tokenizers.decoders.Sequence([tokenizers.decoders.ByteFallback(), tokenizers.decoders.Fuse()])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk)
    ids = [257, 0x33, 0xA4, 256, 257]  # "ok", byte "3", a lone continuation byte, "安保", "ok"
    ds = http_server.DecodeStream(skip_special_tokens=True)
    with pytest.raises(Exception, match=http_server._INVALID_PREFIX):  # (what the server met)
        for i in ids:
            ds.step(tk, i)
    for chunks in ([[i] for i in ids], [ids[:2], ids[2:]]):  # one token per push, and several
        d = http_server._Detok(tok, skip_special_tokens=True)
        assert "".join(d.push(c) for c in chunks) == "ok3安保ok"


def test_detok_restart_keeps_the_space_of_a_stripping_decoder():
    """Sentencepiece-style decoders strip the text's first space (Nanbeige: Replace "▁" -> " ", ByteFallback, Fuse,
    Strip(start=1)): the stream that restarts after a stray byte starts from the last step that gave text, so the
    word after the stray byte keeps its space."""
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    from simpleloop.entrypoints import http_server

    if http_server.DecodeStream is None:
        pytest.skip("tokenizers without DecodeStream")
    vocab = {f"<0x{i:02X}>": i for i in range(256)}
    vocab.update({"Hello": 256, "▁the": 257, "<unk>": 258})
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    D = tokenizers.decoders
    tk.decoder = D.Sequence([D.Replace("▁", " "), D.ByteFallback(), D.Fuse(), D.Strip(" ", 1, 0)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk)
    ids = [256, 0x33, 0xA4, 257, 256]  # "Hello", byte "3", a lone continuation byte, "▁the", "Hello"
    for chunks in ([[i] for i in ids], [ids]):
        d = http_server._Detok(tok, skip_special_tokens=True)
        assert "".join(d.push(c) for c in chunks) == "Hello3 theHello"
    # a stray byte right after a whole multi-byte character: the restart falls back to an empty context
    ids = [256, 0xE5, 0xAE, 0x89, 0xA4, 257]
    d = http_server._Detok(tok, skip_special_tokens=True)
    assert "".join(d.push([i]) for i in ids).startswith("Hello安")


def test_sampling_values_the_sampler_cannot_take_fail_alone():
    """NaN and infinite sampling values are refused with a 400, and a top_k past the vocabulary keeps every
    token: both reached the sampler before, failed the step of every request in the batch and ended the
    engine (every later request: 503)."""
    async def test(app, engine, tok):
        for field, value in [("temperature", "NaN"), ("temperature", "Infinity"), ("top_p", "NaN"),
                             ("min_p", "-Infinity")]:
            raw = f'{{"prompt": "the loop", "max_tokens": 4, "{field}": {value}}}'.encode()
            s, r, _ = await call(app, "POST", "/v1/completions", raw)
            assert s == 400 and r["error"]["param"] == field and "finite" in r["error"]["message"], (raw, s, r)
        body = {"prompt": "the loop", "max_tokens": 6, "ignore_eos": True, "temperature": 0}
        s1, r1, _ = await call(app, "POST", "/v1/completions", {**body, "top_k": 10**23})
        s2, r2, _ = await call(app, "POST", "/v1/completions", {**body, "top_k": -1})
        assert s1 == s2 == 200 and r1["choices"][0]["text"] == r2["choices"][0]["text"]
        s, r, _ = await call(app, "POST", "/v1/completions", {**body, "temperature": 1.0, "top_k": 10**23})
        assert s == 200, r
        s, r, _ = await call(app, "GET", "/health")
        assert s == 200 and app.engine.error is None

    serve_tiny(test)


@pytest.mark.parametrize("bad", [dict(temperature=float("nan")), dict(temperature=float("inf")),
                                 dict(top_p=float("nan")), dict(min_p=float("-inf")), dict(temperature="0.5"),
                                 dict(top_k=2.5), dict(top_k=True), dict(top_k=float("inf"))])
def test_sampling_params_refuse_values_the_sampler_cannot_take(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_sampling_params_take_numpy_numbers_and_integral_floats():
    import numpy as np

    sp = SamplingParams(temperature=np.float32(0.7), top_p=np.float64(0.9), top_k=np.int64(5))
    assert sp.top_k == 5
    assert SamplingParams(top_k=40.0).top_k == 40 and isinstance(SamplingParams(top_k=40.0).top_k, int)


@pytest.mark.parametrize("overlap", [False, True])
def test_a_request_the_kv_pool_cannot_finish_ends_alone(overlap):
    """A KV pool smaller than the context: the one request left that does not fit one more token ends as
    "length" with the tokens it has, instead of failing the engine (over HTTP: the engine thread, so the
    server answered nothing from then on). The engine and an EngineLoop over it go on serving."""
    from conftest import make_engine

    def small_pool():
        return make_engine(ouro_config(), max_total_tokens=16, max_context_len=64, chunked_prefill_size=8, page_size=1,
                           schedule_conservativeness=1.0, disable_overlap_schedule=not overlap)

    engine = small_pool()
    sp = {"max_new_tokens": 4, "ignore_eos": True, "temperature": 0}
    out = engine.generate(input_ids=list(range(1, 16)), sampling_params=sp)
    assert out["meta_info"]["finish_reason"] == "length" and 0 < len(out["output_ids"]) < 4
    assert engine.scheduler.num_kv_truncations == 1
    assert len(engine.generate(input_ids=[1, 2, 3], sampling_params=sp)["output_ids"]) == 4
    assert_no_leak(engine)

    engine = small_pool()  # (the same prompt again would start from its cached prefix)
    got, done = [], threading.Event()

    def sink(batch):
        got.extend(batch)
        if any(o[0] == "after" and o[3] is not None for o in batch):
            done.set()

    loop = EngineLoop(engine, sink).start()
    assert loop.ready.wait(30)
    loop.submit([GenerateRequest("long", list(range(1, 16)), sp)])
    loop.submit([GenerateRequest("after", [4, 5, 6], sp)])
    assert done.wait(30)
    loop.shutdown()
    finish = {o[0]: o[3] for o in got if o[3] is not None}
    assert finish["long"][0] == "length" and finish["after"][0] == "length"
    assert loop.error is None and loop.stats()["kv_truncations"] == 1 and loop.stats()["finished"] == 2
    assert_no_leak(engine)


# ------------------------------------------------- batch 2 of the pre-release review: H01 - H07
def test_token_ids_outside_the_input_vocabulary_are_refused():
    """H01: a tokenizer that does not match the checkpoint (an added token past the embedding's rows) gave ids that
    went to the engine unchecked; they are refused with a 400 on all three endpoints, and the server goes on."""
    async def test(app, engine, tok):
        assert app.engine.info["input_vocab_size"] == V
        tok.add_tokens(["<extra>"])  # (the server's tokenizer: one id past the model's V rows)
        assert tok.encode("a<extra>")[-1] == V
        for path, body, param in [
                ("/v1/completions", {"prompt": "a<extra>", "max_tokens": 2}, "prompt"),
                ("/v1/completions", {"prompt": ["ok", "a<extra>"], "max_tokens": 2}, "prompt"),
                ("/v1/chat/completions", {"messages": [{"role": "user", "content": "a<extra>"}], "max_tokens": 2},
                 "messages"),
                ("/generate", {"text": "a<extra>", "sampling_params": {"max_new_tokens": 2}}, "text")]:
            s, r, _ = await call(app, "POST", path, body)
            assert s == 400 and r["error"]["param"] == param and "input vocabulary" in r["error"]["message"], (path, r)
        assert app.engine.stats()["requests"] == 0  # nothing reached the engine
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": "abc", "max_tokens": 2})
        assert s == 200

    serve_tiny(test)


def test_prompt_ids_are_checked_against_the_input_embedding():
    """H01: prompt ids are checked against the embedding's rows (input_vocab_size), stop_token_ids against the
    logits' width: Inkling 2 Mini keeps special and image tokens in rows past the logits."""
    from simpleloop.entrypoints.protocol import ApiError, Limits, parse_completion, parse_generate

    lim = Limits(512, 1, 1, (1, 1), "per_loop", vocab_size=100, input_vocab_size=120)
    encode = lambda text, special: [ord(c) for c in text]  # noqa: E731
    assert parse_completion({"prompt": [5, 110]}, lim, encode).prompts == [[5, 110]]
    assert parse_generate({"input_ids": [[110], [119]]}, lim, encode).prompts == [[110], [119]]
    assert parse_completion({"prompt": "nv"}, lim, encode).prompts == [[110, 118]]
    for body, param in [({"prompt": [5, 120]}, "prompt"), ({"prompt": "z"}, "prompt"),  # ord("z") = 122
                        ({"prompt": [5], "stop_token_ids": [110]}, "stop_token_ids")]:
        with pytest.raises(ApiError) as e:
            parse_completion(body, lim, encode)
        assert e.value.status == 400 and e.value.param == param
    with pytest.raises(ApiError):
        parse_generate({"input_ids": [5, -1]}, lim, encode)


def test_engine_loop_refuses_ids_outside_the_embedding():
    """H01, the engine's side: a request whose ids lie outside the input embedding is answered with an error (not
    run), except the pseudo ids of its images' placeholders."""
    from types import SimpleNamespace

    check = EngineLoop._check_ids
    check([1, 2, V - 1], V, None)
    check([1, 10**9, 2], V, [SimpleNamespace(pad_id=10**9)])  # an image's expanded placeholders
    for ids, images in [([1, V], None), ([-1, 2], None), ([1, 10**9 + 1], [SimpleNamespace(pad_id=10**9)])]:
        with pytest.raises(ValueError, match="input vocabulary"):
            check(ids, V, images)
    engine = tiny_engine()
    got, seen = [], threading.Event()

    def sink(batch):
        got.extend(batch)
        if any(o[0] == "ok" and o[3] is not None for o in batch):
            seen.set()

    loop = EngineLoop(engine, sink).start()
    assert loop.ready.wait(30)
    loop.submit([GenerateRequest("far", [1, V + 3], {"max_new_tokens": 2}),
                 GenerateRequest("ok", [1, 2], {"max_new_tokens": 2, "ignore_eos": True})])
    assert seen.wait(30)
    loop.shutdown()
    finish = {o[0]: o[3] for o in got if o[3] is not None}
    assert finish["far"][0] == "error" and finish["far"][1]["kind"] == "invalid_request"
    assert finish["ok"][0] == "length"
    assert_no_leak(engine)


def test_each_prompt_keeps_its_own_output_budget():
    """H02: the longest prompt of a request set the output budget of every prompt in it (10 and 510 tokens in a
    512-token context, 20 asked: both got 2); each prompt now has what the context leaves it."""
    async def test(app, engine, tok):
        short, long_ = [5] * 10, [6] * 510
        greedy = {"temperature": 0, "ignore_eos": True}
        s, r, _ = await call(app, "POST", "/v1/completions", {"prompt": [short, long_], "max_tokens": 20, **greedy})
        assert s == 200 and [c["finish_reason"] for c in r["choices"]] == ["length", "length"]
        assert r["usage"]["completion_tokens"] == 20 + 2
        _, alone, _ = await call(app, "POST", "/v1/completions", {"prompt": short, "max_tokens": 20, **greedy})
        assert r["choices"][0]["text"] == alone["choices"][0]["text"]
        s, g, _ = await call(app, "POST", "/generate", {"input_ids": [short, long_], "sampling_params": {
            "max_new_tokens": 20, **greedy}})
        assert s == 200 and [len(o["output_ids"]) for o in g] == [20, 2]
        assert [o["meta_info"]["finish_reason"] for o in g] == [{"type": "length", "length": 20},
                                                                {"type": "length", "length": 2}]

    serve_tiny(test)


def _sp_tokenizer():
    """A sentencepiece-style tokenizer (Nanbeige's decoder: "▁" -> " ", byte fallback, Fuse, Strip of the text's
    first space) with a special end token."""
    import tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {f"<0x{i:02X}>": i for i in range(256)}
    vocab.update({"▁Hello": 256, "▁wor": 257, "ld": 258, "▁ok": 259, "</s>": 260, "<unk>": 261})
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    D = tokenizers.decoders
    tk.decoder = D.Sequence([D.Replace("▁", " "), D.ByteFallback(), D.Fuse(), D.Strip(" ", 1, 0)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="</s>")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    return tok


class _NoBackend:
    """A tokenizer with decode() only (the SentencePiece fallback's shape): the detokenizer re-decodes windows."""

    def __init__(self, tok):
        self.tok, self.chat_template = tok, tok.chat_template

    def encode(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids, skip_special_tokens=False):
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def apply_chat_template(self, *a, **kw):
        return self.tok.apply_chat_template(*a, **kw)


class _FakeEngine:
    def __init__(self):
        self.aborted: list[str] = []

    def abort(self, rids):
        self.aborted += rids


def _front(tok, kind: str, body: dict):
    """The front of one request, without an engine: (server, call); feed it steps with ``call.feed``."""
    from simpleloop.entrypoints.http_server import _Call
    from simpleloop.entrypoints.protocol import Limits, parse_chat, parse_completion, parse_generate

    lim = Limits(512, 1, 1, (1, 1), "per_loop", vocab_size=262, input_vocab_size=262)
    server = Server(_FakeEngine(), tok, model_path="m")
    parse = {"completion": parse_completion, "chat": parse_chat, "generate": parse_generate}[kind]
    call = _Call(server, parse(body, lim, server._render_chat if kind == "chat" else server._encode))
    call.open()
    return server, call


def _events(call) -> list:
    call.frame()  # (as the response's writer does)
    raw = b"".join(call.out)
    return [json.loads(e[6:]) for e in raw.split(b"\n\n") if e and e != b"data: [DONE]"]


SP_IDS = [256, 257, 258, 0xE5, 0xAE, 0x89, 259, 260]  # "▁Hello", "▁wor", "ld", the 3 bytes of "安", "▁ok", "</s>"
SP_STEPS = [[256], [257, 258], [0xE5], [0xAE, 0x89], [259], [260]]  # several tokens a step: speculative decoding
SP_TEXT = "Hello world安 ok"
SP_PIECES = ["Hello", " wor", "ld", "", "", "安", " ok", ""]
SP_META = {"prompt_tokens": 1, "cached_tokens": 1, "loop_schedule": {"num_loops": 1, "kv_policy": "per_loop"}}


def _lps(ids):
    return [-0.01 * (i % 7 + 1) for i in ids]


@pytest.mark.parametrize("backend", [True, False])
def test_logprobs_tokens_and_offsets_follow_the_text(backend):
    """H03: each token's text in logprobs is what the detokenizer gave for it (decoded alone, "▁wor" lost its space
    and each byte of a split character was U+FFFD), so the tokens concatenate to the text; text_offset counts on
    over a stream's events (it restarted at 0 in each); a stream and the same request without one agree."""
    from simpleloop.entrypoints import http_server

    if backend and http_server.DecodeStream is None:
        pytest.skip("tokenizers without DecodeStream")
    tok = _sp_tokenizer() if backend else _NoBackend(_sp_tokenizer())
    offsets = [0, 5, 9, 11, 11, 11, 12, 15]
    for kind, body in [("completion", {"prompt": [256], "logprobs": 0, "max_tokens": 8}),
                       ("chat", {"messages": [{"role": "user", "content": "x"}], "logprobs": True, "max_tokens": 8})]:
        got = {}
        for stream in (False, True):
            _, call = _front(tok, kind, {**body, "stream": stream})
            st = call.streams[0]
            for k, ids in enumerate(SP_STEPS):
                call.feed(st, ids, _lps(ids), ("stop", SP_META) if k == len(SP_STEPS) - 1 else None)
            assert call.done
            if not stream:
                c = call.result()["choices"][0]
                got[stream] = (c["message"]["content"] if kind == "chat" else c["text"], c["logprobs"])
                continue
            events = _events(call)
            assert len(events) == len(SP_STEPS)
            cs = [e["choices"][0] for e in events]
            text = "".join((c["delta"].get("content") or "") if kind == "chat" else c["text"] for c in cs)
            if kind == "chat":
                got[stream] = (text, {"content": [x for c in cs for x in c["logprobs"]["content"]]})
            else:
                assert [c["logprobs"]["text_offset"] for c in cs] == [[0], [5, 9], [11], [11, 11], [12], [15]]
                got[stream] = (text, {k: [x for c in cs for x in c["logprobs"][k]] for k in ("tokens", "token_logprobs",
                                                                                          "text_offset")}
                               | {"top_logprobs": None})
        assert got[False] == got[True]
        text, lp = got[False]
        assert text == SP_TEXT
        if kind == "chat":
            assert [x["token"] for x in lp["content"]] == SP_PIECES
            assert [x["logprob"] for x in lp["content"]] == _lps(SP_IDS)
            assert bytes(b for x in lp["content"] for b in x["bytes"]).decode() == SP_TEXT
        else:
            assert lp["tokens"] == SP_PIECES and lp["text_offset"] == offsets and lp["token_logprobs"] == _lps(SP_IDS)
            assert all(SP_TEXT[o:o + len(t)] == t for o, t in zip(offsets, lp["tokens"]))


def test_streamed_text_offsets_continue_over_a_server_stream():
    """H03 over the tiny server: the streamed logprobs equal the non-streamed ones (text_offset included)."""
    async def test(app, engine, tok):
        body = {"prompt": "the loop", "max_tokens": 8, "logprobs": 0, "ignore_eos": True, "temperature": 0}
        _, r, _ = await call(app, "POST", "/v1/completions", body)
        lp = r["choices"][0]["logprobs"]
        assert "".join(lp["tokens"]) == r["choices"][0]["text"] and lp["text_offset"][-1] > 0
        events = await sse(app, "/v1/completions", {**body, "stream": True})
        cs = [e["choices"][0] for e in events]
        assert [o for c in cs for o in c["logprobs"]["text_offset"]] == lp["text_offset"]
        assert [t for c in cs for t in c["logprobs"]["tokens"]] == lp["tokens"]

    serve_tiny(test)


@pytest.mark.parametrize("stream", [False, True])
def test_a_stop_string_ends_the_output_at_its_token(stream):
    """H05: a step of several tokens (speculative decoding) whose second completes the stop string: the ids, the
    log-probabilities and the counts end with that token (the third was counted). The response, or the stream's
    last event, waits for the engine's end of the request, whose cached tokens and loop record it reports (they
    were lost: the front answered at once)."""
    for kind, body in [("completion", {"prompt": [256], "logprobs": 0, "max_tokens": 8, "stop": "wor"}),
                       ("generate", {"input_ids": [256], "return_logprob": True,
                                     "sampling_params": {"max_new_tokens": 8, "stop": "wor"}})]:
        server, call = _front(_sp_tokenizer(), kind, {**body, "stream": stream})
        st = call.streams[0]
        call.feed(st, [256, 257, 258], _lps([256, 257, 258]), None)  # "Hello", " wor" (the stop string), "ld"
        assert server.engine.aborted == [st.rid] and not call.done and st.n_out == 2
        call.feed(st, [259], _lps([259]), None)  # in flight when the abort arrived: dropped
        assert not call.done
        call.feed(st, [], [], ("abort", SP_META))  # the engine's end of the request
        assert call.done
        if kind == "completion":
            if stream:
                events = _events(call)
                cs = [e["choices"][0] for e in events]
                assert "".join(c["text"] for c in cs) == "Hello "
                assert cs[0]["logprobs"]["tokens"] == ["Hello", " wor"] and cs[0]["finish_reason"] is None
                assert cs[-1]["finish_reason"] == "stop" and cs[-1]["stop_reason"] == "wor"
            else:
                r = call.result()
                c = r["choices"][0]
                assert c["text"] == "Hello " and c["finish_reason"] == "stop" and c["stop_reason"] == "wor"
                assert c["logprobs"]["tokens"] == ["Hello", " wor"] and len(c["logprobs"]["token_logprobs"]) == 2
                assert r["usage"]["completion_tokens"] == 2
                assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 1
                assert r["loop_schedule"] == c["loop_schedule"] == SP_META["loop_schedule"]
        else:
            out = _events(call) if stream else [call.result()]
            ids = [i for o in out for i in o["output_ids"]]
            meta = out[-1]["meta_info"]
            assert ids == [256, 257] and out[-1]["text"] == "Hello " and meta["completion_tokens"] == 2
            assert meta["finish_reason"] == {"type": "stop", "matched": "wor"} and meta["cached_tokens"] == 1
            assert meta["loop_schedule"] == SP_META["loop_schedule"] and len(meta["output_token_logprobs"]) == 2
    # a stop string over two steps ("lo w": "Hello" | " wor", "ld"); the engine ends the request in the same step
    _, call = _front(_sp_tokenizer(), "completion", {"prompt": [256], "max_tokens": 8, "stop": ["lo w"],
                                                      "stream": stream})
    st = call.streams[0]
    call.feed(st, [256], None, None)
    call.feed(st, [257, 258], None, ("length", SP_META))
    assert call.done and st.n_out == 2 and st.finish == "stop"
    if not stream:
        assert call.result()["choices"][0]["text"] == "Hel"


def test_stop_strings_keep_the_engine_record():
    """H05 over the tiny server: a request ended by a stop string reports its loop record and cached tokens."""
    async def test(app, engine, tok):
        body = {"prompt": "the loop ends where it began", "temperature": 0, "max_tokens": 40, "ignore_eos": True}
        _, r, _ = await call(app, "POST", "/v1/completions", body)
        whole = r["choices"][0]["text"]
        stop = whole[11:15]
        _, r, _ = await call(app, "POST", "/v1/completions", {**body, "stop": stop})
        assert r["choices"][0]["finish_reason"] == "stop" and r["loop_schedule"]["num_loops"] == 3
        assert r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0  # (the first request cached the prompt)
        _, g, _ = await call(app, "POST", "/generate", {"text": body["prompt"], "sampling_params": {
            "temperature": 0, "max_new_tokens": 40, "ignore_eos": True, "stop": stop}})
        meta, ids = g["meta_info"], g["output_ids"]
        assert meta["loop_schedule"]["num_loops"] == 3 and meta["cached_tokens"] > 0
        assert meta["completion_tokens"] == len(ids) == r["usage"]["completion_tokens"]
        # the output ends with the token that completes the stop string
        text = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731
        assert stop in text(ids) and stop not in text(ids[:-1])
        events = await sse(app, "/generate", {"text": body["prompt"], "stream": True, "sampling_params": {
            "temperature": 0, "max_new_tokens": 40, "ignore_eos": True, "stop": stop}})
        assert events[-1]["meta_info"]["loop_schedule"]["num_loops"] == 3 and events[-1]["text"] == g["text"]
        assert [i for e in events for i in e["output_ids"]] == ids

    serve_tiny(test)


def test_cached_tokens_count_each_prompt_once():
    """H06: prompt_tokens counts a prompt once whatever n, cached_tokens summed every sample's hit (198 of 100 for
    n=3 with page_size 1). Now each prompt's own hit counts, within [0, prompt_tokens]."""
    async def test(app, engine, tok):
        body = {"prompt": "x" * 100, "max_tokens": 2, "n": 3, "temperature": 1.0, "ignore_eos": True}
        _, cold, _ = await call(app, "POST", "/v1/completions", body)
        _, hot, _ = await call(app, "POST", "/v1/completions", body)
        assert cold["usage"]["prompt_tokens"] == hot["usage"]["prompt_tokens"] == 100
        assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        assert 0 < hot["usage"]["prompt_tokens_details"]["cached_tokens"] <= 100
        _, two, _ = await call(app, "POST", "/v1/completions", {**body, "prompt": ["x" * 100, "y" * 50]})
        assert 0 < two["usage"]["prompt_tokens_details"]["cached_tokens"] <= 100  # (the y prompt was not cached)

    serve_tiny(test)


def test_each_choice_carries_its_loop_record(tmp_path):
    """H04: num_loops="auto" over several prompts gave only the first prompt's loop record (at the top level). Each
    choice now carries its own; the top level keeps the record when every choice shares it, else it is null."""
    from test_depth_auto import head_file

    async def test(app, engine, tok):
        prompts = ["the loop ends where it began", "the"]  # (depths 1 and 3 under this head on CPU)
        body = {"max_tokens": 4, "temperature": 0, "ignore_eos": True, "num_loops": "auto"}
        alone = []
        for p in prompts:
            _, r, _ = await call(app, "POST", "/v1/completions", {**body, "prompt": p})
            assert r["choices"][0]["loop_schedule"] == r["loop_schedule"]
            alone.append(r["loop_schedule"])
        assert alone[0]["num_loops"] != alone[1]["num_loops"]  # the case of the finding
        s, r, _ = await call(app, "POST", "/v1/completions", {**body, "prompt": prompts, "n": 2})
        assert s == 200 and [c["index"] for c in r["choices"]] == [0, 1, 2, 3]
        assert [c["loop_schedule"] for c in r["choices"]] == [alone[0], alone[0], alone[1], alone[1]]
        assert r["loop_schedule"] is None
        s, r, _ = await call(app, "POST", "/v1/completions", {**body, "prompt": prompts[1], "n": 2})
        assert r["loop_schedule"] == alone[1] and all(c["loop_schedule"] == alone[1] for c in r["choices"])

    serve_tiny(test, depth_head=head_file(tmp_path, 3))


def test_one_image_prompt_with_n_samples():
    """H07: /generate with one prompt, its image(s) as a string or a list, and n > 1: n made the request a batch
    before image_data was read, so one image was refused (it wanted a list per prompt). The images follow the
    prompts; n only makes the response a list."""
    from simpleloop.entrypoints.protocol import ApiError, Limits, parse_generate

    lim = Limits(512, 1, 1, (1, 1), "per_loop", vocab_size=100, input_vocab_size=100,
                 image={"cell": 14, "image_token_id": 9, "hidden_size": 8})
    encode = lambda text, special: [1, 9, 2]  # noqa: E731
    for n in (1, 2):
        sp = {"max_new_tokens": 4, "n": n}
        p = parse_generate({"text": "x<img>y", "image_data": "data:a", "sampling_params": sp}, lim, encode)
        assert p.images == [["data:a"]] and p.n == n and p.single is (n == 1)
        p = parse_generate({"text": "x<img><img>y", "image_data": ["data:a", "data:b"], "sampling_params": sp}, lim,
                           encode)
        assert p.images == [["data:a", "data:b"]] and len(p.prompts) == 1
        p = parse_generate({"text": ["x", "y"], "image_data": ["data:a", None], "sampling_params": sp}, lim, encode)
        assert p.images == [["data:a"], []] and not p.single
    with pytest.raises(ApiError) as e:  # a list of prompts still needs an entry per prompt
        parse_generate({"text": ["x", "y"], "image_data": "data:a", "sampling_params": {"n": 2}}, lim, encode)
    assert e.value.param == "image_data"
    # the decoded image (as Server._decode_images hands it over): one prompt, its image placed once, two samples of it
    import numpy as np

    from simpleloop.entrypoints.http_server import _Call
    from simpleloop.entrypoints.protocol import attach_images
    from simpleloop.multimodal import ImageSpec, make_item

    p = parse_generate({"text": "x<img>y", "image_data": "data:a", "sampling_params": {"max_new_tokens": 4, "n": 2}},
                       lim, encode)
    item = make_item(np.zeros((20, 30, 3), np.uint8), ImageSpec(**lim.image))  # 2 x 3 cells of 14 pixels
    attach_images(p, [[item]], lim)
    assert p.prompts == [[1] + [item.pad_id] * 6 + [2]] and p.budgets == [4]
    reqs = _Call(Server(_FakeEngine(), _sp_tokenizer(), model_path="m"), p).open()
    assert len(reqs) == 2 and all(r.images == [item] and r.input_ids == p.prompts[0] for r in reqs)
    assert all(r.sampling["max_new_tokens"] == 4 for r in reqs)


# ----------------------------------------------------------- review round 12
def test_a_stop_that_the_arrival_hook_takes_ends_the_loop():
    """``Scheduler._hold`` polls the arrival hook while a step runs, and the hook takes whatever is in the inbox. A stop taken
    there, in the step that ends the last request, left the loop waiting for its next message: its thread never ended."""
    engine = strong_engine("ouro", ouro_config(vocab_size=V, eos_token_id=V - 1), max_loops=3)
    sch, answered, stopper = engine.scheduler, threading.Event(), []
    loop = EngineLoop(engine, sink=lambda out: answered.set() if any(o[3] for o in out) else None).start()
    assert loop.ready.wait(30)
    step = sch.step

    def held():
        r = sch.running[0] if sch.running else None
        if not stopper and sch._inflight is not None and r is not None and len(r.output_ids) + 1 == r.sampling_params.max_new_tokens:
            stopper.append(threading.Thread(target=loop.shutdown, args=(5,)))
            stopper[0].start()
            while loop._inbox.empty():
                time.sleep(1e-3)
            sch.arrival_hook()  # (what ``_hold`` does on a GPU, where the step in flight takes time)
        return step()

    sch.step = held
    loop.submit([GenerateRequest("a", [1, 2, 3], dict(max_new_tokens=5, temperature=0.0, ignore_eos=True))])
    assert answered.wait(30)
    stopper[0].join()
    assert not loop._thread.is_alive()


BIG = b"9" * 400  # (a JSON integer past what a float holds)


@pytest.mark.parametrize("path, raw", [
    ("/v1/completions", b'{"prompt":[1],"temperature":' + BIG + b"}"),
    ("/v1/completions", b'{"prompt":[1],"top_p":' + BIG + b"}"),
    ("/v1/completions", b'{"prompt":' + b"[" * 200_000 + b"]" * 200_000 + b"}"),
    ("/v1/completions", b'{"prompt":"a\\ud800b","max_tokens":2}'),
    ("/v1/completions", b'{"prompt":[1],"\\ud800":1}'),
    ("/v1/completions", b'{"prompt":"a\xed\xa0\x80b","max_tokens":2}'),
    ("/v1/completions", '{"prompt": "a\ud800b", "max_tokens": 2}'.encode("utf-16-le", "surrogatepass")),
], ids=["temperature past a float", "top_p past a float", "nested too deep", "half a surrogate pair", "a field named by one",
        "half a surrogate pair in bytes", "half a surrogate pair in UTF-16"])
def test_every_bad_body_is_answered_400_in_openais_shape(path, raw):
    """These raised in the handler: a plain "Internal Server Error" 500, and a traceback in the log."""
    async def test(app, engine, tok):
        status, r, _ = await call(app, "POST", path, raw)
        assert status == 400 and set(r["error"]) == {"message", "type", "param", "code"}

    serve_tiny(test)


@pytest.mark.parametrize("kwargs", [dict(truncation=True, max_length=5), dict(padding="max_length", max_length=200)],
                         ids=["truncation", "padding"])
def test_chat_template_kwargs_reach_the_template_only(kwargs):
    """They are "passed to the chat template"; the tokenizer took its own among them: ``truncation`` cut the prompt without a word,
    ``padding`` with a ``max_length`` of 30 million took 4 GB and 4.5 s of the event loop for a request of 150 bytes, without a bound."""
    async def test(app, engine, tok):
        if tok.pad_token is None:
            tok.pad_token = "<eos>"
        body = dict(messages=MSG, max_tokens=2, temperature=0)
        whole = (await call(app, "POST", "/v1/chat/completions", body))[1]["usage"]["prompt_tokens"]
        status, r, _ = await call(app, "POST", "/v1/chat/completions", {**body, "chat_template_kwargs": kwargs})
        assert status == 400 or r["usage"]["prompt_tokens"] == whole

    serve_tiny(test)


def test_chat_template_kwargs_refuse_each_of_the_tokenizers_own_arguments():
    """Whatever arguments the installed transformers has: a list kept by hand here had missed ``sanitize_control_tokens``."""
    import inspect

    async def test(app, engine, tok):
        own = set(inspect.signature(tok.apply_chat_template).parameters) - {"kwargs"}
        assert {"truncation", "max_length", "padding", "tokenize", "chat_template", "add_generation_prompt"} < own
        the_templates = {"tools": [], "documents": [], "continue_final_message": False}
        for name in sorted(own):
            status, r, _ = await call(app, "POST", "/v1/chat/completions", dict(
                messages=MSG, max_tokens=1, chat_template_kwargs={name: the_templates.get(name, True)}))
            assert status == (200 if name in the_templates else 400), (name, r)
            assert status == 200 or (r["error"]["param"] == "chat_template_kwargs" and repr(name) in r["error"]["message"]), r

    serve_tiny(test)


def test_a_native_stream_that_is_not_read_keeps_its_output_once():
    """Every event of a ``/generate`` stream holds the text (and the log-probabilities) so far. The front kept every event a client had
    not read yet, bytes by the square of the output, all but the newest of no use, and framed each on the event loop: 128 streams of
    4,096 tokens to one client that does not read took 3 GB and stopped every other client's stream for seconds."""
    class Deaf(Conn):
        async def _send(self, msg):
            await super()._send(msg)
            if msg["type"] == "http.response.body":  # (uvicorn's ``send`` returns once the socket takes more)
                await self.gone.wait()

    async def test(app, engine, tok):
        c = await Deaf(app, "POST", "/generate", dict(input_ids=[1, 2, 3], stream=True, return_logprob=True, sampling_params=dict(
            max_new_tokens=400, temperature=0, ignore_eos=True))).start()
        kept, stream = [], next(iter(app.streams.values()))
        while app.streams:
            await asyncio.sleep(0.01)
        kept = [len(x) for x in stream.call.out]
        c.disconnect()
        await c.task
        assert sum(kept) < 5 * kept[-1] + 100 * 400, (len(kept), sum(kept), kept[-1])

    serve_tiny(test, max_total_tokens=8192)


LONG = b" " * 20_000  # (behind a body: longer than what is parsed on the event loop)


@pytest.mark.parametrize("path, body", [
    ("/v1/completions", dict(prompt="abc", max_tokens=6, temperature=0)),
    ("/v1/chat/completions", dict(messages=MSG, max_tokens=6, temperature=0)),
    ("/generate", dict(text="abc", sampling_params=dict(max_new_tokens=6, temperature=0))),
], ids=["completions", "chat", "generate"])
def test_a_long_body_is_tokenized_beside_the_other_requests(path, body):
    """A prompt was tokenized on the event loop however long it was: 1 MB of text stopped every stream of the server for half a
    second, 16 MB for nine. Here the tokenizer waits until another request has been answered, or for ten seconds."""
    async def test(app, engine, tok):
        want = (await call(app, "POST", path, body))[1]
        started, answered, waited = threading.Event(), threading.Event(), []

        def slow(encode):
            return lambda *a: (started.set(), waited.append(answered.wait(10)), encode(*a))[2]

        encode, render = app._encode, app._render_chat
        app._encode, app._render_chat = slow(encode), slow(render)
        c = Conn(app, "POST", path, json.dumps(body).encode() + LONG)
        while not started.is_set():
            await asyncio.sleep(0.001)
        app._encode, app._render_chat = encode, render
        assert (await call(app, "POST", path, body))[0] == 200
        answered.set()
        await c.start()
        got = json.loads(await c.body())
        assert waited == [True] and c.status == 200
        assert (got["text"] == want["text"]) if path == "/generate" else (got["choices"] == want["choices"])

    serve_tiny(test)


def test_a_long_body_that_is_refused_or_interrupted():
    """What the parser refuses on a request thread is answered as on the event loop; a server that stops while it tokenizes answers 503."""
    async def test(app, engine, tok):
        status, r, _ = await call(app, "POST", "/v1/completions", dict(prompt="a" * 40_000, max_tokens=1))
        assert status == 400 and r["error"]["code"] == "context_length_exceeded", r
        started, go, encode = threading.Event(), threading.Event(), app._encode
        app._encode = lambda *a: (started.set(), go.wait(10), encode(*a))[2]
        c = Conn(app, "POST", "/v1/completions", json.dumps(dict(prompt="abc")).encode() + LONG)
        while not started.is_set():
            await asyncio.sleep(0.001)
        c.task.cancel()  # (uvicorn does, once the graceful time is up)
        await c.start()
        assert c.status == 503 and "shutting down" in json.loads(await c.body())["error"]["message"]
        go.set()

    serve_tiny(test)


def test_an_engine_that_goes_while_a_prompt_is_tokenized_is_answered_503():
    async def test(app, engine, tok):
        encode = app._encode

        def gone(*a):
            app.engine.error = RuntimeError("the engine process exited")
            return encode(*a)

        app._encode = gone
        status, r, _ = await call(app, "POST", "/v1/completions", json.dumps(dict(prompt="abc")).encode() + LONG)
        app.engine.error = None
        assert status == 503 and "the engine process exited" in r["error"]["message"] and not app.streams

    serve_tiny(test)


def test_the_checkpoints_own_ends_of_turn(tmp_path):
    """generation_config.json's end-of-turn ids stop a request beside the engine's own and its ``stop_token_ids``, not with ``ignore_eos``."""
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [EOS, 5]}))

    async def test(app, engine, tok):
        app.model_path, seen, submit = str(tmp_path), [], app.engine.submit
        app.engine.submit = lambda reqs: (seen.extend(r.sampling.get("stop_token_ids") for r in reqs), submit(reqs))
        for more in ({}, {"stop_token_ids": [7]}, {"ignore_eos": True}):
            assert (await call(app, "POST", "/v1/completions", dict(prompt="ab", max_tokens=2, **more)))[0] == 200
        assert seen[:2] == [[5], [5, 7]] and not seen[2]
        assert (await call(app, "GET", "/get_model_info"))[1]["eos_token_ids"] == [5, EOS]

    serve_tiny(test)


def test_the_queue_bound_counts_every_sample():
    """Two run, two wait. What the server could never hold is a bad request (it was answered 429: come again); what it cannot hold
    now, a 429."""
    async def test(app, engine, tok):
        body = dict(prompt="ab", max_tokens=2)
        for more in ({"n": 5}, {"prompt": ["a", "b"], "n": 3}):
            status, r, _ = await call(app, "POST", "/v1/completions", {**body, **more})
            assert status == 400 and r["error"]["param"] == "n"
        assert (await call(app, "POST", "/v1/completions", {**body, "n": 4}))[0] == 200
        c = await Conn(app, "POST", "/v1/completions", dict(prompt="abc", n=2, max_tokens=300, ignore_eos=True, stream=True)).start()
        assert (await call(app, "POST", "/v1/completions", {**body, "n": 3}))[0] == 429
        assert (await call(app, "POST", "/v1/completions", {**body, "prompt": ["a", "b"], "n": 1}))[0] == 200
        c.disconnect()
        await c.task

    serve_tiny(test, HttpArgs(max_queued_requests=2), max_running_requests=2)


def test_a_body_over_the_limit_is_answered_413(monkeypatch):
    import simpleloop.entrypoints.http_server as H

    assert H.MAX_BODY_BYTES == 64 << 20  # (the user guide's number)
    monkeypatch.setattr(H, "MAX_BODY_BYTES", 1000)

    async def test(app, engine, tok):
        body = json.dumps(dict(prompt="abc", max_tokens=1)).encode()
        assert (await call(app, "POST", "/v1/completions", body.ljust(1000)))[0] == 200
        assert (await call(app, "POST", "/v1/completions", body.ljust(1001)))[0] == 413

    serve_tiny(test)


def test_a_chat_template_file_replaces_the_tokenizers(tmp_path):
    (tmp_path / "t.jinja").write_text("ZZ{% for m in messages %}{{ m['content'] }}{% endfor %}")

    async def test(app, engine, tok):
        r = (await call(app, "POST", "/v1/chat/completions", dict(messages=[dict(role="user", content="abc")], max_tokens=1)))[1]
        assert r["usage"]["prompt_tokens"] == len("ZZabc")

    serve_tiny(test, HttpArgs(chat_template=str(tmp_path / "t.jinja")))


def test_a_handler_that_fails_to_write_ends_its_request():
    """(A server whose ``send`` raises on a lost connection: uvicorn's drops the data.)"""
    class Broken(Conn):
        left = 3

        async def _send(self, msg):
            if not self.left:
                raise OSError("connection lost")
            self.left -= 1
            await super()._send(msg)

    async def test(app, engine, tok):
        c = await Broken(app, "POST", "/v1/completions", dict(prompt="abc", max_tokens=400, stream=True, temperature=0, ignore_eos=True)).start()
        with pytest.raises(OSError):
            await c.task
        await idle(app, engine)
        assert app.engine.stats()["aborted"] == 1 and app.engine.stats()["completion_tokens"] < 400

    serve_tiny(test)


def test_health_of_a_loop_that_ended_without_an_error():
    async def test(app, engine, tok):
        app.engine.shutdown()
        assert app.engine.error is None and (await call(app, "GET", "/health"))[0] == 503

    serve_tiny(test)


def test_clients_that_left_do_not_keep_the_request_threads(caplog):
    """A client gives up while its long prompt waits for a thread: the prompt is not tokenized (a request of 20 KB waited 12 s behind 24
    prompts of 3 MB that nobody waited for)."""
    import simpleloop.entrypoints.http_server as H

    async def test(app, engine, tok):
        go, taken, encode = threading.Event(), [], app._encode
        app._encode = lambda text, *a: (taken.append(text), go.wait(10), encode(text, *a))[2]
        body = lambda text: json.dumps(dict(prompt=text, max_tokens=2, temperature=0)).encode() + LONG
        busy = [Conn(app, "POST", "/v1/completions", body("a")) for _ in range(H.REQUEST_THREADS)]
        while len(taken) < len(busy):
            await asyncio.sleep(0.001)
        left = [Conn(app, "POST", "/v1/completions", body("b")) for _ in range(6)]
        last = Conn(app, "POST", "/v1/completions", body("c"))
        await asyncio.sleep(0.02)
        for c in left:
            c.disconnect()
        await asyncio.gather(*(c.task for c in left))
        go.set()
        for c in (*busy, last):
            assert (await c.start()).status == 200
            await c.body()
        assert taken == ["a"] * len(busy) + ["c"] and app.http["disconnects"] == len(left) and not app.http["errors_4xx"]
        assert not any(c.sent.qsize() > 1 for c in left)  # (nobody is answered: only the end of the handler is there)

    serve_tiny(test, max_running_requests=8)
    gc.collect()
    assert "never retrieved" not in caplog.text  # (a traceback in the log for every client that left)
