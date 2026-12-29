"""OpenAI-compatible HTTP front of the engine (an ASGI application, served by uvicorn).

    POST /v1/chat/completions   POST /v1/completions   POST /generate (native, SGLang's shape)
    GET  /v1/models   /health   /get_model_info   /get_server_info   /metrics

The front tokenizes, validates (``protocol.py``) and detokenizes; the engine runs in a process
or on a thread of its own (``engine_loop.py``) and hands over each scheduler step's tokens in one
message. The step's tokens are detokenized and framed here in one pass over the streams
(``Server._on_step``); a stream's handler then wakes once per step and writes what was framed for
it. (An event of a ``/generate`` stream holds the whole output so far: its handler frames it when it
writes, ``_Call.frame``.) Images are decoded and long prompts tokenized on threads (``_on_threads``).

Text is the detokenizer's incremental output with special tokens skipped (``skip_special_tokens``),
so a stream's pieces concatenate to exactly the text of the same request without ``stream``.
Stop strings are matched on that text, token by token: what could still become a stop string is
held back, a match ends the request (the stop string is not returned; its ids, log-probabilities
and counts end with the token that completes it) and aborts it in the engine, whose end of the
request (its cached tokens, its loop record) the response or the stream's last event then waits
for. A client that disconnects aborts its requests the same way.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from simpleloop.entrypoints.engine_loop import EngineLoop, GcWatch, GenerateRequest, RemoteEngine
from simpleloop.entrypoints.protocol import (
    ApiError,
    Limits,
    Parsed,
    attach_images,
    bad,
    parse_chat,
    parse_completion,
    parse_generate,
)

logger = logging.getLogger(__name__)

try:  # incremental decoding of fast tokenizers
    from tokenizers.decoders import DecodeStream
except ImportError:  # pragma: no cover - old tokenizers
    DecodeStream = None
# DecodeStream's error when a window's text no longer starts with the text it has already given (see _Detok._step_one)
_INVALID_PREFIX = "Invalid prefix encountered"

MAX_BODY_BYTES = 64 << 20
# threads for the slow parts of a request, off the event loop: decoding its images, tokenizing a long prompt (Pillow and
# the tokenizers release the interpreter lock while they work)
REQUEST_THREADS = 4
# A body up to this long is parsed, its prompts tokenized, on the event loop (one prompt of 16 KB: 6 ms; thousands of
# prompts of a character each: 60 ms). (A longer one's JSON is still read there, 10-20 ms per MB: that holds the interpreter lock.)
LOOP_PARSE_BYTES = 16 << 10
_SSE_HEADERS = [(b"content-type", b"text/event-stream; charset=utf-8"), (b"cache-control", b"no-cache"),
                (b"x-accel-buffering", b"no")]
_DONE = b"data: [DONE]\n\n"


def _js(text: str) -> bytes:
    return json.dumps(text, ensure_ascii=False).encode()


def _dump(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


@dataclass
class HttpArgs:
    """The launcher's own arguments (``python -m simpleloop.launch_server``)."""

    host: str = "127.0.0.1"
    port: int = 30000
    # The model name clients pass as "model" (and /v1/models lists). None: the model path's
    # last component.
    served_model_name: str | None = None
    # When set, every endpoint but /health needs "Authorization: Bearer <key>".
    api_key: str | None = None
    # Requests that may wait beyond max_running_requests; one more is answered 429.
    # None: 16 x max_running_requests.
    max_queued_requests: int | None = None
    # A request that finds at least this many requests waiting is scheduled as part of a
    # backlog (prefill first, in full batches) instead of as an arrival between decode steps:
    # a burst over HTTP then fills the batch as fast as an offline batch does.
    # None: max_running_requests // 4; 0: never.
    burst_queue: int | None = None
    # The engine (model, scheduler, GPU) runs in a process of its own instead of on a thread
    # of the server's process: the front's work per token (detokenizing, framing, writing to
    # sockets) then never holds the interpreter lock the scheduler needs between two launches.
    engine_process: bool = True
    # After start-up, everything alive (modules, the model, the captured graphs, the tokenizer)
    # is taken out of the garbage collector's sight (gc.freeze): later collections walk only
    # what requests allocate, instead of pausing a scheduler step to walk the whole heap.
    gc_freeze: bool = True
    # A Jinja chat template file, instead of the tokenizer's own.
    chat_template: str | None = None
    # Image inputs may name local files (``file://`` URLs or paths) under this directory; None: only
    # data URLs and base64 data (a server that reads any file a client names would expose them all).
    allowed_local_media_path: str | None = None
    # Seconds an idle keep-alive connection stays open.
    timeout_keep_alive: int = 5
    # On SIGINT / SIGTERM the server stops accepting, lets running requests finish for this
    # many seconds, then aborts what is left.
    timeout_graceful_shutdown: int = 30
    log_level: str = "info"


class _Detok:
    """Incremental detokenizer of one stream: token ids in, the text they add out."""

    __slots__ = ("_step", "_backend", "_skip", "_pend", "_group", "_decode", "_ids", "_prefix", "_read")

    def __init__(self, tokenizer, skip_special_tokens: bool):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None and DecodeStream is not None:
            self._backend = backend
            self._skip = skip_special_tokens
            self._step = DecodeStream(skip_special_tokens=skip_special_tokens).step
            self._pend: list[int] = []  # ids since the last step that gave text
            self._group: list[int] = []  # the ids of that step's group (a restart's left context)
        else:  # any tokenizer with decode(): re-decode a short window (the prefix / read offsets scheme)
            self._step = None
            self._ids: list[int] = []
            self._prefix = self._read = 0
            try:
                tokenizer.decode([], skip_special_tokens=skip_special_tokens)
                self._decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)
            except TypeError:
                self._decode = tokenizer.decode

    def push(self, ids: list[int]) -> str:
        if self._step is not None:
            if len(ids) == 1:
                return self._step_one(ids[0]) or ""
            return "".join([s for s in map(self._step_one, ids) if s])
        self._ids.extend(ids)
        prefix = self._decode(self._ids[self._prefix:self._read])
        new = self._decode(self._ids[self._prefix:])
        if len(new) > len(prefix) and not new.endswith("�"):
            self._prefix, self._read = self._read, len(self._ids)
            return new[len(prefix):]
        return ""

    def push_each(self, ids: list[int]) -> list[str]:
        """``push`` one token at a time: the text each token adds, in the context of the tokens before it (a word's
        leading space included), "" for a token that completes no character yet (a character's bytes split over
        several tokens arrive with the token that completes it) or a special token that is skipped. The pieces
        concatenate to the stream's text."""
        if self._step is not None:
            return [self._step_one(i) or "" for i in ids]
        return [self.push([i]) for i in ids]

    def _step_one(self, i: int) -> str | None:
        self._pend.append(i)
        try:
            text = self._step(self._backend, i)
        except Exception as e:  # noqa: BLE001 - tokenizers raises a plain Exception
            if not str(e).startswith(_INVALID_PREFIX):
                raise
            self._pend = [i]
            text = self._restart(i)
        if text:
            self._group, self._pend = self._pend, []
        return text

    def _restart(self, i: int) -> str | None:
        """DecodeStream refuses a token after which the text of its window no longer starts with the text it has
        given: byte-fallback pieces whose bytes complete no character turn the earlier bytes of their run into U+FFFD
        as well (a sampled stray continuation byte after a byte token; Nanbeige at temperature 1 over HTTP, round 16).
        The text already sent stays; a new stream starts at this token (vLLM does the same: vllm-project/vllm#17448),
        with the ids of the last step that gave text as its left context: decoders that strip the text's first space
        (sentencepiece's Strip(start=1): Nanbeige) would otherwise glue this token's word to the text before it."""
        if self._group:
            try:
                self._step = DecodeStream(ids=self._group, skip_special_tokens=self._skip).step
                return self._step(self._backend, i)
            except TypeError:  # tokenizers without DecodeStream(ids=...)
                pass
            except Exception as e:  # noqa: BLE001 - this token breaks that context too (a stray byte after it)
                if not str(e).startswith(_INVALID_PREFIX):
                    raise
        self._step = DecodeStream(skip_special_tokens=self._skip).step
        return self._step(self._backend, i)


# a surrogate in a JSON body, escaped or as (invalid) UTF-8, which ``json.loads`` takes
_SURROGATE = re.compile(rb"\\u[dD][89a-fA-F]|\xed[\xa0-\xbf]")


class _Stream:
    """One engine request (one choice of an HTTP request) on the front."""

    __slots__ = ("call", "index", "rid", "budget", "detok", "held", "n_prompt", "n_out", "finish", "owed", "meta",
                 "matched", "engine_done", "text", "ids", "lps", "pieces", "pos", "head", "usage_head", "unsent")

    def __init__(self, call: "_Call", index: int, rid: str, n_prompt: int, budget: int | None = None):
        self.call, self.index, self.rid, self.n_prompt, self.budget = call, index, rid, n_prompt, budget
        self.detok = _Detok(call.server.tokenizer, call.p.skip_special_tokens)
        self.held = ""  # text kept back: it may be the start of a stop string
        self.n_out = 0
        self.finish: str | None = None  # the reason shown to the client
        # ended on the front (a stop string) before the engine ended the request: the stream's end for the client
        # waits for the engine's (``finish`` with the request's counts and loop record; one or two steps)
        self.owed = False
        self.meta: dict = {}
        self.matched: Any = None
        self.engine_done = False
        self.text: list[str] = []
        self.ids: list[int] = []
        self.lps: list[float] = []
        self.pieces: list[str] = []  # each output token's text (logprobs: ``_Detok.push_each``)
        self.pos = 0  # characters of those pieces so far: the next token's text_offset
        self.unsent: list[int] = []  # tokens in no event yet (a stream of ``/generate``: ``_Call.frame``)
        self.head = b""
        self.usage_head = b',"usage":{"prompt_tokens":' + str(n_prompt).encode() + b',"completion_tokens":'

    def _filter(self, text: str, final: bool) -> tuple[str, str | None]:
        """(text that may be shown now, the stop string that ends the stream or None)."""
        buf = self.held + text
        stops = self.call.p.stops
        at, hit = len(buf) + 1, None
        for s in stops:
            i = buf.find(s)
            if i != -1 and i < at:
                at, hit = i, s
        if hit is not None:
            self.held = ""
            return buf[:at], hit
        if final:
            self.held = ""
            return buf, None
        hold = 0
        for s in stops:  # the longest end of buf that starts a stop string
            for k in range(min(len(s) - 1, len(buf)), hold, -1):
                if buf.endswith(s[:k]):
                    hold = k
                    break
        self.held = buf[len(buf) - hold:] if hold else ""
        return (buf[:len(buf) - hold] if hold else buf), None


class _Gone(Exception):
    """The client left before its request was taken in: there is nobody to answer."""


def _closing() -> ApiError:
    return ApiError(503, "the server is shutting down", "server_error")


class _Call:
    """One HTTP request: its streams, and its response in the making."""

    def __init__(self, server: "Server", p: Parsed):
        self.server, self.p = server, p
        self.id = uuid.uuid4().hex
        self.created = int(time.time())
        self.streams: list[_Stream] = []
        self.left = 0  # streams not finished for the client yet
        self.out: list[bytes] = []  # framed events not written yet (stream)
        # ``/generate`` streams with output in no event yet -> the reason of their end, once they have one. Each of their
        # events holds the whole text so far, so one is framed when it can be written (``frame``), for all the steps
        # since the last: framed per step, a client that reads slowly had the square of its output kept for it.
        self.news: dict[_Stream, str | None] = {}
        self.waiter: asyncio.Future | None = None
        self.started = False  # the response's status and headers are sent (stream)
        self.done = False
        self.cancelled = False
        self.error: ApiError | None = None
        kind = p.kind
        self.oid = ("chatcmpl-" if kind == "chat" else "cmpl-") + self.id
        self.keep = not p.stream or kind == "generate"  # keep text / ids for the final object
        if p.stream and kind != "generate":
            obj = "chat.completion.chunk" if kind == "chat" else "text_completion"
            self.prefix = (b'data: {"id":"' + self.oid.encode() + b'","object":"' + obj.encode() + b'","created":'
                           + str(self.created).encode() + b',"model":' + _js(server.model_name) + b',"choices":[{"index":')
            self.null_usage = b',"usage":null' if p.include_usage and not p.continuous_usage else b""

    # ----------------------------------------------------------------- setup
    def open(self) -> list[GenerateRequest]:
        p = self.p
        reqs = []
        for i, ids in enumerate(p.prompts):
            budget = p.budgets[i]  # (each prompt's own: protocol._fit)
            sampling = p.sampling
            if sampling.get("max_new_tokens") != budget:
                sampling = {**sampling, "max_new_tokens": budget}
            for j in range(p.n):
                k = i * p.n + j
                st = _Stream(self, k, f"{self.id}-{k}", len(ids), budget)
                if p.stream and p.kind != "generate":
                    st.head = self.prefix + str(k).encode() + (b',"delta":{' if p.kind == "chat" else b',"text":')
                self.streams.append(st)
                self.server.streams[st.rid] = st
                reqs.append(GenerateRequest(st.rid, ids, sampling, images=p.items[i] if p.items else None))
        self.left = len(self.streams)
        return reqs

    def _wake(self) -> None:
        w = self.waiter
        if w is not None and not w.done():
            self.waiter = None
            w.set_result(None)

    # ------------------------------------------------- engine output -> events
    def feed(self, st: _Stream, ids: list[int], lps: list | None, finish: tuple | None) -> None:
        """A step's output for one stream (called on the event loop, from ``Server._on_step``)."""
        if finish is not None:
            st.engine_done = True
            st.meta = finish[1]
        p = self.p
        if st.finish is not None:  # ended on the front already: late tokens are dropped
            if finish is not None and st.owed and not self.done:
                # a stop string ended it: the engine's end of the request brings its counts and loop record
                st.owed = False
                if p.stream:
                    self._add_event(st, "", [], None, st.finish)
                self._close()
                if p.stream or self.done:
                    self._wake()
            return
        if finish is not None and finish[0] == "error":
            invalid = finish[1].get("kind") == "invalid_request"
            self.fail(ApiError(400 if invalid else 500, finish[1].get("message", "engine error"),
                               "invalid_request_error" if invalid else "server_error"))
            return
        reason = pieces = hit = None
        if not ids:
            text = ""
        elif p.stops or p.logprobs:  # token by token: each token's text, the token that completes a stop string
            pieces = st.detok.push_each(ids)
            text = "".join(pieces)
        else:
            text = st.detok.push(ids)
        if p.stops:
            if pieces is None:
                text, hit = st._filter(text, finish is not None)
            else:
                shown = []
                for k, piece in enumerate(pieces):
                    s, hit = st._filter(piece, finish is not None and k == len(pieces) - 1)
                    shown.append(s)
                    if hit is not None:  # the output ends with the token that completes the stop string
                        ids, pieces = ids[:k + 1], pieces[:k + 1]
                        if lps:
                            lps = lps[:k + 1]
                        break
                text = "".join(shown)
            if hit is not None:
                reason, st.matched = "stop", hit
                if finish is None:
                    self.server.engine.abort([st.rid])
        st.n_out += len(ids)
        if reason is None and finish is not None:
            reason = finish[0]
            if reason == "stop" and ids:
                st.matched = ids[-1]
        offset = st.pos
        if pieces is not None:
            st.pos += sum(map(len, pieces))
        if self.keep:
            if text:
                st.text.append(text)
            st.ids.extend(ids)
            if lps:
                st.lps.extend(lps)
                st.pieces.extend(pieces)
        closing = reason is not None and st.engine_done
        if reason is not None:
            st.finish = reason
            st.owed = not closing
        if p.stream:
            self._add_event(st, text, ids, lps, reason if closing else None, pieces, offset)
        if closing:
            self._close()
        if p.stream or self.done:
            self._wake()

    def _add_event(self, st: _Stream, text: str, ids: list[int], lps: list | None, reason: str | None,
                   pieces: list[str] | None = None, offset: int = 0) -> None:
        if self.p.kind == "generate":
            st.unsent.extend(ids)
            self.news[st] = reason
        else:
            self.out.append(self._event(st, text, ids, lps, reason, pieces, offset))

    def frame(self) -> None:
        """The events of what the ``/generate`` streams have since their last ones."""
        for st, reason in self.news.items():
            self.out.append(self._event(st, "", st.unsent, None, reason))
            st.unsent = []
        self.news.clear()

    def _close(self) -> None:
        """One stream has ended for the client."""
        p = self.p
        self.left -= 1
        if self.left == 0:
            if p.stream and p.include_usage and p.kind != "generate":
                self.out.append(self._usage_event())
            self.done = True

    def fail(self, err: ApiError) -> None:
        """The request cannot be answered: every stream ends, the handler reports ``err``."""
        if self.done:
            return
        self.error = err
        rids = [st.rid for st in self.streams if not st.engine_done and st.finish is None]
        for st in self.streams:
            if st.finish is None:
                st.finish = "error"
        self.left = 0
        self.done = True
        if rids:
            self.server.engine.abort(rids)
        self._wake()

    def cancel(self) -> None:
        """The client went away."""
        if self.done:
            return
        self.cancelled = True
        rids = [st.rid for st in self.streams if not st.engine_done and st.finish is None]
        for st in self.streams:
            if st.finish is None:
                st.finish = "abort"
        self.left = 0
        self.done = True
        if rids:
            self.server.engine.abort(rids)
        self._wake()

    # ---------------------------------------------------------------- framing
    def _total_usage(self) -> dict:
        p = self.p
        n_prompt = sum(len(ids) for ids in p.prompts)  # a prompt counts once, whatever n
        # ... and so do its cached tokens: what the prompt found in the prefix cache, the least any of its samples
        # found (the others reuse the KV that one computed: no cache hit of the prompt's, and summed over n samples
        # it could exceed prompt_tokens)
        n, streams = p.n, self.streams
        cached = sum(min(st.meta.get("cached_tokens", 0) for st in streams[i:i + n]) for i in range(0, len(streams), n))
        n_out = sum(st.n_out for st in streams)
        return {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out,
                "prompt_tokens_details": {"cached_tokens": cached}}

    def _usage_event(self) -> bytes:
        obj = "chat.completion.chunk" if self.p.kind == "chat" else "text_completion"
        return b"data: " + _dump({"id": self.oid, "object": obj, "created": self.created, "model": self.server.model_name,
                                  "choices": [], "usage": self._total_usage()}) + b"\n\n"

    def _logprobs(self, pieces: list[str], lps: list, offset: int = 0) -> dict:
        """``pieces``: each token's text as the detokenizer gave it (``_Detok.push_each``), so the tokens concatenate
        to the text; ``offset``: the first token's position in the choice's text."""
        if self.p.kind == "chat":
            return {"content": [{"token": s, "logprob": lp, "bytes": list(s.encode()), "top_logprobs": []}
                                for s, lp in zip(pieces, lps)]}
        offsets, pos = [], offset
        for s in pieces:
            offsets.append(pos)
            pos += len(s)
        return {"tokens": list(pieces), "token_logprobs": list(lps), "top_logprobs": None, "text_offset": offsets}

    def _event(self, st: _Stream, text: str, ids: list[int], lps: list | None, reason: str | None,
               pieces: list[str] | None = None, offset: int = 0) -> bytes:
        p = self.p
        if p.kind == "generate":
            meta = self._native_meta(st, reason)
            return b"data: " + _dump({"text": "".join(st.text), "output_ids": ids, "meta_info": meta}) + b"\n\n"
        if p.kind == "chat":
            body = (b'"content":' + _js(text) + b"}") if (text or reason is None) else b"}"
        else:
            body = _js(text)
        if lps:
            body += b',"logprobs":' + _dump(self._logprobs(pieces, lps, offset))
        else:
            body += b',"logprobs":null'
        body += b',"finish_reason":' + (b"null" if reason is None else _js(reason))
        if st.matched is not None and reason == "stop":
            body += b',"stop_reason":' + _dump(st.matched)
        body += b"}]"
        if p.continuous_usage:
            body += (st.usage_head + str(st.n_out).encode() + b',"total_tokens":' + str(st.n_prompt + st.n_out).encode()
                     + b"}")
        else:
            body += self.null_usage
        return st.head + body + b"}\n\n"

    def _native_meta(self, st: _Stream, reason: str | None) -> dict:
        meta = {"id": st.rid, "prompt_tokens": st.n_prompt, "completion_tokens": st.n_out,
                "cached_tokens": st.meta.get("cached_tokens", 0), "finish_reason": None}
        if reason is not None:
            fr: dict = {"type": reason}
            if reason == "stop" and st.matched is not None:
                fr["matched"] = st.matched
            elif reason == "length":
                fr["length"] = st.budget
            meta["finish_reason"] = fr
            for k in ("loop_schedule", "spec_verify_steps", "spec_accepted_tokens"):
                if k in st.meta:
                    meta[k] = st.meta[k]
        if self.p.logprobs:
            meta["output_token_logprobs"] = list(st.lps)
        return meta

    def result(self) -> Any:
        """The response object of a request without ``stream``."""
        p, model = self.p, self.server.model_name
        if p.kind == "generate":
            outs = [{"text": "".join(st.text), "output_ids": st.ids, "meta_info": self._native_meta(st, st.finish)}
                    for st in self.streams]
            return outs[0] if p.single else outs
        choices = []
        for st in self.streams:
            text = "".join(st.text)
            c: dict = {"index": st.index}
            if p.kind == "chat":
                c["message"] = {"role": "assistant", "content": text}
            else:
                c["text"] = text
            c["logprobs"] = self._logprobs(st.pieces, st.lps) if p.logprobs else None
            c["finish_reason"] = st.finish
            if st.matched is not None and st.finish == "stop":
                c["stop_reason"] = st.matched
            # each choice's own record: with num_loops="auto" the prompts of one request may run at different depths
            c["loop_schedule"] = st.meta.get("loop_schedule")
            choices.append(c)
        # the top level's: the record every choice shares, else null
        loops = choices[0]["loop_schedule"] if all(c["loop_schedule"] == choices[0]["loop_schedule"]
                                                   for c in choices) else None
        return {"id": self.oid, "object": "chat.completion" if p.kind == "chat" else "text_completion",
                "created": self.created, "model": model, "choices": choices, "usage": self._total_usage(),
                "loop_schedule": loops}

    def role_events(self) -> bytes:
        """Chat streams open with the assistant's role, as OpenAI's do."""
        tail = b',"logprobs":null,"finish_reason":null}]' + self.null_usage + b"}\n\n"
        return b"".join(st.head + b'"role":"assistant","content":""}' + tail for st in self.streams)


class Server:
    """The ASGI application. ``engine``: an ``EngineLoop`` or a ``RemoteEngine`` (started here if
    it is not running)."""

    def __init__(self, engine: EngineLoop | RemoteEngine, tokenizer, http_args: HttpArgs | None = None, model_path: str | None = None,
                 server_args: Any = None):
        self.engine = engine
        self.tokenizer = tokenizer
        # What ``chat_template_kwargs`` may not set: ``apply_chat_template``'s own arguments (``truncation`` would cut the
        # prompt), all but those it hands to the template.
        apply = getattr(tokenizer, "apply_chat_template", None)
        own = inspect.signature(apply).parameters.values() if apply is not None else ()
        self._not_the_templates = ({"messages", "add_generation_prompt"} | {p.name for p in own if p.kind is not p.VAR_KEYWORD}) \
            - {"tools", "documents", "continue_final_message"}
        self.args = http_args or HttpArgs()
        self.server_args = server_args
        self.model_path = model_path or getattr(server_args, "model_path", None) or "model"
        self.model_name = self.args.served_model_name or os.path.basename(os.path.normpath(self.model_path))
        self.streams: dict[str, _Stream] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.limits: Limits | None = None
        self.default_stop_ids: list[int] = []
        self.closing = False
        self._watchdog = None
        self._gc = GcWatch.get()
        self.started = time.time()
        self.http = dict(requests=0, refused_429=0, errors_4xx=0, errors_5xx=0, disconnects=0,
                         front_longest_lag_seconds=0.0, front_steps=0, front_handover_seconds=0.0)
        self._pool = None  # the REQUEST_THREADS (made on first use)
        self.chat_template = None
        if self.args.chat_template:
            with open(self.args.chat_template) as f:
                self.chat_template = f.read()
        self.routes = {
            "/v1/chat/completions": ("POST", self._chat),
            "/v1/completions": ("POST", self._completions),
            "/generate": ("POST", self._native),
            "/v1/models": ("GET", self._models),
            "/health": ("GET", self._health),
            "/get_model_info": ("GET", self._model_info),
            "/get_server_info": ("GET", self._server_info),
            "/metrics": ("GET", self._metrics),
        }

    # -------------------------------------------------------------- lifecycle
    async def startup(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.engine.sink = self._sink
        if self.engine._thread is None:
            self.engine.start()
        # an engine that dies (its process, or its loop) must not leave requests waiting forever
        self._watchdog = asyncio.ensure_future(self._watch_engine())

    async def shutdown(self) -> None:
        self.closing = True
        if self._pool is not None:
            self._pool.shutdown(wait=False)
        if self._watchdog is not None:
            self._watchdog.cancel()
        for st in list(self.streams.values()):
            st.call.fail(_closing())
        await asyncio.get_running_loop().run_in_executor(None, self.engine.shutdown)

    async def _watch_engine(self) -> None:
        clock = time.perf_counter
        while not self.closing:
            t = clock()
            await asyncio.sleep(0.5)
            # how late this timer fires: the longest time something kept the event loop busy
            lag = clock() - t - 0.5
            if lag > self.http["front_longest_lag_seconds"]:
                self.http["front_longest_lag_seconds"] = lag
            if self.engine.error is not None and self.streams:
                err = ApiError(500, f"the engine is down: {self.engine.error}", "server_error")
                for st in list(self.streams.values()):
                    st.call.fail(err)
                self.streams.clear()

    def _sink(self, batch: list) -> None:  # the engine's thread, or the thread that reads the engine's pipe
        self.loop.call_soon_threadsafe(self._on_step, batch, time.perf_counter())

    def _on_step(self, batch: list, handed: float | None = None) -> None:
        """One scheduler step's outputs: detokenize and frame them for their streams."""
        if handed is not None:  # how long the step waited for the event loop
            http = self.http
            http["front_steps"] += 1
            http["front_handover_seconds"] += time.perf_counter() - handed
        streams = self.streams
        for rid, ids, lps, finish in batch:
            st = streams.get(rid)
            if st is None:
                continue
            if finish is not None:
                del streams[rid]
            try:
                st.call.feed(st, ids, lps, finish)
            except Exception as e:  # noqa: BLE001 - one request's failure must not starve the step's other streams
                logger.exception("request %s failed on the front", rid)
                st.call.fail(ApiError(500, f"internal error: {type(e).__name__}: {e}", "server_error"))

    def _ready(self) -> Limits:
        e = self.engine
        if self.closing:
            raise _closing()
        if e.error is not None:
            raise ApiError(503, f"the engine is down: {type(e.error).__name__}: {e.error}", "server_error")
        if not e.ready.is_set():
            raise ApiError(503, "the engine is starting (loading weights, capturing CUDA graphs)", "server_error",
                           code="starting")
        if self.limits is None:
            i = e.info
            self.limits = Limits(i["max_context_len"], i["default_loops"], i["max_loops"], tuple(i["trained_loops"]),
                                 i["kv_policy"], i["allow_untrained_loop_config"], i["vocab_size"], i.get("image"),
                                 auto_depth=i.get("depth_head") is not None,
                                 input_vocab_size=i.get("input_vocab_size", i["vocab_size"]))
            known = set(i["eos_token_ids"])
            self.default_stop_ids = sorted(set(self._model_eos_ids()) - known)
            if self.args.max_queued_requests is None:
                self.args.max_queued_requests = 16 * i["max_running_requests"]
        return self.limits

    def _model_eos_ids(self) -> list[int]:
        """End-of-turn ids the checkpoint declares beside config.json's (generation_config.json,
        the tokenizer's eos token): the engine was built without the tokenizer."""
        ids: set[int] = set()

        def add(v):
            if isinstance(v, int) and not isinstance(v, bool):
                ids.add(v)
            elif isinstance(v, (list, tuple)):
                ids.update(int(x) for x in v if isinstance(x, int))

        for name in ("generation_config.json", "config.json"):
            path = os.path.join(self.model_path, name)
            if os.path.isfile(path):
                with open(path) as f:
                    cfg = json.load(f)
                add(cfg.get("eos_token_id"))
                add((cfg.get("text_config") or {}).get("eos_token_id"))
        add(getattr(self.tokenizer, "eos_token_id", None))
        return sorted(ids)

    # ------------------------------------------------------------- tokenizing
    def _encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        tok = self.tokenizer
        try:
            return list(tok.encode(text, add_special_tokens=add_special_tokens))
        except TypeError:
            return list(tok.encode(text))

    def _render_chat(self, messages: list[dict], add_generation_prompt: bool, kwargs: dict) -> list[int]:
        tok = self.tokenizer
        template = self.chat_template or getattr(tok, "chat_template", None)
        if not template:
            raise ApiError(400, "this checkpoint's tokenizer has no chat template: start the server with "
                           "--chat-template FILE, or use /v1/completions", code="no_chat_template")
        if refused := sorted(set(kwargs) & self._not_the_templates):
            raise bad(f"'chat_template_kwargs' must not set {refused[0]!r}", "chat_template_kwargs")
        try:
            if hasattr(tok, "apply_chat_template"):
                extra = {"chat_template": self.chat_template} if self.chat_template else {}
                ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt,
                                              return_dict=False, **extra, **kwargs)
                return list(ids)
            from jinja2.sandbox import ImmutableSandboxedEnvironment

            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            text = env.from_string(template).render(messages=messages, add_generation_prompt=add_generation_prompt,
                                                    **kwargs)
            return self._encode(text, False)
        except ApiError:
            raise
        except Exception as e:  # noqa: BLE001 - a template that rejects the conversation
            raise bad(f"the chat template rejected the messages: {type(e).__name__}: {e}", "messages") from None

    # ------------------------------------------------------------------- ASGI
    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    try:
                        await self.startup()
                        await send({"type": "lifespan.startup.complete"})
                    except Exception as e:  # noqa: BLE001
                        await send({"type": "lifespan.startup.failed", "message": str(e)})
                        return
                elif msg["type"] == "lifespan.shutdown":
                    await self.shutdown()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        self.http["requests"] += 1
        route = self.routes.get(scope["path"])
        try:
            if route is None:
                raise ApiError(404, f"no such endpoint: {scope['path']}", code="not_found")
            if scope["method"] != route[0]:
                raise ApiError(405, f"{scope['path']} takes {route[0]}", code="method_not_allowed")
            if self.args.api_key and scope["path"] != "/health":
                auth = dict(scope.get("headers") or []).get(b"authorization", b"").decode("latin-1")
                if auth != f"Bearer {self.args.api_key}":
                    raise ApiError(401, "missing or wrong API key (Authorization: Bearer ...)", "authentication_error",
                                   code="invalid_api_key")
            await route[1](scope, receive, send)
        except _Gone:
            self.http["disconnects"] += 1
        except ApiError as e:
            await self._send_error(send, e)

    async def _send_error(self, send, e: ApiError) -> None:
        key = "refused_429" if e.status == 429 else "errors_4xx" if e.status < 500 else "errors_5xx"
        self.http[key] += 1
        headers = [(b"retry-after", b"1")] if e.status in (429, 503) else []
        await self._send_json(send, e.payload(), e.status, headers)

    @staticmethod
    async def _send_json(send, obj: Any, status: int = 200, headers: list | None = None) -> None:
        body = obj if isinstance(obj, bytes) else _dump(obj)
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                                *(headers or [])]})
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    async def _read_json(receive) -> tuple[dict, int]:
        """(a request's body, its bytes)"""
        chunks, size = [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                raise _Gone
            chunks.append(msg.get("body", b""))
            size += len(chunks[-1])
            if size > MAX_BODY_BYTES:
                raise ApiError(413, f"the request body is larger than {MAX_BODY_BYTES} bytes")
            if not msg.get("more_body"):
                break
        raw = b"".join(chunks)
        try:
            body = json.loads(raw)
            # (a pair is one character by now, half of one is no text: nothing can encode it. A NUL: UTF-16 or UTF-32)
            if b"\0" in raw or _SURROGATE.search(raw):
                json.dumps(body, ensure_ascii=False).encode()
        except UnicodeEncodeError:
            raise bad("the request body holds half of a surrogate pair, which is no character") from None
        except (ValueError, RecursionError) as e:
            raise bad(f"the request body is not valid JSON: {e}") from None
        if not isinstance(body, dict):
            raise bad("the request body must be a JSON object")
        return body, size

    # ------------------------------------------------------------- generation
    async def _chat(self, scope, receive, send) -> None:
        p = await self._parse(receive, parse_chat, self._render_chat)
        await self._decode_images(p, receive)
        await self._run(p, receive, send)

    async def _completions(self, scope, receive, send) -> None:
        await self._run(await self._parse(receive, parse_completion, self._encode), receive, send)

    async def _native(self, scope, receive, send) -> None:
        p = await self._parse(receive, parse_generate, self._encode)
        await self._decode_images(p, receive)
        await self._run(p, receive, send)

    async def _parse(self, receive, parse, encode) -> Parsed:
        """Read a request and ``parse`` it, which tokenizes its prompts: a long one on a request thread, since every stream
        of the server stands still while the event loop tokenizes (1 MB of text: 0.5 s)."""
        body, size = await self._read_json(receive)
        lim = self._ready()
        if size <= LOOP_PARSE_BYTES:
            return parse(body, lim, encode)
        return (await self._on_threads([(parse, body, lim, encode)], receive))[0]

    async def _on_threads(self, calls: list[tuple], receive) -> list:
        """The results of ``calls`` (function, arguments), made on the request threads. What still waits for a thread when the
        client leaves is not run: clients that gave up would keep the threads from those behind them."""
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(REQUEST_THREADS, thread_name_prefix="request")
        loop = asyncio.get_running_loop()
        work = asyncio.gather(*(loop.run_in_executor(self._pool, *c) for c in calls))
        work.add_done_callback(lambda f: f.cancelled() or f.exception())  # (retrieved: nobody may wait for it any more)
        gone = asyncio.ensure_future(receive())  # (the body is read: ends when the client disconnects)
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                raise _Gone
            out = work.result()
        except asyncio.CancelledError:  # (uvicorn, once the graceful time is up: see ``_run``)
            raise _closing() from None
        finally:
            gone.cancel()
            work.cancel()
        self._ready()  # (the engine may have gone meanwhile)
        return out

    async def _decode_images(self, p: Parsed, receive) -> None:
        """Decode a request's images on the request threads, then expand its prompts' placeholders
        (``attach_images``)."""
        if not p.images:
            return
        from simpleloop.multimodal import ImageError, ImageSpec, make_item

        lim = self._ready()
        spec = ImageSpec(**lim.image)
        paths = self.args.allowed_local_media_path or False
        try:
            items = iter(await self._on_threads([(make_item, src, spec, paths) for srcs in p.images for src in srcs], receive))
        except ImageError as e:
            raise bad(str(e), p.image_param) from None
        attach_images(p, [[next(items) for _ in srcs] for srcs in p.images], lim)

    async def _run(self, p: Parsed, receive, send) -> None:
        if p.model is not None and p.model != self.model_name:
            raise ApiError(404, f"the model {p.model!r} is not served here (this server serves {self.model_name!r})",
                           param="model", code="model_not_found")
        info = self.engine.info
        new = len(p.prompts) * p.n
        most = info["max_running_requests"] + self.args.max_queued_requests
        if new > most:  # (a 429 would have the client try again for ever)
            raise bad(f"the request asks for {new} samples; this server takes at most {most} at once "
                      f"(max_running_requests + max_queued_requests)", "n")
        room = most - len(self.streams)
        if new > room:
            raise ApiError(429, f"the server is at capacity: {len(self.streams)} requests are running or queued "
                           f"(max_running_requests={info['max_running_requests']}, "
                           f"max_queued_requests={self.args.max_queued_requests})", "rate_limit_error", code="queue_full")
        if self.default_stop_ids and not p.sampling.get("ignore_eos"):
            p.sampling["stop_token_ids"] = sorted({*p.sampling.get("stop_token_ids", ()), *self.default_stop_ids})
        call = _Call(self, p)
        self.engine.submit(call.open())
        watcher = asyncio.ensure_future(self._watch(receive, call))
        try:
            respond = self._stream if p.stream else self._unary
            try:
                await respond(call, send)
            except asyncio.CancelledError:
                # (uvicorn cancels the handlers that still run when the graceful time is up, then tells the app to shut
                # down: the client gets the end ``shutdown`` gives the others)
                call.fail(_closing())
                await respond(call, send)
        finally:
            watcher.cancel()
            call.cancel()  # a handler that ends early (an exception, a cancelled task) leaves nothing running

    async def _watch(self, receive, call: _Call) -> None:
        """Ends when the client disconnects (or when the response is complete: cancelled)."""
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                if not call.done:
                    self.http["disconnects"] += 1
                    call.cancel()
                return

    async def _unary(self, call: _Call, send) -> None:
        if not call.done:
            call.waiter = fut = self.loop.create_future()
            await fut
        if call.cancelled:
            return
        if call.error is not None:
            raise call.error
        await self._send_json(send, call.result())

    async def _stream(self, call: _Call, send) -> None:
        out = call.out
        if not call.started:  # (else: called again to end the stream, see ``_run``)
            await send({"type": "http.response.start", "status": 200, "headers": _SSE_HEADERS})
            call.started = True
            if call.p.kind == "chat":
                out.insert(0, call.role_events())
        while True:
            if not out and not call.news and not call.done:
                call.waiter = fut = self.loop.create_future()
                await fut
            if call.cancelled:
                return
            call.frame()
            n, data = len(out), b"".join(out)
            final = call.done
            if final:
                if call.error is not None:
                    data += b"data: " + _dump(call.error.payload()) + b"\n\n"
                data += _DONE
            await send({"type": "http.response.body", "body": data, "more_body": not final})
            del out[:n]  # (once sent: a cancelled ``send``, waiting for a slow reader, has written nothing)
            if final:
                return

    # ------------------------------------------------------------------- info
    async def _health(self, scope, receive, send) -> None:
        e = self.engine
        if self.closing or e.error is not None or not e.alive:
            status, state = 503, "shutting down" if self.closing else "down"
        elif not e.ready.is_set():
            status, state = 503, "starting"
        else:
            status, state = 200, "ok"
        await self._send_json(send, {"status": state}, status)

    async def _models(self, scope, receive, send) -> None:
        lim = self._ready()
        await self._send_json(send, {"object": "list", "data": [{
            "id": self.model_name, "object": "model", "created": int(self.started), "owned_by": "simpleloop",
            "root": self.model_path, "max_model_len": lim.max_context_len}]})

    async def _model_info(self, scope, receive, send) -> None:
        self._ready()
        i = self.engine.info
        await self._send_json(send, {
            "model_path": self.model_path, "served_model_name": self.model_name, "is_generation": True,
            "model_class": i["model_class"], "max_context_len": i["max_context_len"], "vocab_size": i["vocab_size"],
            "loops": {"default": "auto" if (i.get("depth_head") or {}).get("default") else i["default_loops"],
                      "max": i["max_loops"], "trained": i["trained_loops"],
                      **({"depth_head": i["depth_head"]} if i.get("depth_head") else {})},
            "kv_policy": i["kv_policy"], "eos_token_ids": sorted({*i["eos_token_ids"], *self.default_stop_ids}),
            "has_chat_template": bool(self.chat_template or getattr(self.tokenizer, "chat_template", None))})

    async def _server_info(self, scope, receive, send) -> None:
        self._ready()
        args = dataclasses.asdict(self.server_args) if dataclasses.is_dataclass(self.server_args) else {}
        http = {**dataclasses.asdict(self.args), "api_key": None if not self.args.api_key else "***"}
        await self._send_json(send, {"server_args": args, "http_args": http, "engine": self.engine.info,
                                     "stats": self.engine.stats(),
                                     "http": {**self.http, "open_streams": len(self.streams),
                                              "front_cpu_seconds": time.thread_time(),
                                              "front_gc_seconds": self._gc.seconds,
                                              "front_gc_longest_pause_seconds": self._gc.longest,
                                              "front_gc_frozen_objects": self._gc.frozen,
                                              "front_gc_startup_collect_seconds":
                                                  round(self._gc.startup_collect_seconds, 4)}})

    async def _metrics(self, scope, receive, send) -> None:
        s = {**self.engine.stats(), **{f"http_{k}": v for k, v in self.http.items()}, "open_streams": len(self.streams)}
        s["http_front_cpu_seconds"] = time.thread_time()
        s["http_front_gc_seconds"] = self._gc.seconds
        s["http_front_gc_longest_pause_seconds"] = self._gc.longest
        gauges = {"running", "waiting", "kv_free_tokens", "kv_cached_tokens", "uptime_seconds", "open_streams",
                  "gc_longest_pause_seconds", "http_front_gc_longest_pause_seconds", "longest_step_seconds",
                  "longest_step_at", "longest_handover_seconds", "http_front_longest_lag_seconds",
                  "pipe_longest_delay_seconds"}
        lines = []
        for k, v in s.items():
            name = f"simpleloop_{k}" if k in gauges else f"simpleloop_{k}_total"
            lines.append(f"# TYPE {name} {'gauge' if k in gauges else 'counter'}\n{name} {v}\n")
        body = "".join(lines).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/plain; version=0.0.4"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def serve(server_args, http_args: HttpArgs | None = None) -> None:
    """Start the engine (a process of its own, or a thread) and serve until interrupted
    (``launch_server``'s body)."""
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        raise SystemExit("the HTTP server needs uvicorn: pip install 'simpleloop[server]'") from e
    from simpleloop.entrypoints.engine import Engine
    from simpleloop.utils.hf_config import resolve_model_path
    from simpleloop.utils.tokenizer import load_tokenizer

    http_args = http_args or HttpArgs()
    logging.basicConfig(level=http_args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model_dir = resolve_model_path(server_args.model_path)
    tokenizer = load_tokenizer(resolve_model_path(server_args.tokenizer_path))
    # the front tokenizes: the engine does not need a tokenizer of its own
    engine_args = dataclasses.replace(server_args, skip_tokenizer_init=True)
    engine_args._explicit = getattr(server_args, "_explicit", None)  # (the launcher's flags: tuning/tuned.py)
    if http_args.engine_process:
        engine = RemoteEngine(engine_args, burst_queue=http_args.burst_queue, log_level=http_args.log_level,
                              gc_freeze=http_args.gc_freeze)
    else:  # the engine's thread freezes the whole process once the engine is built
        engine = EngineLoop(lambda: Engine(engine_args), burst_queue=http_args.burst_queue, gc_freeze=http_args.gc_freeze)
    app = Server(engine, tokenizer, http_args, model_path=model_dir, server_args=server_args)
    kw: dict = {}
    try:
        import uvloop  # noqa: F401

        kw["loop"] = "uvloop"
    except ImportError:
        pass
    try:
        import httptools  # noqa: F401

        kw["http"] = "httptools"
    except ImportError:
        pass
    config = uvicorn.Config(app, host=http_args.host, port=http_args.port, log_level=http_args.log_level,
                            access_log=False, timeout_keep_alive=http_args.timeout_keep_alive,
                            timeout_graceful_shutdown=http_args.timeout_graceful_shutdown, lifespan="on", **kw)
    if http_args.gc_freeze and http_args.engine_process:  # this process holds the front only
        GcWatch.get().freeze()
    uvicorn.Server(config).run()
