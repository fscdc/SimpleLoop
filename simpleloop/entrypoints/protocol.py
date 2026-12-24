"""Request validation for the HTTP server: OpenAI's chat / completions bodies and the native
``/generate`` body, checked field by field.

The rule: a field the engine implements is validated and used; a field it does not implement
is refused with a 400 that names it, unless it carries the value that means "off" (``null``,
or the neutral value listed in ``_NEUTRAL``). Nothing is accepted and then ignored, except
``user``, which is an identifier and changes no output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# Fields that are refused unless absent, null or one of these neutral values.
_NEUTRAL: dict[str, tuple] = {
    "frequency_penalty": (0, 0.0),
    "presence_penalty": (0, 0.0),
    "repetition_penalty": (1, 1.0),
    "logit_bias": ({},),
    "seed": (),
    "echo": (False,),
    "suffix": ("",),
    "tools": ([],),
    "tool_choice": ("none", "auto"),
    "functions": ([],),
    "function_call": ("none", "auto"),
    "parallel_tool_calls": (True, False),
    "response_format": ({"type": "text"},),
    "top_logprobs": (0,),
    "min_tokens": (0,),
    "store": (False,),
    "modalities": (["text"],),
}
_REFUSED_WHY = {
    "seed": "sampling uses the server's seed (--seed); a per-request seed is not implemented",
    "top_logprobs": "the engine returns the sampled token's log-probability only (logprobs without alternatives)",
    "echo": "echoing the prompt is not implemented",
    "response_format": "constrained output is not implemented",
    "tools": "tool calling is not implemented",
    "functions": "tool calling is not implemented",
}
MAX_N = 128
MAX_STOPS = 16


class ApiError(Exception):
    """An error answered in OpenAI's shape: {"error": {"message", "type", "param", "code"}}."""

    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", param: str | None = None,
                 code: str | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.param, self.code = status, message, type_, param, code

    def payload(self) -> dict:
        return {"error": {"message": self.message, "type": self.type, "param": self.param, "code": self.code}}


def bad(message: str, param: str | None = None) -> ApiError:
    return ApiError(400, message, param=param)


@dataclass
class Limits:
    """What the front needs to know about the engine to validate a request (``EngineLoop.info``)."""

    max_context_len: int
    default_loops: int
    max_loops: int
    trained_loops: tuple[int, int]
    kv_policy: str
    allow_untrained: bool = False
    vocab_size: int = 0  # the logits' width: the ids the model can output (stop_token_ids)
    # a model that takes images: its ``ImageSpec`` fields (cell, image_token_id, hidden_size); None: text only
    image: dict | None = None
    # the engine has a depth head: requests may ask for num_loops="auto"
    auto_depth: bool = False
    # the input embedding's rows: the ids a prompt may hold (more than vocab_size when a checkpoint keeps special and
    # image tokens past the logits' width: Inkling 2 Mini); 0: not checked
    input_vocab_size: int = 0


@dataclass
class Parsed:
    """One validated HTTP request: ``prompts`` x ``n`` engine requests."""

    kind: str  # "chat" | "completion" | "generate"
    prompts: list[list[int]]  # token ids, one list per prompt
    sampling: dict  # SamplingParams fields shared by every engine request (without n)
    n: int = 1
    stream: bool = False
    include_usage: bool = False
    continuous_usage: bool = False
    stops: list[str] = field(default_factory=list)
    skip_special_tokens: bool = True
    logprobs: bool = False
    single: bool = True  # native /generate: one result object, not a list
    model: str | None = None
    # image inputs: the sources of each prompt's images (``images``, one list per prompt, None without
    # images), replaced by their decoded items (``items``) before the request runs (``attach_images``)
    images: list | None = None
    items: list | None = None
    image_param: str = "messages"
    # each prompt's output budget (``_fit``): the request's max_new_tokens, cut to what the context leaves that prompt
    budgets: list[int] = field(default_factory=list)


def _typed(body: dict, key: str, types, what: str, allow_bool: bool = False):
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) and not allow_bool and bool not in (types if isinstance(types, tuple) else (types,)):
        raise bad(f"'{key}' must be {what}", key)
    if not isinstance(v, types):
        raise bad(f"'{key}' must be {what}", key)
    return v


def _number(body: dict, key: str, lo: float | None = None, hi: float | None = None, lo_open: bool = False):
    v = _typed(body, key, (int, float), "a number")
    if v is None:
        return None
    try:
        v = float(v)
    except OverflowError:  # (an integer past the largest float)
        raise bad(f"'{key}' is too large", key) from None
    if not math.isfinite(v):
        raise bad(f"'{key}' must be a finite number, got {v}", key)
    if (lo is not None and (v < lo or (lo_open and v == lo))) or (hi is not None and v > hi):
        rng = f"{'(' if lo_open else '['}{lo}, {hi if hi is not None else 'inf'}{']' if hi is not None else ')'}"
        raise bad(f"'{key}' must lie in {rng}, got {v}", key)
    return v


def _integer(body: dict, key: str, lo: int | None = None, hi: int | None = None):
    v = _typed(body, key, int, "an integer")
    if v is None:
        return None
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise bad(f"'{key}' must lie in [{lo}, {hi if hi is not None else 'inf'}], got {v}", key)
    return v


def _boolean(body: dict, key: str, default: bool = False) -> bool:
    v = body.get(key)
    if v is None:
        return default
    if not isinstance(v, bool):
        raise bad(f"'{key}' must be true or false", key)
    return v


def _refuse_unimplemented(body: dict, known: set[str], where: str) -> None:
    for key, v in body.items():
        if key in known or v is None:
            continue
        if key in _NEUTRAL:
            if any(type(v) is type(x) and v == x for x in _NEUTRAL[key]) or (
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    and any(isinstance(x, (int, float)) and not isinstance(x, bool) and v == x for x in _NEUTRAL[key])):
                continue
            why = _REFUSED_WHY.get(key, "it is not implemented by this engine")
            raise bad(f"'{key}' is not supported: {why}", key)
        raise bad(f"'{key}' is not a field {where} of this server accepts", key)


def _stops(v: Any, key: str = "stop") -> list[str]:
    if v is None:
        return []
    items = [v] if isinstance(v, str) else v
    if not isinstance(items, list) or not all(isinstance(s, str) for s in items):
        raise bad(f"'{key}' must be a string or a list of strings", key)
    if len(items) > MAX_STOPS:
        raise bad(f"'{key}' takes at most {MAX_STOPS} strings", key)
    if any(not s for s in items):
        raise bad(f"'{key}' must not contain an empty string", key)
    return list(dict.fromkeys(items))


def _token_ids(v: Any, key: str, vocab: int) -> list[int]:
    # checked without a Python-level loop: a burst of long token prompts is the front's
    # largest piece of work per request (types: ints, and bool is not int here)
    if not isinstance(v, list) or (v and set(map(type, v)) != {int}):
        raise bad(f"'{key}' must be a list of token ids", key)
    if vocab and v and (min(v) < 0 or max(v) >= vocab):
        raise bad(f"'{key}' holds a token id outside [0, {vocab})", key)
    return v


def _tokenized(prompts: list[list[int]], lim: Limits, key: str) -> list[list[int]]:
    """The ids the server's tokenizer (or chat template) produced, checked as ids a client sends are: a tokenizer that
    does not match the checkpoint (``--tokenizer-path``, added tokens past the embedding's rows) gives ids past the
    embedding table, which the lookup would read beyond (its GPU path does not check bounds)."""
    vocab = lim.input_vocab_size
    for ids in prompts:
        if vocab and ids and (min(ids) < 0 or max(ids) >= vocab):
            i = min(ids) if min(ids) < 0 else max(ids)
            raise bad(f"'{key}' tokenizes to token id {i}, outside the model's input vocabulary [0, {vocab}): the "
                      "server's tokenizer does not match the checkpoint", key)
    return prompts


def sampling_fields(body: dict, lim: Limits, max_key: str | None, default_max: int | None) -> tuple[dict, dict]:
    """The sampling fields shared by all three request shapes: (SamplingParams fields, the
    front's own: stop strings, skip_special_tokens). ``max_key`` names the body's field
    for the output budget (the caller resolved aliases); None: ``max_new_tokens``."""
    sp: dict = {}
    key = max_key or "max_new_tokens"
    budget = _integer(body, key, 1)
    if budget is None:
        budget = default_max
    if budget is not None:
        sp["max_new_tokens"] = budget
    t = _number(body, "temperature", 0.0)
    if t is not None:
        sp["temperature"] = t
    v = _number(body, "top_p", 0.0, 1.0, lo_open=True)
    if v is not None:
        sp["top_p"] = v
    v = _integer(body, "top_k")
    if v is not None:
        sp["top_k"] = v
    v = _number(body, "min_p", 0.0, 1.0)
    if v is not None:
        sp["min_p"] = v
    if body.get("stop_token_ids") is not None:
        sp["stop_token_ids"] = _token_ids(body["stop_token_ids"], "stop_token_ids", lim.vocab_size)
    if _boolean(body, "ignore_eos"):
        sp["ignore_eos"] = True
    if body.get("num_loops") == "auto":
        if not lim.auto_depth:
            raise bad("'num_loops'='auto' needs a depth head, and this server has none (the checkpoint's "
                      "loop_config.depth_head, or --depth-head)", "num_loops")
        sp["num_loops"] = "auto"
        loops = None
    else:
        loops = _integer(body, "num_loops", 1)
    if loops is not None:
        lo, hi = lim.trained_loops
        if not lim.allow_untrained and not lo <= loops <= hi:
            raise bad(f"'num_loops'={loops} is outside the checkpoint's trained range [{lo}, {hi}]", "num_loops")
        if loops > lim.max_loops:
            raise bad(f"'num_loops'={loops} exceeds the server's max_loops={lim.max_loops} (restart with a larger "
                      "--max-loops)", "num_loops")
        sp["num_loops"] = loops
    policy = _typed(body, "kv_policy", str, "a string")
    if policy is not None and policy != lim.kv_policy:
        raise bad(f"'kv_policy'={policy!r}: this server runs kv_policy={lim.kv_policy!r} for every request "
                  "(the policy sizes the KV pool; restart with --kv-policy)", "kv_policy")
    front = {"stops": _stops(body.get("stop")), "skip_special_tokens": _boolean(body, "skip_special_tokens", True)}
    return sp, front


def _fit(p: Parsed, lim: Limits) -> None:
    """Prompts must leave room for one token; each prompt's output budget (``p.budgets``) is the request's, cut to
    what the context leaves that prompt (the scheduler would end it at the context limit anyway: "length"), so a
    short prompt beside a long one in the same request keeps the budget it would have alone."""
    budgets = []
    for ids in p.prompts:
        if not ids:
            raise bad("the prompt is empty")
        room = lim.max_context_len - len(ids)
        if room < 1:
            raise ApiError(400, f"the prompt has {len(ids)} tokens; this server's context holds {lim.max_context_len} "
                           "tokens, prompt and output together", code="context_length_exceeded")
        budgets.append(min(p.sampling.get("max_new_tokens", room), room))
    p.budgets = budgets


_STREAM_OPTIONS = {"include_usage", "continuous_usage_stats"}


def _stream_options(body: dict, p: Parsed) -> None:
    p.stream = _boolean(body, "stream")
    opts = body.get("stream_options")
    if opts is None:
        return
    if not isinstance(opts, dict) or set(opts) - _STREAM_OPTIONS:
        raise bad("'stream_options' takes 'include_usage' and 'continuous_usage_stats'", "stream_options")
    if not p.stream:
        raise bad("'stream_options' needs 'stream': true", "stream_options")
    p.include_usage = _boolean(opts, "include_usage")
    p.continuous_usage = _boolean(opts, "continuous_usage_stats")


_CHAT_FIELDS = {
    "model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "n", "stop", "stream",
    "stream_options", "logprobs", "user",
    # extensions
    "top_k", "min_p", "stop_token_ids", "ignore_eos", "skip_special_tokens", "num_loops", "kv_policy",
    "add_generation_prompt", "chat_template_kwargs",
}
_COMPLETION_FIELDS = {
    "model", "prompt", "max_tokens", "temperature", "top_p", "n", "stop", "stream", "stream_options", "logprobs",
    "best_of", "user",
    # extensions
    "top_k", "min_p", "stop_token_ids", "ignore_eos", "skip_special_tokens", "num_loops", "kv_policy",
    "add_special_tokens",
}
_GENERATE_FIELDS = {"text", "input_ids", "sampling_params", "stream", "return_logprob", "image_data"}
_GENERATE_SAMPLING = {
    "max_new_tokens", "temperature", "top_p", "top_k", "min_p", "stop", "stop_token_ids", "ignore_eos",
    "skip_special_tokens", "n", "num_loops", "kv_policy", "return_logprob",
}


_IMAGE_PARTS = ("image_url", "input_image")


def _image_source(part: dict, where: str):
    """The source of an image content part: ``{"type": "image_url", "image_url": {"url": ...}}``
    (OpenAI; or the URL as a string), or ``{"type": "input_image", "image_url": ...}``."""
    v = part.get("image_url")
    if isinstance(v, dict):
        extra = set(v) - {"url", "detail"}
        if extra:
            raise bad(f"{where}: image_url.{sorted(extra)[0]} is not supported", "messages")
        if v.get("detail") not in (None, "auto", "high"):
            raise bad(f"{where}: image_url.detail={v['detail']!r} is not supported: images are used at their full "
                      "resolution ('auto' / 'high')", "messages")
        v = v.get("url")
    if not isinstance(v, str) or not v:
        raise bad(f"{where}: an image part needs 'image_url' with a 'url' (a data URL, or a local file the server "
                  "allows)", "messages")
    extra = set(part) - {"type", "image_url"}
    if extra:
        raise bad(f"{where}: {sorted(extra)[0]!r} is not supported in an image part", "messages")
    return v


def _messages(body: dict, images: list | None = None) -> list[dict]:
    """The messages for the chat template. ``images``: a model that takes images collects their
    sources here, in order, and a message with image parts keeps its parts (text parts and
    ``{"type": "image"}``, which the template writes as one image placeholder each); None: content
    parts are text only. Text-only part lists are joined into one string."""
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise bad("'messages' must be a non-empty list", "messages")
    out = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str):
            raise bad(f"messages[{i}] must be an object with a 'role'", "messages")
        extra = set(m) - {"role", "content", "name"}
        if extra:
            raise bad(f"messages[{i}]: {sorted(extra)[0]!r} is not supported (tool calls and audio are not implemented)",
                      "messages")
        content = m.get("content")
        if isinstance(content, list):  # content parts: text, and images where the model takes them
            parts, has_image = [], False
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                if isinstance(part, dict) and kind == "text" and isinstance(part.get("text"), str):
                    parts.append({"type": "text", "text": part["text"]})
                elif isinstance(part, dict) and kind in _IMAGE_PARTS and images is not None:
                    images.append(_image_source(part, f"messages[{i}]"))
                    parts.append({"type": "image"})
                    has_image = True
                else:
                    why = ("text and image_url" if images is not None else
                           "text only: this model takes no images")
                    raise bad(f"messages[{i}]: content part of type {kind!r} is not supported ({why})", "messages")
            content = parts if has_image else "".join(p["text"] for p in parts)
        elif not isinstance(content, str):
            raise bad(f"messages[{i}].content must be a string or a list of content parts", "messages")
        out.append({k: v for k, v in (("role", m["role"]), ("content", content), ("name", m.get("name"))) if v is not None})
    return out


def parse_chat(body: dict, lim: Limits, render) -> Parsed:
    """``render(messages, add_generation_prompt, kwargs) -> token ids`` applies the chat template."""
    _refuse_unimplemented(body, _CHAT_FIELDS, "/v1/chat/completions")
    p = Parsed(kind="chat", prompts=[], sampling={}, model=_typed(body, "model", str, "a string"))
    images: list | None = [] if lim.image else None
    messages = _messages(body, images)
    kwargs = body.get("chat_template_kwargs")
    if kwargs is not None and not isinstance(kwargs, dict):
        raise bad("'chat_template_kwargs' must be an object", "chat_template_kwargs")
    if body.get("max_completion_tokens") is not None and body.get("max_tokens") is not None and (
            body["max_completion_tokens"] != body["max_tokens"]):
        raise bad("'max_tokens' and 'max_completion_tokens' disagree; pass one of them", "max_tokens")
    max_key = "max_completion_tokens" if body.get("max_completion_tokens") is not None else "max_tokens"
    p.sampling, front = sampling_fields(body, lim, max_key, None)
    p.stops, p.skip_special_tokens = front["stops"], front["skip_special_tokens"]
    p.n = _integer(body, "n", 1, MAX_N) or 1
    p.logprobs = _boolean(body, "logprobs")
    _stream_options(body, p)
    # (checked before the image placeholders are expanded: their pseudo ids are not vocabulary ids)
    p.prompts = _tokenized([render(messages, _boolean(body, "add_generation_prompt", True), kwargs or {})], lim,
                           "messages")
    if images:
        p.images = [images]
    else:
        _fit(p, lim)
    if p.logprobs:
        p.sampling["return_logprob"] = True
    return p


def parse_completion(body: dict, lim: Limits, encode) -> Parsed:
    """``encode(text, add_special_tokens) -> token ids``."""
    _refuse_unimplemented(body, _COMPLETION_FIELDS, "/v1/completions")
    p = Parsed(kind="completion", prompts=[], sampling={}, model=_typed(body, "model", str, "a string"))
    prompt = body.get("prompt")
    special = _boolean(body, "add_special_tokens", True)
    if isinstance(prompt, str):
        p.prompts = _tokenized([encode(prompt, special)], lim, "prompt")
    elif isinstance(prompt, list) and prompt and all(isinstance(x, str) for x in prompt):
        p.prompts = _tokenized([encode(x, special) for x in prompt], lim, "prompt")
    elif isinstance(prompt, list) and prompt and type(prompt[0]) is int:
        p.prompts = [_token_ids(prompt, "prompt", lim.input_vocab_size)]
    elif isinstance(prompt, list) and prompt and all(isinstance(x, list) for x in prompt):
        p.prompts = [_token_ids(x, "prompt", lim.input_vocab_size) for x in prompt]
    else:
        raise bad("'prompt' must be a string, a list of strings, a list of token ids or a list of such lists", "prompt")
    p.sampling, front = sampling_fields(body, lim, "max_tokens", 16)  # OpenAI's default for this endpoint
    p.stops, p.skip_special_tokens = front["stops"], front["skip_special_tokens"]
    p.n = _integer(body, "n", 1, MAX_N) or 1
    best_of = _integer(body, "best_of", 1)
    if best_of is not None and best_of != p.n:
        raise bad("'best_of' other than 'n' is not supported: the server returns every sample", "best_of")
    lp = body.get("logprobs")
    if lp is not None:
        if isinstance(lp, bool) or not isinstance(lp, int) or lp < 0:
            raise bad("'logprobs' must be a non-negative integer", "logprobs")
        if lp > 0:
            raise bad("'logprobs' > 0 is not supported: the engine returns the sampled token's log-probability only; "
                      "pass 0 for that", "logprobs")
        p.logprobs = True
    _stream_options(body, p)
    _fit(p, lim)
    if p.logprobs:
        p.sampling["return_logprob"] = True
    return p


def parse_generate(body: dict, lim: Limits, encode) -> Parsed:
    """The native endpoint, in the shape of SGLang's ``/generate``."""
    _refuse_unimplemented(body, _GENERATE_FIELDS, "/generate")
    params = body.get("sampling_params") or {}
    if not isinstance(params, dict):
        raise bad("'sampling_params' must be an object", "sampling_params")
    for key, v in params.items():
        if key not in _GENERATE_SAMPLING and v is not None and not (
                key in _NEUTRAL and any(type(v) is type(x) and v == x for x in _NEUTRAL[key])):
            raise bad(f"sampling_params.{key} is not supported by this engine", f"sampling_params.{key}")
    p = Parsed(kind="generate", prompts=[], sampling={})
    text, ids = body.get("text"), body.get("input_ids")
    if (text is None) == (ids is None):
        raise bad("pass exactly one of 'text' and 'input_ids'")
    if text is not None:
        if isinstance(text, str):
            p.prompts = _tokenized([encode(text, True)], lim, "text")
        elif isinstance(text, list) and text and all(isinstance(x, str) for x in text):
            p.prompts, p.single = _tokenized([encode(x, True) for x in text], lim, "text"), False
        else:
            raise bad("'text' must be a string or a list of strings", "text")
    elif isinstance(ids, list) and ids and type(ids[0]) is int:
        p.prompts = [_token_ids(ids, "input_ids", lim.input_vocab_size)]
    elif isinstance(ids, list) and ids and all(isinstance(x, list) for x in ids):
        p.prompts, p.single = [_token_ids(x, "input_ids", lim.input_vocab_size) for x in ids], False
    else:
        raise bad("'input_ids' must be a list of token ids or a list of such lists", "input_ids")
    p.sampling, front = sampling_fields(params, lim, None, 128)  # SamplingParams' default budget
    p.stops, p.skip_special_tokens = front["stops"], front["skip_special_tokens"]
    p.n = _integer(params, "n", 1, MAX_N) or 1
    p.logprobs = _boolean(params, "return_logprob") or _boolean(body, "return_logprob")
    p.stream = _boolean(body, "stream")
    # image_data follows the shape of the prompts (one prompt: its images); n only makes the response a list
    p.images = _image_data(body.get("image_data"), len(p.prompts), p.single, lim)
    p.image_param = "image_data"
    if p.n > 1:
        p.single = False
    if p.images is None:
        _fit(p, lim)
    if p.logprobs:
        p.sampling["return_logprob"] = True
    return p


def _image_data(v: Any, n: int, one_prompt: bool, lim: Limits) -> list | None:
    """/generate's ``image_data`` (SGLang's field): for one prompt a source or a list of them, for a
    list of prompts a list with an entry per prompt (a source, a list, or null). A source is a data
    URL, base64 data, or a local file the server allows."""
    if v is None:
        return None
    if not lim.image:
        raise bad("'image_data': this model takes no images", "image_data")

    def sources(x, where):
        xs = [x] if isinstance(x, str) else x
        if not isinstance(xs, list) or not all(isinstance(s, str) and s for s in xs):
            raise bad(f"'{where}' must be an image (a string: data URL, base64 or file) or a list of them", "image_data")
        return list(xs)

    if one_prompt:
        out = [sources(v, "image_data")]
    else:
        if not isinstance(v, list) or len(v) != n:
            raise bad(f"'image_data' needs one entry per prompt ({n}): an image, a list of images or null", "image_data")
        out = [[] if x is None else sources(x, f"image_data[{i}]") for i, x in enumerate(v)]
    return out if any(out) else None


def attach_images(p: Parsed, items: list[list], lim: Limits) -> None:
    """The decoded images of each prompt (``items``, from ``p.images``): the prompts' image
    placeholders expanded to the images' tokens, then the context checks of a prompt without
    images. Raises ``ApiError`` (400) when placeholders and images do not match."""
    from simpleloop.multimodal import ImageError, ImageSpec, expand_prompt

    spec = ImageSpec(**lim.image)
    try:
        p.prompts = [expand_prompt(ids, its, spec) if its else ids for ids, its in zip(p.prompts, items)]
    except ImageError as e:
        raise bad(str(e), p.image_param) from None
    p.items = [its or None for its in items]
    p.images = None
    _fit(p, lim)
