"""Workload definitions shared by every suite and engine (standard library at import time).

* fixed lengths: random tokens of the ordinary-token range, ``ignore_eos`` (``make_prompts``, ``make_workload``)
* variable lengths: lengths uniform in [ratio x length, length] (``--range-ratio``)
* real text: token prompts made once with the model's own tokenizer (``text/prompts.py``, ``--prompts-file``),
  optionally ending at the file's stop tokens (``--stop-at-eos``)
* shared prefixes: groups of requests behind one prompt prefix (``prefix`` mode)
* per-request depths (loop models): a depth mix with shares, apportioned and shuffled (``assign_depths``)
* arrivals: all at once (offline) or a Poisson process (online)
* images: a folder of photos, decoded once and varied per request, or sent as data URLs
"""

from __future__ import annotations

import json
import os
import random


# ------------------------------------------------------------------ random tokens
def _tokens(rng: random.Random, n: int, vocab: int) -> list[int]:
    hi = min(vocab, 32000) - 1  # the ordinary-token range of every tokenizer here
    lo = min(100, hi // 2)
    return [rng.randint(lo, hi) for _ in range(n)]


def make_prompts(n: int, length: int, vocab: int, seed: int = 0) -> list[list[int]]:
    """``n`` prompts of ``length`` random tokens (the fixed-batch suites' workload)."""
    rng = random.Random(seed)
    return [_tokens(rng, length, vocab) for _ in range(n)]


def _len(rng: random.Random, n: int, ratio: float) -> int:
    return n if ratio >= 1 else rng.randint(max(1, int(n * ratio)), n)


# ------------------------------------------------------------------ token-prompt files (real text)
_PROMPTS_FILES: dict = {}


def load_prompts_file(path: str) -> dict:
    """{"prompts": [[token ids], ...], "eos_token_ids": [...], ...} of scripts/make_prompts_file.py."""
    if path not in _PROMPTS_FILES:
        with open(path) as f:
            _PROMPTS_FILES[path] = json.load(f)
    return _PROMPTS_FILES[path]


def file_workload(a, seed: int, vocab: int | None = None) -> tuple[list[list[int]], list[int]]:
    """--num-prompts prompts of --prompts-file that fit --input-len: the measured set takes
    the first ones (wrapping around when the file has fewer: ``duplicate_prompts`` counts the repeats), any other
    seed (the warm-up) the ones after them. The warm-up never takes a measured prompt (a server's prefix cache would
    serve the measured run from it): past the end of the file it gets random tokens of the measured prompts'
    lengths (``vocab``)."""
    rng = random.Random(seed)
    pool = [p for p in load_prompts_file(a.prompts_file)["prompts"] if 0 < len(p) <= a.input_len]
    if not pool:
        raise SystemExit(f"{a.prompts_file}: no prompt of at most --input-len {a.input_len} tokens")
    if seed == a.seed:
        prompts = [pool[i % len(pool)] for i in range(a.num_prompts)]
    else:
        prompts = pool[a.num_prompts : 2 * a.num_prompts]
        if len(prompts) < a.num_prompts:
            if vocab is None:
                raise ValueError("the warm-up runs past the prompts file: random tokens need the vocabulary size")
            fill = random.Random(seed + 1)
            prompts += [_tokens(fill, len(pool[i % len(pool)]), vocab) for i in range(len(prompts), a.num_prompts)]
    return prompts, [_len(rng, a.output_len, a.range_ratio) for _ in prompts]


def overlap(warm: list[list[int]], measured: list[list[int]]) -> dict:
    """``warmup_overlap``: measured prompts that the warm-up also ran (a prefix cache could serve them; 0 unless the
    prompts file repeats a prompt), ``duplicate_prompts``: measured prompts that repeat an earlier one."""
    seen = {tuple(p) for p in measured}
    return dict(warmup_overlap=len(seen & {tuple(p) for p in warm}), duplicate_prompts=len(measured) - len(seen))


def lengths_ok(got: list[int], want: list[int], stop_ids) -> bool:
    """Output lengths: one per request, exactly the requested ones, or at most them when requests may stop early."""
    if len(got) != len(want):
        return False
    if stop_ids is None:
        return got == list(want)
    return all(1 <= m <= n for m, n in zip(got, want))


def make_workload(a, vocab: int, seed: int) -> tuple[list[list[int]], list[int]]:
    """(prompts, output lengths) for the selected mode (``a``: the serving suites' arguments)."""
    rng = random.Random(seed)
    if a.prompts_file:
        return file_workload(a, seed, vocab)
    if a.mode == "prefix":
        prompts = []
        for _ in range(a.num_groups):
            prefix = _tokens(rng, a.prefix_len, vocab)
            prompts += [prefix + _tokens(rng, a.suffix_len, vocab) for _ in range(a.group_size)]
        return prompts, [a.output_len] * len(prompts)
    prompts = [_tokens(rng, _len(rng, a.input_len, a.range_ratio), vocab) for _ in range(a.num_prompts)]
    return prompts, [_len(rng, a.output_len, a.range_ratio) for _ in prompts]


def workload_label(row: dict) -> str:
    """fixed / variable / real text / shared prefix: the benchmarks page's name of a serving row's workload."""
    if row.get("mode") == "prefix":
        return "shared prefix"
    if row.get("prompts_file"):
        return "real text"
    if (row.get("range_ratio") or 1.0) < 1:
        return "variable"
    return "fixed"


# ------------------------------------------------------------------ per-request depths (loop models)
def parse_depth_mix(spec: str) -> list[tuple[int, float]]:
    """A depth mix: ``1,2,3,4,5`` (equal shares) or ``1:0.6,5:0.4`` (weights, normalized), optionally named
    ``NAME=SPEC`` (the name is ``mix_name``'s business) -> [(depth, share)] by depth, shares summing to 1."""
    body = spec.split("=", 1)[1] if "=" in spec else spec
    parts = [p.strip() for p in body.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"empty depth mix {spec!r}")
    out: dict[int, float] = {}
    for p in parts:
        d, _, w = p.partition(":")
        depth, weight = int(d), float(w) if w else 1.0
        if depth < 1 or weight <= 0 or depth in out:
            raise ValueError(f"depth mix {spec!r}: depths >= 1, each once, with positive weights")
        out[depth] = weight
    total = sum(out.values())
    return [(d, out[d] / total) for d in sorted(out)]


def mix_name(spec: str) -> str:
    """The name of a depth mix in results: the ``NAME`` of ``NAME=SPEC``, else the spec itself."""
    return spec.split("=", 1)[0] if "=" in spec else spec


def depth_counts(n: int, mix: list[tuple[int, float]]) -> dict[int, int]:
    """How many of ``n`` requests run each depth of ``mix``: the shares rounded by largest remainder (ties to the
    shallower depth), so the counts sum to ``n`` and a share never drifts by a whole request."""
    exact = [(d, n * s) for d, s in mix]
    counts = {d: int(x) for d, x in exact}
    left = n - sum(counts.values())
    for d, _ in sorted(exact, key=lambda e: (-(e[1] - int(e[1])), e[0]))[:left]:
        counts[d] += 1
    return counts


def assign_depths(n: int, mix: list[tuple[int, float]], seed: int) -> list[int]:
    """Each of ``n`` requests' depth: ``depth_counts`` of the mix in a seeded random order (every run of the same
    ``n``, mix and seed gets the same depths in the same order, whatever engine or switch it measures)."""
    out = [d for d, c in depth_counts(n, mix).items() for _ in range(c)]
    random.Random(seed).shuffle(out)
    return out


# ------------------------------------------------------------------ arrivals
def poisson_arrivals(n: int, rate: float, seed: int) -> list[float]:
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(rate) if rate > 0 else 0.0
    return out


# ------------------------------------------------------------------ images
# Inkling 2 Mini's chat template writes the image marker, then one placeholder per image
MARKER, PLACEHOLDER = 200005, 200054  # <|content_image|>, <|unused_200054|>
QUESTIONS = ["Describe this image in detail.", "What is happening in this picture?", "List the objects you can see.",
             "What colors dominate this image?", "Write a caption for this photo.", "Where might this photo have been taken?"]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def image_files(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMAGE_SUFFIXES))


def load_images(folder: str, size: str | None, n: int, seed: int = 0, variant: int | None = None) -> list:
    """``n`` RGB uint8 arrays from the folder's images (cycled from the ``seed``-th; resized to ``size`` = WxH when
    given, and varied per index and ``variant`` (default: ``seed``) by a horizontal flip and a pixel shift so no two
    are identical). Calls with one ``seed`` and other variants take the same files in the same order: the same
    image sizes, so the same image tokens, in new pixels."""
    import numpy as np
    from PIL import Image

    files = image_files(folder)
    base = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if size:
            w, h = (int(x) for x in size.split("x"))
            im = im.resize((w, h), Image.BICUBIC)
        base.append(np.asarray(im))
    out = []
    v = seed if variant is None else variant
    for i in range(n):
        a = base[(i + seed) % len(base)]
        k = i // len(base) + v * 7
        a = a[:, ::-1] if k % 2 else a
        out.append(np.ascontiguousarray(np.clip(a.astype(np.int16) + (k % 5), 0, 255).astype(np.uint8)))
    return out


def image_urls(folder: str, size: str | None) -> list[str]:
    """The folder's images as JPEG data URLs (re-encoded at quality 95 when resized)."""
    import base64
    import io

    out = []
    for f in sorted(os.listdir(folder)):
        if not f.lower().endswith(IMAGE_SUFFIXES):
            continue
        with open(os.path.join(folder, f), "rb") as fh:
            data = fh.read()
        kind = "png" if f.lower().endswith(".png") else "jpeg"
        if size:
            from PIL import Image

            w, h = (int(x) for x in size.split("x"))
            buf = io.BytesIO()
            Image.open(io.BytesIO(data)).convert("RGB").resize((w, h), Image.BICUBIC).save(buf, "JPEG", quality=95)
            data, kind = buf.getvalue(), "jpeg"
        out.append(f"data:image/{kind};base64," + base64.b64encode(data).decode())
    if not out:
        raise SystemExit(f"no images in {folder}")
    return out


def chat_ids(tok, question: str, images: int = 1, **template_kwargs) -> list[int]:
    """One user turn with ``images`` image parts, then the question, through the tokenizer's chat template."""
    content = [{"type": "image"} for _ in range(images)] + [{"type": "text", "text": question}]
    msgs = [{"role": "user", "content": content}]
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=False, **template_kwargs)
    if isinstance(out, dict) or hasattr(out, "input_ids"):
        out = out["input_ids"]
    return list(out)


def drop_placeholders(ids: list[int], placeholder: int = PLACEHOLDER) -> list[int]:
    """A chat prompt for vLLM: its renderer writes the image marker alone and its processor adds the placeholders."""
    return [t for t in ids if t != placeholder]
