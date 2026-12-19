"""The text accuracy tasks: few-shot evals of a (looped) base model through an engine, at given depths. Prompts,
preprocessing, few-shot sampling, target delimiter and scoring rules are those of lm-evaluation-harness's task of the
same name (``gsm8k``, ``mmlu``, ``hellaswag``, ``arc_challenge``, ``arc_easy``, ``winogrande``, ``commonsense_qa``):

* GSM8K (k-shot "Question: ...\\nAnswer: <reference solution>" from the first training problems, greedy generation of
  at most 256 tokens cut at "Question:"; strict match: the number after "#### " must equal the reference's, and
  ``acc_flexible``: the last number of the answer, lm-evaluation-harness's flexible-extract)
* MMLU (k-shot from the subject's dev split; the answer letter's log-probability at the last prompt token)
* HellaSwag, ARC-Challenge, ARC-Easy (k-shot; each ending's log-likelihood: ``acc``, and per character of the
  ending: ``acc_norm``)
* Winogrande (k-shot, partial scoring: the rest of the sentence after each option filled in; ``acc``)
* CommonsenseQA (k-shot, the letters A-E as in MMLU; ``acc``)
* NVIDIA ADLR's variants in NVIDIA's lm-evaluation-harness fork (the Dory paper's protocol): ``mmlu_str`` (MMLU's
  prompts, the answer letter generated), ``adlr_gsm8k`` (8 fixed chain-of-thought examples with "\\boxed{N}"),
  ``adlr_arc_challenge`` (the choices listed with letters, the letter scored) and ``adlr_race`` (RACE-H, the last
  question of each passage)

Few-shot examples come from the training split (MMLU: the subject's dev split) and are drawn as
lm-evaluation-harness draws them (``fewshot_indices``): the first k for GSM8K and MMLU, otherwise from one
``random.Random(1234)`` per task, k examples per eval doc in the data's order. An example is the doc's text, " ", its
answer and "\\n\\n". A k-shot result is stored under ``<task>_<k>shot`` (``registry.Task.key``).

``engine`` is anything with ``Engine.generate``'s interface (``generate(prompts, sampling_params)`` returning
``{"text", "meta_info": {"completion_tokens"}}`` per prompt) and a ``tokenizer``; ``scorer`` gives
log-likelihoods (``continuation_logprobs`` / ``last_logprobs``): ``engines.ours.Scorer`` runs the engine's own
prefill forwards (batched, the serving kernels, each request at the depth evaluated), the baselines' adapters
their prompt log-probabilities. A task returns its metric (``acc`` / ``acc_norm``), ``n``, ``shots`` and, for paired
comparisons (``compare.py``), ``items``: each item's correctness as a string of 0 / 1 in the data's order, and
``items_digest``: a digest of the scored items themselves (their whole prompts, few-shot examples included), in that
order.

A scored continuation is split from its context as lm-evaluation-harness splits it (``continuation_pair``): the
two texts are encoded as one, without the special tokens a tokenizer adds by itself, and the continuation is what
follows the context's own encoding.

Data: the public Hugging Face datasets as parquet files under ``--data-dir`` (``openai/gsm8k`` main,
``cais/mmlu`` all, ``Rowan/hellaswag``, ``allenai/ai2_arc`` ARC-Challenge / ARC-Easy, ``allenai/winogrande``
winogrande_xl, ``tau/commonsense_qa``), found by their path names; few-shot tasks also read the training split.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import string
import time

__all__ = ["gsm8k", "mmlu", "multiple_choice", "hellaswag", "arc", "winogrande", "commonsense_qa", "_parquet", "_find",
           "RUNS", "continuation_pair", "letter_ids", "items_digest", "fewshot_indices", "gsm8k_extract",
           "FEWSHOT_SEED", "mmlu_str", "adlr_gsm8k", "adlr_arc", "adlr_race", "math_answer"]

FEWSHOT_SEED = 1234  # lm-evaluation-harness's default --fewshot_random_seed


def _parquet(paths):
    """The rows of a parquet file, or of a split's shards (a list, read in order)."""
    import pyarrow.parquet as pq

    rows = []
    for p in [paths] if isinstance(paths, str) else paths:
        rows.extend(pq.read_table(p).to_pylist())
    return rows


def _find(d, dataset, configs, split):
    """The parquet shards of one split of a Hugging Face dataset under ``d``: ``<split>-*.parquet`` (or
    ``<split>.parquet``) in a directory named after one of ``configs``, or every ``*.parquet`` in
    ``<config>/<split>/`` (the Hub's converted-parquet layout), below a directory whose name ends in
    ``dataset`` (``openai__gsm8k``, ``datasets--openai--gsm8k``, ``gsm8k``) or in ``d`` itself when its
    name does. Only the path below ``d`` is matched (a ``train`` in ``d``'s own path selects nothing), and
    copies in two directories are refused: which one was read would depend on the listing order."""
    configs = (configs,) if isinstance(configs, str) else tuple(configs)
    named = re.compile(rf"(^|[-_]){re.escape(dataset)}$")
    shard = re.compile(rf"{re.escape(split)}(-.*)?\.parquet")
    d = os.path.abspath(d)
    here = bool(named.search(os.path.basename(d)))
    found: dict[str, list[str]] = {}
    for root, dirs, files in os.walk(d, followlinks=True):
        dirs.sort()
        rel = os.path.relpath(root, d)
        parts = [] if rel == "." else rel.split(os.sep)
        for f in files:
            if not f.endswith(".parquet"):
                continue
            if parts and parts[-1] in configs and shard.fullmatch(f):
                above = parts[:-1]
            elif len(parts) >= 2 and parts[-2] in configs and parts[-1] == split:
                above = parts[:-2]
            else:
                continue
            if here or any(named.search(p) for p in above):
                found.setdefault(root, []).append(os.path.join(root, f))
    if not found:
        raise FileNotFoundError(f"{dataset} ({'/'.join(configs)}) {split}: no {split}-*.parquet under {d}")
    if len(found) > 1:
        raise ValueError(f"{dataset} {split}: copies in {', '.join(sorted(found))}: give a --data-dir that holds one")
    return sorted(next(iter(found.values())))


def items_digest(items) -> str:
    """16 hex digits of SHA-256 over the scored items in order (each one's question, choices and reference): two
    results with the same digest scored the same items in the same order, which a paired comparison needs
    (``compare.py``; equal counts, splits and seeds do not show that)."""
    h = hashlib.sha256()
    for it in items:
        h.update(json.dumps(it, sort_keys=True, ensure_ascii=False, default=str).encode() + b"\n")
    return h.hexdigest()[:16]


def _encode(tok, text: str) -> list[int]:
    """``text``'s token ids without the special tokens a tokenizer adds by itself (a BOS, an EOS). The SentencePiece
    fallback (``utils/tokenizer.py``) adds none and takes no such argument."""
    try:
        return list(tok.encode(text, add_special_tokens=False))
    except TypeError as e:
        if "add_special_tokens" not in str(e):
            raise
        return list(tok.encode(text))


def continuation_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """(context ids, continuation ids) of a scored continuation, split as lm-evaluation-harness splits them: the
    context's trailing whitespace moves to the continuation, context + continuation is encoded as one text, and the
    continuation is the part after the context's own encoding, with no special token added to either. Encoded on
    its own, a continuation can start with tokens that are not its own: a tokenizer's BOS (Nanbeige's
    ``<|im_start|>``) or a SentencePiece word-start piece ("▁" before "▁the"). Where a token merges across the
    boundary, the two encodings part before the context ends; the whole text's tokens from there on are scored,
    so the model reads exactly the whole text's tokens either way."""
    n = len(context) - len(context.rstrip())
    if n:
        context, continuation = context[:-n], context[-n:] + continuation
    whole = _encode(tok, context + continuation)
    ctx = _encode(tok, context)
    k = 0
    while k < min(len(ctx), len(whole)) and ctx[k] == whole[k]:
        k += 1
    if k == 0 or k == len(whole):
        raise ValueError(f"cannot score {continuation!r} after {context[-40:]!r}: the context or the continuation "
                         "has no token of its own")
    return whole[:k], whole[k:]


def letter_ids(tok, prompt: str, letters: str = "ABCD") -> list[int]:
    """The token ids of the answer letters as continuations of ``prompt`` (" A", " B", ...). MMLU reads one
    next-token distribution at the prompt's last token, so every letter must be exactly one token, and a different
    one; a tokenizer for which that does not hold is refused (a letter split in two, or merged with the prompt's
    last token, would score another event)."""
    ids = []
    whole = _encode(tok, prompt)
    for c in letters:
        ctx, cont = continuation_pair(tok, prompt, f" {c}")
        if ctx != whole or len(cont) != 1:
            raise ValueError(f"MMLU scores one token per answer letter after the prompt's last token, but {c!r} there "
                             f"is {len(cont)} tokens ({cont}) after {len(ctx)} of the prompt's {len(whole)} tokens "
                             "with this tokenizer")
        ids.append(cont[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"MMLU needs a different token per answer letter, got {dict(zip(letters, ids))}")
    return ids




def fewshot_indices(pool_size: int, n_docs: int, k: int, extra: bool = False, seed: int = FEWSHOT_SEED) -> list[list[int]]:
    """The few-shot examples of each of ``n_docs`` eval docs, as indices into the pool in prompt order, drawn as
    lm-evaluation-harness's default sampler draws them: one ``random.Random(seed)`` for the task and ``k`` examples per
    eval doc, in the eval docs' order. ``extra``: the task's few-shot split is its test split (both unset: HellaSwag,
    Winogrande, CommonsenseQA), for which the harness draws ``k + 1``, drops the eval doc itself (never in the training
    pool here) and keeps the first ``k``. ``random.sample`` picks the same positions from any population of one size,
    so the indices are the documents the harness puts in each prompt."""
    if k <= 0:
        return [[] for _ in range(n_docs)]
    if k + extra > pool_size:
        raise ValueError(f"{k} few-shot examples (+{int(extra)}) from a pool of {pool_size}")
    rnd = random.Random(seed)
    pool = range(pool_size)
    return [rnd.sample(pool, k + extra)[:k] for _ in range(n_docs)]


def _subset(n_total: int, n, seed: int = 0) -> list[int]:
    """A seeded subset of ``n`` of the ``n_total`` items, in the data's order (all of them: n None, <= 0 or >= n_total).
    A subset of the data's first items would not be a sample: HellaSwag's first 3243 validation items are all
    ActivityNet, the rest WikiHow."""
    if not n or n <= 0 or n >= n_total:
        return list(range(n_total))
    return sorted(random.Random(seed).sample(range(n_total), n))


# lm-evaluation-harness gsm8k: generation_kwargs.until, the two filters and exact_match's regexes_to_ignore (in order)
GSM8K_UNTIL = ("Question:", "</s>", "<|im_end|>")
_GSM8K_STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
_GSM8K_FLEXIBLE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
_GSM8K_IGNORE = (",", "\\$", "(?s).*#### ", "\\.$")


def _regex_filter(rx, text: str, group_select: int) -> str:
    """lm-evaluation-harness's RegexFilter: the selected match (of a pattern with groups: its first non-empty group),
    stripped, else "[invalid]"."""
    m = rx.findall(text)
    if not m:
        return "[invalid]"
    m = m[group_select]
    if isinstance(m, tuple):
        m = next((g for g in m if g), "[invalid]")
    return m.strip()


def _exact_match_text(s: str) -> str:
    for rx in _GSM8K_IGNORE:
        s = re.sub(rx, "", s)
    return s.lower()  # (ignore_case)


def gsm8k_extract(text: str) -> tuple[str, str]:
    """(strict-match, flexible-extract) answer of one generation, cut at the first stop string as the harness cuts it."""
    for stop in GSM8K_UNTIL:
        text = text.split(stop)[0]
    return _regex_filter(_GSM8K_STRICT, text, 0), _regex_filter(_GSM8K_FLEXIBLE, text, -1)


def gsm8k(engine, data_dir, depth, n=None, shots=8, split="test"):
    """lm-evaluation-harness ``gsm8k`` with ``shots`` few-shot examples (the first training problems, whole reference
    solutions). ``acc``: strict match (the number after "#### " equals the reference's, both with commas, "$" and a
    final "." removed); ``acc_flexible``: the answer's last number instead. ``split="train"``: the training problems
    after the few-shot ones (7473 - shots more items, for a tighter paired comparison of two checkpoints whose training
    data did not contain them)."""
    train = _parquet(_find(data_dir, "gsm8k", "main", "train"))
    test = (train[shots:] if split == "train" else _parquet(_find(data_dir, "gsm8k", "main", "test")))[: n or None]
    fewshot = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in train[:shots])
    prompts = [fewshot + f"Question: {x['question']}\nAnswer:" for x in test]
    # (no stop strings in SamplingParams: greedy, so cutting the answer at the first stop string afterwards gives the
    # harness's answer; 256 new tokens is the harness's max_gen_toks)
    sp = {"max_new_tokens": 256, "temperature": 0.0, "num_loops": depth}
    t = time.time()
    outs = engine.generate(prompts, sp)
    dt = time.time() - t
    strict, flexible = [], []
    for x, o in zip(test, outs):
        gold = _exact_match_text(x["answer"])
        s, f = gsm8k_extract(o["text"])
        strict.append(int(_exact_match_text(s) == gold))
        flexible.append(int(_exact_match_text(f) == gold))
    toks = sum(o["meta_info"]["completion_tokens"] for o in outs)
    return {"acc": sum(strict) / len(test), "acc_flexible": sum(flexible) / len(test), "n": len(test), "shots": shots,
            "split": split, "gen_seconds": dt, "gen_tokens": toks, "items": "".join(map(str, strict)),
            "items_flexible": "".join(map(str, flexible)),
            "items_digest": items_digest((p, x["answer"]) for p, x in zip(prompts, test))}


def _letters(engine, scorer, depth, texts, golds, letters):
    """Per-item correctness of a letter answer: the letter (one token each, after every prompt's last token) with the
    highest log-probability there; lm-evaluation-harness's log-likelihood of " A", " B", ... after the prompt."""
    tok = engine.tokenizer
    prompts = [tok.encode(t) for t in texts]
    # every prompt ends in "Answer:", so the letters' tokens after it are those after any one prompt; and the
    # prompt's own last token must be the text's (a tokenizer that appends an EOS would score after that)
    cands = letter_ids(tok, texts[0], letters)
    plain = _encode(tok, texts[0])
    if prompts[0][len(prompts[0]) - len(plain):] != plain:
        raise ValueError("MMLU scores at the prompt's last token, but this tokenizer appends tokens to the text")
    lp = scorer.last_logprobs(prompts, depth, cands)
    return [int(max(range(len(letters)), key=lambda i: s[i]) == g) for s, g in zip(lp, golds)]


def _mmlu_prompts(data_dir, n, shots, seed):
    """(test items, prompts) of lm-evaluation-harness ``mmlu``: the subject's description and its first ``shots`` dev
    questions with answers before each test question, on a seeded subset of ``n`` test items (all: n <= 0) in a
    seeded order."""
    dev = _parquet(_find(data_dir, "mmlu", "all", "dev"))
    test = _parquet(_find(data_dir, "mmlu", "all", "test"))
    random.Random(seed).shuffle(test)
    test = test[:n] if n and n > 0 else test
    by_subject = {}
    for x in dev:
        by_subject.setdefault(x["subject"], []).append(x)
    L = "ABCD"

    def fmt(x, ans=True):
        s = x["question"].strip() + "\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(x["choices"])) + "Answer:"
        return s + (f" {L[x['answer']]}\n\n" if ans else "")

    texts = []
    for x in test:
        head = f"The following are multiple choice questions (with answers) about {x['subject'].replace('_', ' ')}.\n\n"
        texts.append(head + "".join(fmt(d) for d in by_subject[x["subject"]][:shots]) + fmt(x, False))
    return test, texts


def _mmlu_result(test, items, shots, seed):
    per = {}
    for x, ok in zip(test, items):
        per.setdefault(x["subject"], []).append(ok)
    return {"acc": sum(items) / len(test), "acc_macro": sum(sum(v) / len(v) for v in per.values()) / len(per),
            "n": len(test), "shots": shots, "seed": seed, "items": "".join(map(str, items)),
            "items_digest": items_digest((x["subject"], x["question"], list(x["choices"]), x["answer"]) for x in test)}


def mmlu(engine, scorer, data_dir, depth, n=2000, shots=5, seed=0):
    """lm-evaluation-harness ``mmlu`` (the subject's description, the first ``shots`` dev questions of the subject) on a
    seeded subset of ``n`` test items (all: n <= 0), in a seeded order. ``acc`` over all items (the harness's mmlu
    group, weighted by size) and ``acc_macro``: the mean over the subjects."""
    test, texts = _mmlu_prompts(data_dir, n, shots, seed)
    items = _letters(engine, scorer, depth, texts, [x["answer"] for x in test], "ABCD")
    return _mmlu_result(test, items, shots, seed)


def mmlu_str(engine, data_dir, depth, n=2000, shots=5, seed=0):
    """NVIDIA lm-evaluation-harness ``mmlu_str`` (the Dory paper's "MMLU (Str)"): ``mmlu``'s prompts, string
    generation instead of log-likelihoods: greedy, at most 2 new tokens; the first character after leading
    whitespace must be the answer letter (case-sensitive exact match). Unlike ``mmlu`` a reply that does not start
    with a letter is wrong."""
    test, texts = _mmlu_prompts(data_dir, n, shots, seed)
    outs = engine.generate(texts, {"max_new_tokens": 2, "temperature": 0.0, "num_loops": depth})
    items = [int(o["text"].lstrip()[:1] == "ABCD"[x["answer"]]) for x, o in zip(test, outs)]
    return _mmlu_result(test, items, shots, seed)


def multiple_choice(engine, scorer, depth, items, delim=" "):
    """items: [(context text, [choice texts], gold index)]. Each choice is scored as the continuation ``delim + choice``
    of its context (``continuation_pair``). ``acc``: the choice with the highest log-likelihood; ``acc_norm`` (``items``):
    the highest log-likelihood per character of the choice (lm-evaluation-harness's acc_norm: ``len(choice)``, without
    the delimiter)."""
    tok = engine.tokenizer
    pairs = [continuation_pair(tok, ctx, delim + c) for ctx, choices, _ in items for c in choices]
    lls = scorer.continuation_logprobs(pairs, depth)
    acc, norm = [], []
    k = 0
    for ctx, choices, gold in items:
        ll = lls[k : k + len(choices)]
        acc.append(int(max(range(len(choices)), key=lambda j: ll[j]) == gold))
        norm.append(int(max(range(len(choices)), key=lambda j: ll[j] / (len(choices[j]) or 1)) == gold))
        k += len(choices)
    return {"acc_norm": sum(norm) / len(items), "acc": sum(acc) / len(items), "n": len(items),
            "items": "".join(map(str, norm)), "items_acc": "".join(map(str, acc)),
            "items_digest": items_digest((ctx, list(choices), gold) for ctx, choices, gold in items)}


def _with_fewshot(docs, pool, idx, example):
    """[(context, choices, gold)] with each doc's few-shot examples (``example(pool doc)``, joined) before its context."""
    return [("".join(example(pool[j]) for j in fs) + ctx, choices, gold) for (ctx, choices, gold), fs in zip(docs, idx)]


def _hellaswag_preprocess(text: str) -> str:
    """lm-evaluation-harness hellaswag/utils.py ``preprocess`` (in its order: a bracket removed after the strip leaves
    its space, so some endings start with one, as there)."""
    text = text.strip()
    # NOTE: Brackets are artifacts of the WikiHow dataset portion of HellaSwag.
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def _hellaswag_doc(r):
    ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
    return (_hellaswag_preprocess(r["activity_label"] + ": " + ctx), [_hellaswag_preprocess(e) for e in r["endings"]],
            int(r["label"]))


def hellaswag(engine, scorer, data_dir, depth, n=2000, shots=0, seed=0):
    """lm-evaluation-harness ``hellaswag`` on the validation split: a seeded subset of ``n`` items (all: n <= 0), each
    with ``shots`` examples from the training split."""
    docs = [_hellaswag_doc(r) for r in _parquet(_find(data_dir, "hellaswag", ("data", "default"), "validation"))]
    pool = [_hellaswag_doc(r) for r in _parquet(_find(data_dir, "hellaswag", ("data", "default"), "train"))] if shots else []
    docs = _with_fewshot(docs, pool, fewshot_indices(len(pool), len(docs), shots, extra=True),
                         lambda d: f"{d[0]} {d[1][d[2]]}\n\n")
    keep = _subset(len(docs), n, seed)
    r = multiple_choice(engine, scorer, depth, [docs[i] for i in keep])
    r.update(shots=shots, seed=seed if len(keep) < len(docs) else None)
    return r


def _arc_doc(r):
    labels = list(r["choices"]["label"])
    if r["answerKey"] not in labels:
        return None
    return f"Question: {r['question']}\nAnswer:", list(r["choices"]["text"]), labels.index(r["answerKey"])


def arc(engine, scorer, data_dir, depth, shots=0, config="ARC-Challenge"):
    """lm-evaluation-harness ``arc_challenge`` / ``arc_easy`` (``config``) on the test split, with ``shots`` examples
    from the training split."""
    docs = [d for d in map(_arc_doc, _parquet(_find(data_dir, "ai2_arc", config, "test"))) if d]
    pool = [d for d in map(_arc_doc, _parquet(_find(data_dir, "ai2_arc", config, "train"))) if d] if shots else []
    docs = _with_fewshot(docs, pool, fewshot_indices(len(pool), len(docs), shots), lambda d: f"{d[0]} {d[1][d[2]]}\n\n")
    r = multiple_choice(engine, scorer, depth, docs)
    r["shots"] = shots
    return r


def _winogrande_doc(r):
    """(the sentence up to the blank with each option filled in, the rest of the sentence, gold index):
    lm-evaluation-harness preprocess_winogrande's doc_to_choice / doc_to_target / doc_to_text."""
    i = r["sentence"].index("_")
    return [r["sentence"][:i] + o for o in (r["option1"], r["option2"])], r["sentence"][i + 1 :].strip(), \
        {"1": 0, "2": 1}[r["answer"]]


def winogrande(engine, scorer, data_dir, depth, shots=0):
    """lm-evaluation-harness ``winogrande`` (winogrande_xl, the validation split; partial scoring): the same
    continuation, " " + the rest of the sentence, scored after each option's context; ``acc``: the option under which
    it is likelier. A few-shot example is the sentence with its right option, " ", the rest and "\\n\\n"."""
    docs = [_winogrande_doc(r) for r in _parquet(_find(data_dir, "winogrande", "winogrande_xl", "validation"))]
    pool = [_winogrande_doc(r) for r in _parquet(_find(data_dir, "winogrande", "winogrande_xl", "train"))] if shots else []
    idx = fewshot_indices(len(pool), len(docs), shots, extra=True)
    tok = engine.tokenizer
    prefixes = ["".join(f"{pool[j][0][pool[j][2]]} {pool[j][1]}\n\n" for j in fs) for fs in idx]
    pairs = [continuation_pair(tok, pre + c, " " + rest) for pre, (ctxs, rest, _) in zip(prefixes, docs) for c in ctxs]
    lls = scorer.continuation_logprobs(pairs, depth)
    items = [int((lls[2 * i + 1] > lls[2 * i]) == bool(gold)) for i, (_, _, gold) in enumerate(docs)]
    return {"acc": sum(items) / len(docs), "n": len(docs), "shots": shots, "items": "".join(map(str, items)),
            "items_digest": items_digest(([pre + c for c in ctxs], rest, gold)
                                         for pre, (ctxs, rest, gold) in zip(prefixes, docs))}


def commonsense_qa(engine, scorer, data_dir, depth, shots=0):
    """lm-evaluation-harness ``commonsense_qa`` (the validation split): "Question: ...\\nA. ...\\nE. ...\\nAnswer:", the
    letter A-E with the highest log-probability (as MMLU), ``shots`` examples from the training split."""
    L = "ABCDE"

    def text(x):
        return (f"Question: {x['question'].strip()}\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(x["choices"]["text"]))
                + "Answer:")

    docs = _parquet(_find(data_dir, "commonsense_qa", ("data", "default"), "validation"))
    pool = _parquet(_find(data_dir, "commonsense_qa", ("data", "default"), "train")) if shots else []
    idx = fewshot_indices(len(pool), len(docs), shots, extra=True)
    texts = ["".join(f"{text(pool[j])} {pool[j]['answerKey']}\n\n" for j in fs) + text(x) for x, fs in zip(docs, idx)]
    items = _letters(engine, scorer, depth, texts, [L.index(x["answerKey"]) for x in docs], L)
    return {"acc": sum(items) / len(docs), "n": len(docs), "shots": shots, "items": "".join(map(str, items)),
            "items_digest": items_digest((t, x["answerKey"]) for t, x in zip(texts, docs))}


# NVIDIA ADLR's tasks in NVIDIA's lm-evaluation-harness fork (nvidia-lm-eval 26.3, lm_eval/tasks/custom): the
# protocol of the Dory paper (arXiv 2611.03998, Table 1)
ADLR_GSM8K_SHOTS = (  # adlr_gsm8k_fewshot_cot.yaml fewshot_config.samples (question, target)
    ("There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there "
     "will be 21 trees. How many trees did the grove workers plant today?",
     "There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been "
     "21 - 15 = 6. So the answer is \\boxed{6}."),
    ("If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
     "There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. So the answer is \\boxed{5}."),
    ("Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
     "Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they "
     "had 74 - 35 = 39. So the answer is \\boxed{39}."),
    ("Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason "
     "give to Denny?",
     "Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. So the "
     "answer is \\boxed{8}."),
    ("Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
     "Shawn started with 5 toys. If he got 2 toys each from his mom and dad, then that is 4 more toys. 5 + 4 = 9. So "
     "the answer is \\boxed{9}."),
    ("There were nine computers in the server room. Five more computers were installed each day, from monday to "
     "thursday. How many computers are now in the server room?",
     "There were originally 9 computers. For each of 4 days, 5 more computers were added. So 5 * 4 = 20 computers were "
     "added. 9 + 20 is 29. So the answer is \\boxed{29}."),
    ("Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls "
     "did he have at the end of wednesday?",
     "Michael started with 58 golf balls. After losing 23 on tuesday, he had 58 - 23 = 35. After losing 2 more, he had "
     "35 - 2 = 33 golf balls. So the answer is \\boxed{33}."),
    ("Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
     "Olivia had 23 dollars. 5 bagels for 3 dollars each will be 5 x 3 = 15 dollars. So she has 23 - 15 dollars left. "
     "23 - 15 is 8. So the answer is \\boxed{8}."),
)
ADLR_GSM8K_UNTIL = ("Problem:", "Question:", "Q:", "</s>", "<|im_end|>")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def _last_boxed(text: str) -> str | None:
    """The content of the text's last ``\\boxed{...}`` (braces matched), or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return None


def math_answer(text: str) -> float | None:
    """The number a GSM8K solution answers, as math_verify's ``parse`` finds it first: the last ``\\boxed{...}`` (its
    number), else the text's last number; thousands separators dropped. (Not math_verify itself, which also parses
    LaTeX expressions: GSM8K's references are plain numbers.)"""
    boxed = _last_boxed(text)
    nums = _NUMBER.findall(boxed if boxed is not None else text)
    if not nums:
        return None
    try:
        return float((nums[0] if boxed is not None else nums[-1]).replace(",", ""))
    except ValueError:
        return None


def adlr_gsm8k(engine, data_dir, depth, n=None, shots=8):
    """NVIDIA ``adlr_gsm8k_fewshot_cot`` (the Dory paper's GSM8K): the first ``shots`` of eight fixed chain-of-thought
    examples ending in "So the answer is \\boxed{N}." as "Problem: ...\\nSolution: ...", greedy generation of at most
    1024 tokens cut at "Problem:", "Question:", "Q:", "</s>", "<|im_end|>"; ``acc``: the answer (``math_answer``)
    equals the reference number."""
    if shots > len(ADLR_GSM8K_SHOTS):
        raise ValueError(f"adlr_gsm8k has {len(ADLR_GSM8K_SHOTS)} few-shot examples, asked for {shots}")
    test = _parquet(_find(data_dir, "gsm8k", "main", "test"))[: n or None]
    fewshot = "".join(f"Problem: {q}\nSolution: {a}\n\n" for q, a in ADLR_GSM8K_SHOTS[:shots])
    prompts = [fewshot + f"Problem: {x['question']}\nSolution:" for x in test]
    t = time.time()
    outs = engine.generate(prompts, {"max_new_tokens": 1024, "temperature": 0.0, "num_loops": depth})
    dt = time.time() - t
    items = []
    for x, o in zip(test, outs):
        text = o["text"]
        for stop in ADLR_GSM8K_UNTIL:
            text = text.split(stop)[0]
        pred, gold = math_answer(text), float(x["answer"].split("####")[-1].strip().replace(",", ""))
        items.append(int(pred is not None and abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))))
    return {"acc": sum(items) / len(test), "n": len(test), "shots": shots, "gen_seconds": dt,
            "gen_tokens": sum(o["meta_info"]["completion_tokens"] for o in outs), "items": "".join(map(str, items)),
            "items_digest": items_digest((p, x["answer"]) for p, x in zip(prompts, test))}


def _arc_llama_doc(r):
    """NVIDIA adlr_arc utils.py: "Question: ...\nA. ...\nB. ...\nAnswer:" and the letters as the choices."""
    texts = list(r["choices"]["text"])
    letters = "ABCDE"[: len(texts)]
    text = f"Question: {r['question']}" + "".join(f"\n{letters[i]}. {c}" for i, c in enumerate(texts)) + "\nAnswer:"
    key = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}.get(r["answerKey"], r["answerKey"])
    return text, list(letters), "ABCDE".index(key)


def adlr_arc(engine, scorer, data_dir, depth, shots=0, config="ARC-Challenge"):
    """NVIDIA ``adlr_arc_challenge_llama`` (the Dory paper's "ARC-Challenge (Llama)"): the choices listed with letters,
    the letter scored after "Answer:" (acc_norm = acc: every choice is one character), ``shots`` examples from the
    training split."""
    docs = [_arc_llama_doc(r) for r in _parquet(_find(data_dir, "ai2_arc", config, "test"))]
    pool = [_arc_llama_doc(r) for r in _parquet(_find(data_dir, "ai2_arc", config, "train"))] if shots else []
    docs = _with_fewshot(docs, pool, fewshot_indices(len(pool), len(docs), shots), lambda d: f"{d[0]} {d[1][d[2]]}\n\n")
    r = multiple_choice(engine, scorer, depth, docs)
    r["shots"] = shots
    return r


def _race_problem(p, answer=True):
    """NVIDIA adlr_race preprocess_race.py ``problem_to_text``."""
    return "\n".join([f"Question: {p['question'].strip()}",
                      *[f"{c}: {o}" for c, o in zip(string.ascii_uppercase, p["options"])],
                      f"Answer: {p['answer'] if answer else ''}"])


def adlr_race(engine, scorer, data_dir, depth):
    """NVIDIA ``adlr_race`` (RACE high, test: 1045 passages): the article, its earlier questions with their answers,
    then its last question, whose answer letter is scored (zero-shot; ``acc``)."""
    docs = []
    for r in _parquet(_find(data_dir, "race", "high", "test")):
        problems = ast.literal_eval(r["problems"]) if isinstance(r["problems"], str) else list(r["problems"])
        text = "Article: " + r["article"] + "\n\n" + "".join(_race_problem(p) + "\n\n" for p in problems[:-1])
        last = problems[-1]
        letters = string.ascii_uppercase[: len(last["options"])]
        docs.append((text + _race_problem(last, answer=False), list(letters), letters.index(last["answer"])))
    r = multiple_choice(engine, scorer, depth, docs)
    r["shots"] = 0
    return r


# the runner's call of each task: (adapter, depth, the runner's arguments) -> result; ``a.task_shots``: the few-shot
# count of each task (accuracy.py: the task's default, a --preset's, --shots)
RUNS = {
    "gsm8k": lambda ev, d, a: gsm8k(ev, a.data_dir, d, a.gsm8k_n or None, shots=a.task_shots["gsm8k"],
                                    split=a.gsm8k_split),
    "mmlu": lambda ev, d, a: mmlu(ev, ev.scorer, a.data_dir, d, a.mmlu_n, shots=a.task_shots["mmlu"]),
    "hellaswag": lambda ev, d, a: hellaswag(ev, ev.scorer, a.data_dir, d, a.hellaswag_n, shots=a.task_shots["hellaswag"]),
    "arc": lambda ev, d, a: arc(ev, ev.scorer, a.data_dir, d, shots=a.task_shots["arc"]),
    "arc_easy": lambda ev, d, a: arc(ev, ev.scorer, a.data_dir, d, shots=a.task_shots["arc_easy"], config="ARC-Easy"),
    "winogrande": lambda ev, d, a: winogrande(ev, ev.scorer, a.data_dir, d, shots=a.task_shots["winogrande"]),
    "commonsense_qa": lambda ev, d, a: commonsense_qa(ev, ev.scorer, a.data_dir, d, shots=a.task_shots["commonsense_qa"]),
    "mmlu_str": lambda ev, d, a: mmlu_str(ev, a.data_dir, d, a.mmlu_n, shots=a.task_shots["mmlu_str"]),
    "adlr_gsm8k": lambda ev, d, a: adlr_gsm8k(ev, a.data_dir, d, a.gsm8k_n or None, shots=a.task_shots["adlr_gsm8k"]),
    "adlr_arc_challenge": lambda ev, d, a: adlr_arc(ev, ev.scorer, a.data_dir, d, shots=a.task_shots["adlr_arc_challenge"]),
    "adlr_race": lambda ev, d, a: adlr_race(ev, ev.scorer, a.data_dir, d),
}
