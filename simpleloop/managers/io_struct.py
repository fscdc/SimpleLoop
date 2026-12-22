from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from numbers import Integral, Real


@dataclass
class SamplingParams:
    max_new_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    stop_token_ids: list[int] | None = None
    ignore_eos: bool = False
    return_logprob: bool = False
    # Per-request loop depth; None -> server default. Must lie in the checkpoint's
    # trained range and not exceed the server's max_loops. "auto": chosen by the engine's
    # depth head from the prompt (docs/user_guide/loop_depth.md#automatic-depth).
    num_loops: int | str | None = None
    # Samples per prompt. The copies share the prompt's KV through the prefix cache (the
    # first copy computes it, the others wait one step and reuse it).
    n: int = 1

    def __post_init__(self) -> None:
        # Counts are whole numbers >= 1, and only None means "unset" (num_loops): num_loops=0 was read as the
        # default depth, max_new_tokens=0 still produced a token (the budget is looked at after each token);
        # both are refused now, as the HTTP front refuses them
        self.max_new_tokens = _count("max_new_tokens", self.max_new_tokens)
        self.n = _count("n", self.n)
        if isinstance(self.num_loops, str):
            if self.num_loops != "auto":
                raise ValueError(f"num_loops must be an integer or 'auto', got {self.num_loops!r}")
        elif self.num_loops is not None:
            self.num_loops = _count("num_loops", self.num_loops)
        # checked here, before the request joins a batch: a value the sampler cannot take fails the step of
        # every request in its batch
        for name in ("temperature", "top_p", "min_p"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number, got {v!r}")
        # (as the HTTP front: out of these ranges no token may be left to sample from, on a GPU a device-side assert)
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if not 0 <= self.min_p <= 1:
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")
        if self.stop_token_ids is not None and not (isinstance(self.stop_token_ids, Collection) and all(
                isinstance(t, Integral) and not isinstance(t, bool) for t in self.stop_token_ids)):
            raise ValueError(f"stop_token_ids must be a list of token ids, got {self.stop_token_ids!r}")
        if isinstance(self.top_k, float) and self.top_k.is_integer():
            self.top_k = int(self.top_k)
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, Integral):
            raise ValueError(f"top_k must be an integer, got {self.top_k!r}")

    @classmethod
    def from_dict(cls, d: dict | None) -> "SamplingParams":
        return cls(**(d or {}))


def _count(name: str, v) -> int:
    """``v`` as an int >= 1 (a float with an integer value too, as ``top_k`` takes it); else ValueError."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, bool) or not isinstance(v, Integral):
        raise ValueError(f"{name} must be an integer, got {v!r}")
    if v < 1:
        raise ValueError(f"{name} must be >= 1, got {v}")
    return int(v)
