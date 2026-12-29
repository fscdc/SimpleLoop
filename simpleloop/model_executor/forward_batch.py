"""The per-forward input handed to the model (cf. SGLang's ``ForwardBatch``)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import IntEnum, auto
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import torch

from simpleloop.kernels import use_triton

if TYPE_CHECKING:
    from simpleloop.attention.base import AttentionBackend
    from simpleloop.loop.cache_layout import CacheLayout
    from simpleloop.mem_cache.memory_pool import LoopKVPool, ReqToTokenPool


def skip_unused_rows() -> bool:
    """Whether CUDA graphs whose rows are not all used (a depth graph's stopped and padding rows, a stage graph's
    padding rows) mark the used ones (``ForwardBatch.active_rows``), so that the model skips work for the others:
    ``SIMPLELOOP_SKIP_UNUSED_ROWS`` (default on; ``0`` runs every kernel on every row, the used rows' outputs the same
    bit for bit: an A/B switch). Read when the graphs are built."""
    return os.environ.get("SIMPLELOOP_SKIP_UNUSED_ROWS", "1") != "0"


@dataclass(frozen=True)
class KVFamilyMap:
    """Which KV family each slot belongs to (``ModelRunner.families``)."""

    slot_family: dict
    state_family: dict
    windows: tuple  # window per family (None for family 0)


class ForwardMode(IntEnum):
    EXTEND = auto()  # prefill / chunked prefill; the prefix may come from the cache
    DECODE = auto()  # exactly one new token per request
    TARGET_VERIFY = auto()  # speculative verification: extend-like, logits at every token

    def is_extend(self) -> bool:
        return self in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY)


@dataclass
class ForwardBatch:
    forward_mode: ForwardMode
    input_ids: torch.Tensor  # [T]
    positions: torch.Tensor  # [T]
    out_cache_loc: torch.Tensor  # [T] token slots that receive this forward's KV
    req_pool_indices: list[int]  # [B]
    seq_lens: list[int]  # [B] KV length after this forward (prefix + extend)
    extend_lens: list[int]  # [B] tokens computed in this forward
    # Per-request depth. Requests are ordered by non-increasing depth so the set of
    # requests still looping at iteration r is always a prefix of the batch.
    num_loops: list[int]

    req_to_token_pool: "ReqToTokenPool"
    kv_pool: "LoopKVPool"
    attn_backend: "AttentionBackend"
    cache_layout: "CacheLayout"

    logits_mode: str = "last"  # "last": one row per request; "all": every token
    # [T] request-pool row of every token (for per-token gathers such as conv windows).
    token_rows: torch.Tensor | None = None
    # Windowed KV families (see ``KVFamily``): [T] rows of every family, index 0 being
    # ``out_cache_loc``; None when the layout has one family.
    out_cache_locs: list[torch.Tensor] | None = None
    kv_map: "KVFamilyMap | None" = None
    # Mixed step: (n, m) when the batch is one fresh prompt of n tokens followed by m
    # requests with one token each (the decoding requests), in that order: the layout the
    # mixed CUDA graphs replay (see CudaGraphRunner). None: any other batch.
    mixed_split: tuple[int, int] | None = None
    # Image rows of the batch (``multimodal.MMBatch``): the model writes their encoder rows in
    # place of the placeholders' embeddings. Such a batch runs eagerly (no CUDA graph).
    mm: Any = None
    # [T] int32 on the device: ``extend_offsets`` given (a chunk graph's static buffer, rewritten
    # before every replay: in a graph the host-built offsets of several requests would be baked in)
    ext_offsets: torch.Tensor | None = None
    # A sparse prefill forward (``mem_cache/state_rows.py``): family -> the rows allocated for it
    # (its tokens without one carry the dummy row 0 in ``out_cache_locs``)
    sparse_rows: dict = field(default_factory=dict)
    # [B] int64 on the device: the rows whose output the forward needs (each request's last token), when the last
    # loop pass may run its last layer's o_proj / MLP on them alone (``model_executor/prune.py``; set by
    # ``ModelRunner.forward`` for that forward only). The loop state the last pass returns then has these rows only.
    keep_rows: torch.Tensor | None = None
    # [T] bool on the device: the rows whose output this forward uses (a depth graph's running requests, a stage
    # graph's requests; ``skip_unused_rows``); a model may skip work for the others that no used row depends on. None:
    # every row
    active_rows: torch.Tensor | None = None
    # A mixed-stage forward's loop pass (``loop/stage.py``): each request's pass (host), and per KV family [T] int64
    # row offsets of each token's pass in the stacked slots (``LoopKVPool(stacked=True)``: pass p of a row is
    # ``LoopKVPool.pass_offset(p, g)`` rows on from the pass-0 slot). ``out_cache_locs`` hold the offsets already, the
    # attention backend builds its tables from ``passes``, ``token_window`` adds them.
    passes: list[int] | None = None
    pass_offsets: list[torch.Tensor] | None = None

    # Filled by the attention backend / rotary layers; valid for this batch only.
    attn_metadata: Any = None
    scratch: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(a < b for a, b in zip(self.num_loops, self.num_loops[1:])):
            raise ValueError("ForwardBatch requests must be sorted by non-increasing depth")
        self.extend_start_loc = [0, *accumulate(self.extend_lens)][:-1]

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)

    @property
    def num_tokens(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def prefix_lens(self) -> list[int]:
        return [s - e for s, e in zip(self.seq_lens, self.extend_lens)]

    # ------------------------------------------------------------ KV families
    def loc_of_slot(self, slot: int) -> torch.Tensor:
        """[T] rows that receive this forward's K/V in KV slot ``slot``."""
        if self.out_cache_locs is None:
            return self.out_cache_loc
        return self.out_cache_locs[self.kv_map.slot_family[slot]]

    def loc_of_state(self, slot: int) -> torch.Tensor:
        """[T] rows that receive this forward's inputs in state slot ``slot``."""
        if self.out_cache_locs is None:
            return self.out_cache_loc
        return self.out_cache_locs[self.kv_map.state_family[slot]]

    def state_family(self, slot: int) -> int:
        return 0 if self.out_cache_locs is None else self.kv_map.state_family[slot]

    def token_window(self, k: int, family: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows (in ``family``) of the ``k`` most recent tokens of each token's request,
        current token first: (slots [T, k] int64, valid [T, k] bool; False before
        position 0). Shared by every short-convolution visit of the batch."""
        key = ("token_window", k, family)
        if key not in self.scratch and use_triton(self.positions):
            from simpleloop.kernels.triton_ops import row_slots

            self.scratch[key] = row_slots(self.req_to_token_pool.tables[family], self.token_rows, self.positions, k,
                                          None if self.pass_offsets is None else self.pass_offsets[family])
        if key not in self.scratch:
            lags = torch.arange(k, device=self.positions.device)
            pos = self.positions[:, None] - lags[None, :]
            valid = pos >= 0
            rows = self.req_to_token_pool.tables[family]
            slots = rows[self.token_rows[:, None], pos.clamp(min=0)]
            if self.pass_offsets is not None:
                slots = slots + self.pass_offsets[family][:, None]
            self.scratch[key] = (slots, valid)
        return self.scratch[key]

    def extend_offsets(self) -> torch.Tensor:
        """[T] int32: index of each token among its request's tokens in this forward
        (0 for every decode token). Fused conv kernels read history newer than that
        from the input rows rather than from the state slots being written."""
        if self.ext_offsets is not None:
            return self.ext_offsets
        key = "extend_offsets"
        if key not in self.scratch:
            dev = self.positions.device
            if self.forward_mode == ForwardMode.DECODE:
                off = torch.zeros(self.num_tokens, dtype=torch.int32, device=dev)
            elif self.batch_size == 1:  # on the device: a host copy would not survive graph capture
                off = torch.arange(self.num_tokens, dtype=torch.int32, device=dev)
            elif self.mixed_split is not None:  # (on the device as well: mixed graphs)
                n, m = self.mixed_split
                off = torch.cat([torch.arange(n, dtype=torch.int32, device=dev), torch.zeros(m, dtype=torch.int32, device=dev)])
            else:
                from simpleloop.utils.device import h2d

                # (vectorized: a list of every token's index took 0.6 ms of host time at 16k tokens, with the
                # device waiting, as this runs at the first attention layer)
                lens = torch.tensor(self.extend_lens, dtype=torch.int64)
                first = torch.cumsum(lens, 0) - lens
                off = h2d(torch.arange(int(lens.sum()), dtype=torch.int64) - torch.repeat_interleave(first, lens),
                          torch.int32, dev)
            self.scratch[key] = off
        return self.scratch[key]

    def num_active(self, loop_idx: int) -> int:
        """How many leading requests still run loop iteration ``loop_idx``."""
        return sum(1 for n in self.num_loops if n > loop_idx)

    def select(self, rows: list[int], num_loops: list[int]) -> tuple["ForwardBatch", torch.Tensor | None]:
        """Requests ``rows`` of this batch, in that order, at depths ``num_loops`` (non-increasing): the batch the
        rest of a forward runs when its depths are decided after its first loops (``num_loops="auto"``), and
        the indices of its tokens among this batch's ([T'] on the device; None: this batch itself, its depths
        set in place)."""
        if any(a < b for a, b in zip(num_loops, num_loops[1:])):
            raise ValueError("ForwardBatch requests must be sorted by non-increasing depth")
        if self.sparse_rows:  # (the automatic-depth path builds dense forwards: Scheduler._run_auto)
            raise NotImplementedError("ForwardBatch.select of a sparse forward (checkpointed state rows): the "
                                      "sub-batch would lose its sparse_rows")
        if list(rows) == list(range(self.batch_size)):
            self.num_loops = list(num_loops)
            self.scratch.pop("views", None)  # (prefix views of the old depths)
            return self, None
        assert self.mm is None and self.mixed_split is None and self.ext_offsets is None
        starts = self.extend_start_loc
        idx = torch.cat([torch.arange(starts[i], starts[i] + self.extend_lens[i], dtype=torch.int64) for i in rows])
        idx = idx.to(self.input_ids.device)
        sub = ForwardBatch(
            forward_mode=self.forward_mode,
            input_ids=self.input_ids[idx],
            positions=self.positions[idx],
            out_cache_loc=self.out_cache_loc[idx],
            req_pool_indices=[self.req_pool_indices[i] for i in rows],
            seq_lens=[self.seq_lens[i] for i in rows],
            extend_lens=[self.extend_lens[i] for i in rows],
            num_loops=list(num_loops),
            req_to_token_pool=self.req_to_token_pool,
            kv_pool=self.kv_pool,
            attn_backend=self.attn_backend,
            cache_layout=self.cache_layout,
            logits_mode=self.logits_mode,
            token_rows=None if self.token_rows is None else self.token_rows[idx],
            out_cache_locs=None if self.out_cache_locs is None else [loc[idx] for loc in self.out_cache_locs],
            kv_map=self.kv_map,
        )
        return sub, idx

    def prefix_view(self, num_reqs: int) -> "ForwardBatch":
        """The first ``num_reqs`` requests; their tokens are a contiguous prefix."""
        if num_reqs == self.batch_size:
            return self
        cached = self.scratch.setdefault("views", {}).get(num_reqs)
        if cached is not None:
            return cached
        n_tok = sum(self.extend_lens[:num_reqs])
        view = ForwardBatch(
            forward_mode=self.forward_mode,
            input_ids=self.input_ids[:n_tok],
            positions=self.positions[:n_tok],
            out_cache_loc=self.out_cache_loc[:n_tok],
            req_pool_indices=self.req_pool_indices[:num_reqs],
            seq_lens=self.seq_lens[:num_reqs],
            extend_lens=self.extend_lens[:num_reqs],
            num_loops=self.num_loops[:num_reqs],
            req_to_token_pool=self.req_to_token_pool,
            kv_pool=self.kv_pool,
            attn_backend=self.attn_backend,
            cache_layout=self.cache_layout,
            logits_mode=self.logits_mode,
            token_rows=None if self.token_rows is None else self.token_rows[:n_tok],
            out_cache_locs=None if self.out_cache_locs is None else [loc[:n_tok] for loc in self.out_cache_locs],
            kv_map=self.kv_map,
            sparse_rows=self.sparse_rows,
        )
        self.attn_backend.init_forward_metadata(view)
        self.scratch["views"][num_reqs] = view
        return view
