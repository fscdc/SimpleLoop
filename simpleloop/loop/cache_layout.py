"""Mapping from attention *visits* to KV *slots*.

A looped model visits the same physical attention layer several times per token.
Each visit ``(layer_id, loop_idx)`` reads and/or writes one KV *slot* (one buffer,
the analogue of a "layer" in a normal KV cache). A KV policy is nothing more than
the shape of this map:

* ``per_loop``  - every visit owns a slot (Ouro, Nanbeige, Inkling, Dory per_loop)
* ``last_loop`` - all loops of a layer share one slot and overwrite it, so earlier
  tokens are only visible through their last-loop KV (Dory last_loop)
* model-specific layouts, e.g. IQuest: loop 0 owns a full slot that later loops read
  without writing, and each later loop owns a small sliding-window slot.
* converted checkpoints (``train/retrofit.py``): ``share_prev(k)`` - passes 1..k own a slot,
  later passes read pass k's slot without writing (a read-only visit: ``writes()`` is False);
  ``first_global_window(w)`` - passes 2+ own a w-token window slot and also read pass 1's
  slot (``extra_reads()``), IQuest's layout for a loop block.

Non-looped (prelude/coda) layers are visited once, under ``loop_idx = 0``.

A layout can also hold *state slots*: per-token buffers for recurrent state that is
read over a short token window, e.g. the inputs of causal short convolutions
(Inkling's conv states). Storing them per token slot, like KV, keeps paging, prefix
caching, chunked prefill and speculative rollback exact without per-request state
copies; a visit ``(layer_id, loop_idx, kind)`` maps to one state slot.
vLLM/SGLang encode the same idea with "virtual layer ids" (``loop * L + layer``);
making it an explicit object lets the KV pool, the prefix cache and the schedule
record reason about it instead of hard-coding per-architecture multipliers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from simpleloop.loop.spec import FIRST_GLOBAL_WINDOW, LAST_LOOP, PER_LOOP, SHARE_PREV, parse_kv_policy


@dataclass(frozen=True)
class KVSlotSpec:
    num_kv_heads: int
    head_dim: int
    v_head_dim: int | None = None
    # Number of most recent tokens visible to a query, including itself. None = full.
    sliding_window: int | None = None

    @property
    def v_dim(self) -> int:
        return self.head_dim if self.v_head_dim is None else self.v_head_dim

    def bytes_per_token(self, dtype_size: int) -> int:
        return self.num_kv_heads * (self.head_dim + self.v_dim) * dtype_size


@dataclass(frozen=True)
class StateSlotSpec:
    dim: int
    window: int  # tokens read per query, including itself (e.g. conv kernel size)
    # the slot's element type (a ``torch.dtype``); None: the KV pool's. A recurrent state kept in float32 beside a
    # bf16 pool (SenseNova-Loop's Gated DeltaNet state) sets it.
    dtype: object = None

    def bytes_per_token(self, dtype_size: int) -> int:
        return self.dim * (dtype_size if self.dtype is None else self.dtype.itemsize)


class CacheLayout:
    def __init__(self, policy: str):
        self.policy = policy
        self.slots: list[KVSlotSpec] = []
        self.slot_names: list[str] = []
        self._visits: dict[tuple[int, int], int] = {}
        # visits bound to a slot they read without writing it, and further slots a visit reads (read-only)
        self._read_only: set[tuple[int, int]] = set()
        self._extra_reads: dict[tuple[int, int], tuple[int, ...]] = {}
        self.state_slots: list[StateSlotSpec] = []
        self.state_names: list[str] = []
        self._state_visits: dict[tuple[int, int, str], int] = {}

    # ---- building ----
    def add_slot(self, spec: KVSlotSpec, name: str) -> int:
        self.slots.append(spec)
        self.slot_names.append(name)
        return len(self.slots) - 1

    def add_state_slot(self, spec: StateSlotSpec, name: str) -> int:
        self.state_slots.append(spec)
        self.state_names.append(name)
        return len(self.state_slots) - 1

    def bind_state(self, layer_id: int, loop_idx: int, kind: str, slot: int) -> None:
        key = (layer_id, loop_idx, kind)
        if key in self._state_visits:
            raise ValueError(f"state visit {key} already bound")
        self._state_visits[key] = slot

    def state_slot(self, layer_id: int, loop_idx: int, kind: str) -> int:
        try:
            return self._state_visits[(layer_id, loop_idx, kind)]
        except KeyError:
            raise KeyError(f"no state slot {kind!r} for layer {layer_id} at loop {loop_idx}") from None

    def bind(self, layer_id: int, loop_idx: int, slot: int, write: bool = True) -> None:
        """``write=False``: the visit reads ``slot`` (another visit's KV) and writes none."""
        key = (layer_id, loop_idx)
        if key in self._visits:
            raise ValueError(f"visit {key} already bound to slot {self._visits[key]}")
        self._visits[key] = slot
        if not write:
            self._read_only.add(key)

    def bind_read(self, layer_id: int, loop_idx: int, slot: int) -> None:
        """One more slot the visit reads without writing (``first_global_window``: pass 1's slot)."""
        key = (layer_id, loop_idx)
        self._extra_reads[key] = self._extra_reads.get(key, ()) + (slot,)

    # ---- queries ----
    def slot(self, layer_id: int, loop_idx: int = 0) -> int:
        try:
            return self._visits[(layer_id, loop_idx)]
        except KeyError:
            raise KeyError(
                f"no KV slot for layer {layer_id} at loop {loop_idx} "
                f"(policy={self.policy}); was the layout built for enough loops?"
            ) from None

    def writes(self, layer_id: int, loop_idx: int = 0) -> bool:
        """Whether the visit writes its K/V into its slot (False: a read-only visit of another visit's slot)."""
        return (layer_id, loop_idx) not in self._read_only

    def extra_reads(self, layer_id: int, loop_idx: int = 0) -> tuple[int, ...]:
        """Slots the visit reads besides its own (none for most layouts)."""
        return self._extra_reads.get((layer_id, loop_idx), ())

    def visits(self) -> list[tuple[int, int, int]]:
        """All bound visits as (layer_id, loop_idx, slot)."""
        return [(layer, loop, slot) for (layer, loop), slot in self._visits.items()]

    def pass_stacks(self) -> tuple[list[list[int]], list[list[int]]]:
        """(KV, state) slots of each layer (and state kind) that owns a slot of its own per pass, in pass order:
        the slots a pool may keep stacked (``LoopKVPool(stacked=True)``). Layers visited once, and layouts whose
        passes share or read slots, have none."""
        def stacks(visits):
            by_key: dict = {}
            for key, slot in visits.items():
                by_key.setdefault(key[:1] + key[2:], {})[key[1]] = slot
            out = []
            for _, passes in sorted(by_key.items()):
                slots = [passes.get(p) for p in range(len(passes))]
                if len(slots) > 1 and None not in slots and len(set(slots)) == len(slots):
                    out.append(slots)
            return out

        if self._read_only or self._extra_reads:
            return [], []
        return stacks(self._visits), stacks(self._state_visits)

    def unstacked(self, layer_ids: Iterable[int]) -> list[str]:
        """Visits of the layers ``layer_ids`` whose passes do not each own a slot of one stack (``pass_stacks``): "layer
        L KV" / "layer L state K". A mixed-stage pass (``loop/stage.py``) reaches every pass through the pass-0 slot
        of a stack, so it needs none."""
        kv, state = self.pass_stacks()
        kv_heads, state_heads = {s[0] for s in kv}, {s[0] for s in state}
        out = []
        for lid in layer_ids:
            if self._visits.get((lid, 0)) not in kv_heads:
                out.append(f"layer {lid} KV")
            out += [f"layer {lid} state {kind}" for (layer, loop, kind), slot in self._state_visits.items()
                    if layer == lid and loop == 0 and slot not in state_heads]
        return out

    @property
    def num_slots(self) -> int:
        return len(self.slots)

    def bytes_per_token(self, dtype_size: int) -> int:
        kv = sum(s.bytes_per_token(dtype_size) for s in self.slots)
        return kv + sum(s.bytes_per_token(dtype_size) for s in self.state_slots)

    def summary(self) -> str:
        windows = sum(1 for s in self.slots if s.sliding_window is not None)
        extra = f", state_slots={len(self.state_slots)}" if self.state_slots else ""
        return f"CacheLayout(policy={self.policy}, slots={self.num_slots}, swa_slots={windows}{extra})"


def build_layout(
    policy: str,
    attn_slots: dict[int, KVSlotSpec],
    looped_layers: Iterable[int],
    max_loops: int,
) -> CacheLayout:
    """Layout for the common case: prelude/coda layers once, looped layers by policy.

    Slots are ordered loop-major (all loop-0 slots first), which keeps the slots a
    shallow request never touches at the end of the list.

    ``share_prev(k)``: loops 0..k-1 of a looped layer own a slot each; a later loop is bound to loop k-1's slot
    read-only. ``first_global_window(w)``: loop 0 owns the layer's full slot; every later loop owns a slot of a
    w-token sliding window (or the layer's own window, if narrower) and reads loop 0's slot (``extra_reads``)."""
    looped = set(looped_layers)
    name, arg = parse_kv_policy(policy)
    layout = CacheLayout(policy)
    shared: dict[int, int] = {}
    for loop_idx in range(max_loops):
        for layer_id, spec in sorted(attn_slots.items()):
            if layer_id not in looped:
                if loop_idx == 0:
                    layout.bind(layer_id, 0, layout.add_slot(spec, f"L{layer_id}"))
                continue
            if name == PER_LOOP:
                slot = layout.add_slot(spec, f"L{layer_id}.r{loop_idx}")
            elif name == LAST_LOOP:
                if layer_id not in shared:
                    shared[layer_id] = layout.add_slot(spec, f"L{layer_id}.shared")
                slot = shared[layer_id]
            elif name == SHARE_PREV:
                if loop_idx < (arg or 1):
                    slot = shared[layer_id] = layout.add_slot(spec, f"L{layer_id}.r{loop_idx}")
                else:  # the last loop that owns a slot (loop k - 1)
                    layout.bind(layer_id, loop_idx, shared[layer_id], write=False)
                    continue
            elif name == FIRST_GLOBAL_WINDOW:
                if loop_idx == 0:
                    slot = shared[layer_id] = layout.add_slot(spec, f"L{layer_id}.r0")
                else:
                    # (a sliding-window layer keeps its window in every pass: never wider than its own)
                    w = arg if spec.sliding_window is None else min(arg, spec.sliding_window)
                    win = KVSlotSpec(spec.num_kv_heads, spec.head_dim, spec.v_head_dim, sliding_window=w)
                    slot = layout.add_slot(win, f"L{layer_id}.r{loop_idx}.w{arg}")
                    layout.bind_read(layer_id, loop_idx, shared[layer_id])
            else:
                raise ValueError(f"build_layout does not handle policy {policy!r}")
            layout.bind(layer_id, loop_idx, slot)
    return layout


def bind_state_slots(
    layout: CacheLayout,
    kinds: dict[int, dict[str, StateSlotSpec]],
    looped_layers: Iterable[int],
    max_loops: int,
) -> None:
    """One state slot per (layer, kind) for prelude/coda layers and per (layer, loop,
    kind) for looped layers (every loop keeps its own recurrent state)."""
    looped = set(looped_layers)
    for loop_idx in range(max_loops):
        for layer_id, specs in sorted(kinds.items()):
            if layer_id not in looped and loop_idx > 0:
                continue
            for kind, spec in specs.items():
                slot = layout.add_state_slot(spec, f"L{layer_id}.r{loop_idx}.{kind}")
                layout.bind_state(layer_id, loop_idx, kind, slot)


# ---------------------------------------------------------------------- families
@dataclass(frozen=True)
class KVFamily:
    """Slots whose rows are allocated together, in one index space of their own.

    Family 0 holds the full-attention KV slots: every token keeps a row in them. Every
    other family holds the slots of one window size (sliding-window KV slots and state
    slots read over ``window`` tokens): a query at position p reads only positions
    p - window + 1 .. p, so a request keeps rows for its last ``window - 1`` positions
    plus the tokens being computed, and older rows return to the family's allocator.
    """

    window: int | None
    kv_slots: tuple[int, ...]
    state_slots: tuple[int, ...]

    def bytes_per_token(self, layout: "CacheLayout", dtype_size: int) -> int:
        return (sum(layout.slots[s].bytes_per_token(dtype_size) for s in self.kv_slots)
                + sum(layout.state_slots[s].bytes_per_token(dtype_size) for s in self.state_slots))


def kv_families(layout: CacheLayout, windowed: bool = True) -> list[KVFamily]:
    """Family 0 (full KV), then one family per window size. ``windowed=False`` puts every
    slot in family 0: each token keeps a row in every slot (the layout before windows)."""
    if not windowed:
        return [KVFamily(None, tuple(range(layout.num_slots)), tuple(range(len(layout.state_slots))))]
    full = tuple(i for i, s in enumerate(layout.slots) if s.sliding_window is None)
    by_window: dict[int, tuple[list[int], list[int]]] = {}
    for i, s in enumerate(layout.slots):
        if s.sliding_window is not None:
            by_window.setdefault(s.sliding_window, ([], []))[0].append(i)
    for i, s in enumerate(layout.state_slots):
        by_window.setdefault(s.window, ([], []))[1].append(i)
    return [KVFamily(None, full, ())] + [KVFamily(w, tuple(kv), tuple(st)) for w, (kv, st) in sorted(by_window.items())]
