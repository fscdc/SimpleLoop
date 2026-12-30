"""The contract between a model file and the framework.

A looped model is written as a *loop program*:

    state = embed(input_ids)            # LoopState: dict of [num_tokens, ...] tensors
    state = prelude(state)              # layers before the loop (may be identity)
    for r in range(depth):              # depth chosen per request by the framework
        state = loop_step(state, r)     # injection + looped layers + per-loop norm
    hidden = coda(state)                # layers after the loop + final norm
    logits = compute_logits(hidden)

Rules that keep this composable:
* ``loop_step`` must not depend on the total depth (no "if last loop"); anything that
  only happens after the final iteration belongs in ``coda``.
* Attention visits go through ``LoopAttention(..., loop_idx)``; the model declares the
  KV slots in ``self.cache_layout`` (built from ``runtime.max_loops/kv_policy``).
* Parameter names mirror the HF checkpoint so ``load_weights`` stays a thin mapping,
  and loading is strict: unknown tensors or unloaded parameters raise.
"""

from __future__ import annotations

from typing import Iterable

import re

import torch
from torch import nn

from simpleloop.layers.linear import default_weight_loader
from simpleloop.loop.cache_layout import CacheLayout
from simpleloop.loop.runner import LoopState
from simpleloop.loop.spec import LoopRuntime, LoopSpec
from simpleloop.utils.hf_config import HFConfig

# ``init_dummy_weights``: norm weights (a per-pass copy's too: ``loop_q_norm.0.weight``), per-pass LoRA B factors
_DUMMY_NORM = re.compile(r"norm(\.\d+)?\.weight$")
_DUMMY_LORA_B = re.compile(r"loop_lora_\w+_b$")

# (fused param fragment, checkpoint fragment, shard id)
STANDARD_STACKED = [
    (".qkv_proj.", ".q_proj.", "q"),
    (".qkv_proj.", ".k_proj.", "k"),
    (".qkv_proj.", ".v_proj.", "v"),
    (".gate_up_proj.", ".gate_proj.", 0),
    (".gate_up_proj.", ".up_proj.", 1),
]


class LoopCausalLM(nn.Module):
    cache_layout: CacheLayout
    # Whether loop ranges are the whole program (no prelude / coda layers, the loop state
    # is the LM head's input): such ranges can be captured as CUDA graphs on their own
    # (``CudaGraphRunner`` extend graphs, used by depth-split speculative verification).
    loop_range_graphs = False
    # Whether an eager prefill forward waits for the host launching its kernels at any size that matters, also on
    # one GPU (Inkling 2 Mini: ~60 ms of launches on B200 whatever the forward's size). Such a model gets chunk
    # graphs on one device by default (``model_executor/chunk_graph.py``), and its prompts behind a prefix-cache
    # hit replay graphs too (``CudaGraphRunner.can_run_prefix``, ``Scheduler._mixed_candidate``).
    prefill_launch_bound = False
    # Whether prefill and mixed graphs take the coarser buckets below 1024 tokens (``COARSE_BUCKETS``: 64, 128, 256, ...,
    # 896, 1024) instead of one every 64 tokens: a model whose graphs are costly to capture (Inkling 2 Mini: the 35 more
    # graphs of the 64-token buckets took its B200 start-up from 57 to 66 s, for a level TTFT).
    coarse_graph_buckets = False
    # ``max_context_len`` left unset: the checkpoint's declared context, at most this (None: no cap). 131072 by
    # default: Dory's and Nanbeige's 262144 cost their short-prompt decode 0.5% on B200 (trtllm, round 8: graph
    # bounds and tables sized by the context); 262144-token prompts take ``max_context_len=262144``.
    default_context_cap: int | None = 1 << 17
    # ``chunked_prefill_size`` left unset on compute capability 10.0 or newer for a KV layout with windowed families
    # whose state rows are checkpointed (``mem_cache/state_rows.py``; None: the rule's 8192). Such a layout pays for
    # longer prefill forwards only in its sliding-window pool (``config/settings.py resolve_chunked_prefill_size``).
    windowed_chunk_tokens: int | None = None
    # Whether ``loop_step`` honours ``fb.keep_rows`` in its last pass (Dory: ``coda``, in its output section): the
    # last layer's o_proj / MLP on those rows only, the returned state holding them alone
    # (``model_executor/prune.py``); ``prune_shapes`` / ``prune_row_ops`` then name that layer's GEMM shapes and
    # row kernels for the engine's bit-equality check.
    prunes_final_layer = False
    # the pruned layer's attention asks the backend for the kept rows only (``LoopAttention.forward(kept=True)``,
    # ``AttentionBackend.forward_kept``; checked at start-up, ``ModelRunner._check_prune_attention``)
    prunes_final_attention = False
    # Whether the state rows (``CacheLayout`` state slots) are too large to keep per token (SenseNova-Loop's Gated
    # DeltaNet state): every extend forward then writes them only at each request's last ``window`` positions, with no
    # checkpoints between (``mem_cache/state_rows.py``, ``StateCheckpoints.always``), and the model's kernels write a
    # token's state only where its row is not the dummy row 0.
    sparse_state_rows_only = False
    # Mixed-stage loop passes (``depth_schedule="carry"``, ``loop/stage.py``): the keys of the loop state that a token's
    # prelude sets and every pass restarts from (kept per request between passes, ``StageRunner``); a model with such
    # passes also defines ``stage_state_shapes`` and ``loop_step``'s ``first``, and its ``stage_blocker`` returns None.
    stage_prelude_keys: tuple[str, ...] = ()

    def __init__(self, config: HFConfig, runtime: LoopRuntime):
        super().__init__()
        self.config = config
        self.runtime = runtime

    # ---------------------------------------------------------- declaration
    @classmethod
    def get_loop_spec(cls, config: HFConfig) -> LoopSpec:
        raise NotImplementedError

    # --------------------------------------------------------- loop program
    def embed(self, input_ids: torch.Tensor, fb) -> LoopState:
        raise NotImplementedError

    def prelude(self, state: LoopState, fb) -> LoopState:
        return state

    def loop_step(self, state: LoopState, loop_idx: int, fb, first=None) -> LoopState:
        """Loop pass ``loop_idx`` over every row of ``fb``: without messages at ``loop_idx`` 0, else with messages
        from the previous pass in ``state``.

        ``first`` only in a mixed-stage pass (``loop/stage.py`` ``run_part``, for a model whose ``stage_blocker`` is
        None), where ``loop_idx`` is 0, each row runs a pass of its own (addressed from the slots of pass 0 by
        ``fb.pass_offsets``) and ``state`` holds every row's previous pass (``stage_state_shapes``). It says which rows
        are at their first pass, which is the pass's kind (``loop_kind``): None, every row (``PLAIN``: the pass without
        messages, ``loop_idx`` 0's); False, none (``LATER``: every row takes its messages from ``state``); a [T] bool
        tensor, those rows (``MIXED``: the others take their messages, those drop them)."""
        raise NotImplementedError

    def stage_blocker(self) -> str | None:
        """Why this model cannot run mixed-stage loop passes (``loop/stage.py``: ``loop_step`` with ``first``, each
        row at a pass of its own), or None. Such a model also needs ``stage_prelude_keys``, ``stage_state_shapes`` and
        an attention backend whose metadata builds take each row's pass (``init_forward_metadata`` with
        ``ForwardBatch.passes``; for the stage graphs ``init_forward_metadata_capture_cuda_graph`` /
        ``init_forward_metadata_replay_cuda_graph`` with ``passes`` and ``tables``, and ``stage_side_tables``)."""
        return f"{type(self).__name__} has no mixed-stage loop pass"

    def stage_state_shapes(self) -> dict[str, tuple[int, ...]]:
        """Row shapes (model dtype) of the loop state a mixed-stage pass keeps per request between passes: the
        ``stage_prelude_keys`` and what a loop pass writes and the next pass and the coda read (``StageRunner``). In the
        order in which a pass gathers its rows, one launch per key right before the model's first: last a key that no
        kernel launched behind the gathers loads before its PDL wait (``triton_ops.preload``)."""
        raise NotImplementedError

    def coda(self, state: LoopState, fb) -> torch.Tensor:
        raise NotImplementedError

    def prune_shapes(self) -> tuple[list[tuple[int, int]], int | None, int | None, float]:
        """For ``prunes_final_layer``: the (N, K) of every product the pruned layer runs on the kept rows, the
        hidden size its FlashInfer norms run over (None: none), the MLP's intermediate size (FlashInfer's
        SiLU-and-mul; None: none), the norms' eps."""
        raise NotImplementedError

    def prune_row_ops(self) -> list:
        """For ``prunes_final_layer``: the model's own row kernels that the pruned layers run on the kept rows, as
        (name, input widths, function of bf16 [rows, width] inputs) for ``prune.check``."""
        return []

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    def image_spec(self):
        """``multimodal.ImageSpec`` of a model that takes images (its vision tower is built), else
        None. Such a model's ``embed`` writes the encoder rows of ``fb.mm`` (``MMBatch``) in place
        of the image placeholders' embeddings."""
        return None

    def early_hidden(self, state: LoopState, fb) -> torch.Tensor:
        """The LM head's input after an intermediate loop, for models whose loops all end
        in the head's input space (no coda to run): loop-boundary predictions, as
        depth-hierarchical speculative verification reads them."""
        raise NotImplementedError(f"{type(self).__name__} has no LM-head input at loop boundaries")

    def loop_output(self, state: LoopState) -> torch.Tensor:
        """[T, hidden]: the loop block's output held in ``state`` after a pass, the input of a request-level
        depth head (``num_loops="auto"``, ``loop/depth_head.py``). A model without it serves no depth head."""
        raise NotImplementedError(f"{type(self).__name__} does not expose its loop block's output (no depth head)")

    # -------------------------------------------------------------- weights
    stacked_params: list[tuple[str, str, object]] = STANDARD_STACKED
    # Checkpoint tensors that are intentionally not loaded (e.g. rotary caches).
    ignored_weight_suffixes: tuple[str, ...] = ("rotary_emb.inv_freq",)

    def remap_weight_name(self, name: str) -> str | None:
        """Hook for checkpoint-specific renames; return None to skip a tensor."""
        return name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        # the checkpoint tensors read into each fused parameter (q/k/v, gate/up): a parameter counts as loaded once
        # its first part is written, so the parts are counted to find one missing or read twice
        shards: dict[str, set] = {}
        for raw_name, tensor in weights:
            if raw_name.endswith(self.ignored_weight_suffixes):
                continue
            name = self.remap_weight_name(raw_name)
            if name is None:
                continue
            for fused, part, shard_id in self.stacked_params:
                if part in name:
                    target = name.replace(part, fused)
                    if target in params:
                        got = shards.setdefault(target, set())
                        if shard_id in got or (target in loaded and not got):
                            raise KeyError(f"checkpoint tensor {raw_name!r}: part {shard_id!r} of {target} "
                                           "is in the checkpoint twice")
                        params[target].weight_loader(params[target], tensor, shard_id)
                        got.add(shard_id)
                        loaded.add(target)
                        break
            else:
                if name not in params:
                    raise KeyError(f"checkpoint tensor {raw_name!r} has no matching parameter")
                if name in loaded:
                    raise KeyError(f"checkpoint tensor {raw_name!r}: {name} is in the checkpoint twice")
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, tensor)
                loaded.add(name)
        missing = set(params) - loaded - self.tied_parameter_names()
        if missing:
            raise KeyError(f"parameters not found in checkpoint: {sorted(missing)[:10]}")
        for target, got in sorted(shards.items()):
            want = getattr(params[target], "shard_ids", None)
            if want is not None and got != set(want):
                lost = [self._part_name(target, s) for s in want if s not in got]
                raise KeyError(f"{target} is filled in part only: the checkpoint has no {', '.join(lost)}")
        return loaded

    def _part_name(self, target: str, shard_id) -> str:
        """The checkpoint tensor that fills part ``shard_id`` of the fused parameter ``target``."""
        for fused, part, sid in self.stacked_params:
            if sid == shard_id and fused in target:
                return target.replace(fused, part)
        return f"part {shard_id!r}"

    def tied_parameter_names(self) -> set[str]:
        return set()

    def extra_weight_bytes(self, checkpoint_dir: str | None) -> int:
        """Bytes of the weights the model holds besides its parameters once loaded, for capacity planning
        (``distributed/layer_split.plan_capacity`` counts the parameters of the model built without weights). 0
        here: every weight is a parameter. A model whose weights are set at load (Inkling 2's experts) counts them,
        from the tensor headers of ``checkpoint_dir`` where their format is the checkpoint's, and raises ValueError
        when it cannot tell without them."""
        return 0

    @torch.no_grad()
    def init_dummy_weights(self, seed: int = 0) -> None:
        """Random weights for tests/benchmarks: norms at 1 (per-pass ones too: ``loop_q_norm.{r}.weight``), biases
        and per-pass LoRA B factors at 0 (the deltas start off, as the retrofit writes them), rest N(0, std)."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        std = self.config.get("initializer_range", 0.02)
        for name, p in self.named_parameters():
            if _DUMMY_NORM.search(name) or "layernorm" in name:
                p.fill_(1.0)
            elif name.endswith("bias") or _DUMMY_LORA_B.search(name):
                p.zero_()
            else:
                p.copy_(torch.randn(p.shape, generator=gen) * std)
