"""Framework-owned execution of a model's loop program.

Model files describe *what* one loop iteration does (``LoopCausalLM.loop_step``);
the ``LoopRunner`` decides *how many* iterations each request runs and in which
order. Keeping the depth loop out of model files is what lets per-request depth,
schedule recording, depth-draft speculation and (later) loop-body CUDA-graph replay
or per-token exit be added once for every model.
"""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING, Protocol, TypeVar

import torch

if TYPE_CHECKING:
    from simpleloop.model_executor.forward_batch import ForwardBatch
    from simpleloop.models.base import LoopCausalLM

LoopState = dict[str, torch.Tensor]  # every tensor has the token dimension first

_State = TypeVar("_State")
_Output = TypeVar("_Output", covariant=True)


class RefinementModel(Protocol[_State, _Output]):
    """A non-autoregressive loop over one input, with request-local state and no KV pool."""

    def encode(self, inputs: torch.Tensor, num_loops: int) -> _State: ...

    def loop_step(self, state: _State, loop_idx: int) -> bool:
        """Update state in place. Return True to stop after this pass."""
        ...

    def decode(self, state: _State, num_loops: int) -> _Output: ...


def _rejoin(looped: torch.Tensor, stopped: torch.Tensor) -> torch.Tensor:
    """The state of a batch whose first requests ran one more loop. (A layer split: that loop's state may come back on another
    device than the one before it left the stopped requests' rows on, as Dory's ``x`` does.)"""
    return torch.cat([looped, stopped.to(looped.device)], dim=0)


class LoopRunner:
    @torch.inference_mode()
    def run_refinement(self, model: RefinementModel[_State, _Output], inputs: torch.Tensor,
                       *, num_loops: int) -> _Output:
        """Encode once, run up to num_loops refinements, then decode once at the actual depth."""
        if isinstance(num_loops, bool) or not isinstance(num_loops, Integral) or num_loops < 1:
            raise ValueError("num_loops must be a positive integer")
        state = model.encode(inputs, num_loops)
        for loop_idx in range(num_loops):
            if model.loop_step(state, loop_idx):
                break
        return model.decode(state, loop_idx + 1)

    def run(self, model: "LoopCausalLM", fb: "ForwardBatch") -> torch.Tensor:
        state = model.embed(fb.input_ids, fb)
        state = model.prelude(state, fb)
        return self.run_from(model, fb, state, 0)

    def run_from(self, model: "LoopCausalLM", fb: "ForwardBatch", state: LoopState, start: int) -> torch.Tensor:
        """``run`` from loop ``start`` on: ``state`` is what loops ``[0, start)`` left over ``fb``'s tokens
        (``run_loops``), each request runs on to its own depth (``fb.num_loops``, at least ``start``), then
        the coda. A request whose depth is decided after its first loops (``num_loops="auto"``) resumes here."""
        return model.coda(self.run_range(model, fb, state, start, max(fb.num_loops)), fb)

    def run_range(self, model: "LoopCausalLM", fb: "ForwardBatch", state: LoopState, start: int,
                  stop: int) -> LoopState:
        """Loops ``[start, stop)`` of ``run_from``: each request only up to its own depth, the coda not run. A
        prefill forward run a loop at a time (``ModelRunner.prefill_pieces``) gives the state ``run_from`` would."""
        for loop_idx in range(start, stop):
            n_active = fb.num_active(loop_idx)
            if n_active == fb.batch_size:
                state = model.loop_step(state, loop_idx, fb)
                continue
            # Shallower requests are done; only a prefix of the batch keeps looping.
            view = fb.prefix_view(n_active)
            n_tok = view.num_tokens
            if getattr(model, "whole_batch_loops", False):
                # every row runs the loop and the stopped ones keep their state, as in a depth graph: the loop's
                # GEMMs keep the shapes of the loops before, so passes that recompute one another stay bit-equal
                # (the restart topology of models/qwen3_loop.py); the stopped rows' K/V goes to rows of a slot
                # their request never reads
                tail = {k: v[n_tok:].clone() for k, v in state.items()}
                new = model.loop_step(state, loop_idx, fb)
                state = {k: _rejoin(new[k][:n_tok], tail[k]) for k in tail}
                continue
            head = model.loop_step({k: v[:n_tok] for k, v in state.items()}, loop_idx, view)
            state = {k: _rejoin(head[k], v[n_tok:]) for k, v in state.items()}
        return state

    def run_masked(self, model: "LoopCausalLM", fb: "ForwardBatch", views: list["ForwardBatch"],
                   active: torch.Tensor) -> torch.Tensor:
        """Every loop iteration over every row of ``fb``: the body of a CUDA graph of a decode batch
        that mixes depths (``model_executor/depth_graph.py``), which has one shape whatever the depths.
        ``views[r]`` (r >= 1) is the batch as loop r sees it (the same rows; the KV rows of requests
        that stop before loop r point at the dummy row); ``active`` [loops, rows] bool, the rows that
        run each loop. The other rows run it too, and keep their state: the coda reads every request's
        state after its own depth, as in ``run``. (Kept as a copy: a loop step may update its input in
        place, as Ouro's residual stream does.)"""
        state = model.loop_step(model.prelude(model.embed(fb.input_ids, fb), fb), 0, fb)
        for loop_idx in range(1, len(views)):
            kept = {k: v.clone() for k, v in state.items()}
            new = model.loop_step(state, loop_idx, views[loop_idx])
            keep = active[loop_idx]
            state = {k: torch.where(keep.view(-1, *([1] * (v.dim() - 1))), new[k], v) for k, v in kept.items()}
        return model.coda(state, fb)

    def run_loops(self, model: "LoopCausalLM", fb: "ForwardBatch", start: int, stop: int,
                  state: LoopState | None = None) -> LoopState:
        """Loop iterations ``[start, stop)`` of the loop program for every request of ``fb``
        (one depth range for the whole batch: ``fb.num_loops`` is not consulted).

        ``start == 0`` begins at the embeddings (embed + prelude). A later start resumes
        from ``state``, the value an earlier call over the same tokens returned: running
        ``[0, k)`` and then ``[k, R)`` writes the same KV and yields the same state as
        ``[0, R)``. The coda is not run: ``model.coda(state, fb)`` finishes a full-depth
        state, ``model.early_hidden`` reads a loop boundary. Depth-hierarchical
        verification (``speculative/lflash.py``) checks a draft with the first loop and
        finishes only what survives."""
        if start == 0:
            state = model.prelude(model.embed(fb.input_ids, fb), fb)
        elif state is None:
            raise ValueError("resuming at a later loop needs the state of the earlier ones")
        for loop_idx in range(start, stop):
            state = model.loop_step(state, loop_idx, fb)
        return state

    def run_train(self, model: "LoopCausalLM", fb, num_loops: int, bptt_last_k: int | None = None,
                  keep_states: bool = True) -> list[LoopState]:
        """Training mode: embed + prelude + ``num_loops`` loop iterations over every token of ``fb``
        (one depth for the batch); returns the state after each iteration (``states[r]``: after
        r + 1 loops), so a loss can read every loop's exit (``model.coda(states[r], fb)``).

        ``bptt_last_k``: truncated backprop through the loops, gradients through the last k iterations
        only. The earlier ones run without autograd and on the reference (non-fused) ops, whose
        outputs are fresh tensors: the fused inference kernels write some inputs in place, which
        would clobber tensors the autograd graph of the embeddings / prelude still holds. A state
        tensor an iteration passes through unchanged (an injected input, e.g. Dory's ``x``) keeps
        its gradient path. None: full backprop (the default).

        Without autograd (evaluation, a frozen teacher) the fused kernels may write a state's tensors in
        place in the next iteration: with ``keep_states`` the earlier states are copied first, else only
        the last state is valid."""
        from simpleloop.kernels import fused_kernels

        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        state = model.prelude(model.embed(fb.input_ids, fb), fb)
        states = []
        first_grad = 0 if bptt_last_k is None else max(num_loops - bptt_last_k, 0)
        for loop_idx in range(num_loops):
            if loop_idx < first_grad and torch.is_grad_enabled():
                with fused_kernels(False), torch.no_grad():  # (restores the switch and the engine that set it)
                    state = model.loop_step(state, loop_idx, fb)
            else:
                state = model.loop_step(state, loop_idx, fb)
            if keep_states and loop_idx < num_loops - 1 and not torch.is_grad_enabled():
                states.append({k: v.clone() for k, v in state.items()})
            else:
                states.append(state)
        return states
