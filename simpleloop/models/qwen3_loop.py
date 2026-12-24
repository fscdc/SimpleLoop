"""Qwen3 (Alibaba Qwen, Apache-2.0) and the other Llama-style families (Llama, Qwen2 / Qwen2.5, Mistral,
Qwen3-MoE), dense or retrofitted into a gated shallow-loop model.

Reference: vLLM / SGLang ``qwen3.py`` and the HF ``modeling_qwen3.py`` (Llama-style pre-norm layers with
per-head q/k RMSNorm before rope); HF ``modeling_llama.py`` / ``modeling_qwen2.py`` / ``modeling_mistral.py`` /
``modeling_qwen3_moe.py`` for the other families. One file serves them all: the families differ only in what
``ArchSpec`` records (q/k norm, projection biases, per-layer sliding windows, sparse-MoE MLP layers), read from
the config (``arch_spec``).

* ``Qwen3ForCausalLM`` (and ``LlamaForCausalLM``, ``Qwen2ForCausalLM``, ``MistralForCausalLM``,
  ``Qwen3MoeForCausalLM``): a dense checkpoint; every layer runs once (the whole stack is the prelude, the
  loop body is empty, depth 1). Served so a base model and a converted one run on the same kernels.
* ``Qwen3LoopForCausalLM`` (and ``LlamaLoopForCausalLM``, ``Qwen2LoopForCausalLM``, ``MistralLoopForCausalLM``,
  ``Qwen3MoeLoopForCausalLM``): a dense checkpoint converted by ``python -m simpleloop.train.retrofit``: layers
  ``loop_config.loop_range = [a, b)`` form a loop block that runs 1..``max_loops`` times per request.
  Pass 1 is the dense computation. Passes 2+ run the block's layers again with every residual write
  gated, ``h <- h + g[layer, pass, branch] * f(h)`` (a vector per hidden unit; ``loop_gate_attn`` /
  ``loop_gate_mlp`` [max_loops - 1, hidden], row p - 2 for pass p), each pass with its own KV
  (``per_loop``; a sliding-window layer's passes keep its window).

Qwen3-MoE layers run a sparse MoE MLP (``SparseMoE``): a softmax top-k router (``mlp.gate``; the top-k
probabilities renormalised when ``norm_topk_prob``) and SwiGLU experts held stacked, ``mlp.experts.w13``
[E, 2I, H] (gate rows, then up rows) and ``mlp.experts.w2`` [E, H, I], loaded from and exported to the
checkpoint's per-expert tensors (``mlp.experts.{e}.{gate,up,down}_proj.weight``); grouped expert GEMMs on
CUDA (``kernels/fused_moe_triton.py``), the reference loop over experts on the CPU and under autograd. In a
training forward with a load-balancing loss the router logits of every visit are kept for it
(``SparseMoE.router_sink``, ``train/losses.py: RouterBalance``).

Optional per-pass parameters (``loop_config.pass_lora_rank`` / ``pass_norms``, written by the retrofit's
``--pass-lora-rank`` / ``--pass-norms``) let passes 2+ differ from pass 1 beyond the gates: a LoRA delta
``scale * B[p - 2] @ A[p - 2] @ x`` on the block's projections (``self_attn.loop_lora_{qkv,o}_{a,b}``,
``mlp.loop_lora_{gate_up,down}_{a,b}``; A [max_loops - 1, rank, in], B [max_loops - 1, out, rank], on the fused
projections' outputs) and their own RMSNorm weights (``loop_input_layernorm.{p - 2}``,
``loop_post_attention_layernorm.{p - 2}``, ``self_attn.loop_{q,k}_norm.{p - 2}``). The retrofit writes B = 0 and
copies of the base norms, so such a checkpoint computes exactly what the plain one does until trained.
Checkpoints without them run the code path they always ran.

Further loop mechanics of converted checkpoints (``models/retrofit_loop.py``): per-token gates on the residual
writes (``loop_config.token_gates``), the KV layouts ``share_prev(k)`` / ``first_global_window(w)`` for passes 2+
(``kv_policies``), and the restart topology (``topology: restart``: every pass starts from the prelude output,
passes 2+ take gated messages from the previous one). Each starts as the dense model bit for bit.

The residual stream is carried as vLLM carries it, a pair (pending delta ``h``, ``residual``) whose sum
is the hidden state; the next layer's input norm adds them (FlashInfer: in fp32, then the norm of the
unrounded sum). A gated pass keeps the ``residual`` it receives and accumulates its updates into the
pending delta: with every gate at 0 it hands on the pair it received, bit for bit, so the converted
model at any depth computes exactly what the dense model computes (the retrofit's identity at
initialisation, checked in the engine by ``tests/test_retrofit.py``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.kernels import fused_kernels_enabled, has_triton, use_flashinfer, use_triton
from simpleloop.kernels.gemm import linear
from simpleloop.layers.attention import LoopAttention
from simpleloop.layers.basic import LMHead, RMSNorm, SiluAndMul, VocabEmbedding
from simpleloop.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from simpleloop.layers.moe import experts_reference
from simpleloop.layers.rotary import rope_from_config
from simpleloop.loop.cache_layout import KVSlotSpec, build_layout
from simpleloop.loop.spec import FIRST_GLOBAL_WINDOW, PER_LOOP, SHARE_PREV, LoopRuntime, LoopSpec, parse_kv_policy
from simpleloop.models import retrofit_loop as RL
from simpleloop.models.base import LoopCausalLM


def _head_dim(config) -> int:
    return config.get("head_dim") or config.hidden_size // config.num_attention_heads


LORA_TARGETS = ("qkv", "o", "gate_up", "down")

# architectures served by this file -> family (the converted checkpoint of a family declares <Family>LoopForCausalLM)
FAMILIES = {
    "Qwen3ForCausalLM": "qwen3", "Qwen3LoopForCausalLM": "qwen3",
    "LlamaForCausalLM": "llama", "LlamaLoopForCausalLM": "llama",
    "Qwen2ForCausalLM": "qwen2", "Qwen2LoopForCausalLM": "qwen2",
    "MistralForCausalLM": "mistral", "MistralLoopForCausalLM": "mistral",
    "Qwen3MoeForCausalLM": "qwen3_moe", "Qwen3MoeLoopForCausalLM": "qwen3_moe",
}


@dataclass(frozen=True)
class ArchSpec:
    """What the Llama-style families differ in, as HF transformers' classes read their configs."""

    family: str
    qk_norm: bool  # per-head RMSNorm of q and k before rope (Qwen3, Qwen3-MoE)
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool  # (Llama's ``mlp_bias``; dense MLPs only)
    windows: tuple  # per layer: the sliding window (tokens visible to a query, itself included), or None (full)
    moe_layers: frozenset  # layers whose MLP is the sparse MoE (Qwen3-MoE)

    def window(self, layer: int) -> int | None:
        return self.windows[layer]


def arch_spec(config) -> ArchSpec:
    """The family's differences from its config (``architectures`` names the family)."""
    arch = next((a for a in config.get("architectures") or [] if a in FAMILIES), None)
    if arch is None:
        raise ValueError(f"architectures {config.get('architectures')}: none of {sorted(FAMILIES)}")
    family, L = FAMILIES[arch], int(config.num_hidden_layers)
    act = config.get("hidden_act", "silu")
    if act != "silu":
        raise NotImplementedError(f"hidden_act {act!r} (SwiGLU with SiLU only)")
    bias = bool(config.get("attention_bias", False))
    if family == "llama":  # (HF Llama has no sliding window)
        return ArchSpec(family, False, bias, bias, bool(config.get("mlp_bias", False)), (None,) * L, frozenset())
    if family == "mistral":  # every layer (HF MistralConfig: 4096 when the config has no sliding_window key)
        return ArchSpec(family, False, False, False, False, (config.get("sliding_window", 4096),) * L, frozenset())
    # Qwen2 / Qwen3 / Qwen3-MoE: a window only with use_sliding_window
    sw = config.get("sliding_window") if config.get("use_sliding_window") else None
    if family == "qwen3_moe":  # (HF Qwen3-MoE: the window on every layer)
        windows = (sw,) * L
        e, step, only = int(config.get("num_experts") or 0), int(config.get("decoder_sparse_step", 1) or 1), \
            set(config.get("mlp_only_layers") or ())
        moe = frozenset(i for i in range(L) if e > 0 and i not in only and (i + 1) % step == 0)
    else:  # layer_types, else the layers from max_window_layers on (HF's default 28)
        types = config.get("layer_types") or ["sliding_attention" if sw is not None and i >= int(
            config.get("max_window_layers", 28)) else "full_attention" for i in range(L)]
        windows = tuple(sw if t == "sliding_attention" else None for t in types)
        moe = frozenset()
    if family == "qwen2":
        return ArchSpec(family, False, True, False, False, windows, moe)
    return ArchSpec(family, True, bias, bias, False, windows, moe)


def pass_options(config) -> dict:
    """Per-pass parameters of passes 2+ declared by a converted checkpoint (``loop_config``): LoRA rank (0:
    none), its target projections and scale, and whether the passes have their own norms."""
    lc = config.get("loop_config") or {}
    rank = int(lc.get("pass_lora_rank", 0) or 0)
    targets = tuple(lc.get("pass_lora_targets") or LORA_TARGETS) if rank else ()
    bad = set(targets) - set(LORA_TARGETS)
    if bad:
        raise ValueError(f"pass_lora_targets {sorted(bad)}: known {LORA_TARGETS}")
    return {"rank": rank, "targets": targets, "scale": float(lc.get("pass_lora_scale", 1.0)),
            "norms": bool(lc.get("pass_norms", False))}


def _lora(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> torch.Tensor:
    y = F.linear(F.linear(x, a), b)
    return y if scale == 1.0 else y * scale


def _lora_params(module: nn.Module, name: str, rows: int, rank: int, d_in: int, d_out: int) -> None:
    setattr(module, f"loop_lora_{name}_a", nn.Parameter(torch.zeros(rows, rank, d_in)))
    setattr(module, f"loop_lora_{name}_b", nn.Parameter(torch.zeros(rows, d_out, rank)))


def loop_range(config) -> tuple[int, int] | None:
    """The looped block [a, b) of a converted checkpoint, None for a dense one."""
    lc = config.get("loop_config")
    if not lc:
        return None
    a, b = (int(x) for x in lc["loop_range"])
    if not 1 <= a < b <= config.num_hidden_layers:
        raise ValueError(f"loop_range {[a, b]} must lie inside layers 1..{config.num_hidden_layers} (a >= 1)")
    return a, b


class Qwen3MLP(nn.Module):
    def __init__(self, config, pass_rows: int = 0, opts: dict | None = None, bias: bool = False):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(config.hidden_size, [config.intermediate_size] * 2, bias=bias)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=bias)
        self.act_fn = SiluAndMul()
        self.lora = tuple(t for t in (opts or {}).get("targets", ()) if t in ("gate_up", "down")) if pass_rows else ()
        if self.lora:
            self.lora_scale = opts["scale"]
            H, I, r = config.hidden_size, config.intermediate_size, opts["rank"]
            if "gate_up" in self.lora:
                _lora_params(self, "gate_up", pass_rows, r, H, 2 * I)
            if "down" in self.lora:
                _lora_params(self, "down", pass_rows, r, I, H)

    def forward(self, x, row: int | None = None):
        """``row``: the per-pass parameters of pass row + 2 (None: the shared projections only)."""
        if row is None or not self.lora:
            return self.down_proj(self.act_fn(self.gate_up_proj(x)))
        gu = self.gate_up_proj(x)
        if "gate_up" in self.lora:
            gu = gu + _lora(x, self.loop_lora_gate_up_a[row], self.loop_lora_gate_up_b[row], self.lora_scale)
        y = self.act_fn(gu)
        out = self.down_proj(y)
        if "down" in self.lora:
            out = out + _lora(y, self.loop_lora_down_a[row], self.loop_lora_down_b[row], self.lora_scale)
        return out


def softmax_topk_route(logits: torch.Tensor, top_k: int, renormalize: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen3-MoE routing (HF ``Qwen3MoeTopKRouter``): softmax over the experts in fp32, the top-k experts, their
    probabilities renormalised to sum 1 when ``renormalize``. Returns (ids [T, k], fp32 weights [T, k])."""
    probs = torch.softmax(logits.float(), dim=-1)
    w, ids = torch.topk(probs, top_k, dim=-1)
    if renormalize:
        w = w / w.sum(-1, keepdim=True)
    return ids, w


class MoEExperts(nn.Module):
    """The experts' SwiGLU weights stacked: ``w13`` [E, 2I, H] (gate rows, then up rows), ``w2`` [E, H, I].
    ``active_fraction``: the share of the expert parameters a token uses (top-k / E; the trainer's FLOP count)."""

    def __init__(self, experts: int, hidden: int, inter: int, top_k: int):
        super().__init__()
        self.inter = inter
        self.w13 = nn.Parameter(torch.empty(experts, 2 * inter, hidden))
        self.w2 = nn.Parameter(torch.empty(experts, hidden, inter))
        self.active_fraction = top_k / experts

    def load(self, which: str, expert: int, tensor: torch.Tensor) -> None:
        """One checkpoint tensor (``gate_proj`` / ``up_proj`` / ``down_proj`` of ``expert``) into its rows."""
        if which == "down_proj":
            dst = self.w2.data[expert]
        else:
            I = self.inter
            dst = self.w13.data[expert, :I] if which == "gate_proj" else self.w13.data[expert, I:]
        if dst.shape != tensor.shape:
            raise ValueError(f"expert {expert} {which}: param {tuple(dst.shape)} vs checkpoint {tuple(tensor.shape)}")
        dst.copy_(tensor)


class SparseMoE(nn.Module):
    """Qwen3-MoE's sparse MLP (HF ``Qwen3MoeSparseMoeBlock``): router ``gate`` [E, H] (no bias), top-k of the
    softmax, SwiGLU experts. The router GEMM runs in the model dtype, the softmax and the routing weights in fp32;
    each token's expert outputs are summed in fp32."""

    # a list each forward under autograd appends its router logits [T, E] to (the trainer's load-balancing loss sets
    # it for one training forward, ``train/losses.py: router_load_balancing_loss``); None: nothing is kept
    router_sink: list | None = None
    lora = ()  # (no per-pass LoRA on the experts)

    def __init__(self, config):
        super().__init__()
        E, H = int(config.num_experts), config.hidden_size
        self.num_experts, self.top_k = E, int(config.num_experts_per_tok)
        self.renormalize = bool(config.get("norm_topk_prob", True))
        self.gate = nn.Module()
        self.gate.weight = nn.Parameter(torch.empty(E, H))
        self.experts = MoEExperts(E, H, int(config.moe_intermediate_size), self.top_k)
        self.act_fn = SiluAndMul()

    def forward(self, x, row: int | None = None):
        """(``row``: per-pass LoRA does not reach the experts; the converter refuses gate_up / down targets here.)"""
        logits = linear(x, self.gate.weight)
        if self.router_sink is not None and torch.is_grad_enabled():
            self.router_sink.append(logits)
        ids, w = softmax_topk_route(logits, self.top_k, self.renormalize)
        w13, w2 = self.experts.w13, self.experts.w2
        if use_triton(x):
            from simpleloop.kernels.fused_moe_triton import fused_experts

            return fused_experts(x, ids, w, w13, w2, self.act_fn)
        return experts_reference(x, ids, w, w13, w2, self.act_fn)


class Qwen3Attention(nn.Module):
    def __init__(self, config, layer_id: int, pass_rows: int = 0, opts: dict | None = None,
                 spec: ArchSpec | None = None):
        super().__init__()
        spec = spec or arch_spec(config)
        self.head_dim = head_dim = _head_dim(config)
        self.qkv_proj = QKVParallelLinear(config.hidden_size, head_dim, config.num_attention_heads,
                                          config.num_key_value_heads, bias=spec.qkv_bias)
        self.o_proj = RowParallelLinear(config.num_attention_heads * head_dim, config.hidden_size, bias=spec.o_bias)
        self.qk_norm = spec.qk_norm
        if self.qk_norm:  # (Qwen3, Qwen3-MoE)
            self.q_norm = RMSNorm(head_dim, config.rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, config.rms_norm_eps)
        self.rotary_emb = rope_from_config(config, head_dim)
        self.attn = LoopAttention(layer_id, self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads, head_dim, head_dim**-0.5)
        opts = opts or {}
        self.lora = tuple(t for t in opts.get("targets", ()) if t in ("qkv", "o")) if pass_rows else ()
        self.pass_norms = bool(pass_rows and opts.get("norms") and self.qk_norm)
        if self.lora:
            self.lora_scale = opts["scale"]
            H, r = config.hidden_size, opts["rank"]
            qkv_out = self.qkv_proj.q_size + 2 * self.qkv_proj.kv_size
            if "qkv" in self.lora:
                _lora_params(self, "qkv", pass_rows, r, H, qkv_out)
            if "o" in self.lora:
                _lora_params(self, "o", pass_rows, r, self.qkv_proj.q_size, H)
        if self.pass_norms:
            self.loop_q_norm = nn.ModuleList([RMSNorm(head_dim, config.rms_norm_eps) for _ in range(pass_rows)])
            self.loop_k_norm = nn.ModuleList([RMSNorm(head_dim, config.rms_norm_eps) for _ in range(pass_rows)])
        # passes 2+ of a looped layer (models/retrofit_loop.py): the KV layout's visit (share_prev: read-only;
        # first_global_window: own window + pass 1's KV, IQuest's per-head gate per pass) and q / k / v messages
        loop = opts.get("loop") if pass_rows else None
        self.kv = parse_kv_policy(opts.get("kv", PER_LOOP))[0] if pass_rows else PER_LOOP
        self.msg_qkv = tuple(t for t in (loop.message_targets if loop else ()) if t in ("q", "k", "v"))
        self.loop_visit = self.kv in (SHARE_PREV, FIRST_GLOBAL_WINDOW) or bool(loop and loop.message_targets)
        if self.kv == FIRST_GLOBAL_WINDOW:
            heads = self.qkv_proj.num_heads
            self.loop_window_gate = nn.Parameter(torch.zeros(pass_rows, heads, head_dim))
            self.loop_window_gate_bias = nn.Parameter(torch.zeros(pass_rows, heads))

    def forward(self, positions, x, fb, loop_idx, row: int | None = None, msg=None):
        """``row``: the per-pass parameters of pass row + 2 (None: the shared ones only). ``msg``: the restart
        topology's (message [T, H] fp32, {target: MessageGate}) of this pass."""
        if row is not None and (self.lora or self.pass_norms or self.loop_visit):
            return self._forward_pass(positions, x, fb, loop_idx, row, msg)
        q, k, v = self.qkv_proj.split(self.qkv_proj(x))
        if self.qk_norm:
            t = q.shape[0]
            # per-head RMSNorm, as rows of head_dim (the 2-D form takes FlashInfer's kernel at inference)
            q = self.q_norm(q.reshape(-1, self.head_dim)).view(t, -1)
            k = self.k_norm(k.reshape(-1, self.head_dim)).view(t, -1)
        # (q is not read again: a backend that takes contiguous queries gets them rotated that way)
        return self.o_proj(self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions, q_owned=True))

    def _forward_pass(self, positions, x, fb, loop_idx, row: int, msg=None):
        if msg is not None and "attn" in msg[1]:  # one message gate on the attention input (q, k and v)
            x = RL.with_delta(x, msg[1]["attn"].delta(x, msg[0], f"msg_attn_p{row + 2}"))
        qkv = self.qkv_proj(x)
        if "qkv" in self.lora:
            qkv = qkv + _lora(x, self.loop_lora_qkv_a[row], self.loop_lora_qkv_b[row], self.lora_scale)
        if msg is not None and self.msg_qkv:
            qkv = qkv + self._message_qkv(x, msg, row)
        q, k, v = self.qkv_proj.split(qkv)
        if self.qk_norm:
            t = q.shape[0]
            q_norm, k_norm = (self.loop_q_norm[row], self.loop_k_norm[row]) if self.pass_norms else (self.q_norm, self.k_norm)
            q = q_norm(q.reshape(-1, self.head_dim)).view(t, -1)
            k = k_norm(k.reshape(-1, self.head_dim)).view(t, -1)
        a = self._visit(positions, q, k, v, fb, loop_idx, row)
        out = self.o_proj(a)
        if "o" in self.lora:
            out = out + _lora(a, self.loop_lora_o_a[row], self.loop_lora_o_b[row], self.lora_scale)
        return out

    def _visit(self, positions, q, k, v, fb, loop_idx, row: int):
        """Attention of a pass >= 2 under the layout's binding of this visit (``CacheLayout.writes`` /
        ``extra_reads``): its own slot (per_loop), another pass's slot read-only (share_prev), or its own window
        slot mixed with pass 1's slot (first_global_window)."""
        layout, lid = fb.cache_layout, self.attn.layer_id
        if not layout.writes(lid, loop_idx):
            q, _ = self.rotary_emb(positions, q, k, fb.scratch)  # (k rotated with it and dropped: nothing is written)
            return self.attn(q, None, None, fb, slot=layout.slot(lid, loop_idx), save_kv=False)
        reads = layout.extra_reads(lid, loop_idx)
        if not reads:
            return self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions, q_owned=True)
        local, q = self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions, q_owned=True,
                             return_q=True)
        glob = self.attn(q, None, None, fb, slot=reads[0], save_kv=False)
        return RL.window_mix(q, self.loop_window_gate[row], self.loop_window_gate_bias[row], glob, local,
                             f"window_gate_p{row + 2}")

    def _message_qkv(self, x, msg, row: int) -> torch.Tensor:
        """[T, q + 2 kv]: the q / k / v messages through their weight rows, ``W_t (x'_t - x)`` (0 where a target has
        no gate, and exactly 0 where the gates are closed)."""
        m, gates = msg
        w = self.qkv_proj.weight
        sizes = (self.qkv_proj.q_size, self.qkv_proj.kv_size, self.qkv_proj.kv_size)
        parts, lo = [], 0
        for name, n in zip("qkv", sizes):
            if name in gates:
                d = gates[name].delta(x, m, f"msg_{name}_p{row + 2}").to(x.dtype)
                parts.append(F.linear(d, w[lo : lo + n]))
            else:
                parts.append(x.new_zeros(x.shape[0], n))
            lo += n
        return torch.cat(parts, dim=-1)


def _norm_of_sum(norm: RMSNorm, h: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """``norm(h + residual)`` leaving both inputs as they are (the fused kernel writes both in place)."""
    if use_flashinfer(h):
        h, residual = h.clone(), residual.clone()
    return norm(h, residual)[0]


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config, layer_id: int, gate_rows: int = 0, opts: dict | None = None,
                 spec: ArchSpec | None = None):
        super().__init__()
        spec = spec or arch_spec(config)
        self.self_attn = Qwen3Attention(config, layer_id, gate_rows, opts, spec)
        if layer_id in spec.moe_layers:
            self.mlp = SparseMoE(config)
        else:
            self.mlp = Qwen3MLP(config, gate_rows, opts, spec.mlp_bias)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        loop = (opts or {}).get("loop") if gate_rows else None
        self.restart = bool(loop and loop.topology == RL.RESTART)
        if gate_rows and not self.restart:  # residual-write gates of passes 2.. of a looped layer
            self.loop_gate_attn = nn.Parameter(torch.zeros(gate_rows, config.hidden_size))
            self.loop_gate_mlp = nn.Parameter(torch.zeros(gate_rows, config.hidden_size))
        # per-token gates of those writes (GLM-5.4): sigmoid(x . w + b) per (pass, branch), x the branch's input
        self.token_gates = bool(loop and loop.token_gates)
        if self.token_gates:
            for branch in ("attn", "mlp"):
                setattr(self, f"loop_token_gate_{branch}", nn.Parameter(torch.zeros(gate_rows, config.hidden_size)))
                setattr(self, f"loop_token_gate_{branch}_bias", nn.Parameter(torch.zeros(gate_rows)))
        # the restart topology's message gates (Inkling 2 Mini), shared by passes 2..: models/retrofit_loop.py
        if self.restart:
            self.loop_messages = nn.ModuleDict({t: RL.MessageGate(config.hidden_size, loop.message_rank,
                                                                  config.rms_norm_eps) for t in loop.message_targets})
        # per-pass parameters of passes 2.. (LoRA in the projections, own norms): see the module docstring
        self.pass_norms = bool(gate_rows and (opts or {}).get("norms"))
        self.pass_params = bool(self.pass_norms or self.self_attn.lora or self.mlp.lora)
        if self.pass_norms:
            H, eps = config.hidden_size, config.rms_norm_eps
            self.loop_input_layernorm = nn.ModuleList([RMSNorm(H, eps) for _ in range(gate_rows)])
            self.loop_post_attention_layernorm = nn.ModuleList([RMSNorm(H, eps) for _ in range(gate_rows)])

    def forward(self, positions, h, residual, fb, loop_idx=0, gated: bool = False, message=None):
        """Ungated: the dense layer on the (delta, residual) pair; returns (MLP output, residual), the
        MLP output being the delta the next layer's input norm adds. ``gated`` (pass >= 2 of a looped
        layer): returns (h + g_attn * attn + g_mlp * mlp, None): the residual is unchanged and the caller
        keeps its own. (Returning the input itself would hand FSDP2 a view as a unit output, whose
        pre-backward hook an in-place op on it would silently drop.) ``message``: a pass >= 2 of the restart
        topology (``restart_pass``; through ``forward``, so FSDP2's unit hooks and recomputation wrap it)."""
        if message is not None:
            return self.restart_pass(positions, h, residual, fb, loop_idx, message)
        if not gated:
            if residual is None:
                residual, x = h, self.input_layernorm(h)
            else:
                x, residual = self.input_layernorm(h, residual)
            a = self.self_attn(positions, x, fb, loop_idx)
            x, residual = self.post_attention_layernorm(a, residual)
            return self.mlp(x), residual
        row = loop_idx - 1
        if self.pass_params or self.token_gates or self.self_attn.loop_visit:
            return self._gated_pass(positions, h, residual, fb, loop_idx, row)
        a = self.self_attn(positions, _norm_of_sum(self.input_layernorm, h, residual), fb, loop_idx)
        h = torch.addcmul(h, self.loop_gate_attn[row], a)
        m = self.mlp(_norm_of_sum(self.post_attention_layernorm, h, residual))
        return torch.addcmul(h, self.loop_gate_mlp[row], m), None

    def _gated_pass(self, positions, h, residual, fb, loop_idx, row):
        """A gated pass with this pass's own parameters (LoRA deltas, norms), per-token gates or a KV layout's
        visit."""
        in_norm = self.loop_input_layernorm[row] if self.pass_norms else self.input_layernorm
        post_norm = self.loop_post_attention_layernorm[row] if self.pass_norms else self.post_attention_layernorm
        x = _norm_of_sum(in_norm, h, residual)
        a = self.self_attn(positions, x, fb, loop_idx, row)
        if self.token_gates:
            a = RL.token_scale(x, a, self.loop_token_gate_attn[row], self.loop_token_gate_attn_bias[row],
                               f"token_gate_attn_p{row + 2}")
        h = torch.addcmul(h, self.loop_gate_attn[row], a)
        x = _norm_of_sum(post_norm, h, residual)
        m = self.mlp(x, row)
        if self.token_gates:
            m = RL.token_scale(x, m, self.loop_token_gate_mlp[row], self.loop_token_gate_mlp_bias[row],
                               f"token_gate_mlp_p{row + 2}")
        return torch.addcmul(h, self.loop_gate_mlp[row], m), None

    def restart_pass(self, positions, h, residual, fb, loop_idx, message):
        """Pass ``loop_idx`` >= 1 of the restart topology: the dense layer on this pass's (delta, residual) pair, the
        inputs of q / k / v and the MLP gated with ``message`` ([T, H] in the activation dtype, the unweighted norm
        of the previous pass's output; each branch reads it through its own norm's weight, in fp32). Returns (MLP
        output, residual)."""
        row, gates = loop_idx - 1, self.loop_messages
        if residual is None:  # (a loop block starting at layer 0)
            residual, x = h, self.input_layernorm(h)
        else:
            x, residual = self.input_layernorm(h, residual)
        a = self.self_attn(positions, x, fb, loop_idx, row, (message * self.input_layernorm.weight.float(), gates))
        x, residual = self.post_attention_layernorm(a, residual)
        if "mlp" in gates:
            m = message * self.post_attention_layernorm.weight.float()
            x = RL.with_delta(x, gates["mlp"].delta(x, m, f"msg_mlp_p{row + 2}"))
        return self.mlp(x), residual


class Qwen3Model(nn.Module):
    def __init__(self, config, looped: tuple[int, int] | None, gate_rows: int, opts: dict | None = None,
                 spec: ArchSpec | None = None):
        super().__init__()
        spec = spec or arch_spec(config)
        self.embed_tokens = VocabEmbedding(config.vocab_size, config.hidden_size)
        a, b = looped or (0, 0)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config, i, gate_rows if a <= i < b else 0, opts, spec)
                                     for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)


class Qwen3LoopForCausalLM(LoopCausalLM):
    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        lc = config.get("loop_config")
        if not lc:
            return LoopSpec.fixed(1)
        return LoopSpec(default_loops=int(lc.get("num_loops", 2)), min_loops=int(lc.get("min_loops", 1)),
                        max_loops=int(lc["max_loops"]), kv_policies=tuple(lc.get("kv_policies") or (PER_LOOP,)))

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        rng = loop_range(config)
        L = config.num_hidden_layers
        self.a, self.b = rng or (L, L)  # dense: every layer in the prelude, an empty loop body
        gate_rows = int(config.get("loop_config")["max_loops"]) - 1 if rng else 0
        if rng and gate_rows < 1:  # (its passes 2+ would have no parameters: the converter refuses such a block)
            raise ValueError(f"loop_config.max_loops={gate_rows + 1}: a loop block runs at least 2 passes at its "
                             "deepest")
        if rng and runtime.max_loops - 1 > gate_rows:
            raise ValueError(f"max_loops={runtime.max_loops}: the checkpoint has gates for {gate_rows + 1} passes")
        opts = pass_options(config) if rng else None
        self.spec = spec = arch_spec(config)
        if spec.moe_layers or (opts and opts["rank"]):
            from simpleloop.distributed.parallel_state import get_tp_size

            if get_tp_size() > 1:
                raise NotImplementedError("per-pass LoRA or sparse-MoE layers with tensor parallelism")
        if opts and set(opts["targets"]) & {"gate_up", "down"} and spec.moe_layers & set(range(self.a, self.b)):
            raise ValueError("per-pass LoRA targets gate_up / down on sparse-MoE layers (the experts take none)")
        # loop mechanics of passes 2+ (models/retrofit_loop.py): per-token gates, restart topology, KV layout
        self.loop = RL.loop_options(config) if rng else RL.LoopOptions()
        self.restart = self.loop.topology == RL.RESTART
        # (a batch of mixed depths runs every loop over every row: pass 2 recomputes pass 1 on its GEMM shapes, so
        # bit for bit; LoopRunner.run_from)
        self.whole_batch_loops = self.restart
        if rng:  # (the KV policy: one the checkpoint declares, or any with allow_untrained_loop_config)
            if self.restart and (opts["rank"] or opts["norms"]):
                raise ValueError("per-pass LoRA / norms with topology 'restart'")
            opts = dict(opts, loop=self.loop, kv=runtime.kv_policy)
        self.model = Qwen3Model(config, rng, gate_rows, opts, spec)
        self.tie = bool(config.get("tie_word_embeddings", False))
        if not self.tie:
            self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        kv_heads = self.model.layers[0].self_attn.qkv_proj.num_kv_heads
        slots = {i: KVSlotSpec(kv_heads, _head_dim(config), sliding_window=spec.window(i)) for i in range(L)}
        self.cache_layout = build_layout(runtime.kv_policy, slots, range(self.a, self.b), runtime.max_loops)

    def embed(self, input_ids, fb):
        return {"h": self.model.embed_tokens(input_ids)}

    def prelude(self, state, fb):
        h, residual = state["h"], None
        for layer in self.model.layers[: self.a]:
            h, residual = layer(fb.positions, h, residual, fb)
        if self.restart:  # (every pass restarts from the prelude output)
            return {"h": h, "residual": residual, "pre_h": h, "pre_residual": residual}
        return {"h": h, "residual": residual}

    def loop_step(self, state, loop_idx, fb):
        if self.restart:
            return self._restart_step(state, loop_idx, fb)
        h, residual = state["h"], state["residual"]
        for layer in self.model.layers[self.a : self.b]:
            h, new_residual = layer(fb.positions, h, residual, fb, loop_idx, gated=loop_idx > 0)
            if new_residual is not None:  # (a gated pass leaves the residual as it is)
                residual = new_residual
        return {"h": h, "residual": residual}

    def _restart_step(self, state, loop_idx, fb):
        """A pass of the restart topology: the block on the prelude output (a copy: the fused norms write their
        inputs in place), passes 2+ with messages from the previous pass's output (``restart_pass``)."""
        pre_h, pre_residual = state["pre_h"], state["pre_residual"]
        h, residual = pre_h.clone(), None if pre_residual is None else pre_residual.clone()
        message = None
        if loop_idx > 0:  # (in the activation dtype: what FSDP2's input cast would make of it in training anyway)
            message = RL.unweighted_rmsnorm(self.loop_output(state), self.config.rms_norm_eps).to(pre_h.dtype)
        for layer in self.model.layers[self.a : self.b]:
            h, residual = layer(fb.positions, h, residual, fb, loop_idx, message=message)
        return {"h": h, "residual": residual, "pre_h": pre_h, "pre_residual": pre_residual}

    def loop_output(self, state):
        h, residual = state["h"], state["residual"]
        return h if residual is None else h + residual

    def loop_stats(self):
        """Context for a training forward that records the loop gates' activations (``retrofit_loop.collect_stats``;
        the trainer adds ``retrofit_loop.summarise`` of them to its metrics)."""
        return RL.collect_stats()

    @torch.no_grad()
    def init_dummy_weights(self, seed: int = 0) -> None:
        """As ``LoopCausalLM``'s, with the restart topology's message gates closed (W_f = W_g = 0, as the retrofit
        writes them) and the per-token / window gates' weights at 0."""
        super().init_dummy_weights(seed)
        for name, p in self.named_parameters():
            if name.endswith(("forget_weight", "gain_weight")) or ".loop_token_gate_" in name \
                    or "loop_window_gate" in name:
                p.zero_()

    def coda(self, state, fb):
        h, residual = state["h"], state["residual"]
        for layer in self.model.layers[self.b :]:
            h, residual = layer(fb.positions, h, residual, fb)
        return self.model.norm(h, residual)[0]

    def compute_logits(self, hidden):
        weight = self.model.embed_tokens.weight if self.tie else self.lm_head.weight
        return linear(hidden, weight)

    def remap_weight_name(self, name):
        if self.tie and name == "lm_head.weight":
            return None
        return name

    # ---------------------------------------------------- sparse-MoE expert tensors (per expert in the checkpoint)
    @property
    def supports_cuda_graph(self) -> bool:
        # (the reference loop over a sparse MoE's experts syncs the host: only the fused kernels are capturable)
        return not self._experts() or (fused_kernels_enabled() and has_triton())

    _EXPERT = re.compile(r"^(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
    _STACKED = re.compile(r"^(.*\.mlp\.experts)\.(w13|w2)$")

    def _experts(self) -> dict[str, MoEExperts]:
        return {n: m for n, m in self.named_modules() if isinstance(m, MoEExperts)}

    def load_weights(self, weights):
        """The base loader, with the experts' per-expert checkpoint tensors stacked into ``w13`` / ``w2``."""
        experts = self._experts()
        if not experts:
            return super().load_weights(weights)
        seen: dict[str, set] = {n: set() for n in experts}

        def stream():
            for name, t in weights:
                m = self._EXPERT.match(name)
                if m is None or m[1] not in experts:
                    yield name, t
                    continue
                key = (int(m[2]), m[3])
                if key in seen[m[1]]:
                    raise KeyError(f"{name}: loaded twice")
                experts[m[1]].load(m[3], int(m[2]), t)
                seen[m[1]].add(key)

        loaded = super().load_weights(stream())
        for n, mod in experts.items():
            want = mod.w13.shape[0] * 3
            if len(seen[n]) != want:
                raise KeyError(f"{n}: {len(seen[n])} of {want} expert tensors in the checkpoint")
        return loaded | {f"{n}.{w}" for n in experts for w in ("w13", "w2")}

    def tied_parameter_names(self) -> set[str]:
        # (filled by load_weights from the per-expert tensors, not from tensors of their own names)
        return {f"{n}.{w}" for n in self._experts() for w in ("w13", "w2")}

    def export_split(self, name: str, t: torch.Tensor) -> dict[str, torch.Tensor] | None:
        """The checkpoint tensors of a stacked expert parameter (``train/model_io.export_hf_state_dict``), else None."""
        m = self._STACKED.match(name)
        if m is None:
            return None
        if m[2] == "w2":
            return {f"{m[1]}.{e}.down_proj.weight": t[e] for e in range(t.shape[0])}
        gate, up = t.chunk(2, dim=1)
        out = {}
        for e in range(t.shape[0]):
            out[f"{m[1]}.{e}.gate_proj.weight"] = gate[e]
            out[f"{m[1]}.{e}.up_proj.weight"] = up[e]
        return out
