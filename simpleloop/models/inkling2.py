"""Thinking Machines Inkling 2 Mini (2026-11): 24-layer sparse-MoE model whose middle
12 layers run 3 times, with a ViT vision tower (``models/inkling2_vision.py``) whose rows
replace the image placeholders' embeddings after ``embed_norm`` (the MTP draft head is not
loaded).

Reference: HF transformers ``inkling2_loop`` (numerical oracle in tests) and the
checkpoint conversion in transformers' ``conversion_mapping.py``. Parameter names
follow the released checkpoint (``model.llm.*``).

* block attention residuals (AttnRes): layers are grouped in blocks of 6; every
  sublayer input is a learned-query softmax over the normalised completed block
  states and the current partial block; the residual stream restarts at each block
* attention: no RoPE; a learned relative-position bias (per-token mix of distance
  profiles), a per-query sink, an output gate, L2-clipped q/k (log-scaled with
  position in full layers) and causal short convolutions on k/v (dynamic taps in the
  4 full layers); 20 of 24 layers use a 1024-token sliding window
* short convolutions after the attention and the MoE of every layer
* MoE: 128 experts, top-8, sigmoid router with a selection bias, softcapped SwiGLU;
  the checkpoint stores experts in NVFP4 (layers 0-19) and MXFP8 (20-23) and declares
  quantized activations for them: by default they stay packed and run at that
  precision (``layers/block_quant.py``, ``kernels/block_quant_moe.py``);
  ``expert_precision="dequantized"`` expands them to the model dtype instead (HF's
  numerics)
* loop: every pass of layers 6..17 restarts from the prelude output; passes after
  the first mix *messages* (AttnRes reads of the previous pass's states) into their
  q/k/v/MLP inputs through rank-64 tanh gates; each pass keeps its own KV and conv
  state, i.e. per-loop KV and per-loop state slots
"""

from __future__ import annotations

import math
import os
import re
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.attention.rel_bias_attention import rel_bias_attention
from simpleloop.kernels import fused_kernels_enabled, has_triton, use_triton
from simpleloop.kernels.gemm import linear
from simpleloop.layers.linear import ReplicatedLinear
from simpleloop.layers.moe import experts_reference, sigmoid_topk_route
from simpleloop.layers.short_conv import dynamic_short_conv, static_short_conv
from simpleloop.loop.cache_layout import KVSlotSpec, StateSlotSpec, bind_state_slots, build_layout
from simpleloop.loop.spec import PER_LOOP, LoopRuntime, LoopSpec
from simpleloop.model_executor.forward_batch import ForwardMode
from simpleloop.models.base import LoopCausalLM
from simpleloop.models.inkling2_vision import InklingVisionTower, vision_config
from simpleloop.multimodal import PAD_BASE, ImageOverlay
from simpleloop.utils.device import h2d
from simpleloop.utils.hf_config import HFConfig

ATTN_RES_EPS = 1e-6  # Inkling2UnweightedRMSNorm() default used by every AttnRes read


# hoist the cross-pass messages of a whole pass into one launch up to this many tokens
# (the hoisted buffers hold 12 layers' messages: ~0.9 MB per token)
HOIST_MESSAGE_TOKENS = 512


def text_config(config) -> HFConfig:
    tc = config.get("text_config")
    return HFConfig(tc if isinstance(tc, dict) else (tc.to_dict() if tc is not None else config.to_dict()))


def loop_range(tc) -> tuple[int, int, int, bool]:
    lc = tc.get("loop_config") or {}
    start = lc.get("core_start", tc.get("loop_layer_index_start", 6))
    end = lc.get("core_end", tc.get("loop_layer_index_end", 18))
    passes = lc.get("num_passes", tc.get("loop_num_passes", 3))
    return start, end, passes, bool(lc.get("is_varloop", False))


def layer_is_sliding(tc, i: int) -> bool:
    if tc.get("layer_types"):
        return tc.layer_types[i] == "hybrid_sliding"
    if tc.get("local_layer_ids") is not None:
        return i in tc.local_layer_ids
    return (i + 1) % 6 != 0  # HF default


# ------------------------------------------------------------------ small ops
def unweighted_rmsnorm(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    return (xf * (threshold / (torch.linalg.vector_norm(xf, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


class PendingConv(SimpleNamespace):
    """A layer's MLP-output conv + residual on the fused path, deferred to the next layer so it
    runs in one kernel with that layer's attention-input AttnRes (``kernels/conv_mix.py``)."""

    def materialize(self, fb) -> torch.Tensor:
        """The conv + residual alone: on the fused kernel's conv where that runs (the same outputs
        as the boundaries that fuse), else on ``conv_residual``."""
        from simpleloop.kernels import conv_mix as CM
        from simpleloop.kernels import inkling_triton as K

        t = fb.num_tokens if self.rows is not None else self.x.shape[0]
        if CM.wins(t, 0, False, self.topk, self.rows is None) and CM.supported_conv(self.x, self.dtype, self.residual,
                                                                                     self.taps):
            return CM.conv_residual(self.x, self.taps, fb, self.slot, self.residual, self.dtype, topk=self.topk,
                                    x_rows=self.rows)
        return K.conv_residual(self.x, self.weight, fb, self.slot, self.residual, self.dtype, topk=self.topk,
                               x_rows=self.rows)


def materialize(h, fb) -> torch.Tensor:
    return h.materialize(fb) if isinstance(h, PendingConv) else h


def attn_res(blocks: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """Softmax over depth: queries [nq, H] read the normalised [completed blocks...,
    partial block] of every token. blocks [T, nb, H], partial [T, H] -> [T, nq, H] fp32."""
    stacked = torch.cat([blocks.float(), partial.float()[:, None]], dim=1)
    stacked = unweighted_rmsnorm(stacked, ATTN_RES_EPS)
    q = queries.float().view(-1, stacked.shape[-1])
    probs = torch.softmax(torch.einsum("qh,tnh->tqn", q, stacked) * stacked.shape[-1] ** -0.5, dim=-1)
    return torch.einsum("tqn,tnh->tqh", probs, stacked)


class InklingRMSNorm(nn.Module):
    """weight * norm(x), computed in fp32, returned in x's dtype (HF Inkling2 RMSNorm)."""

    def __init__(self, hidden: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (self.weight.float() * (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps))).to(x.dtype)


class ScaleClip(nn.Module):
    """x * scale, L2-clipped per head; with ``log_scaling`` then times
    tau(pos) = 1 + alpha * log(max((pos + 1) / n_floor, 1))."""

    def __init__(self, heads: int, dim: int, threshold: float, log_scaling: tuple[float, int] | None):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(heads, dim))
        self.threshold = threshold
        self.log_scaling = log_scaling

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        y = l2_clip(x.float() * self.scale.float(), self.threshold)
        if self.log_scaling is None:
            return y.to(x.dtype)
        alpha, n_floor = self.log_scaling
        tau = 1.0 + alpha * torch.log(((positions + 1).float() / n_floor).clamp(min=1.0))
        return (y.to(x.dtype).float() * tau[:, None, None]).to(x.dtype)


class Proj(nn.Module):
    """A bare projection parameter (checkpoint name ``<module>.proj``)."""

    def __init__(self, rows: int, cols: int):
        super().__init__()
        self.proj = nn.Parameter(torch.empty(rows, cols))


class SConv(nn.Module):
    """Short-conv weights under the checkpoint names: static ``weight`` [C, 1, k] (fp32),
    or dynamic ``static_w`` [k, C] + ``weight_proj`` [heads * k, hidden]."""

    def __init__(self, channels: int, k: int, dynamic: bool = False, heads: int = 0, hidden: int = 0):
        super().__init__()
        self.dynamic = dynamic
        self.heads = heads
        if dynamic:
            self.static_w = nn.Parameter(torch.zeros(k, channels))
            self.weight_proj = nn.Parameter(torch.empty(heads * k, hidden))
        else:
            self.weight = nn.Parameter(torch.empty(channels, 1, k, dtype=torch.float32))

    def forward(self, x: torch.Tensor, dynamic_input: torch.Tensor, fb, slot: int) -> torch.Tensor:
        if self.dynamic:
            return dynamic_short_conv(x, dynamic_input, self.static_w, self.weight_proj, self.heads, fb, slot)
        return static_short_conv(x, self.weight, fb, slot)


class MessageGate(nn.Module):
    """(1 - tanh(W_f g)) * h + tanh(W_g g) * message, g = W_down [norm(h); norm(message)]."""

    def __init__(self, hidden: int, rank: int, eps: float):
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, 2 * hidden))
        self.forget_weight = nn.Parameter(torch.empty(hidden, rank, dtype=torch.float32))
        self.gain_weight = nn.Parameter(torch.empty(hidden, rank, dtype=torch.float32))
        self.eps = eps

    def forward(self, h: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        h, message = h.float(), message.float()
        g = torch.cat([unweighted_rmsnorm(h, self.eps), unweighted_rmsnorm(message, self.eps)], dim=-1)
        g = F.linear(g.to(self.down_weight.dtype), self.down_weight).float()
        forget = torch.tanh(F.linear(g, self.forget_weight.float()))
        gain = torch.tanh(F.linear(g, self.gain_weight.float()))
        return (1 - forget) * h + gain * message


class Controllers(nn.Module):
    def __init__(self, hidden: int, rank: int, eps: float):
        super().__init__()
        for name in ("attn", "k", "v", "mlp"):  # attn = the query input
            setattr(self, name, MessageGate(hidden, rank, eps))


# ------------------------------------------------------------------ attention
class InklingAttention(nn.Module):
    def __init__(self, tc, layer_id: int, sliding: bool):
        super().__init__()
        hidden = tc.hidden_size
        self.layer_id = layer_id
        self.heads = tc.swa_num_attention_heads if sliding else tc.num_attention_heads
        self.kv_heads = tc.swa_num_key_value_heads if sliding else tc.num_key_value_heads
        self.head_dim = tc.swa_head_dim if sliding else tc.head_dim
        self.window = tc.sliding_window_size if sliding else None
        extent = tc.sliding_window_size if sliding else tc.rel_extent
        log = None if sliding else (tc.log_scaling_alpha, tc.log_scaling_n_floor)
        k = tc.get("sconv_kernel_size", tc.get("conv_kernel_size", 4))
        qd, kvd = self.heads * self.head_dim, self.kv_heads * self.head_dim
        self.wq_du = ReplicatedLinear(hidden, qd)
        self.wk_dv = ReplicatedLinear(hidden, kvd)
        self.wv_dv = ReplicatedLinear(hidden, kvd)
        self.wo_ud = ReplicatedLinear(qd, hidden)
        self.gate_attn = ReplicatedLinear(hidden, qd)
        self.attn_sink_proj = ReplicatedLinear(hidden, self.heads)
        self.wr_du = ReplicatedLinear(hidden, self.heads * tc.d_rel)
        self.q_l2_clip = ScaleClip(self.heads, self.head_dim, tc.qk_l2_clip_threshold, log)
        self.rel_l2_clip = ScaleClip(self.heads, tc.d_rel, tc.rel_l2_clip_threshold, log)
        self.rel_logits_proj = Proj(tc.d_rel, extent)
        dyn = not sliding
        self.k_sconv = SConv(kvd, k, dyn, self.kv_heads, hidden)
        self.v_sconv = SConv(kvd, k, dyn, self.kv_heads, hidden)
        self.qk_clip = tc.qk_l2_clip_threshold
        self.eps = tc.rms_norm_eps

    def forward(self, xq, xk, xv, fb, loop_idx: int) -> torch.Tensor:
        t, layout, pos = xq.shape[0], fb.cache_layout, fb.positions
        q = self.q_l2_clip(self.wq_du(xq).view(t, self.heads, self.head_dim), pos)
        k = self.k_sconv(self.wk_dv(xk), xk, fb, layout.state_slot(self.layer_id, loop_idx, "k"))
        k = l2_clip(k.view(t, self.kv_heads, self.head_dim), self.qk_clip)
        v = self.v_sconv(self.wv_dv(xv), xv, fb, layout.state_slot(self.layer_id, loop_idx, "v"))
        v = unweighted_rmsnorm(v.view(t, self.kv_heads, self.head_dim), self.eps)
        rel = self.rel_l2_clip(self.wr_du(xq).view(t, self.heads, -1), pos)
        out = rel_bias_attention(
            q.reshape(t, -1), k.reshape(t, -1), v.reshape(t, -1), fb, layout.slot(self.layer_id, loop_idx),
            num_heads=self.heads, num_kv_heads=self.kv_heads, head_dim=self.head_dim,
            scale=self.head_dim**-0.5, window=self.window, rel_states=rel,
            rel_proj=self.rel_logits_proj.proj, sinks=self.attn_sink_proj(xq),
        )
        gate = torch.sigmoid(self.gate_attn(xq).float())
        return self.wo_ud((out.float() * gate).to(out.dtype))


# ------------------------------------------------------------------------ MoE
class Router(nn.Module):
    def __init__(self, hidden: int, experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, hidden, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(experts, dtype=torch.float32))


class ExpertWeights:
    """One expert weight stack [E, rows, cols]: ``dense`` (``data`` in the model dtype) or
    kept in its checkpoint format, ``nvfp4`` (``data`` uint8 [E, rows, cols / 2], two
    E2M1 codes per byte, low nibble first; ``scale`` fp8 [E, rows, cols / 16]; the
    outer factor amax / outer_scale_denominator as ``amax`` [E] and ``rcp`` [1] =
    1 / (1536 * denominator), the form the GEMM epilogue multiplies with the
    activation amax) or ``mxfp8`` (``data`` fp8, ``scale`` uint8 exponents
    [E, rows, cols / 32]). ``expanded`` (``codes8``, for GPUs without block-scaled
    tensor cores): NVFP4 ``data`` holds one e4m3 byte per code [E, rows, cols]."""

    def __init__(self, kind: str, data: torch.Tensor | None, scale=None, amax=None, rcp=None, expanded: bool = False,
                 atoms=None, pack4: bool = False, shape: tuple[int, int, int] | None = None):
        self.kind, self.data, self.scale, self.amax, self.rcp = kind, data, scale, amax, rcp
        # with data None (Hopper, NVFP4, 4-bit stream only): the stack's [E, rows, cols]
        self._shape = shape
        self.expanded = expanded
        # Hopper, NVFP4: 4-bit codes in the split layout of ``block_quant_moe.pack_split4``
        # (``expanded`` then means the Hopper kernels with 16-bit activation values)
        self.pack4 = pack4
        self.atoms = atoms  # the scales in tcgen05's layout (kernels/block_quant_moe.py: scale_atoms)
        # Hopper, NVFP4: the codes and scales as the 4-bit stream of kernels/hopper_moe.py (pack_nib4),
        # which its GEMMs read; with data None the only copy of the weights
        self.nib4 = None
        # Hopper, MXFP8: the byte codes and exponents in the order of hopper_moe.pack_codes8 (gemm8's); with data
        # None the only copy
        self.c8 = None
        # sm_100: the TRT-LLM-gen GEMMs' operand layout (kernels/trtllm_moe.py: prepare_experts)
        self.bmm_data = self.bmm_scale = self.bmm_ones = None

    @property
    def packed(self) -> bool:
        return self.kind != "dense"

    @property
    def shape(self) -> tuple[int, int, int]:
        if self.data is None:
            return self._shape
        e, rows, cols = self.data.shape
        return e, rows, cols * 2 if self.kind == "nvfp4" and (not self.expanded or self.pack4) else cols


class Experts(nn.Module):
    """w13 [E, 2I, H] and w2 [E, H, I] as ``ExpertWeights``: packed at checkpoint
    precision (w13 rows as in the checkpoint, gate and up interleaved), or dequantised
    to the model dtype at load (w13: gate rows, then up rows)."""

    def __init__(self, experts: int, hidden: int, inter: int):
        super().__init__()
        self.shapes = {"w13": (experts, 2 * inter, hidden), "w2": (experts, hidden, inter)}
        self.w13: ExpertWeights | None = None
        self.w2: ExpertWeights | None = None


def resolve_swiglu_approx(setting: str, device: torch.device) -> bool:
    """``ServerArgs.swiglu_math`` for the checkpoint-precision expert kernels on ``device``: whether
    the SwiGLU takes the GPU's approximate instructions. "auto": ``SWIGLU_APPROX_ARCHS`` (B200, H200);
    ``SIMPLELOOP_SWIGLU_MATH`` (exact / approx) decides "auto" for A/B checks. The PyTorch
    reference ops are always exact."""
    if setting == "auto":
        setting = os.environ.get("SIMPLELOOP_SWIGLU_MATH", "auto")
    if device.type != "cuda":
        return False
    if setting in ("exact", "approx"):
        return setting == "approx"
    return torch.cuda.get_device_capability(device)[0] in SWIGLU_APPROX_ARCHS


# compute capability majors where "auto" is the approximate math, measured faster: B200 prefill 8 x 1024
# 100.3 -> 95.0 ms, H200 252.5 -> 247.1 ms; decode at batch 64 -0.12 / -0.37 ms per step. The likelihood of
# real text does not move beyond what equivalent last-bit changes move it on either GPU (1000 texts,
# docs/user_guide/expert_precision.md)
SWIGLU_APPROX_ARCHS = (9, 10)


class InklingMoE(nn.Module):
    swiglu_approx = False  # the fused GPU kernels' SwiGLU math (resolve_swiglu_approx, set by prepare_fused)

    def __init__(self, tc):
        super().__init__()
        e = tc.n_routed_experts
        inter = tc.get("moe_intermediate_size", tc.get("intermediate_size"))
        self.gate = Router(tc.hidden_size, e)
        self.experts = Experts(e, tc.hidden_size, inter)
        self.top_k = tc.num_experts_per_tok
        self.route_scale = tc.get("route_scale", tc.get("routed_scaling_factor", 1.0))
        self.gate_cap, self.up_cap = tc.mlp_gate_softcap, tc.mlp_up_softcap

    def act(self, gate_up: torch.Tensor) -> torch.Tensor:
        g, u = gate_up.float().chunk(2, dim=-1)
        return (softcap(g, self.gate_cap) * torch.sigmoid(g) * softcap(u, self.up_cap)).to(gate_up.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w13, w2 = self.experts.w13, self.experts.w2
        if w13.packed:  # checkpoint precision
            if use_triton(x):
                from simpleloop.kernels.block_quant_moe import quantized_moe

                down = quantized_moe(x, self.gate.weight, self.gate.bias, self.top_k, self.route_scale, w13, w2,
                                     self.gate_cap, self.up_cap)
                return down.sum(1).to(x.dtype)
            from simpleloop.layers.block_quant import quantized_experts_reference

            ids, w = sigmoid_topk_route(x, self.gate.weight, self.gate.bias, self.top_k, self.route_scale)
            down = quantized_experts_reference(x, ids, w, w13, w2, self.gate_cap, self.up_cap)
            return down.sum(1).to(x.dtype)
        ids, w = sigmoid_topk_route(x, self.gate.weight, self.gate.bias, self.top_k, self.route_scale)
        w13, w2 = w13.data, w2.data
        if use_triton(x):
            from simpleloop.kernels.fused_moe_triton import fused_experts

            return fused_experts(x, ids, w, w13, w2, self.act)
        return experts_reference(x, ids, w, w13, w2, self.act)


# ---------------------------------------------------------------------- layer
class InklingLayer(nn.Module):
    def __init__(self, tc, layer_id: int, looped: bool):
        super().__init__()
        hidden, eps = tc.hidden_size, tc.rms_norm_eps
        k = tc.get("sconv_kernel_size", tc.get("conv_kernel_size", 4))
        self.layer_id = layer_id
        self.sliding = layer_is_sliding(tc, layer_id)
        self.block_boundary = layer_id % tc.n_layers_per_attn_res_block == 0
        self.attn = InklingAttention(tc, layer_id, self.sliding)
        self.mlp = InklingMoE(tc)
        if self.sliding:
            self.attn_norm = InklingRMSNorm(hidden, eps)
        else:
            self.q_input_norm = InklingRMSNorm(hidden, eps)
            self.k_input_norm = InklingRMSNorm(hidden, eps)
            self.v_input_norm = InklingRMSNorm(hidden, eps)
        self.mlp_norm = InklingRMSNorm(hidden, eps)
        self.attn_sconv = SConv(hidden, k)
        self.mlp_sconv = SConv(hidden, k)
        if looped:
            self.controllers = Controllers(hidden, tc.get("loop_gate_rank") or tc.loop_config["gate_rank"], eps)

    def forward(self, h, blocks, fb, loop_idx, attn_q, mlp_q, messages=None, first=None):
        """h [T, H] (layer input), blocks [T, nb, H]; messages: 4 x [T, H] or None. ``first`` [T] bool (with
        messages, a mixed-stage pass): the rows at their first pass, which take the inputs without messages."""
        dtype, layout = h.dtype, fb.cache_layout
        block_residual = h
        c = self.controllers if messages is not None else None
        if self.sliding:
            x = h if attn_q is None else attn_res(blocks, h, attn_q)[:, 0]
            if c is None:
                xq = xk = xv = self.attn_norm(x).to(dtype)
            else:
                xq, xk, xv = (self.attn_norm(g(x, m)).to(dtype) for g, m in zip((c.attn, c.k, c.v), messages[:3]))
                if first is not None:
                    plain = self.attn_norm(x).to(dtype)
                    xq, xk, xv = (torch.where(first[:, None], plain, y) for y in (xq, xk, xv))
        else:
            xs = (h, h, h) if attn_q is None else attn_res(blocks, h, attn_q).unbind(1)
            norms = (self.q_input_norm, self.k_input_norm, self.v_input_norm)
            gated = xs if c is None else [g(x, m) for g, x, m in zip((c.attn, c.k, c.v), xs, messages[:3])]
            xq, xk, xv = (n(x).to(dtype) for n, x in zip(norms, gated))
            if c is not None and first is not None:
                plain = (n(x).to(dtype) for n, x in zip(norms, xs))
                xq, xk, xv = (torch.where(first[:, None], p, y) for p, y in zip(plain, (xq, xk, xv)))
        a = self.attn(xq, xk, xv, fb, loop_idx)
        a = self.attn_sconv(a, None, fb, layout.state_slot(self.layer_id, loop_idx, "attn_out"))
        residual = a.float()
        if self.block_boundary:
            blocks = torch.cat([blocks, block_residual[:, None]], dim=1)
        else:
            residual = block_residual.float() + residual
        m = attn_res(blocks, residual, mlp_q)[:, 0]
        if c is not None:
            gm = c.mlp(m, messages[3])
            m = gm if first is None else torch.where(first[:, None], m, gm)
        mo = self.mlp(self.mlp_norm(m).to(dtype))
        mo = self.mlp_sconv(mo, None, fb, layout.state_slot(self.layer_id, loop_idx, "mlp_out"))
        return (residual + mo.float()).to(dtype), blocks

    # --------------------------------------------------------- fused CUDA path
    @torch.no_grad()
    def prepare_fused(self) -> SimpleNamespace:
        """Pack the weights the fused path reads together. Parameters become views of
        the packed tensors (no copy is kept), so the reference path and later weight
        writes see the same storage: one GEMM per attention input reads
        [wq; gate; sink; wr], [wk; k taps] and [wv; v taps] (all of them at once when the
        three inputs coincide); the q/k/v message gates run as one batched GEMM."""
        if getattr(self, "_fused", None) is not None:
            return self._fused
        a = self.attn

        def pack(params, dim=0):
            packed = torch.cat([p.data for p in params], dim)
            off = 0
            for p in params:
                n = p.shape[dim]
                p.data = packed.narrow(dim, off, n)
                off += n
            return packed

        qd, kvd = a.heads * a.head_dim, a.kv_heads * a.head_dim
        group_q = [a.wq_du.weight, a.gate_attn.weight, a.attn_sink_proj.weight, a.wr_du.weight]
        group_k = [a.wk_dv.weight] + ([a.k_sconv.weight_proj] if a.k_sconv.dynamic else [])
        group_v = [a.wv_dv.weight] + ([a.v_sconv.weight_proj] if a.v_sconv.dynamic else [])
        sizes = [sum(p.shape[0] for p in g) for g in (group_q, group_k, group_v)]
        f = SimpleNamespace(
            w_all=pack(group_q + group_k + group_v), sizes=sizes,
            gate_col=qd, sink_col=2 * qd, rel_col=2 * qd + a.heads, dyn_col=kvd,
        )
        if not self.sliding:
            norms = [self.q_input_norm.weight, self.k_input_norm.weight, self.v_input_norm.weight]
            f.qkv_norm = torch.stack([w.data for w in norms])  # [3, H]
            for i, w in enumerate(norms):
                w.data = f.qkv_norm[i]
        if hasattr(self, "controllers"):
            c = self.controllers
            gates = (c.attn, c.k, c.v, c.mlp)
            down = torch.stack([g.down_weight.data for g in gates])  # [4, rank, 2H]
            up = torch.stack([torch.cat([g.forget_weight.data, g.gain_weight.data]) for g in gates])  # [4, 2H, rank]
            hid = up.shape[1] // 2
            for i, g in enumerate(gates):
                g.down_weight.data = down[i]
                g.forget_weight.data, g.gain_weight.data = up[i, :hid], up[i, hid:]
            f.down, f.up = down, up
        self._fused = f
        self.refresh_derived()
        return f

    @torch.no_grad()
    def refresh_derived(self) -> None:
        """The fused path's derived weight copies (not views): the router and message up
        weights as bf16 terms (``kernels/split3.py``: three, or one when the fp32 weights
        hold bf16 values, as the released checkpoint's do). Refreshed in place, so captured
        graphs see new values: call after changing those weights in place."""
        f = self._fused
        if f is None:
            return
        f.router_w3 = getattr(f, "router_w3", None)
        f.up3 = getattr(f, "up3", None)
        a = self.attn
        # the fused conv + AttnRes kernel (kernels/conv_mix.py) keeps the conv taps [C, KW] in shared
        # memory as bf16. The checkpoint stores them in bf16 (the parameters are fp32), so the
        # copies are exact; with taps that are not, the Triton kernels run. available() builds
        # the kernel here, at load, not inside the first large prefill while serving
        w = self.attn_sconv.weight
        was = getattr(f, "conv_mix", False)
        f.conv_mix = False
        if w.is_cuda and self.mlp_norm.weight.dtype == torch.bfloat16:
            from simpleloop.kernels import conv_mix as CM

            if CM.available(w.device.index or 0):
                exact = True
                for name, conv in (("attn_taps", self.attn_sconv), ("mlp_taps", self.mlp_sconv)):
                    w32 = conv.weight.detach().reshape(conv.weight.shape[0], -1)
                    new = w32.to(torch.bfloat16)
                    exact &= bool((new.float() == w32).all())
                    old = getattr(f, name, None)
                    setattr(f, name, old.copy_(new) if old is not None and old.shape == new.shape else new.contiguous())
                if was and not exact:  # graphs captured since load may run the kernel with rounded taps
                    raise ValueError("Inkling's short-conv taps no longer hold bf16 values, which the fused conv + "
                                     "AttnRes kernel needs: load the model with SIMPLELOOP_CONV_MIX=0")
                f.conv_mix = exact
        if not a.k_sconv.dynamic:  # static k / v convs: taps [KW, C] lag-major (coalesced loads)
            for name, conv in (("k_taps", a.k_sconv), ("v_taps", a.v_sconv)):
                c, _, kw = conv.weight.shape  # [C, 1, KW] -> [KW, C], row j = the token j steps back
                old, new = getattr(f, name, None), conv.weight.detach().reshape(c, kw).flip(1).t().contiguous()
                setattr(f, name, old.copy_(new) if old is not None and old.shape == new.shape else new)
        # the prefill attention's staggered bias table (kernels/rel_bias_attention_triton.py) is
        # written from proj with the distance axis reversed, once per residue of the row index
        proj = a.rel_logits_proj.proj
        f.proj_stag = getattr(f, "proj_stag", None)
        if proj.is_cuda and proj.dtype == torch.bfloat16 and proj.shape[1] % 8 == 0:
            from simpleloop.kernels import rel_bias_attention_triton as RB

            if torch.cuda.get_device_capability(proj.device)[0] in RB.STAG_ARCHS:
                f.proj_stag = RB.stag_proj(proj.data, f.proj_stag)
        if not a.wq_du.weight.is_cuda or os.environ.get("SIMPLELOOP_SPLIT3", "1") == "0":
            f.router_w3 = f.up3 = None  # cuBLAS's fp32 GEMMs (the env switch is for A/B checks)
            return
        from simpleloop.kernels.split3 import split_terms

        f.router_w3 = split_terms(self.mlp.gate.weight.data, f.router_w3)
        if getattr(f, "up", None) is not None:
            f.up3 = split_terms(f.up, f.up3)

    def forward_fused(self, h, blocks, fb, loop_idx, attn_q, mlp_q, messages=None, first=None):
        """``forward`` on the Triton kernels of ``kernels/inkling_triton.py``.
        ``messages``: (m32 [4, T, H] fp32, g_in [4, T, 2H]) from ``fused_messages``,
        whose second halves already hold the normalised messages. ``first`` [T] int8 (with messages, a
        mixed-stage pass): the rows at their first pass. They take, selected per row, the inputs a pass
        without messages computes: the AttnRes weighted outputs, with that pass's values but from other
        launches (the launches that compute the messages' inputs write them too; a sliding layer's attention
        input, of one query, takes a launch of its own). Their q / k / v in sliding layers come from the
        split GEMMs every row of the pass takes, not from that pass's packed GEMM, and differ from its in the
        last bits at decode sizes (the projections below)."""
        from simpleloop.kernels import conv_mix as CM
        from simpleloop.kernels import inkling_triton as K

        f = self.prepare_fused()
        a, layout = self.attn, fb.cache_layout
        pending = h if isinstance(h, PendingConv) else None
        if pending is not None and attn_q is None:  # nothing to fuse with: layer 0 reads h directly
            h, pending = pending.materialize(fb), None
        ref = pending.residual if pending is not None else h
        dtype = pending.dtype if pending is not None else h.dtype
        (t, hid), dev = ref.shape, ref.device
        res_eps = ATTN_RES_EPS
        # the convs' window slots and offsets, made by launches of their own at the forward's first visit: here, not at
        # the prologue that reads them before its PDL wait, so that the projections' launches lie between
        dyn, k_state = a.k_sconv.dynamic, layout.state_slot(self.layer_id, loop_idx, "k")
        k_taps = a.k_sconv.static_w if dyn else f.k_taps  # [KW, C]
        fb.token_window(k_taps.shape[0], fb.state_family(k_state))
        fb.extend_offsets()

        def attn_inputs(queries, norm_weight, norm_eps, copies=1, **outs):
            # AttnRes over [blocks..., h] for the attention inputs; a deferred MLP-output conv
            # runs in the same kernel where that wins (kernels/conv_mix.py). copies > 1: one
            # query feeding that many streams, fused only (its out_norm is written to each
            # stream, its out32 once): returns False, with h materialised, when not fused.
            nonlocal h, pending
            nq = queries.shape[0]
            if pending is not None and CM.wins(t, nq, "out32" in outs, pending.topk, pending.rows is None) and CM.supported(
                    pending.x, blocks, nq, dtype, pending.residual, list(outs.values()), (pending.taps, norm_weight)):
                h = CM.conv_mix(pending.x, pending.taps, fb, pending.slot, pending.residual, dtype, blocks,
                                queries.contiguous(), eps=res_eps, topk=pending.topk, x_rows=pending.rows,
                                norm_weight=norm_weight, norm_eps=norm_eps, norm_copies=copies, **outs)
                pending = None
                return True
            if pending is not None:
                h, pending = pending.materialize(fb), None
            if copies == 1:
                K.attn_res(blocks, h, queries, eps=res_eps, norm_weight=norm_weight, norm_eps=norm_eps,
                           active=fb.active_rows, **outs)
            return False

        # ---- attention inputs xq, xk, xv
        if messages is None:
            if attn_q is None:  # layer 0 reads the embedding directly
                norms = [self.attn_norm] * 3 if self.sliding else [self.q_input_norm, self.k_input_norm, self.v_input_norm]
                xs = [K.rmsnorm(h, n.weight, n.eps) for n in norms[: 1 if self.sliding else 3]]
                xs = xs * 3 if self.sliding else xs
            elif self.sliding:
                x = torch.empty(1, t, hid, dtype=dtype, device=dev)
                attn_inputs(attn_q[None], self.attn_norm.weight[None], self.attn_norm.eps, out_weighted=x)
                xs = [x[0]] * 3
            else:
                x = torch.empty(3, t, hid, dtype=dtype, device=dev)
                attn_inputs(attn_q, f.qkv_norm, self.q_input_norm.eps, out_weighted=x)
                xs = list(x.unbind(0))
        else:
            m32, g_in = messages
            x32 = xp = None
            if self.sliding and pending is not None and first is None:
                # one query for q, k and v: fused, one mix with its norm written per stream
                x1 = torch.empty(1, t, hid, dtype=torch.float32, device=dev)
                if attn_inputs(attn_q[None], None, self.controllers.attn.eps, copies=3, out32=x1,
                               out_norm=g_in[:3, :, :hid]):
                    x32 = x1.expand(3, t, hid)
            if x32 is None:
                x32 = torch.empty(3, t, hid, dtype=torch.float32, device=dev)
                queries = attn_q[None].expand(3, hid) if self.sliding else attn_q
                plain = {}
                if first is not None and not self.sliding:  # (three queries either way: the same launch)
                    xp = torch.empty(3, t, hid, dtype=dtype, device=dev)
                    plain = dict(out_weighted=xp)
                attn_inputs(queries, f.qkv_norm if plain else None, self.controllers.attn.eps, out32=x32,
                            out_norm=g_in[:3, :, :hid], **plain)
                if first is not None and self.sliding:  # (one query without messages: its own launch)
                    xp = torch.empty(1, t, hid, dtype=dtype, device=dev)
                    K.attn_res(blocks, h, attn_q[None], eps=res_eps, norm_weight=self.attn_norm.weight[None],
                               norm_eps=self.attn_norm.eps, out_weighted=xp)
                    xp = xp.expand(3, t, hid)
            nw = self.attn_norm.weight[None].expand(3, hid) if self.sliding else f.qkv_norm
            eps = self.attn_norm.eps if self.sliding else self.q_input_norm.eps
            up3 = f.up3[:, :3] if f.up3 is not None else None
            xs = list(K.message_gates(x32, m32[:3], g_in[:3], f.down[:3], f.up[:3], nw, eps, dtype, up3, first,
                                      xp, active=fb.active_rows).unbind(0))
        # ---- packed projections
        nq, nk, _ = f.sizes
        if xs[0] is xs[1] is xs[2]:
            y = linear(xs[0], f.w_all)
            yq, yk, yv = y[:, :nq], y[:, nq : nq + nk], y[:, nq + nk :]
        else:
            # (a mixed-stage pass's first-pass rows too: their q / k / v differ in the last bits from the packed GEMM's
            # of a pass without messages at decode sizes, B200 M <= 32; the packed GEMM on their rows as well cost
            # 2.3-2.6% of tokens/s at 16 requests, docs/user_guide/loop_depth.md)
            yq, yk, yv = (linear(x, w) for x, w in zip(xs, f.w_all.split(f.sizes)))
        # ---- q / rel clip, k / v convs, KV write
        kv_slot = layout.slot(self.layer_id, loop_idx)
        kv_dense = None
        if fb.forward_mode != ForwardMode.DECODE and f.proj_stag is not None:
            from simpleloop.kernels import rel_bias_attention_triton as RB

            # a batch without cached prefixes: each request's keys are its own tokens, so the prologue's K / V
            # in token order are the staggered attention's keys (no gathered copies). Not a chunk graph's static
            # tables (``kv_rows``): its replays may have prefixes
            fresh = fb.seq_lens == fb.extend_lens and "kv_rows" not in fb.attn_metadata[a.window]
            if RB.stag_dense_kv_ok(t, fresh, dev):
                kv_dtype = fb.kv_pool.get_kv(kv_slot)[0].dtype
                kv_dense = tuple(torch.empty(t, a.kv_heads, a.head_dim, dtype=kv_dtype, device=dev) for _ in range(2))
        q, rel = K.attn_prologue(
            yq, yk, yv, rel_col=f.rel_col, dyn_col=f.dyn_col, q_scale=a.q_l2_clip.scale, rel_scale=a.rel_l2_clip.scale,
            k_weight=k_taps, v_weight=a.v_sconv.static_w if dyn else f.v_taps, fb=fb, k_state_slot=k_state,
            v_state_slot=layout.state_slot(self.layer_id, loop_idx, "v"), kv_slot=kv_slot,
            heads=a.heads, kv_heads=a.kv_heads, head_dim=a.head_dim, d_rel=a.rel_l2_clip.scale.shape[1],
            q_thr=a.q_l2_clip.threshold, rel_thr=a.rel_l2_clip.threshold, k_thr=a.qk_clip, v_eps=a.eps,
            log_scaling=a.q_l2_clip.log_scaling, dynamic=dyn, kv_dense=kv_dense,
        )
        # ---- attention (sink and output gate inside the kernel)
        k_buf, v_buf = fb.kv_pool.get_kv(kv_slot)
        tables = fb.attn_metadata[a.window]
        sinks = yq[:, f.sink_col : f.sink_col + a.heads]
        gate = yq[:, f.gate_col : f.gate_col + a.heads * a.head_dim]
        proj = a.rel_logits_proj.proj
        if "mixed" in tables:  # a mixed graph: a prompt's rows, then one-token rows; each part on its kernel
            out = _mixed_attention(a, q, rel, k_buf, v_buf, proj, sinks, gate, *tables["mixed"])
        elif fb.forward_mode == ForwardMode.DECODE:
            out = K.rel_attn_decode(q, rel, k_buf, v_buf, proj, sinks, gate, scale=a.head_dim**-0.5, window=a.window,
                                    active=fb.active_rows, **tables)
        else:
            out = _prefill_attention(a, f.proj_stag, q, rel, k_buf, v_buf, proj, sinks, gate, tables, fb, kv_dense,
                                     fb.seq_lens, fb.extend_lens)
        o = linear(out, a.wo_ud.weight)
        # ---- attention-output conv + residual (fp32), block bookkeeping, MLP input
        slot = layout.state_slot(self.layer_id, loop_idx, "attn_out")
        res_in = None if self.block_boundary else h
        if self.block_boundary:
            blocks = torch.cat([blocks, h[:, None]], dim=1)
        if messages is None:
            xm = torch.empty(1, t, hid, dtype=dtype, device=dev)
            outs = dict(norm_weight=self.mlp_norm.weight[None], norm_eps=self.mlp_norm.eps, out_weighted=xm)
        else:
            x32 = torch.empty(1, t, hid, dtype=torch.float32, device=dev)
            outs = dict(out32=x32, out_norm=g_in[3:, :, :hid], norm_eps=self.controllers.mlp.eps)
            if first is not None:  # (the first-pass rows' MLP input from the same launch)
                xp = torch.empty(1, t, hid, dtype=dtype, device=dev)
                outs.update(norm_weight=self.mlp_norm.weight[None], out_weighted=xp)
        mq = mlp_q[None]
        if f.conv_mix and CM.wins(t, 1, messages is not None, 0) and CM.supported(
                o, blocks, 1, torch.float32, res_in, [v for k, v in outs.items() if k.startswith("out")],
                (f.attn_taps, outs.get("norm_weight"))):
            # one kernel: conv + residual, then the MLP input's AttnRes over [blocks..., it]
            residual = CM.conv_mix(o, f.attn_taps, fb, slot, res_in, torch.float32, blocks, mq, eps=res_eps, **outs)
        else:
            residual = K.conv_residual(o, self.attn_sconv.weight, fb, slot, res_in, torch.float32)
            K.attn_res(blocks, residual, mq, eps=res_eps, active=fb.active_rows, **outs)
        if messages is not None:
            xm = K.message_gates(x32, m32[3:], g_in[3:], f.down[3:], f.up[3:], self.mlp_norm.weight[None],
                                 self.mlp_norm.eps, dtype, f.up3[:, 3:] if f.up3 is not None else None, first, xp,
                                 active=fb.active_rows)
        # ---- MoE, output conv + residual
        mlp = self.mlp
        rows = None
        if mlp.experts.w13.bmm_data is not None:  # sm_100: TRT-LLM-gen expert GEMMs, rows in sorted order
            from simpleloop.kernels.trtllm_moe import trtllm_moe

            down, rows = trtllm_moe(xm[0], mlp.gate.weight, mlp.gate.bias, mlp.top_k, mlp.route_scale,
                                    mlp.experts.w13, mlp.experts.w2, mlp.gate_cap, mlp.up_cap, f.router_w3,
                                    approx=mlp.swiglu_approx, active=fb.active_rows)
        elif mlp.experts.w13.packed:  # checkpoint precision: [T, k, H] in the model dtype
            from simpleloop.kernels.block_quant_moe import quantized_moe

            down = quantized_moe(xm[0], mlp.gate.weight, mlp.gate.bias, mlp.top_k, mlp.route_scale,
                                 mlp.experts.w13, mlp.experts.w2, mlp.gate_cap, mlp.up_cap, f.router_w3,
                                 mlp.swiglu_approx, active=fb.active_rows)
        else:
            down = K.moe_experts(xm[0], mlp.gate.weight, mlp.gate.bias, mlp.top_k, mlp.route_scale,
                                 mlp.experts.w13.data, mlp.experts.w2.data, mlp.gate_cap, mlp.up_cap,
                                 active=fb.active_rows)
        slot = layout.state_slot(self.layer_id, loop_idx, "mlp_out")
        # the top-k sum inside the conv (fp32, rounded to the model dtype as the reference's
        # sum): no [T, H] round trip, the same numerics for decode and prefill
        # the next layer fuses it: bf16 expert outputs (checkpoint precision; the dequantized
        # experts' fp32 outputs keep the Triton conv), see CM.wins for the layouts
        if f.conv_mix and down.dtype == torch.bfloat16 and CM.wins(t, 1, False, mlp.top_k, rows is None):
            return PendingConv(x=down, taps=f.mlp_taps, weight=self.mlp_sconv.weight, slot=slot,
                               residual=residual, dtype=dtype, topk=mlp.top_k, rows=rows), blocks
        return K.conv_residual(down, self.mlp_sconv.weight, fb, slot, residual, dtype, topk=mlp.top_k,
                               x_rows=rows), blocks


def _prefill_attention(a, proj_stag, q, rel, k_buf, v_buf, proj, sinks, gate, tables: dict, fb, kv_dense,
                       seq_lens: list[int], extend_lens: list[int]) -> torch.Tensor:
    """A prefill visit's attention, [T, heads * head_dim], of the requests of ``tables`` (their KV lengths after the
    forward and tokens in it: ``seq_lens``, ``extend_lens``) on the kernel the batch takes: behind a long prefix the
    far-key split (the keys past the bias extent on FlashAttention 4, the band on the staggered kernel), else the
    staggered kernel, else the TMA or pointer kernel on the plain bias table. The kernel is chosen for the whole
    batch; on a kernel that gathers the keys (all but the pointer kernel, which reads them in place), a batch whose
    keys exceed ``RB.gather_limit`` (requests behind one cached prefix), or whose staggered bias table exceeds
    ``RB.STAG_TABLE_MAX_BYTES`` (many short prompts; not behind a prefix so long that the far-key split runs), runs it per group of requests (``RB.prefill_in_groups``), which gives
    every request the whole call's output."""
    from simpleloop.kernels import rel_bias_attention_triton as RB

    t, mq, nreq = q.shape[0], tables["max_q_len"], tables["kv_pos0"].numel()
    scale = a.head_dim**-0.5
    stag = RB.stag_prefill_ok(q, k_buf, gate, mq, rel, proj_stag, nreq)
    far = stag and RB.far_prefill_ok(q, a.window, seq_lens, tables.get("kv_rows"), mq)
    tma = not stag and RB.tma_prefill_ok(q, k_buf, gate, mq)
    tab = fwd = None
    if not stag:
        tab = (rel.reshape(t * a.heads, -1) @ proj).view(t, a.heads, -1)
        fwd = RB.rel_bias_attention_prefill if tma else RB.rel_bias_attention_fwd

    def call(rows, tabs, kv_lens, cache):
        r = slice(None) if rows is None else rows
        n = t if rows is None else rows.stop - rows.start
        if far:
            return RB.rel_bias_attention_prefill_far(
                q[r], k_buf, v_buf, rel[r], proj_stag, sinks[r], scale=scale, gate=gate[r], extent=proj.shape[1],
                kv_lens=kv_lens, cache=cache, max_kv_len=max(seq_lens), **tabs).view(n, -1)
        if stag:
            return RB.rel_bias_attention_prefill_stag(
                q[r], k_buf, v_buf, rel[r], proj_stag, sinks[r], scale=scale, window=a.window, gate=gate[r],
                extent=proj.shape[1], cache=cache, cache_key=a.window,
                kv_dense=None if kv_dense is None else tuple(x[r] for x in kv_dense), **tabs).view(n, -1)
        return fwd(q[r], k_buf, v_buf, tab[r], sinks[r], scale=scale, window=a.window, gate=gate[r], cache=cache,
                   cache_key=a.window, **tabs).view(n, -1)

    if "kv_rows" in tables or not (stag or tma):
        # (static tables; the pointer kernel gathers nothing: groups would only add launches)
        return call(None, tables, seq_lens, fb.scratch)
    tables = dict(tables, q_blocks=RB.query_blocks(extend_lens))
    w = a.window
    kv_lens = seq_lens if w is None else [s - max(0, s - e - w + 1) for s, e in zip(seq_lens, extend_lens)]
    # (a fresh batch's keys are its tokens, in place: ``kv_dense``)
    limit = sum(kv_lens) if kv_dense is not None else RB.gather_limit(fb.req_to_token_pool.max_context_len)
    return RB.prefill_in_groups(call, tables, kv_lens, extend_lens, limit, fb.scratch, key=("attn", w),
                                max_blocks=RB.stag_max_blocks(a.heads, proj_stag) if stag and not far else None)


def _mixed_attention(a, q, rel, k_buf, v_buf, proj, sinks, gate, n: int, pre: dict, dec: dict) -> torch.Tensor:
    """The attention of a mixed graph's batch: the prompt's ``n`` rows (tables ``pre``) on the
    prefill kernel, the one-token rows behind them (tables ``dec``) on the decode kernel."""
    from simpleloop.kernels import inkling_triton as K
    from simpleloop.kernels import rel_bias_attention_triton as RB

    tab = (rel[:n].reshape(n * a.heads, -1) @ proj).view(n, a.heads, -1)
    fwd = RB.rel_bias_attention_prefill if RB.tma_prefill_ok(q[:n], k_buf, gate[:n], pre["max_q_len"]) \
        else RB.rel_bias_attention_fwd
    kw = dict(scale=a.head_dim**-0.5, window=a.window)
    return torch.cat([
        fwd(q[:n], k_buf, v_buf, tab, sinks[:n], gate=gate[:n], **kw, **pre).view(n, -1),
        K.rel_attn_decode(q[n:], rel[n:], k_buf, v_buf, proj, sinks[n:], gate[n:], **kw, **dec),
    ])


class AttnResQueries(nn.Module):
    def __init__(self, tc):
        super().__init__()
        h, n = tc.hidden_size, tc.num_hidden_layers
        # attn_queries[i] belongs to layer i + 1 (layer 0 reads the embedding directly);
        # full-attention layers have separate q/k/v queries
        self.attn_queries = nn.ParameterList(
            nn.Parameter(torch.zeros(h if layer_is_sliding(tc, i) else (3, h), dtype=torch.float32))
            for i in range(1, n)
        )
        self.mlp_queries = nn.ParameterList(nn.Parameter(torch.zeros(h, dtype=torch.float32)) for _ in range(n))
        self.output_query = nn.Parameter(torch.zeros(h, dtype=torch.float32))


class InklingTextModel(nn.Module):
    def __init__(self, tc):
        super().__init__()
        start, end, _, _ = loop_range(tc)
        n_loop = end - start
        self.embed = nn.Embedding(tc.vocab_size, tc.hidden_size)
        self.embed_norm = InklingRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.layers = nn.ModuleList(InklingLayer(tc, i, start <= i < end) for i in range(tc.num_hidden_layers))
        self.attn_res = AttnResQueries(tc)
        # message queries: [query, mlp] and [key, value] of each loop layer
        self.middle_cycle_cross_pass_queries = nn.Parameter(torch.zeros(2 * n_loop, tc.hidden_size, dtype=torch.float32))
        self.middle_cycle_cross_pass_kv_queries = nn.Parameter(torch.zeros(2 * n_loop, tc.hidden_size, dtype=torch.float32))
        self.norm = InklingRMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.unembed = nn.Embedding(tc.vocab_size, tc.hidden_size)


class Inkling2LoopForConditionalGeneration(LoopCausalLM):
    attention_backend = "rel_bias"  # learned relative bias + sinks (see attention/rel_bias_attention.py)
    # its declared 1048576 tokens by default (``text_config.model_max_length``): no cost at short prompts (round 8)
    default_context_cap = None
    # about 25 launches per layer visit, 48 visits: an eager forward costs ~60 ms of launches on B200 whatever its
    # size (56-68 ms for 58-1210 tokens, 7.5-24 ms as a prefill graph)
    prefill_launch_bound = True
    coarse_graph_buckets = True  # (LoopCausalLM: ~0.25 s per graph to capture)
    # B200 and H200: 16384-token prefill forwards (``LoopCausalLM.windowed_chunk_tokens``): its conv-state rows are
    # checkpointed, so they cost the full-attention pool only the sliding-window rows of 8192 more tokens (2.5%:
    # 3.14M tokens instead of 3.22M; 2.82M with every row). Offline, 64 prompts of 8-32k: 19.2 s against 19.9;
    # 32768-token forwards: 19.2-19.3 s (394 ms per forward against 2 x 195). H200 (2026-12-12): prefill at
    # batch 16 / 32 3.5% / 3.8% faster, offline 50.8 / 50.0 s against 52.0 / 51.5, chat equal, KV pool 6% smaller
    windowed_chunk_tokens = 16384
    # the loop state a token's prelude sets (``loop/stage.py``): every pass restarts from it
    stage_prelude_keys = ("pre_h", "pre_blocks")

    @property
    def supports_cuda_graph(self) -> bool:
        # the reference attention/MoE sync the host; only the Triton kernels are capturable
        return fused_kernels_enabled() and has_triton()

    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        _, _, passes, varloop = loop_range(text_config(config))
        if varloop:  # TML-d24-varloop-research: trained with 1..5 passes
            return LoopSpec(default_loops=passes, min_loops=1, max_loops=5, kv_policies=(PER_LOOP,))
        return LoopSpec.fixed(passes, (PER_LOOP,))

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        self.expert_precision = runtime.expert_precision
        self.swiglu_math = runtime.swiglu_math
        tc = self.tc = text_config(config)
        self.loop_start, self.loop_end, _, _ = loop_range(tc)
        self._fused_msg_queries: torch.Tensor | None = None  # (``_pack_message_queries``)
        self.model = nn.Module()
        self.model.llm = InklingTextModel(tc)
        # (registered after the text model: its parameters come first, so dummy weights are drawn as before)
        vc = vision_config(config) if runtime.vision else None
        if vc is not None:
            self.model.visual = InklingVisionTower(vc)
        self.logits_size = tc.get("unpadded_vocab_size", tc.vocab_size)
        self.input_vocab_size = tc.vocab_size  # (the embedding's rows: ``ModelRunner.input_vocab_size``)
        k = tc.get("sconv_kernel_size", tc.get("conv_kernel_size", 4))
        kv_slots, state_kinds = {}, {}
        for i, layer in enumerate(self.model.llm.layers):
            a = layer.attn
            kv_slots[i] = KVSlotSpec(a.kv_heads, a.head_dim, sliding_window=a.window)
            kvd = a.kv_heads * a.head_dim
            state_kinds[i] = {
                "k": StateSlotSpec(kvd, k), "v": StateSlotSpec(kvd, k),
                "attn_out": StateSlotSpec(tc.hidden_size, k), "mlp_out": StateSlotSpec(tc.hidden_size, k),
            }
        looped = range(self.loop_start, self.loop_end)
        self.cache_layout = build_layout(runtime.kv_policy, kv_slots, looped, runtime.max_loops)
        bind_state_slots(self.cache_layout, state_kinds, looped, runtime.max_loops)

    # -------------------------------------------------------- loop program
    @staticmethod
    def _fused(x, fb) -> bool:
        # the Triton path needs the rel-bias backend's index tables
        return use_triton(x) and isinstance(fb.attn_metadata, dict)

    def _layer(self, i, h, blocks, fb, loop_idx, messages=None, first=None):
        q = self.model.llm.attn_res
        attn_q = None if i == 0 else q.attn_queries[i - 1]
        layer = self.model.llm.layers[i]
        if isinstance(h, PendingConv) or self._fused(h, fb):
            return layer.forward_fused(h, blocks, fb, loop_idx, attn_q, q.mlp_queries[i], messages, first)
        return layer(h, blocks, fb, loop_idx, attn_q, q.mlp_queries[i], messages, first)

    def _message_queries(self, j: int) -> torch.Tensor:
        """[4, H]: the (query, key, value, mlp) message queries of loop layer j."""
        llm = self.model.llm
        qs, kvs = llm.middle_cycle_cross_pass_queries, llm.middle_cycle_cross_pass_kv_queries
        return torch.stack([qs[2 * j], kvs[2 * j], kvs[2 * j + 1], qs[2 * j + 1]])

    @torch.no_grad()
    def _pack_message_queries(self) -> None:
        """[L, 4, H]: every loop layer's message queries, which ``_fused_messages`` reads together; made at load, or
        refreshed in place. (Made at its first use, the copy of an engine whose default depth is 1 was a node of its first
        depth graph, and every other forward of two loops or more read it before that graph had run.)"""
        q = torch.stack([self._message_queries(k) for k in range(self.loop_end - self.loop_start)])
        if self._fused_msg_queries is None:
            self._fused_msg_queries = q
        else:
            self._fused_msg_queries.copy_(q)

    def _fused_messages(self, prev_blocks, prev_h, layers: slice, eps: float, active=None):
        """Messages of the loop layers ``layers`` for the next pass: (m32 [L, 4, T, H] fp32,
        g_in [L, 4, T, 2H] with the normalised messages in the second halves); ``active``: the
        rows whose messages are used (``ForwardBatch.active_rows``)."""
        from simpleloop.kernels import inkling_triton as K

        q = self._fused_msg_queries[layers]
        nl = q.shape[0]
        t, hid = prev_h.shape
        m32 = torch.empty(nl, 4, t, hid, dtype=torch.float32, device=prev_h.device)
        g_in = torch.empty(nl, 4, t, 2 * hid, dtype=prev_h.dtype, device=prev_h.device)
        K.attn_res(prev_blocks, prev_h, q.reshape(nl * 4, hid), eps=ATTN_RES_EPS, out32=m32.view(nl * 4, t, hid),
                   out_norm=g_in.view(nl * 4, t, 2 * hid)[:, :, hid:], norm_eps=eps, active=active)
        return m32, g_in

    @property
    def image_spec(self):
        visual = getattr(self.model, "visual", None)
        return visual.spec if visual is not None else None

    def embed(self, input_ids, fb):
        llm = self.model.llm
        mm = fb.mm
        if mm is not None:  # image placeholders carry pseudo ids: their rows are replaced below
            input_ids = torch.where(input_ids >= PAD_BASE, 0, input_ids)
        w, x = llm.embed.weight, None
        if input_ids.dim() == 1 and use_triton(input_ids) and w.stride(1) == 1:
            from simpleloop.kernels.triton_ops import EMBED_ROWS_MAX, embed_rows

            if input_ids.numel() <= EMBED_ROWS_MAX:  # (decode sizes: PyTorch's small-index kernel is slow)
                x = embed_rows(input_ids, w)
        if x is None:
            x = F.embedding(input_ids, w)
        if self._fused(x, fb):
            from simpleloop.kernels.inkling_triton import rmsnorm

            h = rmsnorm(x, llm.embed_norm.weight, llm.embed_norm.eps)
        else:
            h = llm.embed_norm(x)
        if isinstance(mm, ImageOverlay):  # a prefill / mixed graph: its static image rows
            h = torch.where(mm.mask[: h.shape[0], None], mm.vals[: h.shape[0]], h)
        elif mm is not None:
            rows, vals = self.image_rows(mm)
            h.index_copy_(0, rows, vals)
            self.release_images(mm)
        return {"h": h, "blocks": h.new_zeros(h.shape[0], 0, h.shape[1])}

    def encode_images(self, items) -> None:
        """Encoder rows of the items that have none yet (``item.embeds``)."""
        todo = [it for it in items if it.embeds is None]
        if todo:
            for it, rows in zip(todo, self.model.visual.encode(todo)):
                it.embeds = rows

    def image_rows(self, mm) -> tuple[torch.Tensor, torch.Tensor]:
        """The batch's image rows (``MMBatch``): (their rows in the batch [n] int64, the encoder rows
        [n, hidden]), the images encoded first where needed. They replace the placeholders'
        embeddings after ``embed_norm``, as the references merge them."""
        import numpy as np

        self.encode_images(mm.items())
        dev = self.model.llm.embed.weight.device
        rows = np.concatenate([np.arange(r, r + n) for r, _, _, n in mm.segments])
        vals = torch.cat([it.embeds[a : a + n] for _, it, a, n in mm.segments])
        return h2d(torch.from_numpy(rows), torch.int64, dev), vals.to(self.model.llm.embed.weight.dtype)

    @staticmethod
    def release_images(mm) -> None:
        """An image whose last row is in this forward drops its encoder rows (a later chunk or a
        retraction encodes it again)."""
        for _, it, a, n in mm.segments:
            if a + n == it.length:
                it.embeds = None

    def prelude(self, state, fb):
        h, blocks = state["h"], state["blocks"]
        for i in range(self.loop_start):
            h, blocks = self._layer(i, h, blocks, fb, 0)
        h = materialize(h, fb)
        return {"h": h, "blocks": blocks, "pre_h": h, "pre_blocks": blocks}

    def loop_step(self, state, loop_idx, fb, first=None):
        """``LoopCausalLM.loop_step``. With ``first`` False or a [T] bool tensor (a mixed-stage pass, ``loop_idx``
        0: each row at a pass of its own, addressed by ``fb.pass_offsets``) the messages are computed from the
        previous pass in ``state`` for every row, and the rows ``first`` marks drop them (``forward_fused``)."""
        pre_h, pre_blocks = state["pre_h"], state["pre_blocks"]
        h, blocks = pre_h, pre_blocks
        fused = self._fused(pre_h, fb)
        gated = loop_idx > 0 or first is not None
        if first is False:
            first = None
        elif first is not None and fused:  # (the fused gates' select reads it as int8)
            first = first.to(torch.int8)
        if gated:
            # the previous pass: its last output and its blocks after the first loop
            # block (which every pass shares: it is the prelude output)
            prev_h, prev_blocks = state["h"], state["blocks"][:, pre_blocks.shape[1] + 1 :]
        n_loop = self.loop_end - self.loop_start
        # loop-invariant hoisting: every message of this pass reads only the previous pass,
        # so for decode-size batches all loop layers' messages come from one launch at the
        # pass boundary (one read of the previous pass's stack, 12x the programs per launch)
        hoist = gated and fused and pre_h.shape[0] <= HOIST_MESSAGE_TOKENS
        if hoist:
            eps = self.model.llm.layers[self.loop_start].controllers.attn.eps
            all_m32, all_g = self._fused_messages(prev_blocks, prev_h, slice(0, n_loop), eps, fb.active_rows)
        for j, i in enumerate(range(self.loop_start, self.loop_end)):
            messages = None
            if gated:
                if hoist:
                    messages = all_m32[j], all_g[j]
                elif fused:
                    m32, g_in = self._fused_messages(prev_blocks, prev_h, slice(j, j + 1),
                                                     self.model.llm.layers[i].controllers.attn.eps, fb.active_rows)
                    messages = m32[0], g_in[0]
                else:
                    messages = attn_res(prev_blocks, prev_h, self._message_queries(j)).unbind(1)
            h, blocks = self._layer(i, h, blocks, fb, loop_idx, messages, first)
        h = materialize(h, fb)
        return {"h": h, "blocks": blocks, "pre_h": pre_h, "pre_blocks": pre_blocks}

    def stage_state_shapes(self) -> dict[str, tuple[int, ...]]:
        """Row shapes of the loop state a mixed-stage pass keeps per request (``loop/stage.py``): the prelude's
        output and the last loop pass's (in the model dtype). ``h`` last: a pass's rows are gathered in this order, a
        launch each, and the AttnRes that follows the gathers (the messages of a pass without first-pass rows, the
        coda's first layer) loads the blocks before its PDL wait, so the launch right before it must not write them
        (``inkling_triton._attn_res_row_kernel``'s STACK)."""
        llm, hid = self.model.llm, self.tc.hidden_size
        pre = sum(layer.block_boundary for layer in llm.layers[: self.loop_start])
        core = sum(layer.block_boundary for layer in llm.layers[self.loop_start : self.loop_end])
        return {"pre_h": (hid,), "pre_blocks": (pre, hid), "blocks": (pre + core, hid), "h": (hid,)}

    def stage_blocker(self) -> str | None:
        looped = self.model.llm.layers[self.loop_start : self.loop_end]
        missing = self.cache_layout.unstacked(layer.layer_id for layer in looped)
        if missing:
            more = " ..." if len(missing) > 4 else ""
            return (f"KV policy {self.cache_layout.policy!r}: mixed-stage passes need a slot per pass for every looped "
                    f"layer's KV and conv states (per_loop; not: {', '.join(missing[:4])}{more})")
        for layer in looped:
            # (a mixed pass writes the gates' norm and the first-pass rows' weighted norm from one AttnRes launch)
            c, norm = layer.controllers, layer.attn_norm if layer.sliding else layer.q_input_norm
            if len({c.attn.eps, c.mlp.eps, norm.eps, layer.mlp_norm.eps}) > 1:
                return f"layer {layer.layer_id}: the message gates' norm eps differs from the layer norms'"
        return None

    def coda(self, state, fb):
        llm = self.model.llm
        h, blocks = state["h"], state["blocks"]
        for i in range(self.loop_end, len(llm.layers)):
            h, blocks = self._layer(i, h, blocks, fb, 0)
        h = materialize(h, fb)
        if self._fused(h, fb):
            from simpleloop.kernels.inkling_triton import attn_res as fused_attn_res

            x = torch.empty(1, *h.shape, dtype=h.dtype, device=h.device)
            fused_attn_res(blocks, h, llm.attn_res.output_query[None], eps=ATTN_RES_EPS,
                           norm_weight=llm.norm.weight[None], norm_eps=llm.norm.eps, out_weighted=x,
                           active=fb.active_rows)
            return x[0]
        x = attn_res(blocks, h, llm.attn_res.output_query)[:, 0]
        return llm.norm(x).to(h.dtype)

    def compute_logits(self, hidden):
        # GEMM over the padded vocabulary, then drop the padding columns: 200058 output
        # columns would leave the rows 4-byte aligned, which puts cuBLAS on an align-2 SM80
        # kernel (B200, batch 256: 0.79 ms per step)
        w = self.model.llm.unembed.weight
        y, cap = linear(hidden, w), self.tc.final_logit_softcapping
        if use_triton(y) and y.stride(-1) == 1:
            from simpleloop.kernels import logits as LG

            if LG.enabled(y):  # the slice to fp32 and the softcap as one pass, PyTorch's values
                return LG.softcap_logits(y, self.logits_size, cap)
        return softcap(y[:, : self.logits_size].float(), cap)

    # -------------------------------------------------------------- weights
    _EXPERT = re.compile(r"(.*\.mlp\.experts)\.(w13|w2)_weight(?:_(scale|amax|outer_scale_denominator))?$")

    def load_weights(self, weights):
        device = self.model.llm.embed.weight.device
        dtype = self.model.llm.embed.weight.dtype
        pending: dict[tuple[str, str], dict[str, torch.Tensor]] = {}

        visual = getattr(self.model, "visual", None)

        def stream():
            for name, t in weights:
                if name.startswith("model.mtp.") or (visual is None and name.startswith("model.visual.")):
                    continue  # the MTP draft head is not loaded; the vision tower only when built
                m = self._EXPERT.match(name)
                if m is None:
                    yield name, t
                    continue
                parts = pending.setdefault((m[1], m[2]), {})
                if f"{m[1]}.{m[2]}" in experts_loaded or (m[3] or "weight") in parts:
                    raise KeyError(f"checkpoint tensor {name!r} is in the checkpoint twice")
                parts[m[3] or "weight"] = t
                if _expert_parts_complete(parts):
                    del pending[(m[1], m[2])]
                    self._set_experts(m[1], m[2], parts, device, dtype)
                    experts_loaded.add(f"{m[1]}.{m[2]}")

        experts_loaded: set[str] = set()
        loaded = super().load_weights(stream())
        if pending:
            raise KeyError(f"incomplete quantized expert tensors: {sorted(pending)[:4]}")
        want = {f"{n}.{w}" for n, mod in self.named_modules() if isinstance(mod, Experts) for w in mod.shapes}
        if want - experts_loaded:
            raise KeyError(f"expert weights not found in checkpoint: {sorted(want - experts_loaded)[:4]}")
        for n, mod in self.named_modules():
            # the expert kernels run a layer's two stacks in one format (``quantized_moe``, the reference's)
            if isinstance(mod, Experts) and (mod.w13.packed or mod.w2.packed) and mod.w13.kind != mod.w2.kind:
                raise ValueError(f"{n}: w13 is {mod.w13.kind} and w2 {mod.w2.kind}: at checkpoint precision a "
                                 "layer's experts need one format (expert_precision='dequantized' reads them)")
        self.prepare_fused()
        if visual is not None:
            visual.pack()
            visual.warm_up(graphs=self.runtime.cuda_graph)
        self._warm_up_far()
        return loaded | experts_loaded

    def _warm_up_far(self) -> None:
        """Build the long-prefix attention's kernels now (``rel_bias_attention_prefill_far``: FA4 takes about 5 s to
        build its kernel on first use), where the split can run: sm_100, FlashAttention 4 installed, bf16; and the
        pointer prefill kernel of each layer layout (``warm_up_pointer``), which no other start-up run builds."""
        ref = self.model.llm.embed.weight
        if not ref.is_cuda or ref.dtype != torch.bfloat16 or not fused_kernels_enabled():
            return
        from simpleloop.kernels import rel_bias_attention_triton as RB

        far, small = False, set()
        for layer in self.model.llm.layers:
            a = layer.attn
            if a.window is None and not far:
                RB.warm_up_far(ref.device, a.heads, a.kv_heads, a.head_dim, a.rel_logits_proj.proj.shape[1],
                               a.rel_l2_clip.scale.shape[1])
                far = True
            # the pointer kernel of each layout as forward_fused calls it: the window, and the row stride of the
            # q projections, whose columns hold the sinks and the gate (one GEMM for q / k / v or one for q alone)
            f = getattr(layer, "_fused", None)
            if f is None:
                continue
            for cols in (sum(f.sizes), f.sizes[0]):
                key = (a.window, cols, f.gate_col, f.sink_col)
                if key not in small:
                    small.add(key)
                    RB.warm_up_pointer(ref.device, a.heads, a.kv_heads, a.head_dim, a.rel_logits_proj.proj.shape[1],
                                       a.window, cols, f.gate_col, f.sink_col)

    def warm_up_prefill_kernels(self, max_tokens: int) -> int:
        """Build the expert routing's kernels (``moe_align``) for forwards of up to ``max_tokens`` tokens where the
        experts run ``quantized_moe`` (Hopper): its path and block size follow the forward's tokens, and the
        start-up's own runs reach the small forwards only (``inkling_triton.warm_up_align``). The engine calls it at
        the end of its start-up with the chunk size (``kernels/jit_variants.py``). Returns the routing calls run."""
        ref = self.model.llm.embed.weight
        if not ref.is_cuda:
            return 0
        from simpleloop.kernels.block_quant_moe import align_block_rows
        from simpleloop.kernels.inkling_triton import warm_up_align

        done, runs = set(), 0
        for layer in self.model.llm.layers:
            mlp = getattr(layer, "mlp", None)
            ex = getattr(mlp, "experts", None)
            if ex is None or getattr(ex.w13, "bmm_data", None) is not None or not ex.w13.packed:
                continue  # dense, Blackwell's TRT-LLM-gen experts, or experts in the model dtype
            w13, w2 = ex.w13, ex.w2
            key = (w13.kind, w13.expanded, mlp.top_k,
                   *(getattr(w, a, None) is None for w in (w13, w2) for a in ("c8", "nib4", "data")))
            if key not in done:
                done.add(key)
                # (from 2 tokens: route_quantize_align places one token's rows without moe_align)
                runs += warm_up_align(ref.device, w13.shape[0], mlp.top_k, max_tokens,
                                      lambda tk, w13=w13, w2=w2: align_block_rows(tk, w13, w2), min_tokens=2)
        return runs

    def prefill_products(self, max_tokens: int) -> list:
        """The cuBLAS products of an eager prefill visit (``forward_fused``) whose kernel follows the forward's rows, as
        (run, rows) pairs for ``gemm.warm_up_rows``, which the engine runs at the end of its start-up with the chunk
        size: the attention inputs' projections (a sliding layer's packed GEMM while it has no messages; q / k / v
        apart otherwise) and the output projection, past the decode-size kernels' rows; the message gates' down
        projections (q / k / v batched, the MLP's), and their up projections where they are not split3's, past the
        GEMV kernels' rows; the bias table of the plain prefill attention ([tokens x heads, rank] x [rank, extent]),
        below the staggered kernel's tokens where that one runs. Seeded random inputs: a listed cuBLASLt algorithm is
        taken only after its first product equals cuBLAS's (``gemm._prefill_algo``), which an all-zero one would."""
        ref = self.model.llm.embed.weight
        if not ref.is_cuda or ref.dtype != torch.bfloat16 or not fused_kernels_enabled() or max_tokens < 1:
            return []
        from simpleloop.kernels import gemm
        from simpleloop.kernels import inkling_triton as K
        from simpleloop.kernels import rel_bias_attention_triton as RB

        gens, bufs = {}, {}

        def rand(key, shape, dtype, device):
            # (one buffer per shape: products of one shape read the first rows of it)
            if key not in bufs:
                if device not in gens:
                    gens[device] = torch.Generator(device=device)
                    gens[device].manual_seed(0)
                bufs[key] = torch.randn(shape, generator=gens[device], device=device).to(dtype)
            return bufs[key]

        out, seen = [], set()

        def add(key, run, rows):
            if key not in seen:
                seen.add(key)
                out.append((run, rows))

        prompt = range(gemm.LT_MAX_M + 1, max_tokens + 1)
        for layer in self.model.llm.layers:
            f = getattr(layer, "_fused", None)
            if f is None:
                continue
            a, dev = layer.attn, f.w_all.device
            weights = (*([f.w_all] if layer.sliding else []), *f.w_all.split(f.sizes), a.wo_ud.weight)
            for w in weights:
                x = rand(("x", dev, w.shape[1]), (max_tokens, w.shape[1]), w.dtype, dev)
                add(("linear", dev, tuple(w.shape), w.stride()), lambda m, x=x, w=w: linear(x[:m], w), prompt)
            down = getattr(f, "down", None)
            if down is not None:
                rank, h2 = down.shape[1], down.shape[2]
                gates = range(K.MSG_TRITON_MAX_TOKENS + 1 if K._p2(rank) == rank else 1, max_tokens + 1)
                n = max_tokens * max(3, down.shape[0] - 3)  # (rows of the larger group: q / k / v)
                for d, u in ((down[:3], f.up[:3]), (down[3:], f.up[3:])):
                    g = d.shape[0]
                    gi = rand(("g", dev, h2), (n * h2,), d.dtype, dev)
                    add(("gate_down", dev, tuple(d.shape)),
                        lambda m, gi=gi, d=d, g=g: K._bmm(gi[: g * m * h2].view(g, m, h2), d.transpose(1, 2)), gates)
                    if f.up3 is None:  # (else split3's GEMM: message_gates)
                        gu = rand(("gu", dev, rank), (n * rank,), torch.float32, dev)
                        add(("gate_up", dev, tuple(u.shape)),
                            lambda m, gu=gu, u=u, g=g: K._bmm(gu[: g * m * rank].view(g, m, rank), u.transpose(1, 2)),
                            gates)
            proj = a.rel_logits_proj.proj
            tokens = range(1, (min(max_tokens, RB.STAG_MIN_TOKENS - 1) if f.proj_stag is not None else max_tokens) + 1)
            rel = rand(("rel", dev, proj.shape[0]), (max_tokens * a.heads, proj.shape[0]), proj.dtype, dev)
            add(("table", dev, tuple(proj.shape), a.heads), lambda t, r=rel, p=proj, h=a.heads: r[: t * h] @ p, tokens)
        return out

    def _set_experts(self, module: str, which: str, parts: dict, device, dtype) -> None:
        mod = self.get_submodule(module)
        check_expert_parts(f"{module}.{which}", parts, mod.shapes[which])  # (before any of them is read)
        w = parts["weight"]
        quantized = w.dtype in (torch.uint8, torch.float8_e4m3fn)
        if quantized and self.expert_precision == "checkpoint":
            # packed, in the checkpoint's row order (w13: gate and up rows interleaved)
            data, scale = w.to(device).contiguous(), parts["scale"].to(device).contiguous()
            if w.dtype == torch.uint8:
                den = parts["outer_scale_denominator"].float().reshape(-1)
                rcp = torch.reciprocal(den * 1536.0).to(device)  # fp32, as the kernels' epilogue
                amax = parts["amax"].float().reshape(-1).contiguous().to(device)
                ew = ExpertWeights("nvfp4", data, scale, amax, rcp)
            else:
                ew = ExpertWeights("mxfp8", data, scale)
            dev = torch.device(device)
            if dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] < 10:
                from simpleloop.kernels.block_quant_moe import expand_experts, hopper_pack4, pack_split4

                # no block-scaled tensor cores: the codes are decoded to fp16 for wgmma, from 4 bits
                # per code (NVFP4, pack_split4) or one e4m3 byte per code (expand_experts)
                nib4, c8, only = None, None, False
                if ew.kind == "nvfp4":
                    from simpleloop.kernels import hopper_moe

                    # both stacks of the layer or neither: the 4-bit GEMMs run the layer's whole MoE
                    if hopper_moe.usable(ew, dev.index or 0) and hopper_moe.layer_ok(mod.shapes.values()):
                        nib4, only = hopper_moe.pack_nib4(ew.data, ew.scale), hopper_moe.only()
                elif ew.kind == "mxfp8":
                    from simpleloop.kernels import hopper_moe

                    # (the same rule: the CUDA byte-code GEMMs run the layer's whole MoE)
                    if hopper_moe.usable8(ew, dev.index or 0) and hopper_moe.layer_ok(mod.shapes.values()):
                        c8, only = hopper_moe.pack_codes8(ew.data, ew.scale), hopper_moe.only8()
                if only:  # the 4-bit stream is the only copy of the weights: every call size runs on it
                    ew = ExpertWeights(ew.kind, None, None, ew.amax, ew.rcp, expanded=True, shape=ew.shape)
                elif hopper_pack4(ew):
                    ew = ExpertWeights(ew.kind, pack_split4(ew), ew.scale, ew.amax, ew.rcp, expanded=True, pack4=True)
                else:
                    ew = ExpertWeights(ew.kind, expand_experts(ew), ew.scale, ew.amax, ew.rcp, expanded=True)
                ew.nib4, ew.c8 = nib4, c8
            elif dev.type == "cuda" and ew.shape[1] % 128 == 0 and ew.scale.shape[2] % 4 == 0:
                from simpleloop.kernels.block_quant_moe import scale_atoms

                ew.atoms = scale_atoms(ew.scale)  # for the sorted prefill GEMMs
                from simpleloop.kernels import trtllm_moe

                # (its kernels read a row's activations as pairs of bf16 values: another dtype runs on the Triton ones)
                if dtype == torch.bfloat16 and trtllm_moe.available(dev.index or 0) and trtllm_moe.supports(ew):
                    trtllm_moe.prepare_experts(ew)
        else:
            dense = dequantize_experts(parts, device, dtype)
            ew = ExpertWeights("dense", deinterleave_gate_up(dense) if which == "w13" else dense)
        if ew.shape != mod.shapes[which]:
            raise ValueError(f"{module}.{which}: shape {ew.shape} != expected {mod.shapes[which]}")
        setattr(mod, which, ew)

    def extra_weight_bytes(self, checkpoint_dir: str | None) -> int:
        """The experts (``Experts``: set at load, not parameters). At checkpoint precision, a stack the checkpoint
        stores packed counts as stored (codes, scales, amax and the denominator, whose reciprocal is kept), read from
        the checkpoint's tensor headers: the format is the checkpoint's choice, per stack. Dequantized, or a stack
        stored in another dtype: [E, rows, cols] in the model dtype. The copies some GPUs' kernels add beside the
        packed stacks (sm_100's TRT-LLM-gen layout, Hopper's encodings) are not counted: see
        docs/user_guide/expert_precision.md."""
        from simpleloop.model_executor.weight_utils import safetensors_headers, tensor_bytes

        size = self.model.llm.embed.weight.element_size()
        headers, total = None, 0
        for name, mod in self.named_modules():
            if not isinstance(mod, Experts):
                continue
            for which, shape in mod.shapes.items():
                dense = math.prod(shape) * size
                if self.expert_precision != "checkpoint":
                    total += dense
                    continue
                if headers is None:
                    if checkpoint_dir is None:
                        raise ValueError(f"{type(self).__name__}: the experts' format, and so their size, is the "
                                         "checkpoint's: give the model directory, not its config alone")
                    headers = safetensors_headers(checkpoint_dir)
                key = f"{name}.{which}_weight"
                if key not in headers:
                    raise ValueError(f"{key} is not in the checkpoint at {checkpoint_dir}")
                if headers[key][0] in ("U8", "F8_E4M3"):  # kept packed (``_set_experts``)
                    names = (key, *(f"{key}_{part}" for part in _EXPERT_PARTS))
                    total += sum(tensor_bytes(*headers[k]) for k in names if k in headers)
                else:
                    total += dense
        return total

    def prepare_fused(self) -> None:
        """Pack weights for the fused CUDA path (views, no extra memory, except the split
        router / message weights of ``refresh_derived``); after loading."""
        weight = self.model.llm.embed.weight
        if weight.dtype in (torch.float16, torch.float64) and use_triton(weight):
            raise ValueError(f"dtype={str(weight.dtype).split('.')[-1]!r} is not supported on this model's fused kernels: use "
                             "'bfloat16' (the checkpoint's), or disable_fused_kernels=True")
        for layer in self.model.llm.layers:
            layer._fused = None
            layer.prepare_fused()
        self._fused_msg_queries = None
        self._pack_message_queries()
        approx = resolve_swiglu_approx(self.swiglu_math, self.model.llm.embed.weight.device)
        for mod in self.modules():
            if isinstance(mod, InklingMoE):
                mod.swiglu_approx = approx
        # rank the TRT-LLM-gen GEMM configs per (format, tile, shape) now: it loads their
        # kernels, which a CUDA graph capture may not do
        tuned: dict = {}
        for mod in self.modules():
            if isinstance(mod, Experts) and mod.w13 is not None and mod.w13.bmm_data is not None:
                from simpleloop.kernels import trtllm_moe

                key = (mod.w13.kind, mod.w2.kind, mod.w13.shape, mod.w2.shape)
                if key not in tuned:
                    tuned[key] = mod.w2.bmm_data is not None and trtllm_moe.tune_all(mod.w13, mod.w2)
                    if tuned[key]:  # compile the glue kernels for every token tile now
                        moe = next(m for m in self.modules() if isinstance(m, InklingMoE) and m.experts is mod)
                        trtllm_moe.warm_up(mod.w13, mod.w2, moe.gate.bias, moe.top_k, moe.gate_cap, moe.up_cap, approx)
                if not tuned[key]:
                    trtllm_moe.drop(mod.w13)
                    trtllm_moe.drop(mod.w2)

    def refresh_derived(self) -> None:
        """Recompute the fused path's derived weight copies in place (after in-place weight
        updates, e.g. a training step; graphs stay valid)."""
        for layer in self.model.llm.layers:
            layer.refresh_derived()
        self._pack_message_queries()

    @torch.no_grad()
    def init_dummy_weights(self, seed: int = 0) -> None:
        super().init_dummy_weights(seed)
        for name, p in self.named_parameters():
            if name.endswith((".scale", "weight")) and ("norm" in name or "clip" in name):
                p.fill_(1.0)
        gen = torch.Generator(device="cpu").manual_seed(seed + 1)
        ref = self.model.llm.embed.weight
        for mod in self.modules():
            if isinstance(mod, Experts):
                for which, shape in mod.shapes.items():
                    w = torch.randn(shape, generator=gen) * self.config.get("initializer_range", 0.02)
                    setattr(mod, which, ExpertWeights("dense", w.to(device=ref.device, dtype=ref.dtype)))
        self.prepare_fused()
        if getattr(self.model, "visual", None) is not None:
            self.model.visual.pack()
            self.model.visual.warm_up(graphs=self.runtime.cuda_graph)


# ------------------------------------------------------- expert dequantisation
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


_EXPERT_PARTS = ("scale", "amax", "outer_scale_denominator")


def check_expert_parts(name: str, parts: dict, shape: tuple[int, int, int]) -> None:
    """One expert stack's checkpoint tensors (``weight`` and, quantized, its ``scale``, ``amax`` and
    ``outer_scale_denominator``) against the stack's shape [E, rows, cols] and the format its weight's dtype
    declares, before anything reads them: the dequantization and the kernels index a scale table and the per-expert
    amax by the weight's shape, so a short, long or mistyped one would be read out of bounds or as other values.
    NVFP4: uint8 codes [E, rows, cols / 2], e4m3 scales [E, rows, cols / 16], amax [E], one denominator;
    MXFP8: fp8 codes [E, rows, cols], uint8 exponents [E, rows, cols / 32]; otherwise a dense [E, rows, cols]."""
    e, rows, cols = shape
    w = parts["weight"]
    if w.dtype == torch.uint8:
        fmt, block = "NVFP4", 16
        want = {"weight": (torch.uint8, (e, rows, cols // 2)), "scale": (torch.float8_e4m3fn, (e, rows, cols // 16)),
                "amax": ("float", (e,)), "outer_scale_denominator": ("float", None)}
    elif w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        fmt, block = "MXFP8", 32
        want = {"weight": (w.dtype, (e, rows, cols)), "scale": (torch.uint8, (e, rows, cols // 32))}
    else:
        fmt, block = "dense", 1
        want = {"weight": (None, (e, rows, cols))}
    if cols % block:
        raise ValueError(f"{name}: {cols} columns are not whole {fmt} blocks of {block}")
    extra = sorted(set(parts) - set(want))
    if extra:
        raise ValueError(f"{name}: unexpected {', '.join(extra)} beside a {fmt} weight ({w.dtype})")
    for part, (dt, shp) in want.items():
        t = parts[part]
        label = name if part == "weight" else f"{name}_{part}"
        if part == "outer_scale_denominator":  # (one value for the stack)
            if t.dim() > 1 or t.numel() != 1:
                raise ValueError(f"{label}: expected one value, got shape {tuple(t.shape)}")
        elif tuple(t.shape) != shp:
            raise ValueError(f"{label}: shape {tuple(t.shape)}, expected {shp} for {fmt} experts {shape}")
        if (dt == "float" and not t.dtype.is_floating_point) or (dt not in (None, "float") and t.dtype != dt):
            raise ValueError(f"{label}: dtype {t.dtype}, expected {'a float' if dt == 'float' else dt} for {fmt}")


def _expert_parts_complete(parts: dict) -> bool:
    w = parts.get("weight")
    if w is None:
        return False
    if w.dtype == torch.uint8:  # NVFP4
        return {"scale", "amax", "outer_scale_denominator"} <= parts.keys()
    if w.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):  # MXFP8
        return "scale" in parts
    return True  # already dense


@torch.no_grad()
def dequantize_experts(parts: dict, device, dtype, chunk: int = 8) -> torch.Tensor:
    """NVFP4: two E2M1 codes per byte (low nibble first), one fp8 scale per 16 values,
    times amax / outer_scale_denominator per expert. MXFP8: fp8 values, one 2^(s-127)
    scale per 32 values. Same arithmetic as transformers' Inkling2LoopDequantizeExperts."""
    w = parts["weight"]
    if w.dtype not in (torch.uint8, torch.float8_e4m3fn, torch.float8_e5m2):
        return w.to(device=device, dtype=dtype)
    w, scale = w.to(device), parts["scale"].to(device)
    num, rows = w.shape[:2]
    nvfp4 = w.dtype == torch.uint8
    cols = w.shape[2] * 2 if nvfp4 else w.shape[2]
    out = torch.empty(num, rows, cols, dtype=dtype, device=device)
    if nvfp4:
        e2m1 = torch.tensor(_E2M1, device=device)
        byte = torch.arange(256, device=device)
        table = torch.stack((e2m1[byte & 0xF], e2m1[byte >> 4]), dim=-1)
        factor = parts["amax"].to(device).float() / parts["outer_scale_denominator"].to(device).float()
    for s in range(0, num, chunk):
        e = slice(s, s + chunk)
        block = scale[e].float()
        if nvfp4:
            vals = table[w[e].long()].view(*block.shape, 16) * block[..., None]
            vals = vals * factor[e, None, None, None]
        else:
            vals = w[e].float().view(*block.shape, 32) * torch.exp2(block - 127)[..., None]
        out[e] = vals.reshape(-1, rows, cols).to(dtype)
    return out


def deinterleave_gate_up(w: torch.Tensor) -> torch.Tensor:
    """Checkpoint rows alternate gate/up (g0, u0, g1, u1, ...); return gate rows, then up."""
    e, rows, cols = w.shape
    return w.view(e, rows // 2, 2, cols).transpose(1, 2).reshape(e, rows, cols).contiguous()
