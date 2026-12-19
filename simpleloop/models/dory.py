"""NVIDIA Nemotron-Labs Dory (2026-10): normalized (nGPT) latent-recurrent model.

Reference: vLLM ``dory.py`` (module/parameter names follow the released checkpoint)
and HF transformers ``models/dory`` (used as the numerical oracle in tests).
* physical layers are attention-only or MLP-only blocks (``layer_types``), split into
  input / recurrent / output sections; only the recurrent section is looped
* every loop restarts from the input section's output: x_r = norm(s_{r-1} + x_in)
* hidden states live on the unit sphere; residuals are slerp-like interpolations
* KV policies: ``per_loop`` (one cache per loop) or ``last_loop`` (one cache per
  recurrent layer, overwritten by every loop), both declared by the checkpoint
* trained with loops sampled uniformly from 1..4, default ``n_recurrent_loops`` (2)
"""

from __future__ import annotations

import functools
import math
import re

import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.kernels import use_triton
from simpleloop.kernels.gemm import linear
from simpleloop.layers.attention import LoopAttention
from simpleloop.layers.basic import LMHead, VocabEmbedding
from simpleloop.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
from simpleloop.layers.rotary import rope_from_config
from simpleloop.loop.cache_layout import KVSlotSpec, build_layout
from simpleloop.loop.spec import LAST_LOOP, PER_LOOP, LoopRuntime, LoopSpec
from simpleloop.model_executor import prune
from simpleloop.models.base import LoopCausalLM


# compute capability majors where the fused logits scale (``triton_ops.scale_columns``) was measured (B200, round 19);
# elsewhere, and with SIMPLELOOP_LOGITS_KERNELS=0, ``compute_logits`` keeps PyTorch's two ops (the same bits either way)
SCALE_COLUMNS_ARCHS = (10,)


@functools.cache
def _scale_columns_arch(index) -> bool:
    from simpleloop.kernels import logits as logits_kernels

    return logits_kernels.ON and torch.cuda.get_device_capability(index)[0] in SCALE_COLUMNS_ARCHS


EPS = 1e-6
TRAINED_MAX_LOOPS = 4  # model card: loops sampled uniformly from {1, 2, 3, 4}


# Each nGPT op below is the PyTorch reference; on CUDA inference it runs as one fused
# Triton kernel (kernels/triton_ops.py) that reproduces the same roundings.


def justnorm(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2 and x.stride(-1) == 1 and use_triton(x):
        from simpleloop.kernels import triton_ops

        return triton_ops.l2norm(x, EPS)
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + EPS)).to(x.dtype)


def slerp_alpha(a: torch.Tensor, b: torch.Tensor, alpha: torch.Tensor, alpha_scale: float,
                renorm: bool = False, a_ready: bool = False) -> torch.Tensor:
    """``renorm``: ``justnorm`` of the result as well (the next layer's input norm), in the same kernel. ``a_ready``:
    see ``triton_ops.slerp_alpha``."""
    if a.dim() == 2 and a.stride(-1) == 1 and b.stride(-1) == 1 and use_triton(a):
        from simpleloop.kernels import triton_ops

        return triton_ops.slerp_alpha(a, b, alpha, alpha_scale, EPS, renorm=renorm, a_ready=a_ready)
    ya, yb = justnorm(a).float(), justnorm(b).float()
    rate = (alpha.float() * alpha_scale).abs()
    out = justnorm(ya + rate * (yb - ya)).to(a.dtype)
    return justnorm(out) if renorm else out


class DoryAttention(nn.Module):
    def __init__(self, config, layer_id: int):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        q_size = self.num_heads * self.head_dim
        std = config.initializer_range
        self.qkv_proj = QKVParallelLinear(config.hidden_size, self.head_dim, self.num_heads, self.num_kv_heads)
        self.g_proj = ColumnParallelLinear(config.hidden_size, q_size)
        self.o_proj = RowParallelLinear(q_size, config.hidden_size)
        self.sqk = nn.Parameter(torch.empty(q_size))
        self.s_gate = nn.Parameter(torch.empty(q_size))
        self._sqk_factor = self.head_dim**0.5 / std
        g0 = config.get("attention_output_gate_logit_scale_init") or config.hidden_size**0.5
        self._s_gate_factor = g0**0.5 / std
        self.rotary_emb = rope_from_config(config, self.head_dim, config.layer_types[layer_id])
        self.attn = LoopAttention(layer_id, self.num_heads, self.num_kv_heads, self.head_dim, 1.0 / math.sqrt(self.head_dim))

    def forward(self, positions, h, fb, loop_idx, keep=None):
        """``keep``: attention over every row (its K/V are written), the output gate and projection on these rows
        only, with those rows' bits (``model_executor/prune.py``)."""
        q, k, v = self.qkv_proj.split(self.qkv_proj(h))
        gate = self.g_proj(h) if keep is None else prune.rows_linear(h.index_select(0, keep), self.g_proj)
        out_proj = self.o_proj if keep is None else lambda x: prune.rows_linear(x, self.o_proj)
        if use_triton(q):
            from simpleloop.kernels import triton_ops

            if self.attn.fuses_rope(fb, q):  # rope + q/k justnorm + K/V write in one kernel
                out = self.attn(q, k, v, fb, loop_idx, rope=self.rotary_emb, positions=positions,
                                q_norm=(self.sqk, self._sqk_factor, EPS), k_norm=True)
            else:
                q, k = self.rotary_emb(positions, q, k, fb.scratch)
                q = triton_ops.l2norm(q, EPS, self.num_heads, self.sqk, self._sqk_factor)
                k = triton_ops.l2norm(k, EPS, self.num_kv_heads)
                out = self.attn(q, k, v, fb, loop_idx)
            if keep is not None:
                out = out.index_select(0, keep)
            # (gate_ready: the rope + norm kernels above wait for their predecessors before they let their dependents
            # launch, so the gate projection has finished when the gated norm launches: ``triton_ops.slerp_alpha``)
            return out_proj(triton_ops.gated_l2norm(out, gate, self.s_gate, self._s_gate_factor, EPS, gate_ready=True))
        q, k = self.rotary_emb(positions, q, k, fb.scratch)
        t = q.shape[0]
        sqk = (self.sqk.float() * self._sqk_factor).view(1, self.num_heads, self.head_dim)
        q = (sqk.square() * justnorm(q.view(t, self.num_heads, self.head_dim)).float()).to(q.dtype).view(t, -1)
        k = justnorm(k.view(t, self.num_kv_heads, self.head_dim)).view(t, -1)
        out = self.attn(q, k, v, fb, loop_idx)
        if keep is not None:
            out = out.index_select(0, keep)
        sg = (self.s_gate.float() * self._s_gate_factor).square()
        out = justnorm((out.float() * torch.sigmoid(gate.float() * sg)).to(out.dtype))
        return out_proj(out)


class DoryMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(config.hidden_size, [config.intermediate_size] * 2)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size)
        self.suv_gate = nn.Parameter(torch.empty(config.intermediate_size))
        self.suv_up = nn.Parameter(torch.empty(config.intermediate_size))
        self._suv_factor = config.hidden_size**0.5

    def forward(self, h, rows=False):
        """``rows``: ``h`` is a few rows of a prefill forward (a pruned last layer): the products get those rows'
        bits (``model_executor/prune.py``)."""
        gate_up = self.gate_up_proj(h) if not rows else prune.rows_linear(h, self.gate_up_proj)
        down = self.down_proj if not rows else lambda x: prune.rows_linear(x, self.down_proj)
        if use_triton(gate_up):
            from simpleloop.kernels import triton_ops

            return down(triton_ops.ngpt_mlp_act(gate_up, self.suv_gate, self.suv_up, self._suv_factor, EPS))
        g, u = gate_up.chunk(2, dim=-1)
        g = g.float() * (self.suv_gate.float() * self._suv_factor)
        u = u.float() * (self.suv_up.float() * self._suv_factor)
        return down(justnorm((F.silu(g) * u).to(h.dtype)))


class DoryLayer(nn.Module):
    """One physical block: attention OR MLP, followed by the slerp residual."""

    def __init__(self, config, layer_id: int):
        super().__init__()
        self.is_attention = config.layer_types[layer_id] != "mlp"
        self._alpha_scale = config.ngpt_alpha_init / config.initializer_range
        if self.is_attention:
            self.mixer = DoryAttention(config, layer_id)
            self.attn_alpha = nn.Parameter(torch.empty(config.hidden_size))
        else:
            self.mixer = DoryMLP(config)
            self.mlp_alpha = nn.Parameter(torch.empty(config.hidden_size))

    def forward(self, positions, h, fb, loop_idx=0, normed=False, renorm=False, keep=None, rows=False):
        """``normed``: ``h`` is already the block input's norm (the previous layer's ``renorm``);
        ``renorm``: return the next layer's input norm of the output instead of the output (the
        same values, one kernel fewer per layer: the norm runs in the residual's kernel).
        ``keep`` (attention): the output on these rows only; ``rows`` (MLP): ``h`` holds such rows alone
        (``model_executor/prune.py``)."""
        # Normalize the block input as HF does (vLLM skips it, which only matches when
        # the input is already on the sphere: true except for un-normalized embeddings).
        if not normed:
            h = justnorm(h)
        # (a_ready: the mixer's gated norm / activation kernel waits for its predecessor before it lets its dependent
        # launch, so ``h``'s writer has finished when the slerp launches: ``triton_ops.slerp_alpha``)
        if self.is_attention:
            mixed = self.mixer(positions, h, fb, loop_idx, keep)
            if keep is not None:
                h = h.index_select(0, keep)
            return slerp_alpha(h, mixed, self.attn_alpha, self._alpha_scale, renorm, a_ready=keep is None)
        return slerp_alpha(h, self.mixer(h, rows), self.mlp_alpha, self._alpha_scale, renorm, a_ready=not rows)


class DoryBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = VocabEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DoryLayer(config, i) for i in range(config.num_hidden_layers)])


class DoryForCausalLM(LoopCausalLM):
    @staticmethod
    def _sections(config) -> tuple[int, int, int]:
        n_in = config.get("n_input_layers", 0)
        n_out = config.get("n_output_layers", 0)
        n_rec = config.get("n_recurrent_layers") or config.num_hidden_layers - n_in - n_out
        return n_in, n_rec, n_out

    def peft_module_name(self, path: str) -> str:
        """The HF transformers module a checkpoint module of a decoder layer is (PEFT adapters name those):
        transformers pairs layers 2i (attention) and 2i + 1 (MLP) into its layer i (its conversion mapping), and the
        attention's output gate ``g_proj`` is its ``self_attn.gate_proj``."""
        m = re.fullmatch(r"backbone\.layers\.(\d+)\.mixer\.(\w+)", path)
        if m is None:
            return path
        j, x = int(m[1]), m[2]
        if self.backbone.layers[j].is_attention:
            return f"model.layers.{j // 2}.self_attn.{'gate_proj' if x == 'g_proj' else x}"
        return f"model.layers.{j // 2}.mlp.{x}"

    @classmethod
    def get_loop_spec(cls, config) -> LoopSpec:
        default = config.get("n_recurrent_loops", 1)
        trained_policy = config.get("recurrent_kv_cache_mode", PER_LOOP)
        other = LAST_LOOP if trained_policy == PER_LOOP else PER_LOOP
        return LoopSpec(
            default_loops=default,
            min_loops=1,
            max_loops=max(default, TRAINED_MAX_LOOPS),
            kv_policies=(trained_policy, other),
        )

    def __init__(self, config, runtime: LoopRuntime):
        super().__init__(config, runtime)
        if config.get("tie_word_embeddings", False):
            raise ValueError("Dory requires untied embeddings")
        self.backbone = DoryBackbone(config)
        self.lm_head = LMHead(config.vocab_size, config.hidden_size)
        self.lm_head.logit_scale = nn.Parameter(torch.empty(config.vocab_size))
        self.n_in, self.n_rec, self.n_out = self._sections(config)
        window = config.get("sliding_window")
        slots = {
            i: KVSlotSpec(
                config.num_key_value_heads,
                config.head_dim,
                sliding_window=window if t == "sliding_attention" else None,
            )
            for i, t in enumerate(config.layer_types)
            if t != "mlp"
        }
        looped = range(self.n_in, self.n_in + self.n_rec)
        self.cache_layout = build_layout(runtime.kv_policy, slots, looped, runtime.max_loops)

    def embed(self, input_ids, fb):
        return {"x": self.backbone.embeddings(input_ids)}

    @staticmethod
    def _section(layers, h, fb, loop_idx=0, renorm_last=False):
        """The layers of a section in order. Each layer but the first takes the norm of its input
        from the layer before it (``DoryLayer.forward``: ``renorm`` / ``normed``); the last returns
        its output, or its norm with ``renorm_last``."""
        last = len(layers) - 1
        if last < 0:
            return justnorm(h) if renorm_last else h
        for i, layer in enumerate(layers):
            h = layer(fb.positions, h, fb, loop_idx, normed=i > 0, renorm=i < last or renorm_last)
        return h

    def prelude(self, state, fb):
        h = self._section(self.backbone.layers[: self.n_in], state["x"], fb)
        return {"x": h, "s": h}

    def loop_step(self, state, loop_idx, fb):
        h = justnorm(state["s"] + state["x"])
        # (the section's output norm, justnorm(h), in its last layer's kernel)
        s = self._section(self.backbone.layers[self.n_in : self.n_in + self.n_rec], h, fb, loop_idx, renorm_last=True)
        return {"x": state["x"], "s": s}

    def loop_output(self, state):
        return state["s"]

    def coda(self, state, fb):
        layers = self.backbone.layers[self.n_in + self.n_rec :]
        keep = getattr(fb, "keep_rows", None)  # (a ForwardBatch; training batches have none)
        if keep is None:
            return self._section(layers, state["s"], fb)
        # the last attention layer on the LM head's rows, the MLP layers after it on those rows alone (prune.py);
        # the layers chained as _section chains them
        cut, last, h = self._prune_at, len(layers) - 1, state["s"]
        for i, layer in enumerate(layers):
            h = layer(fb.positions, h, fb, 0, normed=i > 0, renorm=i < last,
                      keep=keep if i == cut else None, rows=i > cut)
        return h

    @property
    def prunes_final_layer(self) -> bool:
        return self._prune_at is not None

    @property
    def _prune_at(self) -> int | None:
        """The output section's last attention layer (the pruned one), or None (no output section with one)."""
        layers = self.backbone.layers[self.n_in + self.n_rec :]
        at = [i for i, layer in enumerate(layers) if layer.is_attention]
        return at[-1] if at else None

    def _pruned(self):
        layers = self.backbone.layers[self.n_in + self.n_rec :]
        return layers[self._prune_at], list(layers[self._prune_at + 1 :])

    def prune_shapes(self):
        attn, mlps = self._pruned()
        ws = [attn.mixer.g_proj.weight, attn.mixer.o_proj.weight]
        for m in mlps:
            ws += [m.mixer.gate_up_proj.weight, m.mixer.down_proj.weight]
        return sorted({tuple(w.shape) for w in ws}), None, None, EPS

    def prune_row_ops(self):
        from simpleloop.kernels import triton_ops

        attn, mlps = self._pruned()
        a, q = attn.mixer, attn.mixer.o_proj.weight.shape[1]
        ops = [("gated L2 norm", (q, q), lambda o, g: triton_ops.gated_l2norm(o, g, a.s_gate, a._s_gate_factor, EPS))]
        for layer in [attn, *mlps]:
            alpha = layer.attn_alpha if layer.is_attention else layer.mlp_alpha
            for renorm in (False, True):
                ops.append((f"slerp (renorm {renorm})", (self.config.hidden_size,) * 2,
                            lambda x, y, al=alpha, sc=layer._alpha_scale, rn=renorm:
                            triton_ops.slerp_alpha(x, y, al, sc, EPS, renorm=rn)))
        for layer in mlps:
            m = layer.mixer
            ops.append(("nGPT MLP activation", (m.gate_up_proj.weight.shape[0],),
                        lambda gu, m=m: triton_ops.ngpt_mlp_act(gu, m.suv_gate, m.suv_up, m._suv_factor, EPS)))
        return ops

    @torch.no_grad()
    def warm_up_prefill_kernels(self, max_tokens: int) -> int:
        """Compile the prefill-sized kernel variants (``triton_ops``: the nGPT kernels' launches from
        ``NGPT_PREFILL_ROWS`` rows, the rope over every head of a token tile from ``ROPE_HEADS_FROM`` tokens) on
        throwaway rows: decode steps and their graphs never reach them, so the first long prompt would otherwise compile
        them while requests wait. The engine calls it at the end of its start-up with the chunk size
        (``kernels/jit_variants.py``). Returns the kernels run."""
        from simpleloop.kernels import triton_ops

        ref = self.lm_head.weight
        if not use_triton(ref) or ref.dtype != torch.bfloat16:
            return 0
        dev, dt, runs = ref.device, ref.dtype, 0
        layers = list(self.backbone.layers)
        att = next((layer for layer in layers if layer.is_attention), None)
        mlp = next((layer for layer in layers if not layer.is_attention), None)
        t = triton_ops.NGPT_PREFILL_ROWS
        if 0 < t <= max_tokens:
            hd = self.config.hidden_size
            x, y = torch.randn(t, hd, device=dev, dtype=dt), torch.randn(t, hd, device=dev, dtype=dt)
            for layer, alpha in ((att, "attn_alpha"), (mlp, "mlp_alpha")):
                if layer is not None:
                    for renorm in (False, True):
                        triton_ops.slerp_alpha(x, y, getattr(layer, alpha), layer._alpha_scale, EPS, renorm=renorm,
                                               a_ready=True)
                        runs += 1
            if mlp is not None:
                m = mlp.mixer
                gu = torch.randn(t, m.gate_up_proj.weight.shape[0], device=dev, dtype=dt)
                triton_ops.ngpt_mlp_act(gu, m.suv_gate, m.suv_up, m._suv_factor, EPS)
                runs += 1
            if att is not None:
                a = att.mixer
                o = torch.randn(t, a.num_heads * a.head_dim, device=dev, dtype=dt)
                triton_ops.gated_l2norm(o, torch.randn_like(o), a.s_gate, a._s_gate_factor, EPS, gate_ready=True)
                runs += 1
        t = triton_ops.ROPE_HEADS_FROM
        if att is not None and 0 < t <= max_tokens:
            a = att.mixer
            h, hkv, d = a.num_heads, a.num_kv_heads, a.head_dim
            q, k, v = torch.randn(t, (h + 2 * hkv) * d, device=dev, dtype=dt).split([h * d, hkv * d, hkv * d], dim=1)
            kb, vb = torch.empty(t, hkv * d, device=dev, dtype=dt), torch.empty(t, hkv * d, device=dev, dtype=dt)
            pos = torch.arange(t, device=dev)
            a.rotary_emb.rotate_and_store(pos, q, k, v, kb, vb, pos, h, hkv, (a.sqk, a._sqk_factor, EPS), True)
            runs += 1
        return runs

    def compute_logits(self, hidden):
        logits = linear(hidden, self.lm_head.weight)
        scale = self.lm_head.logit_scale.float() / self.config.initializer_range
        if logits.dim() == 2 and logits.stride(-1) == 1 and use_triton(logits) and _scale_columns_arch(logits.device.index):
            from simpleloop.kernels import triton_ops

            return triton_ops.scale_columns(logits, scale)  # (the conversion and the product in one kernel)
        return logits.float() * scale

    def compute_logits_parts(self, hidden):
        """``compute_logits``' two factors, the head's product and the fp32 column scale (``compute_logits(h) ==
        p.float() * scale``): the training losses apply the scale inside their cross-entropy kernel
        (``train/losses.py``: ``_ScaledRowsCE``) instead of reading fp32 logits."""
        return linear(hidden, self.lm_head.weight), self.lm_head.logit_scale.float() / self.config.initializer_range

    @torch.no_grad()
    def init_dummy_weights(self, seed: int = 0) -> None:
        super().init_dummy_weights(seed)
        std = self.config.initializer_range
        for name, p in self.named_parameters():
            if name.endswith(("sqk", "s_gate", "attn_alpha", "mlp_alpha", "logit_scale")):
                p.fill_(std)
            elif name.endswith(("suv_gate", "suv_up")):
                p.fill_(1.0)
