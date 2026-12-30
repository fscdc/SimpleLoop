"""Inkling 2's vision tower: a ViT over 20-pixel patches with a 2 x 2 merge projector (one
language-model token per 40 x 40-pixel cell).

Written from the checkpoint (``model.visual.*``) and ``vision_config``, with HF transformers'
``Inkling2VisionModel`` and vLLM's ``Inkling2VisionEncoder`` (Thinking Machines' own port) read
as references; neither is imported. Parameter names are the checkpoint's.

* pixels: the image is padded to whole cells with -1 (on the 0-255 scale; never resized) and
  normalised as the release's processor does: CLIP-normalised and rounded to bf16, then mapped
  to [-1, 1] (``normalize_pixels``; vLLM's rule. HF's processor maps ``x / 127.5 - 1`` directly,
  which differs in the last bf16 bit for a quarter of the levels)
* embeddings: a patch embedding (a linear map of the 20 x 20 x 3 values, ordered row, column,
  channel) plus a learned 32 x 32 position grid resized bilinearly (``align_corners=False``) to
  the image's grid of patches; a CLS token per image (class + its position embedding), dropped
  before the merge; ``ln_pre``
* 23 pre-norm layers: LayerNorm, attention over the image's own tokens (non-causal; axial 2D
  RoPE, theta 10000: channel pairs 0-15 rotate by the column + 1, pairs 16-31 by the row + 1,
  the CLS token by 0), a layer scale ``ls_1``; LayerNorm, a GELU MLP (4x), layer scale ``ls_2``
* projector: the 4 patch states of each cell (row-major) concatenated, ``proj_in``, GELU,
  ``proj_out`` to the text model's width

Rounding: every tensor between ops is in the model dtype, the position grid's interpolation is
rounded once before its addition, and the residual adds ``round(update * gamma)``, as in both
references. ``fused=True`` (CUDA, bf16) runs the elementwise parts as Triton kernels with the same
roundings (``kernels/inkling_vision.py``) and the attention on FlashAttention's varlen kernels;
the PyTorch ops here are the reference path.
"""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from simpleloop.layers.linear import default_weight_loader
from simpleloop.multimodal import ImageItem, ImageSpec
from simpleloop.utils.device import CAPTURE_MODE

logger = logging.getLogger(__name__)

# The release's processor: CLIP-normalised pixels rounded to bf16, then mapped to [-1, 1] with
# the exact CLIP constants. Its std constants are the float32-rounded ones (vLLM's
# ``_PROCESSOR_CLIP_STD``), the mapping back uses the exact ones.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PROCESSOR_CLIP_STD = (0.26862954, 0.2613026, 0.2757771)
ROPE_THETA = 10000.0
# images per encoder call are grouped up to this many patches (the activations of one call)
ENCODE_PATCH_BUDGET = 1 << 16
# head sizes the fused path runs on FlashAttention (others: PyTorch's SDPA)
FA_HEAD_DIMS = (64, 128)
# encoder graphs: the patches of the images of one call that each graph takes (their CLS tokens take extra
# rows), and the images one graph takes. A COCO photo (640 x 480: 192 cells, 768 patches) is launch-bound
# eagerly (B200: 1.5 ms of kernels in an 8.4 ms call); beyond the largest graph the encoder is bound by its kernels
GRAPH_ROWS = (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192)
GRAPH_IMAGES = 4


def vision_config(config) -> SimpleNamespace | None:
    """The tower's shape from ``config.vision_config`` (None: the checkpoint has no tower)."""
    vc = config.get("vision_config") if hasattr(config, "get") else None
    if not vc:
        return None
    vc = vc if isinstance(vc, dict) else vc.to_dict()
    hidden, heads = vc["hidden_size"], vc["num_attention_heads"]
    tc = config.get("text_config") or {}
    tc = tc if isinstance(tc, dict) else tc.to_dict()
    return SimpleNamespace(
        hidden=hidden, heads=heads, head_dim=hidden // heads, layers=vc["num_hidden_layers"],
        patch=vc.get("native_patch_size", vc.get("patch_size", 20)),
        merge=vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2)),
        grid=vc.get("posemb_grid_size", 32),
        inter=vc.get("intermediate_size") or int(hidden * vc.get("mlp_ratio", 4.0)),
        proj_hidden=vc.get("projection_hidden_dim", 4096), proj_bias=bool(vc.get("projector_bias", False)),
        text_hidden=vc.get("text_hidden_size") or tc.get("hidden_size") or config.get("hidden_size"),
        eps=vc.get("layer_norm_eps", 1e-5), channels=vc.get("num_channels", 3),
        image_token_id=config.get("image_token_id", 200054),
    )


# ------------------------------------------------------------------ modules
def _param(*shape) -> nn.Parameter:
    p = nn.Parameter(torch.empty(*shape))
    p.weight_loader = default_weight_loader  # type: ignore[attr-defined]
    return p


class Linear(nn.Module):
    def __init__(self, cols: int, rows: int, bias: bool = True):
        super().__init__()
        self.weight = _param(rows, cols)
        self.bias = _param(rows) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LayerNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = _param(dim)
        self.bias = _param(dim)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = _param(dim)


class VisionAttention(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj = Linear(dim, dim), Linear(dim, dim), Linear(dim, dim)
        self.out_proj = Linear(dim, dim)


class VisionMLP(nn.Module):
    def __init__(self, dim: int, inter: int):
        super().__init__()
        self.c_fc = Linear(dim, inter)
        self.c_proj = Linear(inter, dim)


class VisionLayer(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.ln_1 = LayerNorm(vc.hidden, vc.eps)
        self.self_attn = VisionAttention(vc.hidden)
        self.ln_2 = LayerNorm(vc.hidden, vc.eps)
        self.mlp = VisionMLP(vc.hidden, vc.inter)
        self.ls_1 = LayerScale(vc.hidden)
        self.ls_2 = LayerScale(vc.hidden)


class VisionEmbeddings(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.patch_embedding = Linear(vc.channels * vc.patch * vc.patch, vc.hidden, bias=False)
        self.position_embedding = _param(vc.grid * vc.grid, vc.hidden)
        self.class_embedding = _param(vc.hidden)
        self.cls_position_embedding = _param(vc.hidden)


class VisionBackbone(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.embeddings = VisionEmbeddings(vc)
        self.ln_pre = LayerNorm(vc.hidden, vc.eps)
        self.layers = nn.ModuleList(VisionLayer(vc) for _ in range(vc.layers))


# ------------------------------------------------------------------ numerics
def normalize_pixels(raw: torch.Tensor) -> torch.Tensor:
    """Raw pixel values (0-255, -1 for padding; any float dtype, channels last) -> the encoder's
    input in bf16: ``2 * (bf16((v / 255 - mean) / clip_std) * std + mean) - 1``, every operation
    rounded to fp32 on its own (no FMA; the divisions correctly rounded: device tensors as
    divisors, since PyTorch divides by a host scalar through its reciprocal)."""
    dev = raw.device
    f32 = torch.float32
    v = raw.to(f32)
    mean = torch.tensor(CLIP_MEAN, dtype=f32, device=dev)
    x = v / torch.full((1,), 255.0, dtype=f32, device=dev)
    x = (x - mean) / torch.tensor(PROCESSOR_CLIP_STD, dtype=f32, device=dev)
    x = x.to(torch.bfloat16).to(f32)
    x = x * torch.tensor(CLIP_STD, dtype=f32, device=dev)
    x = x + mean
    return (x * 2.0 - 1.0).to(torch.bfloat16)


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """fp32 ``a * b + c`` rounded once (through float64, exact for the product), as a GPU FMA."""
    if a.device.type == "mps":  # (no float64 there: two roundings)
        return a * b + c
    return (a.double() * b.double() + c.double()).float()


def _lerp(a, b, wa, wb):
    # the larger weight's term carries the FMA (vLLM's order, which the release's resize matches)
    return torch.where(wa >= wb, _fma(a, wa, b * wb), _fma(b, wb, a * wa))


def _source_coords(n: int, source: int, device):
    """Bilinear ``align_corners=False`` coordinates of ``n`` target cells in a ``source`` grid,
    clamped to it: (index 0, index 1, weight 0, weight 1), fp32."""
    i = torch.arange(n, dtype=torch.float32, device=device)
    tgt = torch.full((1,), float(n), dtype=torch.float32, device=device)
    coord = (float(source) * (i + 0.5)) / tgt - 0.5
    coord = coord.clamp(0.0, source - 1.0)
    i0 = coord.floor().long()
    i1 = (i0 + 1).clamp(max=source - 1)
    w1 = coord - i0.float()
    return i0, i1, 1.0 - w1, w1


def interpolate_positions(table: torch.Tensor, grid: int, rows: int, cols: int) -> torch.Tensor:
    """The ``grid x grid`` position table resized to ``rows x cols`` patches, row-major, fp32
    (rounded to the table's dtype by the caller)."""
    t = table.float().view(grid, grid, -1)
    y0, y1, wy0, wy1 = _source_coords(rows, grid, table.device)
    x0, x1, wx0, wx1 = _source_coords(cols, grid, table.device)
    wx0, wx1 = wx0[None, :, None], wx1[None, :, None]
    top = _lerp(t[y0][:, x0], t[y0][:, x1], wx0, wx1)
    bottom = _lerp(t[y1][:, x0], t[y1][:, x1], wx0, wx1)
    out = _lerp(top, bottom, wy0[:, None, None], wy1[:, None, None])
    return out.reshape(rows * cols, -1)


def rope_inv_freq(head_dim: int, device) -> torch.Tensor:
    """head_dim / 4 frequencies ``theta ** (-4 i / head_dim)``, computed in float64 and rounded."""
    return torch.tensor([ROPE_THETA ** (-d / head_dim) for d in range(0, head_dim, 4)], dtype=torch.float32,
                        device=device)


def block_order(rows: int, cols: int, merge: int) -> torch.Tensor:
    """Row-major patch indices of a rows x cols grid of cells (merge x merge patches each) in
    the encoder's order: cell by cell, row-major inside each cell."""
    idx = torch.arange(rows * merge * cols * merge).view(rows, merge, cols, merge)
    return idx.permute(0, 2, 1, 3).reshape(-1)


# ------------------------------------------------------------------- tower
class InklingVisionTower(nn.Module):
    def __init__(self, vc):
        super().__init__()
        self.vc = vc
        self.backbone = VisionBackbone(vc)
        self.proj_in = Linear(vc.merge * vc.merge * vc.hidden, vc.proj_hidden, bias=vc.proj_bias)
        self.proj_out = Linear(vc.proj_hidden, vc.text_hidden, bias=vc.proj_bias)
        self._qkv = None  # per layer: (packed weight [3D, D], packed bias [3D]); see pack()
        self._attn: dict = {}  # the fused path's attention, eager and in graphs (resolved on first use)
        self._freq = None  # the RoPE frequencies on the device
        self._graphs: dict | None = None  # encoder graphs by rows (capture_graphs)
        self.graph_replays = 0
        self.capture_seconds = 0.0

    @property
    def spec(self) -> ImageSpec:
        vc = self.vc
        return ImageSpec(cell=vc.patch * vc.merge, image_token_id=vc.image_token_id, hidden_size=vc.text_hidden)

    @torch.no_grad()
    def pack(self) -> None:
        """After loading: each layer's q / k / v weights and biases become views of one packed
        tensor (one GEMM per layer)."""
        self._qkv = []
        for layer in self.backbone.layers:
            a = layer.self_attn
            projs = (a.q_proj, a.k_proj, a.v_proj)
            w = torch.cat([p.weight.data for p in projs])
            b = torch.cat([p.bias.data for p in projs])
            d = projs[0].weight.shape[0]
            for i, p in enumerate(projs):
                p.weight.data = w[i * d : (i + 1) * d]
                p.bias.data = b[i * d : (i + 1) * d]
            self._qkv.append((w, b))

    # ------------------------------------------------------------- inputs
    def _pixels(self, item: ImageItem, device) -> torch.Tensor:
        """An item's raw pixels padded to its grid with -1: [rows * cell, cols * cell, 3] fp32."""
        cell = self.vc.patch * self.vc.merge
        rows, cols = item.grid
        px = item.pixels
        px = torch.from_numpy(px if px.flags.writeable and px.flags.c_contiguous else np.array(px))
        if device.type == "cuda":
            px = px.pin_memory().to(device, non_blocking=True)
        else:
            px = px.to(device)
        h, w, _ = px.shape
        out = torch.full((rows * cell, cols * cell, 3), -1.0, dtype=torch.float32, device=device)
        out[:h, :w] = px
        return out

    def patches(self, item: ImageItem, device) -> torch.Tensor:
        """The item's normalised patches in the encoder's order: [rows * cols * merge^2,
        patch * patch * 3] bf16, values ordered (row, column, channel) inside a patch."""
        vc = self.vc
        rows, cols = item.grid
        m, p = vc.merge, vc.patch
        x = normalize_pixels(self._pixels(item, device))
        x = x.view(rows, m, p, cols, m, p, 3).permute(0, 3, 1, 4, 2, 5, 6)
        return x.reshape(rows * cols * m * m, p * p * 3)

    def positions(self, rows: int, cols: int, dtype) -> torch.Tensor:
        """Position embeddings of an image's patches (encoder order), rounded to ``dtype``."""
        vc = self.vc
        table = self.backbone.embeddings.position_embedding
        m = vc.merge
        pos = interpolate_positions(table, vc.grid, rows * m, cols * m).to(dtype)
        return pos[block_order(rows, cols, m).to(table.device)]

    def rope_angles(self, rows: int, cols: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """cos, sin [1 + patches, head_dim / 2] fp32 of an image's tokens (CLS first, then its
        patches in encoder order): pairs [0, head_dim / 4) by column + 1, the rest by row + 1."""
        vc = self.vc
        m = vc.merge
        idx = block_order(rows, cols, m)
        y = (idx // (cols * m)).float() + 1.0
        x = (idx % (cols * m)).float() + 1.0
        y = torch.cat([torch.zeros(1), y]).to(device)
        x = torch.cat([torch.zeros(1), x]).to(device)
        f = rope_inv_freq(vc.head_dim, device)
        ang = torch.cat([x[:, None] * f, y[:, None] * f], dim=1)
        return ang.cos(), ang.sin()

    # ------------------------------------------------------------ forward
    @torch.no_grad()
    def encode(self, items: list[ImageItem]) -> list[torch.Tensor]:
        """Encoder rows of each item: [rows * cols, text hidden] in the model dtype. With encoder
        graphs the items go in groups that a graph takes (at most ``GRAPH_IMAGES`` images and the
        largest bucket's patches), an image too large for any graph eagerly on its own; else in
        groups of up to ``ENCODE_PATCH_BUDGET`` patches."""
        per = self.vc.merge**2
        graphs = bool(self._graphs) and self.fused()
        cap_rows, cap_items = (max(self._graphs), GRAPH_IMAGES) if graphs else (ENCODE_PATCH_BUDGET, len(items))
        out, group, size = [], [], 0
        for item in items:
            n = item.length * per
            if group and (size + n > cap_rows or len(group) == cap_items):
                out += self._encode(group)
                group, size = [], 0
            group.append(item)
            size += n
        if group:
            out += self._encode(group)
        return out

    def fused(self) -> bool:
        """The Triton kernels and FlashAttention (CUDA, bf16, fused kernels on), else PyTorch."""
        from simpleloop.kernels import use_triton

        w = self.backbone.embeddings.patch_embedding.weight
        return w.dtype == torch.bfloat16 and use_triton(w)

    def _encode(self, items: list[ImageItem]) -> list[torch.Tensor]:
        if self.fused():
            return self._encode_fused(items)
        vc = self.vc
        emb = self.backbone.embeddings
        w = emb.patch_embedding.weight
        dev, dtype = w.device, w.dtype
        per = vc.merge**2
        patch = self.patch_embedding_input(items, dev).to(dtype)
        pe = emb.patch_embedding(patch)
        cls = emb.class_embedding + emb.cls_position_embedding
        # each image: its CLS token, then its patches (encoder order) with their positions
        parts, cos, sin, lens, start = [], [], [], [], 0
        for item in items:
            rows, cols = item.grid
            n = item.length * per
            parts += [cls[None], pe[start : start + n] + self.positions(rows, cols, dtype)]
            c, s = self.rope_angles(rows, cols, dev)
            cos.append(c)
            sin.append(s)
            lens.append(n + 1)
            start += n
        h = self.backbone.ln_pre(torch.cat(parts))
        cos, sin = torch.cat(cos), torch.cat(sin)
        for i, layer in enumerate(self.backbone.layers):
            h = self._layer(i, layer, h, cos, sin, lens)
        keep = torch.cat([torch.arange(s + 1, s + n, device=dev) for s, n in zip(
            [0, *np.cumsum(lens)[:-1].tolist()], lens)])
        pooled = h[keep].view(-1, per * vc.hidden)
        rows = self.proj_out(F.gelu(self.proj_in(pooled)))
        return list(rows.split([item.length for item in items]))

    def patch_embedding_input(self, items: list[ImageItem], device) -> torch.Tensor:
        return torch.cat([self.patches(item, device) for item in items])

    def _layer(self, i: int, layer: VisionLayer, h, cos, sin, lens) -> torch.Tensor:
        vc = self.vc
        t, d = h.shape
        a = layer.self_attn
        x = layer.ln_1(h)
        w, b = self._qkv[i] if self._qkv is not None else (
            torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]),
            torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]))
        qkv = F.linear(x, w, b).view(t, 3, vc.heads, vc.head_dim)
        q, k = (apply_rope(qkv[:, j], cos, sin) for j in (0, 1))
        o = attention(q, k, qkv[:, 2], lens, vc.head_dim**-0.5)
        o = a.out_proj(o.reshape(t, d))
        h = h + o * layer.ls_1.gamma
        x = layer.mlp.c_proj(F.gelu(layer.mlp.c_fc(layer.ln_2(h))))
        return h + x * layer.ls_2.gamma

    # ----------------------------------------------------------- fused path
    def _tables(self, items: list[ImageItem], bucket: int | None = None):
        """The fused path's host-side tables (numpy): per patch (image byte offset, height, width,
        top row, left column), per token (patch row or -1 for a CLS token, patch row y, column x,
        the image's patch rows, columns), the RoPE positions per token (column + 1, row + 1; CLS
        0, 0), the patches' token rows (pooling order), the images' cumulative token counts, and
        the pixels' byte offsets. With ``bucket`` (an encoder graph's patches) every table is padded
        to the graph's shapes: patches to ``bucket`` rows (outside every image: they read -1), tokens
        to ``bucket + GRAPH_IMAGES + 1`` rows as one-row dummy sequences for the unused image slots
        and one sequence of the rest (CLS rows; at least one, as the images' CLS tokens take at most
        GRAPH_IMAGES of the extra rows), the pooling rows to ``bucket``."""
        vc = self.vc
        m, p = vc.merge, vc.patch
        pmeta, tmeta, rpos, keep, cu, offs = [], [], [], [], [0], []
        off = patch0 = tok0 = 0
        for item in items:
            h, w = item.pixels.shape[:2]
            rows, cols = item.grid
            hn, wn = rows * m, cols * m
            idx = block_order(rows, cols, m).numpy()
            y, x = idx // wn, idx % wn
            n = idx.size
            pm = np.empty((n, 5), np.int64)
            pm[:, 0], pm[:, 1], pm[:, 2], pm[:, 3], pm[:, 4] = off, h, w, y * p, x * p
            pmeta.append(pm)
            tm = np.empty((n + 1, 5), np.int64)
            tm[0] = (-1, 0, 0, hn, wn)
            tm[1:, 0], tm[1:, 1], tm[1:, 2], tm[1:, 3], tm[1:, 4] = patch0 + np.arange(n), y, x, hn, wn
            tmeta.append(tm)
            rp = np.zeros((n + 1, 2), np.int64)
            rp[1:, 0], rp[1:, 1] = x + 1, y + 1
            rpos.append(rp)
            keep.append(tok0 + 1 + np.arange(n))
            offs.append(off)
            off += item.pixels.size
            patch0 += n
            tok0 += n + 1
            cu.append(tok0)
        if bucket is not None:
            pad_tok = bucket + GRAPH_IMAGES + 1 - tok0
            pmeta.append(np.zeros((bucket - patch0, 5), np.int64))
            tmeta.append(np.tile(np.array([[-1, 0, 0, 1, 1]], np.int64), (pad_tok, 1)))
            rpos.append(np.zeros((pad_tok, 2), np.int64))
            keep.append(np.zeros(bucket - patch0, np.int64))
            cu += [tok0 + i for i in range(1, GRAPH_IMAGES - len(items) + 1)] + [bucket + GRAPH_IMAGES + 1]
        ints = [np.concatenate(pmeta).ravel(), np.concatenate(tmeta).ravel(), np.concatenate(rpos).ravel(),
                np.concatenate(keep)]
        return ints, np.asarray(cu, np.int32), offs, off

    def _stage_pixels(self, items: list[ImageItem], offs: list[int], nbytes: int, cuda: bool) -> torch.Tensor:
        """The items' pixels in one (pinned) host buffer: one host copy per image."""
        pixels = torch.empty(nbytes, dtype=torch.uint8, pin_memory=cuda)
        flat = pixels.numpy()
        for item, off in zip(items, offs):
            flat[off : off + item.pixels.size] = item.pixels.reshape(-1)
        return pixels

    def _upload(self, items: list[ImageItem], device, bucket: int | None = None, dst=None):
        """The tables and pixels on the device (into ``dst``'s static buffers for a graph)."""
        cuda = device.type == "cuda"
        ints, cu, offs, nbytes = self._tables(items, bucket)
        packed = torch.from_numpy(np.concatenate(ints))
        cu_t = torch.from_numpy(cu)
        pixels = self._stage_pixels(items, offs, nbytes, cuda)
        if cuda:
            packed, cu_t = packed.pin_memory(), cu_t.pin_memory()
        if dst is not None:
            dst.packed.copy_(packed, non_blocking=True)
            dst.cu.copy_(cu_t, non_blocking=True)
            dst.pixels[:nbytes].copy_(pixels, non_blocking=True)
            return dst.tables
        packed = packed.to(device, non_blocking=True)
        pm, tm, rp, kp = packed.split([x.size for x in ints])
        lens = np.diff(cu).tolist()
        return SimpleNamespace(pixels=pixels.to(device, non_blocking=True), patch_meta=pm.view(-1, 5),
                               token_meta=tm.view(-1, 5), rope_pos=rp.view(-1, 2), keep=kp,
                               cu=cu_t.to(device, non_blocking=True), max_len=max(lens), lens=lens)

    def _metadata(self, items: list[ImageItem], device):
        return self._upload(items, device)

    def _encode_fused(self, items: list[ImageItem]) -> list[torch.Tensor]:
        rows = self._graph_encode(items)
        if rows is None:
            dev = self.backbone.embeddings.patch_embedding.weight.device
            rows = self._body(self._upload(items, dev), self._attention(eager=True))
        return list(rows[: sum(it.length for it in items)].split([it.length for it in items]))

    def _body(self, t, attn) -> torch.Tensor:
        """The fused encoder over uploaded tables ``t``: [pooled rows, text hidden]."""
        from simpleloop.kernels import inkling_vision as K

        vc = self.vc
        bb, emb = self.backbone, self.backbone.embeddings
        dev = emb.patch_embedding.weight.device
        x = K.patches(t.pixels, t.patch_meta, vc.patch, CLIP_MEAN, PROCESSOR_CLIP_STD, CLIP_STD)
        pe = emb.patch_embedding(x)
        h, normed = K.embed(pe, t.token_meta, emb.position_embedding, vc.grid, emb.class_embedding,
                            emb.cls_position_embedding, bb.ln_pre, bb.layers[0].ln_1)
        if self._freq is None or self._freq.device != dev:
            self._freq = rope_inv_freq(vc.head_dim, dev)
        n = h.shape[0]
        layers = bb.layers
        for i, layer in enumerate(layers):
            w, b = self._qkv[i]
            qkv = F.linear(normed, w, b)
            K.rope_(qkv, t.rope_pos, self._freq, vc.heads)
            q, k, v = qkv.view(n, 3, vc.heads, vc.head_dim).unbind(1)
            o = attn(q, k, v, t)
            o = layer.self_attn.out_proj(o.reshape(n, vc.hidden))
            normed = K.residual_(h, o, layer.ls_1.gamma, layer.ln_2)
            o = layer.mlp.c_proj(F.gelu(layer.mlp.c_fc(normed)))
            normed = K.residual_(h, o, layer.ls_2.gamma, layers[i + 1].ln_1 if i + 1 < len(layers) else None)
        pooled = h.index_select(0, t.keep).view(-1, vc.merge**2 * vc.hidden)
        return self.proj_out(F.gelu(self.proj_in(pooled)))

    def _attention(self, eager: bool = False):
        """The fused path's attention over the packed images (non-causal, each image to itself):
        FlashAttention 4 (sm_100) or 3 (sm_90), varlen, in the encoder graphs; eagerly PyTorch's
        SDPA per image on sm_100 (cuDNN's kernel: B200, an image of 11201 rows, 23 calls 12.8 ms
        against FlashAttention 4's 14.8), FlashAttention 3 on sm_90. None: no varlen kernel here."""
        key = "eager" if eager else "graph"
        if key not in self._attn:
            scale = self.vc.head_dim**-0.5
            dev = self.backbone.embeddings.patch_embedding.weight.device
            major = torch.cuda.get_device_capability(dev)[0]
            fn = None
            try:
                if self.vc.head_dim not in FA_HEAD_DIMS or (eager and major == 10):
                    pass
                elif major == 10:
                    from flash_attn.cute import flash_attn_varlen_func as fa4

                    def fn(q, k, v, t):
                        out = fa4(q, k, v, cu_seqlens_q=t.cu, cu_seqlens_k=t.cu, max_seqlen_q=t.max_len,
                                  max_seqlen_k=t.max_len, softmax_scale=scale, causal=False)
                        return out[0] if isinstance(out, tuple) else out
                elif major == 9:
                    from flash_attn_interface import flash_attn_varlen_func as fa3

                    def fn(q, k, v, t):
                        out = fa3(q, k, v, t.cu, t.cu, t.max_len, t.max_len, softmax_scale=scale, causal=False)
                        return out[0] if isinstance(out, tuple) else out
            except ImportError:
                fn = None
            if fn is None and eager:
                def fn(q, k, v, t):
                    return attention(q, k, v, t.lens, scale)
            self._attn[key] = fn
        return self._attn[key]

    # ------------------------------------------------------- encoder graphs
    def graphs_on(self) -> bool:
        return self._graphs is not None

    def _graph_encode(self, items: list[ImageItem]) -> torch.Tensor | None:
        """The items through an encoder graph (the smallest bucket that holds their patches; a
        640 x 480 photo's 768 patches take the 768 bucket, their CLS tokens the extra rows), or None."""
        if not self._graphs or len(items) > GRAPH_IMAGES:
            return None
        patches = sum(it.length * self.vc.merge**2 for it in items)
        g = next((g for b, g in sorted(self._graphs.items()) if b >= patches), None)
        if g is None:
            return None
        self._upload(items, g.pixels.device, g.bucket, dst=g)
        g.graph.replay()
        self.graph_replays += 1
        return g.out.clone()

    def _capture(self, bucket: int, pool, stream) -> SimpleNamespace:
        """One encoder graph of ``bucket`` patches (and ``bucket + GRAPH_IMAGES + 1`` tokens): static
        tables and pixels, warmed up twice on the current stream, then captured into ``pool``."""
        from simpleloop.model_executor.cuda_graph_runner import _gc_frozen

        vc = self.vc
        dev = self.backbone.embeddings.patch_embedding.weight.device
        p = vc.patch
        n_tok = bucket + GRAPH_IMAGES + 1
        sizes = [bucket * 5, n_tok * 5, n_tok * 2, bucket]
        g = SimpleNamespace(bucket=bucket, packed=torch.zeros(sum(sizes), dtype=torch.int64, device=dev),
                            cu=torch.zeros(GRAPH_IMAGES + 2, dtype=torch.int32, device=dev),
                            pixels=torch.zeros(bucket * p * p * 3, dtype=torch.uint8, device=dev))
        pm, tm, rp, kp = g.packed.split(sizes)
        g.tables = SimpleNamespace(pixels=g.pixels, patch_meta=pm.view(-1, 5), token_meta=tm.view(-1, 5),
                                   rope_pos=rp.view(-1, 2), keep=kp, cu=g.cu, max_len=n_tok, lens=None)
        # a dummy image that fills the bucket's patches as far as whole cells allow
        cells = max(1, bucket // vc.merge**2)
        cell = p * vc.merge
        dummy = ImageItem(pixels=np.zeros((cell, cell * cells, 3), np.uint8), grid=(1, cells), key=0)
        self._upload([dummy], dev, bucket, dst=g)
        attn = self._attention()
        torch.cuda.synchronize(dev)
        # two eager runs before the capture, not the text graphs' one (``cuda_graph_runner.CAPTURE_WARMUPS``): one was
        # checked kernel by kernel for those only (docs/user_guide/cuda_graphs.md), not for this encoder's fused path
        # and its varlen attention
        for _ in range(2):
            self._body(g.tables, attn)
        torch.cuda.synchronize(dev)
        g.graph = torch.cuda.CUDAGraph()
        with _gc_frozen(), torch.cuda.graph(g.graph, pool=pool, stream=stream, capture_error_mode=CAPTURE_MODE):
            g.out = self._body(g.tables, attn)
        return g

    def capture_graphs(self) -> None:
        """The encoder graphs (largest first, one memory pool of their own), where the fused path
        and a varlen attention kernel run; ``SIMPLELOOP_VISION_GRAPHS=0`` keeps the encoder eager."""
        import os
        import time

        self._graphs = None
        if (not self.fused() or self._attention() is None or os.environ.get("SIMPLELOOP_VISION_GRAPHS", "1") == "0"):
            return
        t = time.perf_counter()
        graphs, pool = {}, None
        # (PyTorch's own capture stream is one for the process, on the GPU of its first use)
        stream = torch.cuda.Stream(device=self.backbone.embeddings.patch_embedding.weight.device)
        try:
            for b in sorted(GRAPH_ROWS, reverse=True):
                g = self._capture(b, pool, stream)
                pool = g.graph.pool()
                graphs[b] = g
        except Exception:  # noqa: BLE001 - the encoder stays eager (correct, slower for small images)
            logger.warning("vision encoder graphs could not be captured; the encoder runs eagerly", exc_info=True)
            return
        self._graphs = graphs
        self.capture_seconds = time.perf_counter() - t
        logger.info("captured %d vision encoder graphs (%s rows, up to %d images) in %.1fs", len(graphs),
                    "/".join(map(str, sorted(graphs))), GRAPH_IMAGES, self.capture_seconds)

    @torch.no_grad()
    def warm_up(self, graphs: bool = True) -> None:
        """Encode two small images once (kernels built and specialised at load, not mid-serving),
        then capture the encoder graphs (``graphs``)."""
        if not self.fused():
            return
        cell = self.vc.patch * self.vc.merge
        imgs = [np.zeros((cell, cell, 3), np.uint8), np.zeros((2 * cell - 1, 3 * cell - 2, 3), np.uint8)]
        self.encode([ImageItem(pixels=im, grid=(-(-im.shape[0] // cell), -(-im.shape[1] // cell)), key=0)
                     for im in imgs])
        if graphs:
            self.capture_graphs()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved pairs (x[2i], x[2i + 1]) of [T, H, D] rotated by the angles [T, D / 2] in
    fp32, rounded to x's dtype."""
    t, hd, d = x.shape
    xf = x.float().view(t, hd, d // 2, 2)
    even, odd = xf[..., 0], xf[..., 1]
    c, s = cos[:, None], sin[:, None]
    out = torch.stack([_fma(even, c, -(odd * s)), _fma(odd, c, even * s)], dim=-1)
    return out.view(t, hd, d).to(x.dtype)


def attention(q, k, v, lens: list[int], scale: float) -> torch.Tensor:
    """Non-causal attention of each image's tokens among themselves: [T, H, D] -> [T, H, D]."""
    outs, s = [], 0
    for n in lens:
        qi, ki, vi = (x[s : s + n].transpose(0, 1)[None] for x in (q, k, v))
        outs.append(F.scaled_dot_product_attention(qi, ki, vi, scale=scale)[0].transpose(0, 1))
        s += n
    return torch.cat(outs)


def num_image_tokens(height: int, width: int, cell: int) -> int:
    return math.ceil(height / cell) * math.ceil(width / cell)
