"""Paged attention with a learned relative-position bias and per-query sinks
(Inkling 2): logits = q.k * scale + bias[q, h, i - j] for 0 <= i - j < extent, with
``bias = rel_states @ rel_proj`` (a per-token mix of learned distance profiles), and
one extra zero-value logit per query and head (the sink) inside the softmax.

The bias is an arbitrary function of distance, so it cannot be folded into q.k and
the standard FlashInfer kernels do not apply. On CUDA inference (index tables
from ``RelBiasAttnBackend``) this runs the Triton kernel in
``kernels/rel_bias_attention_triton.py``; otherwise the PyTorch reference below
(per request, query blocks against the window-trimmed KV).
"""

from __future__ import annotations

import torch

from simpleloop.kernels import use_triton


def rel_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    fb,
    slot: int,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    window: int | None,
    rel_states: torch.Tensor,
    rel_proj: torch.Tensor,
    sinks: torch.Tensor,
    q_block: int = 512,
) -> torch.Tensor:
    """q [T, H*D]; k, v [T, Hkv*D] (written to ``slot``); rel_states [T, H, d_rel];
    rel_proj [d_rel, extent]; sinks [T, H]. ``window`` = visible tokens incl. self."""
    h, hkv, d = num_heads, num_kv_heads, head_dim
    pool = fb.kv_pool
    pool.set_kv(slot, fb.loc_of_slot(slot), k.view(-1, hkv, d), v.view(-1, hkv, d))
    k_buf, v_buf = pool.get_kv(slot)
    extent = rel_proj.shape[1]
    tables = fb.attn_metadata.get(window) if isinstance(fb.attn_metadata, dict) else None
    if tables is not None and use_triton(q):  # index tables come from RelBiasAttnBackend
        from simpleloop.kernels.rel_bias_attention_triton import rel_bias_attention_fwd

        t = q.shape[0]
        tab = (rel_states.reshape(t * h, -1) @ rel_proj).view(t, h, extent)
        out = rel_bias_attention_fwd(
            q.view(t, h, d), k_buf, v_buf, tab, sinks.contiguous(), scale=scale, window=window, **tables
        )
        return out.view(t, h * d)
    fam = 0 if fb.kv_map is None else fb.kv_map.slot_family[slot]
    rows = fb.req_to_token_pool.tables[fam]
    q = q.view(-1, h, d)
    out = q.new_empty(q.shape[0], h, d)
    dev = q.device
    for i in range(fb.batch_size):
        start, n, seq = fb.extend_start_loc[i], fb.extend_lens[i], fb.seq_lens[i]
        prefix = seq - n
        kv0 = 0 if window is None else max(0, prefix - window + 1)
        idx = rows[fb.req_pool_indices[i], kv0:seq]
        if fb.pass_offsets is not None:  # (a mixed-stage forward: the request's pass in the stacked slots)
            idx = idx + fb.pass_offsets[fam][start]
        ki = k_buf[idx].float().repeat_interleave(h // hkv, dim=1)  # [S, H, D]
        vi = v_buf[idx].float().repeat_interleave(h // hkv, dim=1)
        k_pos = torch.arange(kv0, seq, device=dev)
        for c0 in range(0, n, q_block):
            c1 = min(n, c0 + q_block)
            rows_q = slice(start + c0, start + c1)
            logits = torch.einsum("qhd,khd->hqk", q[rows_q].float(), ki) * scale
            dist = torch.arange(prefix + c0, prefix + c1, device=dev)[:, None] - k_pos[None, :]
            rel = (rel_states[rows_q] @ rel_proj).float().transpose(0, 1)  # [H, q, extent]
            bias = rel.gather(-1, dist.clamp(0, extent - 1).expand(h, -1, -1))
            logits = logits + bias * ((dist >= 0) & (dist < extent))
            allowed = dist >= 0
            if window is not None:
                allowed &= dist < window
            logits = logits.masked_fill(~allowed, float("-inf"))
            sink = sinks[rows_q].float().t()[:, :, None]  # [H, q, 1]
            probs = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]
            out[rows_q] = torch.einsum("hqk,khd->qhd", probs, vi).to(out.dtype)
    return out.view(-1, h * d)
