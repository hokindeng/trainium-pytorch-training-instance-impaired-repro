"""Multi-head attention as LTX-2.3 defines it: separate q/k/v projections
(with bias), RMSNorm on q and k over the full inner dim (BEFORE the head
split and before RoPE), optional per-head sigmoid gating of the output
(`to_gate_logits`, gate = 2 * sigmoid(logit)), then the output projection.

The projection / rotation / attention / gating stages are separate methods so
the streaming session can cache K and V of past chunks *pre-RoPE* and rotate
them with the positions of the moment they are attended (rolling window).

Backend contract (all (B, H, T, dh)):
    attend(q, k, v, mask) with mask None | bool (True = attend) | additive
    float, broadcastable to (B, H, Tq, Tk). "sdpa" is the dense oracle; an
    NKI bounds backend plugs in here later without touching the module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .rope import apply_rope


def sdpa(q, k, v, mask=None) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def manual(q, k, v, mask=None) -> torch.Tensor:
    """The same attention written out (q k^T -> + mask -> float32 softmax -> p v). On Neuron the SDPA lowering was
    3x slower than this form on an earlier branch (one-core probe 2026-11-06); not yet measured for this model."""
    s = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if mask is not None:
        s = s.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else s + mask
    return torch.matmul(torch.softmax(s.float(), dim=-1).to(v.dtype), v)


_BACKENDS = {"sdpa": sdpa, "manual": manual}


class Attention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        heads: int,
        head_dim: int,
        context_dim: int | None = None,
        eps: float = 1e-6,
        gated: bool = True,
        backend: str = "sdpa",
    ):
        super().__init__()
        inner = heads * head_dim
        context_dim = query_dim if context_dim is None else context_dim
        self.heads, self.head_dim, self.inner = heads, head_dim, inner
        self.q_norm = nn.RMSNorm(inner, eps=eps)
        self.k_norm = nn.RMSNorm(inner, eps=eps)
        self.to_q = nn.Linear(query_dim, inner, bias=True)
        self.to_k = nn.Linear(context_dim, inner, bias=True)
        self.to_v = nn.Linear(context_dim, inner, bias=True)
        self.to_gate_logits = nn.Linear(query_dim, heads, bias=True) if gated else None
        # `to_out.0` keeps the checkpoint key layout (Linear + Identity).
        self.to_out = nn.Sequential(nn.Linear(inner, query_dim, bias=True), nn.Identity())
        self.attend = _BACKENDS[backend]
        # tensor-parallel TRAINING (`parallel/tp.py`): marks the replicated query / key-value inputs entering this
        # rank's heads (identity in the forward, an all-reduce in the backward); None otherwise
        self.fan_in = None
        # > heads: run the attention with this many heads, the extra ones all zero (q = k = v = 0 -> their output is
        # zero and is dropped before the gate: the same function). Tensor-parallel training on the native Neuron
        # backend: the compiled block graph is wrong at 2 heads x 64 per rank (tp16) and right at 4 (duplex/train.py)
        self.pad_heads = 0
        # > 0: a cross attention without RoPE (the text context) takes its keys in pieces of this many tokens, each a
        # complete attention over its own keys, merged with the softmax of the pieces' log-sum-exps (== one softmax
        # over all keys). Same reason: the compiled graph is right up to 512 text tokens and wrong above.
        self.key_chunk = 0

    # ---- stages --------------------------------------------------------
    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.heads, self.head_dim).transpose(1, 2)   # (B, H, T, dh)

    def q_pre_rope(self, x: torch.Tensor) -> torch.Tensor:
        return self._heads(self.q_norm(self.to_q(x)))

    def k_pre_rope(self, context: torch.Tensor) -> torch.Tensor:
        return self._heads(self.k_norm(self.to_k(context)))

    def v_heads(self, context: torch.Tensor) -> torch.Tensor:
        return self._heads(self.to_v(context))

    def merge(self, out: torch.Tensor) -> torch.Tensor:
        b, _, t, _ = out.shape
        return out.transpose(1, 2).reshape(b, t, self.inner)

    def gate(self, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Per-head gating from the (un-normalised) query input x (B, T, Dq)."""
        if self.to_gate_logits is None:
            return out
        b, t, _ = out.shape
        g = 2.0 * torch.sigmoid(self.to_gate_logits(x))                  # (B, T, H)
        return (out.view(b, t, self.heads, self.head_dim) * g.unsqueeze(-1)).view(b, t, self.inner)

    # ---- full forward --------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        pe: tuple[torch.Tensor, torch.Tensor] | None = None,
        k_pe: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """x (B, T, Dq); context (B, S, Dc) or None for self-attention; pe =
        (cos, sin) for the queries (and keys unless k_pe is given)."""
        if self.fan_in is not None:
            x, context = self.fan_in(x), (None if context is None else self.fan_in(context))
        context = x if context is None else context
        if self.pad_heads > self.heads or (self.key_chunk and pe is None and context is not x):
            return self._forward_padded(x, context, mask, pe, k_pe)
        q = self.q_pre_rope(x)
        k = self.k_pre_rope(context)
        v = self.v_heads(context)
        if pe is not None:
            q = apply_rope(q, *pe)
            k = apply_rope(k, *(pe if k_pe is None else k_pe))
        out = self.merge(self.attend(q, k, v, mask))
        return self.to_out(self.gate(x, out))

    def _forward_padded(self, x, context, mask, pe, k_pe) -> torch.Tensor:
        """`forward` with `pad_heads` heads (zero heads appended after the projections and the norms) and / or the
        keys in pieces of `key_chunk` (the context is cut BEFORE the k / v projections: no tensor is longer)."""
        h, d = self.heads, self.head_dim
        n = max(self.pad_heads, h)
        extra = n - h

        def wide(t: torch.Tensor) -> torch.Tensor:                      # (B, T, h d) -> (B, n, T, d)
            return F.pad(t, (0, extra * d)).view(t.shape[0], t.shape[1], n, d).transpose(1, 2)

        q = wide(self.q_norm(self.to_q(x)))
        chunk = self.key_chunk
        if chunk and pe is None and context is not x and context.shape[1] > chunk and (
                mask is None or torch.is_floating_point(mask)):
            masks = [None] * -(-context.shape[1] // chunk) if mask is None else mask.split(chunk, dim=-1)
            outs, lse = [], []
            for c, m in zip(context.split(chunk, dim=1), masks):
                k, v = wide(self.k_norm(self.to_k(c))), wide(self.to_v(c))
                s = torch.matmul(q, k.transpose(-1, -2)) * (d ** -0.5)
                s = (s if m is None else s + m).float()
                lse.append(torch.logsumexp(s, dim=-1, keepdim=True))
                outs.append(torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v))
            w = torch.softmax(torch.cat(lse, dim=-1), dim=-1).to(outs[0].dtype)   # (B, n, T, pieces)
            out = outs[0] * w[..., 0:1]
            for i in range(1, len(outs)):
                out = out + outs[i] * w[..., i:i + 1]
        else:
            k, v = wide(self.k_norm(self.to_k(context))), wide(self.to_v(context))
            if pe is not None:
                more = lambda cs: tuple(F.pad(c, (0, 0, 0, 0, 0, extra)) for c in cs)   # noqa: E731  (B, h, T, d/2)
                q = apply_rope(q, *more(pe))
                k = apply_rope(k, *more(pe if k_pe is None else k_pe))
            out = self.attend(q, k, v, mask)                            # (B, n, T, d)
        b, _, t, _ = out.shape
        out = out.transpose(1, 2).reshape(b, t, n * d)[..., :h * d]
        return self.to_out(self.gate(x, out))
