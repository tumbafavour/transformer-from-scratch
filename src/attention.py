"""Scaled dot-product self-attention, built from scratch (Milestone 1).

The math behind every line here is explained in Part 1 of the README.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V

    Args:
        q: queries, shape (..., T_q, d_k)
        k: keys,    shape (..., T_k, d_k)
        v: values,  shape (..., T_k, d_v)
        mask: optional boolean tensor broadcastable to (..., T_q, T_k).
            Positions where mask is False are forbidden (set to -inf pre-softmax).

    Returns:
        (output, attention_weights) — output has shape (..., T_q, d_v),
        weights have shape (..., T_q, T_k) and each row sums to 1.
    """
    d_k = q.size(-1)

    # Step 1+2: all query·key dot products, scaled to keep variance ~1.
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    # Step 3 (masking): -inf becomes exactly 0 after softmax.
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = F.softmax(scores, dim=-1)

    # Step 4: each output is a weighted average of the value vectors.
    return weights @ v, weights


class SelfAttentionHead(nn.Module):
    """A single head of causal self-attention.

    Owns the learned projections that turn each input vector into its
    query, key, and value, then applies scaled dot-product attention
    with a causal (no-peeking-at-the-future) mask.
    """

    def __init__(self, d_model: int, d_head: int, max_len: int = 1024):
        super().__init__()
        self.query = nn.Linear(d_model, d_head, bias=False)
        self.key = nn.Linear(d_model, d_head, bias=False)
        self.value = nn.Linear(d_model, d_head, bias=False)

        # Lower-triangular matrix of ones: entry (i, j) is 1 iff j <= i,
        # i.e. key j is in query i's past (or is itself). Registered as a
        # buffer: part of the module's state, but not a trained parameter.
        causal = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, T, d_model) -> (batch, T, d_head)"""
        T = x.size(1)
        q, k, v = self.query(x), self.key(x), self.value(x)
        mask = self.causal_mask[:T, :T]
        out, _ = scaled_dot_product_attention(q, k, v, mask)
        return out
