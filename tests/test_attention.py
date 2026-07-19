"""Tests for Milestone 1: scaled dot-product self-attention.

Each test checks one property the README claims the math guarantees.
"""

import math

import torch

from src.attention import SelfAttentionHead, scaled_dot_product_attention

torch.manual_seed(0)


def test_output_shapes():
    q = torch.randn(2, 5, 8)   # batch=2, T=5, d_k=8
    k = torch.randn(2, 5, 8)
    v = torch.randn(2, 5, 16)  # d_v can differ from d_k
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 5, 16)
    assert weights.shape == (2, 5, 5)


def test_attention_weights_are_probabilities():
    q, k, v = (torch.randn(2, 7, 8) for _ in range(3))
    _, weights = scaled_dot_product_attention(q, k, v)
    assert (weights >= 0).all()
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 7))


def test_matches_manual_loop_computation():
    """The vectorized formula must equal a naive per-token loop."""
    q, k, v = (torch.randn(1, 4, 8) for _ in range(3))
    out, _ = scaled_dot_product_attention(q, k, v)

    for i in range(4):
        scores = torch.tensor(
            [q[0, i] @ k[0, j] / math.sqrt(8) for j in range(4)]
        )
        w = torch.softmax(scores, dim=0)
        expected_i = sum(w[j] * v[0, j] for j in range(4))
        assert torch.allclose(out[0, i], expected_i, atol=1e-5)


def test_mask_forbids_positions():
    """A masked-out position must receive exactly zero attention weight."""
    q, k, v = (torch.randn(1, 4, 8) for _ in range(3))
    mask = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    _, weights = scaled_dot_product_attention(q, k, v, mask)
    future = weights[0][~mask]
    assert (future == 0).all()


def test_scaling_keeps_score_variance_near_one():
    """Without /sqrt(d_k), score variance grows with d_k; with it, it stays ~1."""
    for d_k in (16, 64, 256):
        q = torch.randn(1, 200, d_k)
        k = torch.randn(1, 200, d_k)
        scaled = (q @ k.transpose(-2, -1) / math.sqrt(d_k)).var()
        unscaled = (q @ k.transpose(-2, -1)).var()
        assert 0.8 < scaled < 1.2
        assert unscaled > d_k * 0.8  # blows up without scaling


def test_causality_future_edit_does_not_change_past():
    """Editing token 5 must leave outputs for tokens 0-4 untouched."""
    head = SelfAttentionHead(d_model=16, d_head=8)
    x = torch.randn(1, 8, 16)
    out_before = head(x)

    x_edited = x.clone()
    x_edited[0, 5] = torch.randn(16)  # change a later token
    out_after = head(x_edited)

    assert torch.equal(out_before[0, :5], out_after[0, :5])
    assert not torch.allclose(out_before[0, 5:], out_after[0, 5:])


def test_head_is_trainable():
    """Gradients must flow back to the Q/K/V projection weights."""
    head = SelfAttentionHead(d_model=16, d_head=8)
    out = head(torch.randn(2, 6, 16))
    out.sum().backward()
    for name, p in head.named_parameters():
        assert p.grad is not None, f"no gradient reached {name}"
        assert p.grad.abs().sum() > 0
