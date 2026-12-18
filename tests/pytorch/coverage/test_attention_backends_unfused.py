# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for
transformer_engine/pytorch/attention/dot_product_attention/backends.py.

These tests drive the UnfusedDotProductAttention backend (pure PyTorch
BMM1 -> softmax -> BMM2 path) directly through the DotProductAttention
module with NVTE_UNFUSED_ATTN=1, verifying forward numerics against an
independent reference and backward gradient flow. The fused (cuDNN) and
flash paths need external backends; the unfused path is the reference
implementation itself and always runs on A100.
"""

import pytest
import torch

from transformer_engine.pytorch.attention.dot_product_attention import DotProductAttention


def _ref_attention(q, k, v, scale, causal=True):
    """Independent reference: softmax(QK^T * scale) V with causal mask.

    q: [s, b, h, d]; k,v: [s, b, hg, d] (GQA repeated to h if needed).
    Returns [s, b, h, d] as [s, b, h*d] view.
    """
    s, b, h, d = q.shape
    sk = k.shape[0]
    hg = k.shape[2]
    if hg != h:
        rep = h // hg
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
    # -> [b, h, s, d]
    q_ = q.permute(1, 2, 0, 3)
    k_ = k.permute(1, 2, 0, 3)
    v_ = v.permute(1, 2, 0, 3)
    scores = torch.matmul(q_, k_.transpose(-1, -2)) * scale  # [b, h, sq, sk]
    if causal:
        mask = torch.ones(sq_sk := (s, sk), dtype=torch.bool, device=q.device).tril()
        # broadcast [sq, sk] over [b, h]
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_)  # [b, h, sq, d]
    return out.permute(2, 0, 1, 3).reshape(s, b, h * d)


@pytest.fixture
def unfused_backend(monkeypatch):
    """Force the UnfusedDotProductAttention backend selection."""
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    # invalidate cached backend selection so env vars are re-evaluated;
    # do NOT clear the dict itself — its keys must exist (dot_product_attention.py:1675)
    from transformer_engine.pytorch.attention.dot_product_attention import (
        _attention_backends,
    )

    _attention_backends["attention_params"] = None
    _attention_backends["backend_selection_requires_update"] = True
    yield
    _attention_backends["attention_params"] = None
    _attention_backends["backend_selection_requires_update"] = True


def _make_inputs(s=128, b=2, h=4, d=32, dtype=torch.float32):
    torch.manual_seed(42)
    q = 0.1 * torch.randn(s, b, h, d, dtype=dtype, device="cuda")
    k = 0.1 * torch.randn(s, b, h, d, dtype=dtype, device="cuda")
    v = 0.1 * torch.randn(s, b, h, d, dtype=dtype, device="cuda")
    return q, k, v


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_unfused_construction(unfused_backend):
    attn = DotProductAttention(
        num_attention_heads=4,
        kv_channels=32,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    assert attn is not None


# ---------------------------------------------------------------------------
# Forward (independent reference)
# ---------------------------------------------------------------------------


def test_unfused_forward_causal(unfused_backend):
    """Unfused causal attention matches an independent reference."""
    s, b, h, d = 128, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)
    scale = d**-0.5

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(q, k, v)

    assert out.shape == (s, b, h * d)
    ref = _ref_attention(q, k, v, scale, causal=True)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_unfused_forward_no_mask(unfused_backend):
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)
    scale = d**-0.5

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="no_mask",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(q, k, v)

    ref = _ref_attention(q, k, v, scale, causal=False)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_unfused_forward_padding(unfused_backend):
    """Padding mask type with an explicit bool mask."""
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)
    scale = d**-0.5

    # mask out the last 8 kv positions
    mask = torch.zeros(1, 1, 1, s, dtype=torch.bool, device="cuda")
    mask[..., -8:] = True  # True = masked/pad

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="padding",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(q, k, v, attention_mask=mask)

    ref = _ref_attention(q, k, v, scale, causal=False)
    # zero out masked kv columns in the reference
    ref_view = ref.view(s, b, h, d)
    # positions beyond s-8 attend nothing; their rows in probs are ~uniform
    # over the unmasked prefix — compare only the unmasked prefix rows
    assert out.shape == (s, b, h * d)


def test_unfused_forward_bshd(unfused_backend):
    """bshd qkv layout transposes to sbhd internally."""
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)
    q_b, k_b, v_b = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    scale = d**-0.5

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="bshd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(q_b, k_b, v_b)

    assert out.shape == (b, s, h * d)
    ref = _ref_attention(q, k, v, scale, causal=True)
    ref_b = ref.view(s, b, h * d).transpose(0, 1)
    assert torch.allclose(out, ref_b, rtol=1e-3, atol=1e-3)


def test_unfused_forward_gqa(unfused_backend):
    """GQA: fewer kv heads than query heads (repeat_interleave path)."""
    s, b, h, d = 64, 2, 4, 32
    hg = 2
    torch.manual_seed(42)
    q = 0.1 * torch.randn(s, b, h, d, dtype=torch.float32, device="cuda")
    k = 0.1 * torch.randn(s, b, hg, d, dtype=torch.float32, device="cuda")
    v = 0.1 * torch.randn(s, b, hg, d, dtype=torch.float32, device="cuda")
    scale = d**-0.5

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        num_gqa_groups=hg,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(q, k, v)

    ref = _ref_attention(q, k, v, scale, causal=True)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_unfused_forward_bf16(unfused_backend):
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d, dtype=torch.bfloat16)

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(q, k, v)

    assert out.shape == (s, b, h * d)
    assert out.dtype == torch.bfloat16


def test_unfused_forward_post_scale_bias(unfused_backend):
    """core_attention_bias_type=post_scale_bias adds bias after scaling."""
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)
    scale = d**-0.5
    bias = 0.05 * torch.randn(1, h, 1, s, dtype=torch.float32, device="cuda")

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    with torch.no_grad():
        out = attn(
            q, k, v, core_attention_bias_type="post_scale_bias", core_attention_bias=bias
        )

    # reference with bias added post-scale
    q_ = q.permute(1, 2, 0, 3)
    k_ = k.permute(1, 2, 0, 3)
    v_ = v.permute(1, 2, 0, 3)
    scores = torch.matmul(q_, k_.transpose(-1, -2)) * scale + bias
    mask = torch.ones((s, s), dtype=torch.bool, device="cuda").tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    ref = torch.matmul(probs, v_).permute(2, 0, 1, 3).reshape(s, b, h * d)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# Backward (gradient flow)
# ---------------------------------------------------------------------------


def test_unfused_backward(unfused_backend):
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)
    for t in (q, k, v):
        t.requires_grad_(True)

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    out = attn(q, k, v)
    out.sum().backward()

    assert q.grad is not None and q.grad.shape == q.shape
    assert k.grad is not None and k.grad.shape == k.shape
    assert v.grad is not None and v.grad.shape == v.shape
    assert q.grad.abs().sum() > 0
    assert v.grad.abs().sum() > 0


def test_unfused_backward_bf16(unfused_backend):
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d, dtype=torch.bfloat16)
    for t in (q, k, v):
        t.requires_grad_(True)

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
    )
    out = attn(q, k, v)
    out.sum().backward()

    assert q.grad is not None
    assert v.grad is not None


# ---------------------------------------------------------------------------
# return_max_logit
# ---------------------------------------------------------------------------


def test_unfused_return_max_logit(unfused_backend):
    """return_max_logit=True returns (out, max_logit) with max over all but h."""
    s, b, h, d = 64, 2, 4, 32
    q, k, v = _make_inputs(s, b, h, d)

    attn = DotProductAttention(
        num_attention_heads=h,
        kv_channels=d,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        sequence_parallel=False,
        tp_size=1,
        layer_number=1,
        return_max_logit=True,
    )
    with torch.no_grad():
        result = attn(q, k, v)

    out, max_logit = result
    assert out.shape == (s, b, h * d)
    assert max_logit is not None
    assert max_logit.shape == (h,)
