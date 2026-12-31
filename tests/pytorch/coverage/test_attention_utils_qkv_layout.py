# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for get_qkv_format / get_qkv_layout in
``transformer_engine.pytorch.attention.dot_product_attention.utils``.

get_qkv_layout infers the memory layout of q/k/v from data pointers,
shapes, strides and storage offsets. Each test constructs the tensors
the way a real fused layer would (slices/views of one or more storages)
and asserts the inferred layout string, the q/kv formats, and the
not-supported fallback paths.
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch.attention.dot_product_attention.utils import (
    get_qkv_format,
    get_qkv_layout,
)

B, S, H, D = 2, 3, 2, 4


def _randn(*shape):
    return torch.randn(*shape, device=te_device_type())


def _check(layout_tuple, expected_layout, q_format=None, kv_format=None):
    qkv_layout, q, k, v, out_q_format, out_kv_format = layout_tuple
    assert qkv_layout == expected_layout
    if q_format is not None:
        assert out_q_format == q_format
    if kv_format is not None:
        assert out_kv_format == kv_format
    return q, k, v


# ---------------------------------------------------------------------------
# get_qkv_format
# ---------------------------------------------------------------------------


def test_get_qkv_format_without_inference_params():
    fmt, q_fmt, kv_fmt = get_qkv_format("bshd_bshd_bshd")
    assert (fmt, q_fmt, kv_fmt) == ("bshd", "bshd", "bshd")


def test_get_qkv_format_with_inference_params_same_formats():
    # paged_kv_ prefix is stripped; equal q/kv formats collapse to one.
    fmt, q_fmt, kv_fmt = get_qkv_format("paged_kv_thd_thd", inference_params=SimpleNamespace())
    assert (fmt, q_fmt, kv_fmt) == ("thd", "thd", "thd")


def test_get_qkv_format_with_inference_params_different_formats():
    fmt, q_fmt, kv_fmt = get_qkv_format("thd_bshd_bshd", inference_params=SimpleNamespace())
    assert (fmt, q_fmt, kv_fmt) == ("thd_2bshd", "thd", "bshd")


# ---------------------------------------------------------------------------
# get_qkv_layout: single-chunk interleaved layouts
# ---------------------------------------------------------------------------


def test_layout_3hd_qkv_interleaved_at_dim_minus_3():
    qkv = _randn(B, S, 3 * H, D)
    q, k, v = qkv[:, :, 0:H, :], qkv[:, :, H : 2 * H, :], qkv[:, :, 2 * H : 3 * H, :]
    _check(get_qkv_layout(q, k, v, qkv_format="bshd"), "bs3hd")


def test_layout_3hd_thd_qkv_interleaved():
    qkv = _randn(S * B, 3 * H, D)
    q, k, v = qkv[:, 0:H, :], qkv[:, H : 2 * H, :], qkv[:, 2 * H : 3 * H, :]
    _check(get_qkv_layout(q, k, v, qkv_format="thd"), "t3hd")


def test_layout_h3d_qkv_interleaved_at_dim_minus_2():
    qkv = _randn(B, S, H, 3 * D)
    q, k, v = qkv[..., 0:D], qkv[..., D : 2 * D], qkv[..., 2 * D : 3 * D :]
    _check(get_qkv_layout(q, k, v, qkv_format="bshd"), "bsh3d")


# ---------------------------------------------------------------------------
# get_qkv_layout: two-chunk q + interleaved kv layouts
# ---------------------------------------------------------------------------


def test_layout_q_plus_kv_interleaved_at_dim_minus_3():
    q = _randn(B, S, H, D)
    kv = _randn(B, S, 2 * H, D)
    k, v = kv[:, :, 0:H, :], kv[:, :, H : 2 * H, :]
    _check(get_qkv_layout(q, k, v, qkv_format="bshd"), "bshd_bs2hd")


def test_layout_q_plus_kv_interleaved_at_dim_minus_2():
    q = _randn(B, S, H, D)
    kv = _randn(B, S, H, 2 * D)
    k, v = kv[..., 0:D], kv[..., D : 2 * D]
    _check(get_qkv_layout(q, k, v, qkv_format="bshd"), "bshd_bsh2d")


# ---------------------------------------------------------------------------
# get_qkv_layout: three-chunk layouts
# ---------------------------------------------------------------------------


def test_layout_three_disjoint_chunks_bshd():
    q, k, v = _randn(B, S, H, D), _randn(B, S, H, D), _randn(B, S, H, D)
    _check(get_qkv_layout(q, k, v, qkv_format="bshd"), "bshd_bshd_bshd")


def test_layout_three_disjoint_chunks_thd():
    q, k, v = _randn(B * S, H, D), _randn(B * S, H, D), _randn(B * S, H, D)
    _check(get_qkv_layout(q, k, v, qkv_format="thd"), "thd_thd_thd")


def test_layout_three_consecutive_chunks_in_one_storage():
    # The fused-Linear pattern: one flat buffer, q/k/v re-viewed after
    # each other at element granularity.
    n = B * S * H * D
    storage = _randn(3 * n)
    q = storage[:n].view(B, S, H, D)
    k = storage[n : 2 * n].view(B, S, H, D)
    v = storage[2 * n :].view(B, S, H, D)
    _check(get_qkv_layout(q, k, v, qkv_format="bshd"), "bshd_bshd_bshd")


def test_layout_mixed_thd_q_and_bshd_kv():
    q = _randn(B * S, H, D)
    k, v = _randn(B, S, H, D), _randn(B, S, H, D)
    _check(
        get_qkv_layout(q, k, v, qkv_format="thd_2bshd"),
        "thd_bshd_bshd",
        q_format="thd",
        kv_format="bshd",
    )


# ---------------------------------------------------------------------------
# get_qkv_layout: paged prefix, fallbacks and guards
# ---------------------------------------------------------------------------


def test_layout_paged_kv_prefix():
    q, k, v = _randn(B, S, H, D), _randn(B, S, H, D), _randn(B, S, H, D)
    paged = SimpleNamespace(is_paged=True)
    layout = get_qkv_layout(q, k, v, qkv_format="bshd", inference_params=paged)
    assert layout[0] == "paged_kv_bshd_bshd_bshd"


def test_layout_unsupported_strides_fall_back_to_contiguous():
    # Strided views whose k/v stride patterns do not match any supported
    # layout; .contiguous() on the fallback path succeeds.
    wide_q = _randn(B, S, H, 2 * D)
    wide_k = _randn(B, S, 2 * H, D)
    q = wide_q[..., 0:D]
    k = wide_k[:, :, 0:H, :]
    v = _randn(B, S, H, D)
    qkv_layout, q_out, k_out, v_out, _, _ = get_qkv_layout(q, k, v, qkv_format="bshd")
    assert qkv_layout == "bshd_bshd_bshd"
    assert q_out.is_contiguous() and k_out.is_contiguous() and v_out.is_contiguous()
    assert q_out.data_ptr() != q.data_ptr()


def test_layout_unrecoverable_shape_mismatch_raises():
    q = _randn(B, S, H, D)
    k = _randn(B, S, H, D)
    v = _randn(B, S, H + 1, D)  # k and v shapes differ: no layout can match
    with pytest.raises(RuntimeError, match="not supported"):
        get_qkv_layout(q, k, v, qkv_format="bshd")


def test_layout_requires_unit_stride_in_last_dim():
    q = _randn(D, B, S, H).permute(1, 2, 3, 0)  # last dim strided
    k, v = _randn(B, S, H, D), _randn(B, S, H, D)
    with pytest.raises(AssertionError, match="stride 1 in their last dimension"):
        get_qkv_layout(q, k, v)
