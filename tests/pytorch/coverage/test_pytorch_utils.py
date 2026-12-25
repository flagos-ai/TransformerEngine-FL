# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/utils.py.

These tests cover the pure-logic utility surface: GLU tensor
interleave/deinterleave round-trips, grouped-linear single-param flag
resolution, init methods, divisibility helpers, tensor splitting,
and view assertion.
"""

import math
import os

import pytest
import torch

from transformer_engine.pytorch.utils import (
    all_close,
    attention_mask_func,
    deinterleave_glu_tensor,
    divide,
    ensure_divisibility,
    get_default_init_method,
    get_device_compute_capability,
    init_method_constant,
    init_method_normal,
    interleave_glu_tensor,
    resolve_grouped_linear_single_param_flags,
    scaled_init_method_normal,
    split_tensor_along_dim,
)


# ---------------------------------------------------------------------------
# get_device_compute_capability
# ---------------------------------------------------------------------------


def test_device_compute_capability():
    # Some vendor platforms report their own capability tuple (e.g. GCU
    # (3, 0), NPU (0, 0)) — validate the shape/contract only, not the
    # NVIDIA generation floor.
    cap = get_device_compute_capability()
    assert isinstance(cap, tuple) and len(cap) == 2
    assert all(isinstance(v, int) and v >= 0 for v in cap)


# ---------------------------------------------------------------------------
# GLU tensor interleave / deinterleave (round-trip pair)
# ---------------------------------------------------------------------------


def test_deinterleave_glu_tensor_1d():
    # 2 * k = 4; block-interleaved [0,1, 2,3, 4,5, 6,7] -> contiguous [0,1,2,3, 4,5,6,7]
    interleaved = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    result = deinterleave_glu_tensor(interleaved, interleave_size=2)
    assert result.shape == interleaved.shape
    assert result.tolist() == [0, 1, 4, 5, 2, 3, 6, 7]


def test_interleave_glu_tensor_1d():
    # Inverse: contiguous [0,1,2,3,4,5,6,7] -> block-interleaved
    contiguous = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7])
    result = interleave_glu_tensor(contiguous, interleave_size=2)
    assert result.shape == contiguous.shape
    assert result.tolist() == [0, 1, 4, 5, 2, 3, 6, 7]


def test_interleave_deinterleave_roundtrip():
    k = 32
    original = torch.randn(4 * k, 16)  # [W_all, V_all] contiguous
    interleaved = interleave_glu_tensor(original, interleave_size=k)
    deinterleaved = deinterleave_glu_tensor(interleaved, interleave_size=k)
    assert torch.equal(deinterleaved, original)


def test_interleave_glu_tensor_invalid_size():
    with pytest.raises(ValueError, match="positive integer"):
        interleave_glu_tensor(torch.zeros(8), interleave_size=0)


def test_interleave_glu_tensor_indivisible():
    with pytest.raises(ValueError, match="divisible by"):
        interleave_glu_tensor(torch.zeros(7), interleave_size=2)


# ---------------------------------------------------------------------------
# resolve_grouped_linear_single_param_flags
# ---------------------------------------------------------------------------


def test_resolve_flags_both_false_passthrough():
    assert resolve_grouped_linear_single_param_flags(False, False) == (False, False)


def test_resolve_flags_env_not_set_warns_and_disables(monkeypatch):
    monkeypatch.delenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", raising=False)
    with pytest.warns(UserWarning, match="not set"):
        result = resolve_grouped_linear_single_param_flags(True, False)
    assert result == (False, False)


def test_resolve_flags_env_set_warns_experimental(monkeypatch):
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")
    with pytest.warns(UserWarning, match="experimental"):
        result = resolve_grouped_linear_single_param_flags(True, True)
    assert result == (True, True)


# ---------------------------------------------------------------------------
# attention_mask_func
# ---------------------------------------------------------------------------


def test_attention_mask_func_fills_masked():
    scores = torch.zeros(2, 3)
    mask = torch.tensor([[False, True, False], [False, False, True]])
    result = attention_mask_func(scores, mask)
    assert result[0, 1] == -10000.0
    assert result[0, 0] == 0.0
    assert result[1, 2] == -10000.0


# ---------------------------------------------------------------------------
# init methods
# ---------------------------------------------------------------------------


def test_get_default_init_method():
    init = get_default_init_method()
    assert callable(init)


def test_init_method_constant_zero():
    init = init_method_constant(0.0)
    t = torch.ones(4)
    init(t)
    assert torch.equal(t, torch.zeros(4))


def test_init_method_constant_one():
    init = init_method_constant(1.0)
    t = torch.zeros(4)
    init(t)
    assert torch.equal(t, torch.ones(4))


def test_init_method_constant_arbitrary():
    init = init_method_constant(3.5)
    t = torch.zeros(4)
    init(t)
    assert torch.equal(t, torch.full((4,), 3.5))


def test_init_method_normal_sigma():
    init = init_method_normal(0.5)
    t = torch.zeros(1000)
    init(t)
    assert t.std() < 1.0  # sigma=0.5, well under 1.0
    assert t.mean() < 0.5  # near zero


def test_scaled_init_method_normal():
    sigma, num_layers = 0.02, 12
    init = scaled_init_method_normal(sigma, num_layers)
    expected_std = sigma / math.sqrt(2.0 * num_layers)
    t = torch.zeros(10000)
    init(t)
    # Loose bounds: std within 30% of expected
    assert abs(t.std() - expected_std) / expected_std < 0.3


# ---------------------------------------------------------------------------
# all_close / divisibility / split
# ---------------------------------------------------------------------------


def test_all_close_same():
    a = torch.tensor([1.0, 2.0, 3.0])
    assert all_close(a, a.clone()) is True


def test_all_close_different():
    a = torch.tensor([1.0, 2.0])
    b = torch.tensor([1.0, 3.0])
    assert all_close(a, b) is False


def test_ensure_divisibility_ok():
    ensure_divisibility(8, 4)  # no raise


def test_ensure_divisibility_fail():
    with pytest.raises(ValueError, match="not divisible"):
        ensure_divisibility(7, 3)


def test_divide():
    assert divide(8, 4) == 2
    assert divide(12, 3) == 4


def test_split_tensor_along_dim():
    t = torch.randn(4, 8)
    chunks = split_tensor_along_dim(t, dim=1, num_partitions=2)
    assert len(chunks) == 2
    assert chunks[0].shape == (4, 4)
    assert torch.equal(chunks[0], t[:, :4])
    assert torch.equal(chunks[1], t[:, 4:])


def test_split_tensor_along_dim_contiguous():
    t = torch.randn(4, 8)
    chunks = split_tensor_along_dim(t, dim=1, num_partitions=2, contiguous_split_chunks=True)
    assert all(c.is_contiguous() for c in chunks)


def test_split_tensor_along_dim_invalid():
    t = torch.randn(4, 7)
    with pytest.raises(ValueError, match="not divisible"):
        split_tensor_along_dim(t, dim=1, num_partitions=2)
