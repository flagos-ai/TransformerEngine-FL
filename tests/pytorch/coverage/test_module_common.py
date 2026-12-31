# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/module/_common.py.

Covers _NoopCatFunc / noop_cat (no-op concatenation of memory-contiguous
views, out-of-place fallback, backward slicing, validation errors),
_get_normalization_func dispatch, apply_normalization numerics, and
WeightGradStore queue semantics (single-GPU, non-distributed branches).
"""

import pytest
import torch

from transformer_engine import te_device_type

from transformer_engine.pytorch.module._common import (
    WeightGradStore,
    _get_normalization_func,
    apply_normalization,
    noop_cat,
)


# ---------------------------------------------------------------------------
# _get_normalization_func / apply_normalization
# ---------------------------------------------------------------------------


def test_get_normalization_func_dispatch():
    for norm in ("LayerNorm", "RMSNorm"):
        fwd = _get_normalization_func(norm, True)
        bwd = _get_normalization_func(norm, False)
        assert callable(fwd) and callable(bwd)
        assert fwd is not bwd


def test_get_normalization_func_unknown():
    with pytest.raises(KeyError):
        _get_normalization_func("BatchNorm", True)


def test_apply_normalization_layernorm_reference():
    """apply_normalization(LayerNorm) matches the analytic reference."""
    torch.manual_seed(42)
    x = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    w = torch.randn(64, dtype=torch.float32, device=te_device_type())
    b = torch.randn(64, dtype=torch.float32, device=te_device_type())

    mu, rsigma = None, None
    out, mu, rsigma = apply_normalization(
        x, None, w, b, 1e-5, None, torch.float32, "LayerNorm", 0, False
    )
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    ref = (x - mean) / torch.sqrt(var + 1e-5) * w + b
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_apply_normalization_rmsnorm_reference():
    torch.manual_seed(42)
    x = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    w = torch.randn(64, dtype=torch.float32, device=te_device_type())

    out, _, rsigma = apply_normalization(
        x, None, w, None, 1e-5, None, torch.float32, "RMSNorm", 0, False
    )
    ref = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# noop_cat
# ---------------------------------------------------------------------------


def test_noop_cat_single_tensor():
    t = torch.randn(4, 8, device=te_device_type())
    out = noop_cat([t])
    assert out is t


def test_noop_cat_empty():
    with pytest.raises(ValueError, match="0 tensors"):
        noop_cat([])


def test_noop_cat_contiguous_views_noop():
    """Views carved out of one buffer concatenate into a strided view."""
    buf = torch.randn(16, 8, device=te_device_type())
    a = buf[:6]
    b = buf[6:11]
    c = buf[11:]
    out = noop_cat([a, b, c], dim=0)
    assert out.shape == (16, 8)
    assert torch.equal(out, buf)
    # No-op path: the output shares storage with the first tensor
    assert out.data_ptr() == a.data_ptr()


def test_noop_cat_out_of_place_fallback():
    """Independent tensors trigger torch.cat semantics."""
    a = torch.randn(4, 8, device=te_device_type())
    b = torch.randn(6, 8, device=te_device_type())
    out = noop_cat([a, b], dim=0)
    assert out.shape == (10, 8)
    assert torch.equal(out, torch.cat([a, b], dim=0))
    assert out.data_ptr() != a.data_ptr()


def test_noop_cat_dim1():
    buf = torch.randn(8, 16, device=te_device_type())
    a, b = buf[:, :7], buf[:, 7:]
    out = noop_cat([a, b], dim=1)
    assert out.shape == (8, 16)
    assert torch.equal(out, buf)


def test_noop_cat_negative_dim():
    a = torch.randn(4, 8, device=te_device_type())
    b = torch.randn(6, 8, device=te_device_type())
    out = noop_cat([a, b], dim=-2)
    assert out.shape == (10, 8)


def test_noop_cat_invalid_dim():
    a = torch.randn(4, 8, device=te_device_type())
    with pytest.raises(ValueError, match="along dim"):
        noop_cat([a, a], dim=5)


def test_noop_cat_mismatched_shapes():
    a = torch.randn(4, 8, device=te_device_type())
    b = torch.randn(4, 16, device=te_device_type())  # differs on non-cat dim
    with pytest.raises(ValueError, match="shapes"):
        noop_cat([a, b], dim=0)


def test_noop_cat_backward_gradient_slices():
    """Backward splits grad_output along the concat dim."""
    a = torch.randn(4, 8, device=te_device_type(), requires_grad=True)
    b = torch.randn(6, 8, device=te_device_type(), requires_grad=True)
    out = noop_cat([a, b], dim=0)
    out.sum().backward()
    assert a.grad is not None and a.grad.shape == a.shape
    assert b.grad is not None and b.grad.shape == b.shape
    assert torch.allclose(a.grad, torch.ones_like(a))
    assert torch.allclose(b.grad, torch.ones_like(b))


def test_noop_cat_noop_backward():
    """No-op path backward also splits gradients correctly."""
    buf = torch.randn(16, 8, device=te_device_type())
    a, b = buf[:6], buf[6:]
    a = a.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    # clones share contiguity per-tensor -> force out-of-place or noop path
    out = noop_cat([a, b], dim=0)
    out.sum().backward()
    assert a.grad is not None and a.grad.shape == a.shape


def test_noop_cat_onnx_mode():
    """In ONNX export mode, plain torch.cat is used."""
    from transformer_engine.pytorch.export import onnx_export

    a = torch.randn(4, 8, device=te_device_type())
    b = torch.randn(4, 8, device=te_device_type())
    with onnx_export(enabled=True):
        out = noop_cat([a, b], dim=0)
    assert out.shape == (8, 8)
    assert out.data_ptr() != a.data_ptr()  # out-of-place under export


# ---------------------------------------------------------------------------
# WeightGradStore
# ---------------------------------------------------------------------------


def test_wgrad_store_disabled_by_default():
    s = WeightGradStore()
    assert s.delay_wgrad_compute() is False
    assert s.context is None


def test_wgrad_store_enabled_queue_semantics():
    s = WeightGradStore(delay_wgrad_compute=True)
    assert s.delay_wgrad_compute() is True
    assert s.context is not None

    t = torch.randn(4, device=te_device_type())
    s.put([t], lambda x: x * 2)
    assert s.context.qsize() == 1

    (result, tensor_list) = s.pop()
    assert torch.equal(result, t * 2)
    assert s.context.qsize() == 0


def test_wgrad_store_pop_empty_raises():
    s = WeightGradStore(delay_wgrad_compute=True)
    with pytest.raises(RuntimeError, match="empty queue"):
        s.pop()


def test_wgrad_store_put_requires_enabled():
    s = WeightGradStore()
    with pytest.raises(AssertionError, match="not enabled"):
        s.put([torch.randn(2, device=te_device_type())], lambda x: x)


def test_wgrad_store_pop_requires_enabled():
    s = WeightGradStore()
    with pytest.raises(AssertionError, match="not enabled"):
        s.pop()


def test_wgrad_store_toggle_enable_disable():
    s = WeightGradStore(delay_wgrad_compute=True)
    s.disable_delay_wgrad_compute()
    assert s.delay_wgrad_compute() is False
    s.enable_delay_wgrad_compute()
    assert s.delay_wgrad_compute() is True
    s.put([torch.randn(2, device=te_device_type())], lambda x: x.sum())
    result, _ = s.pop()
    assert result.numel() == 1


def test_wgrad_store_delay_with_ub_bulk_rejected():
    with pytest.raises(AssertionError, match="ub_bulk_wgrad"):
        WeightGradStore(delay_wgrad_compute=True, ub_bulk_wgrad=True)
