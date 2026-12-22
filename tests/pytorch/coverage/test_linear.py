# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/module/linear.py.

These tests cover the fundamental Linear module lifecycle: construction
with various configurations, BF16/FP32 forward passes with independent
reference comparison, backward gradient flow, return_bias mode,
reset_parameters and parameters_split.
"""

import pytest
import torch

from transformer_engine import te_device_type

from transformer_engine.pytorch.module.linear import Linear


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_linear_default_construction():
    m = Linear(64, 32, device=te_device_type())
    assert m.in_features == 64
    assert m.out_features == 32
    assert m.bias is not None  # bias parameter exists (tensor, not bool)
    assert m.bias.shape == (32,)  # correct bias shape
    assert m.return_bias is False
    assert m.sequence_parallel is False
    assert m.tp_size == 1


def test_linear_no_bias():
    m = Linear(64, 32, bias=False, device=te_device_type())
    # bias=False creates an empty bias tensor, not None
    assert m.bias is not None
    assert m.bias.numel() == 0
    weight_params = [k for k in dict(m.named_parameters()) if "bias" not in k]
    bias_params = [k for k in dict(m.named_parameters()) if "bias" in k]
    assert len(weight_params) > 0
    assert len(bias_params) == 0


def test_linear_return_bias():
    m = Linear(64, 32, return_bias=True, device=te_device_type())
    assert m.return_bias is True


def test_linear_fp32_dtype():
    m = Linear(64, 32, params_dtype=torch.float32, device=te_device_type())
    weight = dict(m.named_parameters())["weight"]
    assert weight.dtype == torch.float32


def test_linear_bf16_dtype():
    m = Linear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    weight = dict(m.named_parameters())["weight"]
    assert weight.dtype == torch.bfloat16


def test_linear_parameters_split_tuple():
    m = Linear(64, 32, parameters_split=("gate", "up"))
    params = dict(m.named_parameters())
    assert "gate_weight" in params
    assert "up_weight" in params
    assert params["gate_weight"].shape == (16, 64)  # 32 // 2
    assert params["up_weight"].shape == (16, 64)


def test_linear_parameters_split_dict():
    from collections import OrderedDict

    split = OrderedDict([("q", 16), ("k", 16)])
    m = Linear(64, 32, parameters_split=split)
    params = dict(m.named_parameters())
    assert "q_weight" in params
    assert "k_weight" in params


# ---------------------------------------------------------------------------
# Forward pass: BF16 (independent reference)
# ---------------------------------------------------------------------------


def test_linear_forward_bf16():
    m = Linear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    assert out.dtype == torch.bfloat16

    # Independent reference: y = x @ W^T + b
    weight = m.weight.detach().cpu().float()
    bias = m.bias.detach().cpu().float() if m.bias is not None else None
    x_ref = x.cpu().float()
    ref = x_ref @ weight.T
    if bias is not None:
        ref = ref + bias
    # Tolerance for BF16 matmul: allow moderate deviation
    assert torch.allclose(out.cpu().float(), ref, rtol=0.05, atol=0.05)


def test_linear_forward_fp32():
    m = Linear(64, 32, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    assert out.dtype == torch.float32

    weight = m.weight.detach().cpu()
    bias = m.bias.detach().cpu() if m.bias is not None else None
    ref = x.cpu() @ weight.T
    if bias is not None:
        ref = ref + bias
    assert torch.allclose(out.cpu(), ref, rtol=1e-5, atol=1e-5)


def test_linear_forward_no_bias():
    m = Linear(64, 32, bias=False, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    weight = m.weight.detach().cpu()
    ref = x.cpu() @ weight.T
    assert torch.allclose(out.cpu(), ref, rtol=1e-5, atol=1e-5)


def test_linear_forward_return_bias():
    m = Linear(64, 32, return_bias=True, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        result = m(x)

    assert isinstance(result, tuple) and len(result) == 2
    out, bias = result
    assert out.shape == (4, 32)
    assert bias.shape == (32,)


def test_linear_forward_3d_input():
    m = Linear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (2, 8, 32)


# ---------------------------------------------------------------------------
# Backward pass (gradient flow)
# ---------------------------------------------------------------------------


def test_linear_backward_bf16():
    m = Linear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type())

    out = m(x)
    loss = out.sum()
    loss.backward()

    assert x.requires_grad or m.weight.grad is not None
    if m.weight.grad is not None:
        assert m.weight.grad.shape == m.weight.shape
    if m.bias is not None and m.bias.grad is not None:
        assert m.bias.grad.shape == m.bias.shape


def test_linear_backward_fp32():
    m = Linear(64, 32, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    out = m(x)
    loss = out.sum()
    loss.backward()

    assert m.weight.grad is not None
    assert m.weight.grad.shape == m.weight.shape
    if m.bias is not None:
        assert m.bias.grad is not None


# ---------------------------------------------------------------------------
# reset_parameters
# ---------------------------------------------------------------------------


def test_linear_reset_parameters_reinitializes():
    m = Linear(16, 8, params_dtype=torch.float32, device=te_device_type())
    weight_before = m.weight.detach().clone()
    m.reset_parameters()
    weight_after = m.weight.detach()
    # The weight should have been re-initialized (different values)
    assert not torch.equal(weight_before, weight_after)


def test_linear_reset_parameters_deferred():
    """reset_parameters(defer_init=True) is a no-op (early return in the
    base class); the weight stays on its current device."""
    # Vendor platforms expose their devices through CUDA-compat layers
    # where the resulting device type is the platform name (npu/gcu/...),
    # not "cuda" — assert the weight stayed on the current device instead.
    m = Linear(16, 8, params_dtype=torch.float32, device=te_device_type())
    weight_before = m.weight.detach().clone()
    m.reset_parameters(defer_init=True)
    # Deferred: parameter is untouched (same values, same device)
    assert torch.equal(weight_before, m.weight.detach())
    assert (
        m.weight.device.type == torch.device("cuda").type
        or m.weight.is_cuda
        or str(m.weight.device) != "cpu"
    )


# ---------------------------------------------------------------------------
# parameters_split (dict / tuple / validation)
# ---------------------------------------------------------------------------


def test_linear_parameters_split_tuple():
    """Even split into named parameters (gate/up style)."""
    m = Linear(
        64, 32, parameters_split=("gate", "up"), params_dtype=torch.float32, device=te_device_type()
    )
    params = dict(m.named_parameters())
    assert "gate_weight" in params and "up_weight" in params
    assert "gate_bias" in params and "up_bias" in params
    assert params["gate_weight"].shape == (16, 64)
    assert params["up_weight"].shape == (16, 64)
    # forward through the split params produces the concatenated output
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad():
        out = m(x)
    assert out.shape == (4, 32)
    ref = torch.cat([x @ m.gate_weight.T + m.gate_bias, x @ m.up_weight.T + m.up_bias], dim=-1)
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_linear_parameters_split_dict():
    """Custom split sizes via a dict."""
    m = Linear(
        64,
        30,
        parameters_split={"a": 10, "b": 20},
        params_dtype=torch.float32,
        device=te_device_type(),
    )
    params = dict(m.named_parameters())
    assert params["a_weight"].shape == (10, 64)
    assert params["b_weight"].shape == (20, 64)


def test_linear_parameters_split_empty_rejected():
    with pytest.raises(ValueError, match="0 parameters"):
        Linear(64, 32, parameters_split=(), params_dtype=torch.float32, device=te_device_type())


def test_linear_parameters_split_invalid_type_rejected():
    with pytest.raises(TypeError, match="Invalid configuration"):
        Linear(64, 32, parameters_split=[1, 2], params_dtype=torch.float32, device=te_device_type())


def test_linear_parameters_split_sizes_must_sum():
    """Even split of 30 by 3 does not sum back to 31 (out_features)."""
    with pytest.raises(ValueError, match="split sizes"):
        Linear(
            64,
            31,
            parameters_split=("a", "b", "c"),
            params_dtype=torch.float32,
            device=te_device_type(),
        )


def test_linear_parameters_split_trailing_underscore():
    """Names keep a single trailing underscore before the suffix."""
    m = Linear(
        64,
        32,
        parameters_split=("gate_", "up"),
        params_dtype=torch.float32,
        device=te_device_type(),
    )
    params = dict(m.named_parameters())
    assert "gate_weight" in params  # rstrip('_') removes the trailing one


# ---------------------------------------------------------------------------
# onnx_forward
# ---------------------------------------------------------------------------


def test_linear_onnx_forward_gelu_style():
    """onnx_forward matches the plain forward for a warmed-up module."""
    from transformer_engine.pytorch.export import onnx_export

    m = Linear(64, 32, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad():
        m(x)  # warm up

    with torch.no_grad(), onnx_export(enabled=True):
        out = m(x)
    assert out.shape == (4, 32)
    with torch.no_grad():
        ref = m(x)
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_linear_onnx_forward_return_bias():
    from transformer_engine.pytorch.export import onnx_export

    m = Linear(64, 32, return_bias=True, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad():
        m(x)

    with torch.no_grad(), onnx_export(enabled=True):
        result = m(x)
    out, bias = result
    assert out.shape == (4, 32)
    assert bias.shape == (32,)
    with torch.no_grad():
        ref_out, ref_bias = m(x)
    assert torch.allclose(out + bias, ref_out + ref_bias, rtol=1e-4, atol=1e-4)


def test_linear_onnx_forward_requires_warmup():
    from transformer_engine.pytorch.export import onnx_export

    m = Linear(64, 32, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad(), onnx_export(enabled=True):
        with pytest.raises(AssertionError, match="warmed up"):
            m(x)


# ---------------------------------------------------------------------------
# meta device / misc construction validation
# ---------------------------------------------------------------------------


def test_linear_parameters_split_on_meta_rejected():
    with pytest.raises(AssertionError, match="meta"):
        Linear(64, 32, parameters_split=("a", "b"), device="meta")


def test_linear_invalid_parallel_mode_rejected():
    with pytest.raises(AssertionError, match="not supported"):
        Linear(
            64, 32, parallel_mode="diagonal", params_dtype=torch.float32, device=te_device_type()
        )


def test_linear_meta_device_construction():
    m = Linear(64, 32, device="meta")
    assert m.weight.is_meta
