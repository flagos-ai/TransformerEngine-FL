# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for
transformer_engine/pytorch/module/layernorm_linear.py.

These tests cover the fundamental LayerNormLinear module lifecycle:
construction (normalization types, bias modes, parameters_split),
forward passes with independent reference comparison, and backward
gradient flow. Follows the same pattern as test_linear.py.
"""

import pytest
import torch

from transformer_engine import te_device_type

from transformer_engine.pytorch.module.layernorm_linear import LayerNormLinear


def _bf16(rows, cols):
    return torch.randn(rows, cols, dtype=torch.bfloat16, device=te_device_type())


def _ref_layernorm(x, weight, bias, eps=1e-5):
    """Independent LayerNorm reference."""
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    normalized = (x - mean) / torch.sqrt(var + eps)
    return normalized * weight + bias


def _ref_rmsnorm(x, weight, eps=1e-5):
    """Independent RMSNorm reference."""
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x / rms * weight


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_ln_linear_default():
    m = LayerNormLinear(64, 32, device=te_device_type())
    assert m.in_features == 64
    assert m.out_features == 32
    assert m.normalization == "LayerNorm"
    assert m.use_bias is True
    assert m.return_bias is False
    assert m.apply_bias is True


def test_ln_linear_rmsnorm():
    m = LayerNormLinear(64, 32, normalization="RMSNorm", device=te_device_type())
    assert m.normalization == "RMSNorm"


def test_ln_linear_invalid_normalization():
    with pytest.raises(AssertionError, match="Unsupported normalization"):
        LayerNormLinear(64, 32, normalization="BatchNorm")


def test_ln_linear_no_bias():
    m = LayerNormLinear(64, 32, bias=False, device=te_device_type())
    assert m.use_bias is False
    assert m.apply_bias is False


def test_ln_linear_return_bias():
    m = LayerNormLinear(64, 32, return_bias=True, device=te_device_type())
    assert m.return_bias is True
    assert m.apply_bias is False  # bias not applied in forward


def test_ln_linear_return_layernorm_output():
    m = LayerNormLinear(64, 32, return_layernorm_output=True, device=te_device_type())
    assert m.return_layernorm_output is True


def test_ln_linear_zero_centered_gamma():
    m = LayerNormLinear(64, 32, zero_centered_gamma=True, device=te_device_type())
    assert m.zero_centered_gamma is True


def test_ln_linear_bf16_dtype():
    m = LayerNormLinear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    ln_weight = dict(m.named_parameters())["layer_norm_weight"]
    assert ln_weight.dtype == torch.bfloat16


def test_ln_linear_fp32_dtype():
    m = LayerNormLinear(64, 32, params_dtype=torch.float32, device=te_device_type())
    ln_weight = dict(m.named_parameters())["layer_norm_weight"]
    assert ln_weight.dtype == torch.float32


def test_ln_linear_parameters_split():
    m = LayerNormLinear(64, 32, parameters_split=("gate", "up"), device=te_device_type())
    params = dict(m.named_parameters())
    assert "gate_weight" in params
    assert "up_weight" in params
    assert params["gate_weight"].shape == (16, 64)


# ---------------------------------------------------------------------------
# Forward: LayerNorm + Linear (independent reference)
# ---------------------------------------------------------------------------


def test_ln_linear_forward_layernorm():
    """LN(x) @ W^T + b verified against an independent reference."""
    m = LayerNormLinear(64, 32, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    # Reference: layernorm then linear
    ln_out = _ref_layernorm(
        x.cpu(),
        m.layer_norm_weight.detach().cpu(),
        m.layer_norm_bias.detach().cpu(),
    )
    weight = m.weight.detach().cpu()
    bias = m.bias.detach().cpu() if hasattr(m, "bias") else None
    ref = ln_out @ weight.T
    if bias is not None:
        ref = ref + bias
    assert torch.allclose(out.cpu(), ref, rtol=1e-4, atol=1e-4)


def test_ln_linear_forward_rmsnorm():
    """RMSNorm(x) @ W^T + b verified against an independent reference."""
    m = LayerNormLinear(
        64, 32, normalization="RMSNorm", params_dtype=torch.float32, device=te_device_type()
    )
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    rms_out = _ref_rmsnorm(x.cpu(), m.layer_norm_weight.detach().cpu())
    weight = m.weight.detach().cpu()
    bias = m.bias.detach().cpu() if hasattr(m, "bias") else None
    ref = rms_out @ weight.T
    if bias is not None:
        ref = ref + bias
    assert torch.allclose(out.cpu(), ref, rtol=1e-4, atol=1e-4)


def test_ln_linear_forward_bf16():
    m = LayerNormLinear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    m.reset_parameters()
    x = _bf16(4, 64)

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    assert out.dtype == torch.bfloat16


def test_ln_linear_forward_return_ln_output():
    """return_layernorm_output=True returns (linear_out, ln_out)."""
    m = LayerNormLinear(
        64, 32, return_layernorm_output=True, params_dtype=torch.float32, device=te_device_type()
    )
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        result = m(x)

    assert isinstance(result, tuple) and len(result) == 2
    linear_out, ln_out = result
    assert linear_out.shape == (4, 32)  # linear output first
    assert ln_out.shape == (4, 64)  # layernorm output second


def test_ln_linear_forward_no_bias():
    m = LayerNormLinear(64, 32, bias=False, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)


# ---------------------------------------------------------------------------
# Backward (gradient flow)
# ---------------------------------------------------------------------------


def test_ln_linear_backward():
    m = LayerNormLinear(64, 32, params_dtype=torch.float32, device=te_device_type())
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device=te_device_type())

    out = m(x)
    loss = out.sum()
    loss.backward()

    assert m.weight.grad is not None
    assert m.weight.grad.shape == m.weight.shape
    assert m.layer_norm_weight.grad is not None
    assert m.layer_norm_weight.grad.shape == m.layer_norm_weight.shape


def test_ln_linear_backward_bf16():
    m = LayerNormLinear(64, 32, params_dtype=torch.bfloat16, device=te_device_type())
    m.reset_parameters()
    x = _bf16(4, 64)

    out = m(x)
    loss = out.sum()
    loss.backward()

    assert m.weight.grad is not None or m.weight.main_grad is not None


# ---------------------------------------------------------------------------
# reset_layer_norm_parameters
# ---------------------------------------------------------------------------


def test_ln_linear_reset_layer_norm_parameters():
    """zero_centered_gamma shifts gamma init to start at zero."""
    m = LayerNormLinear(
        16, 8, zero_centered_gamma=True, params_dtype=torch.float32, device=te_device_type()
    )
    m.reset_layer_norm_parameters()
    # After reset, layer_norm_weight should be initialized around zero
    ln_w = m.layer_norm_weight.detach()
    assert ln_w.abs().mean() < 1.0  # near zero for zero-centered gamma
