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

from transformer_engine.pytorch.module.linear import Linear


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_linear_default_construction():
    m = Linear(64, 32)
    assert m.in_features == 64
    assert m.out_features == 32
    assert m.bias is not None  # bias parameter exists (tensor, not bool)
    assert m.bias.shape == (32,)  # correct bias shape
    assert m.return_bias is False
    assert m.sequence_parallel is False
    assert m.tp_size == 1


def test_linear_no_bias():
    m = Linear(64, 32, bias=False)
    # bias=False creates an empty bias tensor, not None
    assert m.bias is not None
    assert m.bias.numel() == 0
    weight_params = [k for k in dict(m.named_parameters()) if "bias" not in k]
    bias_params = [k for k in dict(m.named_parameters()) if "bias" in k]
    assert len(weight_params) > 0
    assert len(bias_params) == 0


def test_linear_return_bias():
    m = Linear(64, 32, return_bias=True)
    assert m.return_bias is True


def test_linear_fp32_dtype():
    m = Linear(64, 32, params_dtype=torch.float32)
    weight = dict(m.named_parameters())["weight"]
    assert weight.dtype == torch.float32


def test_linear_bf16_dtype():
    m = Linear(64, 32, params_dtype=torch.bfloat16)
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
    m = Linear(64, 32, params_dtype=torch.bfloat16, device="cuda")
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")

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
    m = Linear(64, 32, params_dtype=torch.float32, device="cuda")
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device="cuda")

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
    m = Linear(64, 32, bias=False, params_dtype=torch.float32, device="cuda")
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device="cuda")

    with torch.no_grad():
        out = m(x)

    assert out.shape == (4, 32)
    weight = m.weight.detach().cpu()
    ref = x.cpu() @ weight.T
    assert torch.allclose(out.cpu(), ref, rtol=1e-5, atol=1e-5)


def test_linear_forward_return_bias():
    m = Linear(64, 32, return_bias=True, params_dtype=torch.float32, device="cuda")
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device="cuda")

    with torch.no_grad():
        result = m(x)

    assert isinstance(result, tuple) and len(result) == 2
    out, bias = result
    assert out.shape == (4, 32)
    assert bias.shape == (32,)


def test_linear_forward_3d_input():
    m = Linear(64, 32, params_dtype=torch.bfloat16, device="cuda")
    m.reset_parameters()
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16, device="cuda")

    with torch.no_grad():
        out = m(x)

    assert out.shape == (2, 8, 32)


# ---------------------------------------------------------------------------
# Backward pass (gradient flow)
# ---------------------------------------------------------------------------


def test_linear_backward_bf16():
    m = Linear(64, 32, params_dtype=torch.bfloat16, device="cuda")
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.bfloat16, device="cuda")

    out = m(x)
    loss = out.sum()
    loss.backward()

    assert x.requires_grad or m.weight.grad is not None
    if m.weight.grad is not None:
        assert m.weight.grad.shape == m.weight.shape
    if m.bias is not None and m.bias.grad is not None:
        assert m.bias.grad.shape == m.bias.shape


def test_linear_backward_fp32():
    m = Linear(64, 32, params_dtype=torch.float32, device="cuda")
    m.reset_parameters()
    x = torch.randn(4, 64, dtype=torch.float32, device="cuda")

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
    m = Linear(16, 8, params_dtype=torch.float32, device="cuda")
    weight_before = m.weight.detach().clone()
    m.reset_parameters()
    weight_after = m.weight.detach()
    # The weight should have been re-initialized (different values)
    assert not torch.equal(weight_before, weight_after)


def test_linear_reset_parameters_deferred():
    """reset_parameters(defer_init=True) is a no-op (early return in the
    base class); the weight stays on its current device."""
    m = Linear(16, 8, params_dtype=torch.float32, device="cuda")
    weight_before = m.weight.detach().clone()
    m.reset_parameters(defer_init=True)
    # Deferred: parameter is untouched (same values, same device)
    assert torch.equal(weight_before, m.weight.detach())
    assert m.weight.device.type == "cuda"
