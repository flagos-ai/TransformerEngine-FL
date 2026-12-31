# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/jit.py.

These tests cover the JIT-fused elementwise helpers with independent
references (tanh-GELU and its gradient, L2 normalization forward and
backward, bias-dropout-add), the AMP-disabling wrappers' bias/no-bias
branches, and the warmup helpers across dtypes.
"""

import pytest
import torch

from transformer_engine import te_device_type

from transformer_engine.pytorch import jit


def _ref_gelu(x):
    return x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))


def _ref_dgelu(grad_out, x):
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    ff = 0.5 * x * ((1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)) + 0.5 * (
        1 + tanh_out
    )
    return ff * grad_out


def _ref_l2norm(x, eps):
    return (x.float() / torch.sqrt(x.float().pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


# ---------------------------------------------------------------------------
# bias_gelu / gelu (forward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_jit_bias_gelu_fused(dtype):
    torch.manual_seed(42)
    inp = torch.randn(8, 64, dtype=dtype, device=te_device_type())
    bias = torch.randn(64, dtype=dtype, device=te_device_type())
    out = jit.bias_gelu_fused(inp, bias)
    assert torch.allclose(out.float(), _ref_gelu(inp.float() + bias.float()), rtol=2e-2, atol=2e-2)


def test_jit_bias_gelu_fused_no_bias():
    """Empty/None bias falls back to the plain gelu variant."""
    torch.manual_seed(42)
    inp = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    empty = torch.Tensor().to(device=te_device_type())
    out = jit.bias_gelu_fused(inp, empty)
    assert torch.allclose(out, _ref_gelu(inp), rtol=1e-5, atol=1e-5)


def test_jit_gelu_fused():
    torch.manual_seed(42)
    inp = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    out = jit.bias_gelu_fused(inp, None)
    assert torch.allclose(out, _ref_gelu(inp), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# bgrad / dgelu (backward)
# ---------------------------------------------------------------------------


def test_jit_bgrad_dgelu_fused():
    torch.manual_seed(42)
    grad_out = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    inp = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    bias = torch.randn(64, dtype=torch.float32, device=te_device_type())

    bgrad, dgelu = jit.bgrad_dgelu_fused(grad_out, inp, bias)

    ref_dgelu = _ref_dgelu(grad_out, inp + bias)
    assert torch.allclose(dgelu, ref_dgelu, rtol=1e-4, atol=1e-4)
    assert torch.allclose(bgrad, ref_dgelu.sum(dim=0), rtol=1e-4, atol=1e-4)


def test_jit_bgrad_dgelu_fused_no_bias():
    """Empty bias returns (None, dgelu)."""
    torch.manual_seed(42)
    grad_out = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    inp = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    empty = torch.Tensor().to(device=te_device_type())

    bgrad, dgelu = jit.bgrad_dgelu_fused(grad_out, inp, empty)

    assert bgrad is None
    assert torch.allclose(dgelu, _ref_dgelu(grad_out, inp), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# L2 normalization (forward / training fwd / backward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_jit_l2normalization_fused(dtype):
    torch.manual_seed(42)
    x = torch.randn(8, 64, dtype=dtype, device=te_device_type())
    eps = 1e-6
    out = jit.l2normalization_fused(x, eps)
    assert torch.allclose(out.float(), _ref_l2norm(x, eps).float(), rtol=2e-2, atol=2e-2)


def test_jit_l2normalization_fwd_fused():
    torch.manual_seed(42)
    x = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    eps = 1e-6
    y, rsqrt_norm = jit.l2normalization_fwd_fused(x, eps)
    assert torch.allclose(y, _ref_l2norm(x, eps), rtol=1e-5, atol=1e-5)
    ref_rs = torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)
    assert torch.allclose(rsqrt_norm, ref_rs, rtol=1e-5, atol=1e-5)


def test_jit_l2normalization_backward_fused():
    """L2-norm backward matches autograd through the reference forward."""
    torch.manual_seed(42)
    x = torch.randn(8, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    grad_out = torch.randn(8, 64, dtype=torch.float32, device=te_device_type())
    eps = 1e-6

    # reference via autograd
    x_ref = x.detach().clone().requires_grad_(True)
    (_ref_l2norm(x_ref, eps)).backward(grad_out)

    _, rsqrt_norm = jit.l2normalization_fwd_fused(x.detach(), eps)
    dx = jit.l2normalization_backward_fused(grad_out, x.detach(), rsqrt_norm, eps)
    assert torch.allclose(dx, x_ref.grad, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# bias_dropout_add family
# ---------------------------------------------------------------------------


def test_jit_bias_dropout_add_reference():
    """Unfused reference: dropout(x + bias) + residual with prob=0."""
    torch.manual_seed(42)
    x = torch.randn(4, 32, dtype=torch.float32, device=te_device_type())
    bias = torch.randn(32, dtype=torch.float32, device=te_device_type())
    residual = torch.randn(4, 32, dtype=torch.float32, device=te_device_type())

    out_train = jit.bias_dropout_add(x, bias, residual, 0.0, True)
    ref = residual + (x + bias)
    assert torch.allclose(out_train, ref, rtol=1e-6, atol=1e-6)

    out_inf = jit.bias_dropout_add(x, bias, residual, 0.0, False)
    assert torch.allclose(out_inf, ref, rtol=1e-6, atol=1e-6)


def test_jit_get_bias_dropout_add_dispatch():
    fn_train = jit.get_bias_dropout_add(True)
    fn_inf = jit.get_bias_dropout_add(False)
    torch.manual_seed(42)
    x = torch.randn(4, 32, dtype=torch.float32, device=te_device_type())
    bias = torch.zeros(32, dtype=torch.float32, device=te_device_type())
    residual = torch.zeros_like(x)
    torch.manual_seed(7)
    a = fn_train(x, bias, residual, 0.0)
    torch.manual_seed(7)
    b = fn_inf(x, bias, residual, 0.0)
    assert torch.allclose(a, b)  # p=0: train and inference identical


def test_jit_bias_dropout_add_fused_train():
    """Fused train path applies dropout: p=0.5 zeroes ~half of (x+bias)
    positions and scales the kept ones by 1/(1-p)=2."""
    torch.manual_seed(42)
    x = torch.randn(64, 128, dtype=torch.float32, device=te_device_type())
    bias = torch.randn(128, dtype=torch.float32, device=te_device_type())
    residual = torch.randn(64, 128, dtype=torch.float32, device=te_device_type())

    out = jit.bias_dropout_add_fused_train(x, bias, residual, 0.5)
    dropped = (x + bias).abs() > 1e-3  # positions where input is nonzero
    zeroed = dropped & ((out - residual).abs() < 1e-4)
    # ~half of the meaningful positions were dropped
    assert 0.2 < zeroed.float().sum() / dropped.float().sum() < 0.8
    # kept positions are scaled by 2
    kept = dropped & ~zeroed
    if kept.any():
        ref_kept = residual[kept] + 2 * (x + bias)[kept]
        assert torch.allclose(out[kept], ref_kept, rtol=1e-4, atol=1e-4)


def test_jit_bias_dropout_add_fused_inference():
    torch.manual_seed(42)
    x = torch.randn(8, 32, dtype=torch.float32, device=te_device_type())
    bias = torch.randn(32, dtype=torch.float32, device=te_device_type())
    residual = torch.randn(8, 32, dtype=torch.float32, device=te_device_type())

    out = jit.bias_dropout_add_fused_inference(x, bias, residual, 0.5)
    ref = residual + (x + bias)  # inference: no dropout
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# warmup helpers (compile paths, rng state preserved)
# ---------------------------------------------------------------------------


# The product warmup helpers hardcode torch.cuda.get_rng_state() /
# set_rng_state(), which raise on platforms built without CUDA support
# (e.g. MUSA: "Torch not compiled with CUDA enabled"). Skip until jit.py
# switches to te_platform().
def _cuda_rng_available():
    try:
        torch.cuda.get_rng_state()
        return True
    except Exception:
        return False


_warmup_skip = pytest.mark.skipif(
    not _cuda_rng_available(),
    reason="jit.warmup_* uses torch.cuda RNG, unavailable without CUDA support",
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@_warmup_skip
def test_jit_warmup_bias_dropout_add(dtype):
    state_before = torch.cuda.get_rng_state()
    jit.warmup_jit_bias_dropout_add(64, dtype, 8, 2)
    assert torch.equal(state_before, torch.cuda.get_rng_state())


@_warmup_skip
def test_jit_warmup_bias_dropout_add_all_dtypes():
    state_before = torch.cuda.get_rng_state()
    jit.warmup_jit_bias_dropout_add_all_dtypes(64, 8, 2)
    assert torch.equal(state_before, torch.cuda.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@_warmup_skip
def test_jit_warmup_bias_gelu(dtype):
    state_before = torch.cuda.get_rng_state()
    jit.warmup_jit_bias_gelu(64, dtype, 8, 2)
    assert torch.equal(state_before, torch.cuda.get_rng_state())


@_warmup_skip
def test_jit_warmup_bias_gelu_all_dtypes():
    state_before = torch.cuda.get_rng_state()
    jit.warmup_jit_bias_gelu_all_dtypes(64, 8, 2)
    assert torch.equal(state_before, torch.cuda.get_rng_state())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@_warmup_skip
def test_jit_warmup_l2normalization(dtype):
    state_before = torch.cuda.get_rng_state()
    jit.warmup_jit_l2normalization(64, dtype, 8, 2)
    assert torch.equal(state_before, torch.cuda.get_rng_state())


@_warmup_skip
def test_jit_warmup_l2normalization_all_dtypes():
    state_before = torch.cuda.get_rng_state()
    jit.warmup_jit_l2normalization_all_dtypes(64, 8, 2)
    assert torch.equal(state_before, torch.cuda.get_rng_state())


def test_jit_set_fusion_options():
    # No crash on current torch (>= 2.2 is a pass-through branch)
    jit.set_jit_fusion_options()


# ---------------------------------------------------------------------------
# lazy_compile decorator
# ---------------------------------------------------------------------------


def test_jit_lazy_compile_defers_and_runs():
    """lazy_compile wraps a function; compilation happens on first call."""

    calls = []

    @jit.lazy_compile
    def add_one(x):
        calls.append(1)
        return x + 1

    out = add_one(torch.ones(4, device=te_device_type()))
    assert torch.equal(out, torch.full((4,), 2.0, device=te_device_type()))
    # wrapper is invoked (whether torch.compile kicks in is env-dependent)
    assert len(calls) >= 1
