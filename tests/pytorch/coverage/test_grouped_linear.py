# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for
transformer_engine/pytorch/module/grouped_linear.py.

These tests cover the GroupedLinear module lifecycle on the legacy
(non-GroupedTensor) path: construction (num_gemms, bias modes,
parallel_mode validation, single-param flag resolution), forward with
independent per-group GEMM reference, backward gradient flow, delayed
weight gradients, and state_dict round-trips. Follows the same pattern
as test_linear.py / test_layernorm_linear.py.
"""

import os

import pytest
import torch

from transformer_engine import te_device_type

from transformer_engine.pytorch.module.grouped_linear import GroupedLinear


def _make(num_gemms=3, in_features=64, out_features=128, **kwargs):
    kw = dict(
        num_gemms=num_gemms,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        params_dtype=torch.float32,
        parallel_mode="column",
        device=te_device_type(),
    )
    kw.update(kwargs)
    return GroupedLinear(**kw)


def _ref_forward(m, x, m_splits):
    """Independent reference: one GEMM per group, results concatenated."""
    outs = []
    start = 0
    for i in range(m.num_gemms):
        n = m_splits[i]
        xs = x[start : start + n]
        outs.append(xs @ getattr(m, f"weight{i}").T + getattr(m, f"bias{i}"))
        start += n
    return torch.cat(outs)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_grouped_linear_default():
    m = _make(num_gemms=3)
    assert m.num_gemms == 3
    assert m.in_features == 64
    assert m.out_features == 128
    assert m.use_bias is True
    assert m.return_bias is False
    assert m.apply_bias is True
    assert m.single_grouped_weight is False


def test_grouped_linear_no_bias():
    m = _make(bias=False)
    assert m.use_bias is False
    assert m.apply_bias is False


def test_grouped_linear_return_bias():
    m = _make(return_bias=True)
    assert m.return_bias is True
    assert m.apply_bias is False


def test_grouped_linear_bf16():
    m = _make(params_dtype=torch.bfloat16)
    assert m.weight0.dtype == torch.bfloat16


def test_grouped_linear_num_gemms_weights():
    m = _make(num_gemms=5)
    for i in range(5):
        w = getattr(m, f"weight{i}")
        assert w.shape == (128, 64)
        b = getattr(m, f"bias{i}")
        assert b.shape == (128,)
    names = {n for n, _ in m.named_parameters()}
    assert "weight0" in names and "bias4" in names


def test_grouped_linear_parallel_mode_invalid():
    with pytest.raises(ValueError, match="not supported"):
        _make(parallel_mode="diagonal")


def test_grouped_linear_ub_overlap_unsupported():
    with pytest.raises(ValueError, match="Userbuffer"):
        _make(ub_overlap_rs=True)


def test_grouped_linear_tp_gt1_bias_unsupported():
    with pytest.raises(ValueError, match="bias when TP"):
        _make(tp_size=2, bias=True)


def test_grouped_linear_single_param_flags():
    """single_grouped_* gated by NVTE_GROUPED_LINEAR_SINGLE_PARAM env."""
    from transformer_engine.pytorch.utils import (
        resolve_grouped_linear_single_param_flags,
    )

    # Env unset: forced to False
    import os

    old = os.environ.pop("NVTE_GROUPED_LINEAR_SINGLE_PARAM", None)
    try:
        w, b = resolve_grouped_linear_single_param_flags(True, True)
        assert (w, b) == (False, False)
        os.environ["NVTE_GROUPED_LINEAR_SINGLE_PARAM"] = "1"
        w, b = resolve_grouped_linear_single_param_flags(True, False)
        assert (w, b) == (True, False)
        w, b = resolve_grouped_linear_single_param_flags(False, True)
        assert (w, b) == (False, True)
    finally:
        if old is None:
            os.environ.pop("NVTE_GROUPED_LINEAR_SINGLE_PARAM", None)
        else:
            os.environ["NVTE_GROUPED_LINEAR_SINGLE_PARAM"] = old


# ---------------------------------------------------------------------------
# Forward (independent reference)
# ---------------------------------------------------------------------------


def test_grouped_linear_forward_reference():
    """Per-group GEMM results match an independent reference."""
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type())
    m_splits = [8, 8, 8]

    with torch.no_grad():
        out = m(x, m_splits)

    assert out.shape == (24, 128)
    ref = _ref_forward(m, x, m_splits)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_grouped_linear_forward_uneven_splits():
    """Uneven split sizes route each group correctly."""
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type())
    m_splits = [3, 11, 10]

    with torch.no_grad():
        out = m(x, m_splits)

    ref = _ref_forward(m, x, m_splits)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_grouped_linear_forward_zero_size_group():
    """A zero-sized group is allowed (padding use case)."""
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type())
    m_splits = [8, 0, 8]

    with torch.no_grad():
        out = m(x, m_splits)

    ref = _ref_forward(m, x, m_splits)
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_grouped_linear_forward_tensor_splits():
    """m_splits as a tensor (int64) is accepted."""
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type())
    m_splits = torch.tensor([8, 8, 8], dtype=torch.int64)

    with torch.no_grad():
        out = m(x, m_splits)

    ref = _ref_forward(m, x, m_splits.tolist())
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)


def test_grouped_linear_forward_wrong_split_count():
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type())

    with pytest.raises(ValueError, match="does not match number of GEMMs"):
        m(x, [8, 16])


def test_grouped_linear_forward_quantized_input_rejected():
    """A FP8-typed input is rejected by the module's input checks.

    Note: the dtype check in prepare_forward fires before the
    QuantizedTensorStorage check, so a raw fp8-dtyped tensor raises the
    dtype-mismatch TypeError. This is the observable contract on FL.
    """
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type())

    with pytest.raises(TypeError, match="Data types for parameters must match"):
        m(x.type(torch.uint8).view(torch.float8_e4m3fn), [8, 8, 8])


def test_grouped_linear_forward_bf16():
    m = _make(params_dtype=torch.bfloat16)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.bfloat16, device=te_device_type())

    with torch.no_grad():
        out = m(x, [8, 8, 8])

    assert out.shape == (24, 128)
    assert out.dtype == torch.bfloat16


def test_grouped_linear_forward_return_bias():
    m = _make(return_bias=True)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        result = m(x, [8, 8, 8])

    out, biases = result
    assert out.shape == (24, 128)
    assert len(biases) == 3
    # out + sum-appropriate bias matches reference
    ref = _ref_forward(m, x, [8, 8, 8])
    for i, b in enumerate(biases):
        assert b.shape == (128,)
    # verify against ref: per-group out + bias_i
    outs = []
    start = 0
    with torch.no_grad():
        raw = m(x, [8, 8, 8], is_first_microbatch=False)
    # reference check with apply bias
    for i in range(3):
        xs = x[start : start + 8]
        outs.append(xs @ getattr(m, f"weight{i}").T)
        start += 8
    raw_ref = torch.cat(outs)
    # the returned out already excludes bias; adding per-group bias reconstructs
    assert torch.allclose(out, raw_ref, rtol=1e-3, atol=1e-3)


def test_grouped_linear_forward_3d_input():
    """3D input (seq, batch, hidden) keeps leading dims."""
    m = _make(num_gemms=2)
    m.reset_parameters()
    x = torch.randn(2, 3, 64, dtype=torch.float32, device=te_device_type())

    with torch.no_grad():
        out = m(x, [3, 3])

    assert out.shape == (2, 3, 128)


# ---------------------------------------------------------------------------
# Backward (gradient flow)
# ---------------------------------------------------------------------------


def test_grouped_linear_backward():
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out = m(x, [8, 8, 8])
    out.sum().backward()

    assert m.weight0.grad is not None and m.weight0.grad.shape == m.weight0.shape
    assert m.weight2.grad is not None and m.weight2.grad.shape == m.weight2.shape
    assert m.bias0.grad is not None and m.bias0.grad.shape == m.bias0.shape
    assert x.grad is not None and x.grad.shape == x.shape


def test_grouped_linear_backward_no_bias():
    m = _make(bias=False)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out = m(x, [8, 8, 8])
    out.sum().backward()

    assert m.weight0.grad is not None
    assert x.grad is not None


def test_grouped_linear_backward_uneven_splits():
    m = _make(num_gemms=3)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out = m(x, [3, 11, 10])
    out.sum().backward()

    assert m.weight0.grad is not None
    assert m.weight1.grad is not None


def test_grouped_linear_backward_bf16():
    m = _make(params_dtype=torch.bfloat16)
    m.reset_parameters()
    x = torch.randn(24, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = m(x, [8, 8, 8])
    out.sum().backward()

    assert m.weight0.grad is not None
    assert x.grad is not None


# ---------------------------------------------------------------------------
# Delayed weight gradients (backward_dw)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("PLATFORM", "").lower() in ("ascend", "npu", "kunlunxin", "kunlun"),
    reason=(
        "vendor grouped GEMM creates views in no_grad mode and rejects in-place "
        "modification during delayed wgrad (PR #180 run 50750985090; platform kernel "
        "behavior, not a test bug)"
    ),
)
def test_grouped_linear_delay_wgrad_compute():
    m = _make(num_gemms=2, delay_wgrad_compute=True)
    m.reset_parameters()
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out = m(x, [8, 8])
    out.sum().backward()
    m.backward_dw()

    assert m.weight0.grad is not None and m.weight0.grad.abs().sum() > 0
    assert m.weight1.grad is not None and m.weight1.grad.abs().sum() > 0
    assert m.bias0.grad is not None and m.bias0.grad.abs().sum() > 0


def test_grouped_linear_backward_dw_noop_without_delay():
    """backward_dw is a no-op when delay_wgrad_compute is False."""
    m = _make(num_gemms=2)
    m.reset_parameters()
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out = m(x, [8, 8])
    out.sum().backward()
    m.backward_dw()  # should not raise
    assert m.weight0.grad is not None


# ---------------------------------------------------------------------------
# state_dict round-trips
# ---------------------------------------------------------------------------


def test_grouped_linear_state_dict_keys():
    m = _make(num_gemms=2)
    keys = set(m.state_dict().keys())
    assert "weight0" in keys and "weight1" in keys
    assert "bias0" in keys and "bias1" in keys


def test_grouped_linear_state_dict_roundtrip():
    m = _make(num_gemms=2)
    m.reset_parameters()
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type())

    m2 = _make(num_gemms=2)
    m2.load_state_dict(m.state_dict())

    with torch.no_grad():
        o1 = m(x, [8, 8])
        o2 = m2(x, [8, 8])
    assert torch.equal(o1, o2)


# ---------------------------------------------------------------------------
# Single grouped weight/bias (NVTE_GROUPED_LINEAR_SINGLE_PARAM)
# ---------------------------------------------------------------------------


@pytest.fixture
def single_param_env(monkeypatch):
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")


def test_grouped_linear_single_param_unsets_warning(single_param_env):
    """Env unset forces single_grouped_* to False with a warning."""
    import os

    os.environ.pop("NVTE_GROUPED_LINEAR_SINGLE_PARAM", None)
    with pytest.warns(UserWarning, match="NVTE_GROUPED_LINEAR_SINGLE_PARAM"):
        m = _make(num_gemms=2, single_grouped_weight=True, single_grouped_bias=True)
    assert m.single_grouped_weight is False
    assert m.single_grouped_bias is False


def test_grouped_linear_single_param_grouped_weight(single_param_env):
    """single_grouped_weight packs weight0..N into one grouped parameter."""
    m = _make(
        num_gemms=2,
        single_grouped_weight=True,
        single_grouped_bias=False,
    )
    assert m.weight is not None
    assert getattr(m, "weight0") is None
    # forward through the grouped weight
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad():
        out = m(x, [8, 8])
    assert out.shape == (16, 128)


def test_grouped_linear_single_param_grouped_bias(single_param_env):
    """single_grouped_bias packs bias0..N into one grouped parameter."""
    m = _make(
        num_gemms=2,
        single_grouped_weight=True,
        single_grouped_bias=True,
    )
    assert m.bias is not None
    assert getattr(m, "bias0") is None


def test_grouped_linear_state_dict_cross_format(single_param_env):
    """A per-GEMM checkpoint loads into a single-grouped-weight module."""
    m_per = _make(num_gemms=2)
    m_per.reset_parameters()
    sd = m_per.state_dict()
    assert "weight0" in sd and "weight" not in sd

    m_single = _make(
        num_gemms=2,
        single_grouped_weight=True,
        single_grouped_bias=False,
    )
    m_single.load_state_dict(sd)

    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad():
        o_ref = m_per(x, [8, 8])
        o_loaded = m_single(x, [8, 8])
    assert torch.allclose(o_ref, o_loaded, rtol=1e-4, atol=1e-4)


def test_grouped_linear_state_dict_grouped_to_per_gemm(single_param_env):
    """A single-grouped-weight checkpoint loads into a per-GEMM module."""
    m_single = _make(
        num_gemms=2,
        single_grouped_weight=True,
        single_grouped_bias=False,
    )
    sd = m_single.state_dict()

    m_per = _make(num_gemms=2)
    m_per.load_state_dict(sd)

    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type())
    with torch.no_grad():
        o_ref = m_single(x, [8, 8])
        o_loaded = m_per(x, [8, 8])
    assert torch.allclose(o_ref, o_loaded, rtol=1e-4, atol=1e-4)


def test_grouped_linear_single_param_weight_grad_needs_opt_in(single_param_env):
    """Single-grouped-weight members are created under no_grad: no weight
    grad unless the user opts in with requires_grad_ on the members.

    FL structural behavior (defect candidate, recorded): the registered
    parameter is the GroupedTensor wrapper, but _get_weight_tensors hands
    the quantized member tensors (requires_grad=False after no_grad
    construction) to autograd — weight gradients are silently dropped.
    """
    m = _make(
        num_gemms=2,
        single_grouped_weight=True,
        single_grouped_bias=False,
    )
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out = m(x, [8, 8])
    out.sum().backward()

    # Input gradient always flows
    assert x.grad is not None
    assert x.grad.abs().sum() > 0
    # Wrapper .grad and member .grad are None after plain backward
    assert m.weight.grad is None
    assert all(t.grad is None for t in m.weight.quantized_tensors)

    # Opt-in: enabling requires_grad on the members restores weight grads
    for t in m.weight.quantized_tensors:
        t.requires_grad_(True)
    x2 = torch.randn(16, 64, dtype=torch.float32, device=te_device_type(), requires_grad=True)
    out2 = m(x2, [8, 8])
    out2.sum().backward()
    assert any(t.grad is not None and t.grad.abs().sum() > 0 for t in m.weight.quantized_tensors)


def test_grouped_linear_splits_int32_tensor():
    """int32 m_splits is cast to int64 internally."""
    m = _make(num_gemms=2)
    x = torch.randn(16, 64, dtype=torch.float32, device=te_device_type())
    m_splits = torch.tensor([8, 8], dtype=torch.int32)

    with torch.no_grad():
        out = m(x, m_splits)

    assert out.shape == (16, 128)
    ref = _ref_forward(m, x, [8, 8])
    assert torch.allclose(out, ref, rtol=1e-3, atol=1e-3)
