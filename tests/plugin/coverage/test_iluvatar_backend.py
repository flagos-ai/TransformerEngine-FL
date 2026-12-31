# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the Iluvatar BI vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/iluvatar/).

Mirrors test_cuda_backend.py: IluvatarBackend initialization and availability
paths (including the VendorTECompat wrapper), the attention-backend adapter,
the activation/softmax/amax/multi-tensor/THD-context-parallel wrappers that
the installed IXTE 5.0.0 vendor extension actually exposes, and the
register_ops registration structure (both its static shape and a live
register_builtins() pass into an OpRegistry).

Iluvatar BI-platform only: skip on every other backend. The PLATFORM check
matches the CI set_env.sh contract and is conservative (unset PLATFORM skips).
"""

import os

import pytest
import torch
import torch.nn.functional as F

from transformer_engine.plugin.core.backends.vendor.iluvatar.iluvatar import (
    IluvatarBackend,
)

try:
    import transformer_engine.plugin.core.backends.vendor.iluvatar.register_ops as vendor_register
except ImportError:
    vendor_register = None


# Iluvatar BI device guard: this file only runs where iluvatar devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        platform = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        return platform == "iluvatar"
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Iluvatar BI backend tests require the iluvatar platform"
)


_backend = IluvatarBackend()


def _bf16(rows, cols=64):
    return torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")


def _close(actual, expected, atol=1e-2, rtol=1e-2):
    torch.testing.assert_close(actual.float(), expected.float(), atol=atol, rtol=rtol)


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available():
    assert IluvatarBackend.check_available() is True


def test_backend_availability():
    backend = IluvatarBackend()
    assert backend.is_available() is True


def test_backend_te_interface():
    """The backend exposes the FL plugin interface methods."""
    backend = IluvatarBackend()
    for attr in ("get_attention_backend", "is_available"):
        assert hasattr(backend, attr)
        assert callable(getattr(backend, attr))
    assert callable(IluvatarBackend.check_available)


def test_backend_get_tex():
    """_get_tex returns the ABI-compat wrapper around ixte_torch, cached."""
    backend = IluvatarBackend()
    tex = backend._get_tex()
    assert tex is not None
    # The installed IXTE extension exposes these activation bindings.
    for attr in ("gelu", "swiglu", "dgelu", "dswiglu"):
        assert hasattr(tex, attr)
    assert backend._get_tex() is tex


# ---------------------------------------------------------------------------
# Attention backend adapter
# ---------------------------------------------------------------------------


def test_get_attention_backend_defaults(monkeypatch):
    """With the CI defaults (Flash/Fused off, Unfused on) only unfused runs."""
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    result = _backend.get_attention_backend()
    assert len(result) == 6
    use_flash, flash_backend, use_fused, fused_backend, use_unfused, available = result
    assert use_flash == 0 and flash_backend is None
    assert use_fused == 0
    assert use_unfused == 1
    from transformer_engine.plugin.core.ops import NVTE_Fused_Attn_Backend

    assert fused_backend == NVTE_Fused_Attn_Backend.NVTE_No_Backend
    assert available == [0, 0, 1]


def test_get_attention_backend_all_enabled(monkeypatch):
    """Flash enables with version 2.6.0; fused stays NVTE_No_Backend."""
    from packaging.version import Version

    from transformer_engine.plugin.core.ops import NVTE_Fused_Attn_Backend

    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    result = _backend.get_attention_backend()
    use_flash, flash_backend, use_fused, fused_backend, use_unfused, available = result
    assert use_flash == 1
    assert flash_backend == Version("2.6.0")
    assert use_fused == 1
    assert fused_backend == NVTE_Fused_Attn_Backend.NVTE_No_Backend
    assert use_unfused == 1
    assert available == [1, 1, 1]


def test_get_attention_backend_all_disabled(monkeypatch):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    result = _backend.get_attention_backend()
    use_flash, flash_backend, use_fused, fused_backend, use_unfused, available = result
    assert use_flash == 0 and flash_backend is None
    assert use_fused == 0
    assert use_unfused == 0
    assert available == [0, 0, 0]


# ---------------------------------------------------------------------------
# Activation wrappers (real Iluvatar kernels; only IXTE-supported bindings)
# ---------------------------------------------------------------------------


def test_activation_gelu():
    inp = _bf16(4, 64)
    out = _backend.gelu(inp, None)
    assert out.shape == inp.shape
    assert out.dtype == inp.dtype
    # Vendor gelu matches the tanh approximation in reference.torch.
    ref = F.gelu(inp, approximate="tanh")
    _close(out, ref, atol=0.02, rtol=0.02)


def test_activation_swiglu():
    inp = _bf16(2, 128)
    out = _backend.swiglu(inp, None)
    assert out.shape[-1] == inp.shape[-1] // 2
    assert out.dtype == inp.dtype
    a, b = inp.float().chunk(2, dim=-1)
    ref = (F.silu(a) * b).to(inp.dtype)
    _close(out, ref, atol=0.03, rtol=0.02)


def test_activation_dgelu():
    grad = _bf16(4, 64)
    inp = _bf16(4, 64)
    out = _backend.dgelu(grad, inp, None)
    assert out.shape == inp.shape
    assert out.dtype == inp.dtype
    x = inp.detach().clone().requires_grad_(True)
    y = F.gelu(x, approximate="tanh")
    y.backward(grad)
    _close(out, x.grad, atol=0.03, rtol=0.02)


def test_activation_dswiglu():
    inp = _bf16(2, 128)
    grad = _bf16(2, 64)
    out = _backend.dswiglu(grad, inp, None)
    assert out.shape == inp.shape
    assert out.dtype == inp.dtype
    a, b = inp.detach().float().chunk(2, dim=-1)
    a = a.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    y = F.silu(a) * b
    y.backward(grad.float())
    ref = torch.cat([a.grad, b.grad], dim=-1)
    _close(out, ref, atol=0.06, rtol=0.03)


# ---------------------------------------------------------------------------
# Softmax wrappers (real Iluvatar kernels)
# ---------------------------------------------------------------------------


def _softmax_ref_bwd(grad, softmax_out, scale):
    g = grad.float()
    y = softmax_out.float()
    return (y * (g - (y * g).sum(dim=-1, keepdim=True)) * scale).to(grad.dtype)


def test_scaled_softmax_forward():
    inp = torch.randn(2, 4, 64, 64, dtype=torch.bfloat16, device="cuda")
    scale = 0.5
    out = _backend.scaled_softmax_forward(inp, scale)
    assert out.shape == inp.shape
    assert out.dtype == inp.dtype
    ref = F.softmax(inp.float() * scale, dim=-1)
    _close(out, ref, atol=1e-2, rtol=1e-2)


def test_scaled_softmax_backward():
    inp = torch.randn(2, 4, 64, 64, dtype=torch.bfloat16, device="cuda")
    scale = 0.5
    out = _backend.scaled_softmax_forward(inp, scale)
    grad = torch.randn_like(inp)
    expected = _softmax_ref_bwd(grad, out, scale)
    result = _backend.scaled_softmax_backward(grad, out, scale)
    # The vendor binding produces the gradient in place (same contract as CUDA).
    assert result.data_ptr() == grad.data_ptr()
    _close(result, expected, atol=1e-2, rtol=1e-2)


def test_scaled_masked_softmax_forward():
    inp = torch.randn(2, 4, 64, 64, dtype=torch.bfloat16, device="cuda")
    mask = torch.zeros(2, 1, 64, 64, dtype=torch.bool, device="cuda")
    mask[..., :, 32:] = True
    scale = 0.5
    out = _backend.scaled_masked_softmax_forward(inp, mask, scale)
    assert out.shape == inp.shape
    assert out.dtype == inp.dtype
    ref = F.softmax((inp.float() * scale).masked_fill(mask, -10000.0), dim=-1)
    _close(out, ref, atol=1e-2, rtol=1e-2)


def test_scaled_masked_softmax_backward():
    inp = torch.randn(2, 4, 64, 64, dtype=torch.bfloat16, device="cuda")
    mask = torch.zeros(2, 1, 64, 64, dtype=torch.bool, device="cuda")
    mask[..., :, 32:] = True
    scale = 0.5
    out = _backend.scaled_masked_softmax_forward(inp, mask, scale)
    grad = torch.randn_like(inp)
    expected = _softmax_ref_bwd(grad, out, scale)
    result = _backend.scaled_masked_softmax_backward(grad, out, scale)
    assert result.data_ptr() == grad.data_ptr()
    _close(result, expected, atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# Amax / quantization metadata / unsupported-feature wrappers
# ---------------------------------------------------------------------------


def test_compute_amax():
    inp = torch.tensor([[1.0, -3.0], [2.0, 0.5]], dtype=torch.float32, device="cuda")
    amax = torch.zeros(1, dtype=torch.float32, device="cuda")
    _backend.compute_amax(inp, amax)
    assert amax.item() == pytest.approx(3.0)


def test_fp8_block_scaling_compute_partial_amax():
    # The vendor kernel accepts block_len == 128 only and a 2D amax tensor.
    inp = torch.randn(4, 128, dtype=torch.float32, device="cuda")
    amax = torch.zeros(1, 1, dtype=torch.float32, device="cuda")
    _backend.fp8_block_scaling_compute_partial_amax(inp, amax, 4, 128, 0, 128)
    assert amax.item() == pytest.approx(inp.abs().max().item(), rel=1e-4)


def test_create_fp8_tensor_meta():
    meta = _backend.create_fp8_tensor_meta()
    assert type(meta).__name__ == "FP8TensorMeta"
    for attr in ("amax_history", "scale", "scale_inv"):
        assert hasattr(meta, attr)


def test_get_flash_attention_class_not_implemented():
    with pytest.raises(NotImplementedError):
        _backend.get_flash_attention_class()


def test_comm_overlap_rejects_cublasmp():
    with pytest.raises(NotImplementedError):
        _backend.create_comm_overlap([16, 16], torch.bfloat16, None, 1, use_cublasmp=True)
    with pytest.raises(NotImplementedError):
        _backend.create_comm_overlap_p2p([16, 16], torch.bfloat16, None, 1, None, use_cublasmp=True)


# ---------------------------------------------------------------------------
# THD / context-parallel helper wrappers
# ---------------------------------------------------------------------------


def test_thd_read_half_tensor():
    # Two packed sequences of 4 tokens each: half 0 is the first two tokens of
    # every sequence, half 1 the last two.
    inp = torch.arange(8 * 2 * 4, dtype=torch.float32, device="cuda").reshape(8, 2, 4)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
    half0 = _backend.thd_read_half_tensor(inp, cu, 0)
    half1 = _backend.thd_read_half_tensor(inp, cu, 1)
    assert half0.shape == (4, 2, 4)
    torch.testing.assert_close(half0, inp[[0, 1, 4, 5]])
    torch.testing.assert_close(half1, inp[[2, 3, 6, 7]])


def test_thd_second_half_lse_correction():
    cu = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
    lse = torch.randn(2, 2, 8, dtype=torch.float32, device="cuda")
    per_step = torch.randn(2, 2, 4, dtype=torch.float32, device="cuda")
    before = lse.clone()
    _backend.thd_second_half_lse_correction(lse, per_step, cu, False)
    torch.testing.assert_close(lse[..., :4], before[..., :4])
    expected_second = torch.logaddexp(before[..., 4:], per_step)
    torch.testing.assert_close(lse[..., 4:], expected_second)


def test_thd_read_second_half_lse():
    cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    lse = torch.arange(8, dtype=torch.float32, device="cuda").reshape(1, 1, 8)
    out = _backend.thd_read_second_half_lse(lse, cu, False, 4)
    assert out.shape == (1, 1, 4)
    torch.testing.assert_close(out, lse[..., 4:])


def test_thd_out_correction():
    cu = torch.tensor([0, 8, 16], dtype=torch.int32, device="cuda")
    out_per_step = torch.randn(16, 2, 4, dtype=torch.float32, device="cuda")
    lse = torch.randn(2, 2, 8, dtype=torch.float32, device="cuda")
    lse_per_step = torch.randn(2, 2, 8, dtype=torch.float32, device="cuda")
    out = torch.zeros_like(out_per_step)
    _backend.thd_out_correction(out, out_per_step, lse, lse_per_step, cu, False, False)
    expected = out_per_step.clone()
    for batch in range(2):
        for head in range(2):
            for row in range(8):
                token = batch * 8 + row
                expected[token, head] *= torch.exp(
                    lse_per_step[batch, head, row] - lse[batch, head, row]
                )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def _grad_correction_inputs():
    cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    grad = torch.cat(
        [
            torch.full((4, 4, 8), 2.0, device="cuda"),
            torch.full((4, 4, 8), 2.0, device="cuda"),
        ]
    )
    per_step = torch.cat(
        [
            torch.full((4, 4, 8), 3.0, device="cuda"),
            torch.full((4, 4, 8), 7.0, device="cuda"),
        ]
    )
    return cu, grad, per_step


def test_thd_grad_correction_copy_add():
    cu, grad, per_step = _grad_correction_inputs()
    _backend.thd_grad_correction(grad, per_step, cu, "copy", "add")
    # First half is copied from per-step; second half adds per-step onto grad.
    torch.testing.assert_close(grad[:4], torch.full_like(grad[:4], 3.0))
    torch.testing.assert_close(grad[4:], torch.full_like(grad[4:], 9.0))


def test_thd_grad_correction_add_copy():
    cu, grad, per_step = _grad_correction_inputs()
    _backend.thd_grad_correction(grad, per_step, cu, "add", "copy")
    torch.testing.assert_close(grad[:4], torch.full_like(grad[:4], 5.0))
    torch.testing.assert_close(grad[4:], torch.full_like(grad[4:], 7.0))


def test_thd_get_partitioned_indices():
    # Must match the reference implementation in reference/impl/context_parallel.
    cu = torch.tensor([0, 8, 12], dtype=torch.int32, device="cuda")
    rank0 = _backend.thd_get_partitioned_indices(cu, 12, 2, 0)
    rank1 = _backend.thd_get_partitioned_indices(cu, 12, 2, 1)
    assert rank0.dtype == torch.int32
    assert rank0.cpu().tolist() == [0, 1, 6, 7, 8, 11]
    assert rank1.cpu().tolist() == [2, 3, 4, 5, 9, 10]


# ---------------------------------------------------------------------------
# Multi-tensor wrappers
# ---------------------------------------------------------------------------


def test_multi_tensor_scale():
    noop = torch.zeros(1, dtype=torch.int32, device="cuda")
    src = [torch.ones(8, dtype=torch.float32, device="cuda")]
    dst = [torch.zeros(8, dtype=torch.float32, device="cuda")]
    _backend.multi_tensor_scale(8, noop, [src, dst], 3.0)
    torch.testing.assert_close(dst[0], torch.full_like(dst[0], 3.0))
    assert noop.item() == 0


def test_multi_tensor_compute_scale_and_scale_inv():
    noop = torch.zeros(1, dtype=torch.int32, device="cuda")
    amax = [torch.tensor([1.0, 2.0], dtype=torch.float32, device="cuda")]
    scale = [torch.empty_like(amax[0])]
    scale_inv = [torch.empty_like(amax[0])]
    # max_fp8 = 448, force_pow_2_scales=True, epsilon=0.
    _backend.multi_tensor_compute_scale_and_scale_inv(
        16, noop, [amax, scale, scale_inv], 448.0, True, 0.0
    )
    torch.testing.assert_close(
        scale[0], torch.tensor([256.0, 128.0], dtype=torch.float32, device="cuda")
    )
    torch.testing.assert_close(
        scale_inv[0],
        torch.tensor([1.0 / 256.0, 1.0 / 128.0], dtype=torch.float32, device="cuda"),
    )


# ---------------------------------------------------------------------------
# register_ops registration structure (static import, no device needed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(vendor_register is None, reason="register_ops not importable")
def test_register_ops_module_loads():
    """The vendor register_ops module defines OpImpl entries."""
    assert vendor_register is not None
    registered = [name for name in dir(vendor_register) if not name.startswith("_")]
    assert len(registered) > 0


def test_register_ops_counts():
    """The Iluvatar backend registers a substantial op set."""
    import inspect

    assert vendor_register is not None
    src = inspect.getsource(vendor_register)
    count = src.count("op_name=")
    assert count >= 130  # 135 registered ops at the time of writing


def test_register_ops_contains_core_operations():
    """Spot-check that critical ops are in the registration source."""
    import inspect

    assert vendor_register is not None
    src = inspect.getsource(vendor_register)
    for op in [
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "layernorm_fwd",
        "layernorm_bwd",
        "generic_gemm",
        "quantize",
        "dequantize",
        "gelu",
        "swiglu",
        "dgelu",
        "dswiglu",
        "scaled_softmax_forward",
        "scaled_softmax_backward",
        "scaled_masked_softmax_forward",
        "scaled_masked_softmax_backward",
        "fused_attn_fwd",
        "fused_attn_bwd",
        "copy_to_kv_cache",
        "convert_thd_to_bshd",
        "convert_bshd_to_thd",
        "fused_rope_forward",
        "multi_tensor_scale",
        "multi_tensor_adam",
        "dropout_fwd",
    ]:
        assert f'"{op}"' in src or f"'{op}'" in src, f"op {op} not found in register_ops"


def test_register_builtins_registers_all_ops():
    """register_builtins() populates an OpRegistry with vendor.iluvatar impls."""
    from transformer_engine.plugin.core.registry import OpRegistry
    from transformer_engine.plugin.core.types import BackendImplKind

    assert vendor_register is not None
    registry = OpRegistry()
    vendor_register.register_builtins(registry)
    snapshot = registry.snapshot()
    assert len(snapshot.impls_by_op) >= 130
    for op_name, impls in snapshot.impls_by_op.items():
        assert len(impls) == 1, f"unexpected impl count for {op_name}"
        impl = impls[0]
        assert impl.op_name == op_name
        assert impl.impl_id == "vendor.iluvatar"
        assert impl.kind == BackendImplKind.VENDOR
        assert impl.vendor == "Iluvatar"
        assert impl.priority == 100
        assert hasattr(
            IluvatarBackend, impl.fn.__name__
        ), f"fn {impl.fn.__name__} not a backend method"
        assert impl.is_available() is True


def test_register_builtins_skips_when_unavailable(monkeypatch):
    """An unavailable backend registers nothing."""
    from transformer_engine.plugin.core.registry import OpRegistry

    assert vendor_register is not None
    monkeypatch.setattr(IluvatarBackend, "is_available", lambda self: False)
    registry = OpRegistry()
    vendor_register.register_builtins(registry)
    assert registry.snapshot().impls_by_op == {}
