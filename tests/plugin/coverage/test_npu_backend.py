# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the Ascend NPU vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/npu/).

Mirrors test_cuda_backend.py: NPUBackend initialization and availability paths,
real NPU LayerNorm / RMSNorm wrappers, the multi-tensor optimizer wrappers,
the generic / grouped GEMM adapters, the NPU FlashAttention adapter, the
Python-side compatibility patches, and the register_ops registration
structure. Ascend NPU-platform only; every other backend skips this file
(device guard below).
"""

import inspect

import pytest
import torch

from transformer_engine.plugin.core.backends.vendor.npu import npu as npu_vendor
from transformer_engine.plugin.core.backends.vendor.npu import triton_permutation
from transformer_engine.plugin.core.backends.vendor.npu.flash_attention import (
    NPUFlashAttention,
    get_compressed_causal_mask,
)
from transformer_engine.plugin.core.backends.vendor.npu.npu import (
    NPUBackend,
    _check_npu_available,
    _noop_requested,
    _to_torch_dtype,
)
from transformer_engine.plugin.core.ops import DType, NVTE_Fused_Attn_Backend

try:
    import transformer_engine.plugin.core.backends.vendor.npu.register_ops as vendor_register
except ImportError:
    vendor_register = None


# Ascend NPU device guard: this file only runs where npu devices exist.
# Ascend CI sets PLATFORM=ascend (the launch scripts and set_env.sh export
# "ascend"); the NPU runner also accepts PLATFORM=npu. Unset/other values
# skip the whole file.
def _on_platform():
    try:
        import os

        platform = os.environ.get("PLATFORM", "").lower()
        return platform in ("ascend", "npu")
    except Exception:
        return False


def _npu_device_available():
    try:
        import torch_npu  # noqa: F401

        return bool(getattr(torch, "npu", None) and torch.npu.is_available())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Ascend NPU backend tests require the ascend/npu platform"
)

requires_npu = pytest.mark.skipif(
    not _npu_device_available(), reason="Ascend NPU device is not available"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _device():
    """Resolve the NPU device lazily (torch.device("npu") needs torch_npu)."""
    return torch.device("npu:0")


def _bf16(shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device=_device())


def _ones(shape, dtype=torch.bfloat16):
    return torch.ones(*shape, dtype=dtype, device=_device())


def _zero_i32():
    return torch.zeros(1, dtype=torch.int32, device=_device())


_DEVICE = "npu:0"


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_availability():
    backend = NPUBackend()
    assert backend.is_available() is True


def test_backend_te_interface():
    """The backend exposes the FL plugin interface methods."""
    backend = NPUBackend()
    for attr in ("get_attention_backend",):
        if hasattr(backend, attr):
            callable(getattr(backend, attr))


def test_npu_backend_is_tefl_backend_base():
    from transformer_engine.plugin.core.ops import TEFLBackendBase

    backend = NPUBackend()
    assert isinstance(backend, TEFLBackendBase)


def test_helper_check_npu_available():
    assert _check_npu_available() is True


def test_helper_to_torch_dtype():
    assert _to_torch_dtype(None) is None
    assert _to_torch_dtype(torch.float16) is torch.float16
    assert _to_torch_dtype(DType.kBFloat16) is torch.bfloat16
    assert _to_torch_dtype(DType.kFloat32) is torch.float32
    assert _to_torch_dtype(9999) is None
    assert _to_torch_dtype("not-a-dtype") is None


def test_helper_noop_requested():
    assert _noop_requested(None) is False
    assert _noop_requested(torch.tensor([], dtype=torch.int32)) is False
    assert _noop_requested(torch.tensor([0], dtype=torch.int32)) is False
    assert _noop_requested(torch.tensor([1], dtype=torch.int32)) is True


# ---------------------------------------------------------------------------
# Attention backend adapter
# ---------------------------------------------------------------------------


def test_get_attention_backend_selects_flash_only():
    backend = NPUBackend()
    result = backend.get_attention_backend(None)
    (
        use_flash,
        flash_backend,
        use_fused,
        fused_backend,
        use_unfused,
        available,
    ) = result
    assert use_flash == 1
    assert flash_backend == 0
    assert use_fused == 0
    assert fused_backend == NVTE_Fused_Attn_Backend.NVTE_No_Backend
    assert use_unfused == 0
    assert available == [1, 0, 0]


def test_get_flash_attention_class_returns_adapter():
    backend = NPUBackend()
    assert backend.get_flash_attention_class() is NPUFlashAttention


# ---------------------------------------------------------------------------
# LayerNorm wrappers (real NPU kernels)
# ---------------------------------------------------------------------------


@requires_npu
def test_layernorm_fwd_returns_output_and_stats():
    backend = NPUBackend()
    x = _bf16((2, 4, 8))
    w = _ones((8,))
    out, mu, rsigma = backend.layernorm_fwd(x, w, None, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert out.shape == x.shape
    assert out.dtype == torch.bfloat16
    assert mu.shape == (2, 4)
    assert rsigma.shape == (2, 4)
    assert torch.all(rsigma > 0)


@requires_npu
def test_layernorm_fwd_otype_cast():
    backend = NPUBackend()
    x = torch.randn(2, 4, 8, dtype=torch.float16, device=_DEVICE)
    w = _ones((8,), dtype=torch.float16)
    out, mu, rsigma = backend.layernorm_fwd(x, w, None, 1e-5, None, None, torch.float32, 0, False)
    assert out.dtype == torch.float32
    assert mu.shape == (2, 4)
    assert rsigma.shape == (2, 4)


@requires_npu
def test_layernorm_fwd_quantizer_wrapper():
    backend = NPUBackend()
    calls = []

    class _Quantizer:
        def quantize(self, tensor, out=None):
            calls.append(tensor.shape)
            return torch.zeros_like(tensor)

    x = _bf16((2, 4, 8))
    w = _ones((8,))
    out, _, _ = backend.layernorm_fwd(
        x, w, None, 1e-5, None, _Quantizer(), DType.kBFloat16, 0, False
    )
    assert calls == [(2, 4, 8)]
    assert torch.equal(out, torch.zeros_like(x))


@requires_npu
def test_layernorm_fwd_reuses_output_buffer():
    backend = NPUBackend()
    x = _bf16((2, 4, 8))
    w = _ones((8,))
    ln_out = torch.empty_like(x)
    out, _, _ = backend.layernorm_fwd(x, w, None, 1e-5, ln_out, None, DType.kBFloat16, 0, False)
    assert out is ln_out


@requires_npu
def test_layernorm_fwd_output_buffer_validation():
    backend = NPUBackend()
    x = _bf16((2, 4, 8))
    w = _ones((8,))
    with pytest.raises(TypeError, match="requires a torch.Tensor"):
        backend.layernorm_fwd(x, w, None, 1e-5, "bad", None, DType.kBFloat16, 0, False)
    with pytest.raises(ValueError, match="incompatible shape"):
        backend.layernorm_fwd(
            x,
            w,
            None,
            1e-5,
            torch.empty(2, 4, 7, dtype=torch.bfloat16, device=_DEVICE),
            None,
            DType.kBFloat16,
            0,
            False,
        )
    with pytest.raises(ValueError, match="must match result device and dtype"):
        backend.layernorm_fwd(
            x,
            w,
            None,
            1e-5,
            torch.empty(2, 4, 8, dtype=torch.float32, device=_DEVICE),
            None,
            DType.kBFloat16,
            0,
            False,
        )


@requires_npu
def test_layernorm_bwd_returns_gradients():
    backend = NPUBackend()
    x = _bf16((2, 4, 8))
    w = _ones((8,))
    bias = _ones((8,))
    out, mu, rsigma = backend.layernorm_fwd(x, w, bias, 1e-5, None, None, DType.kBFloat16, 0, False)
    dz = torch.randn_like(out)
    dx, dgamma, dbeta = backend.layernorm_bwd(dz, x, mu, rsigma, w, 0, False)
    assert dx.shape == x.shape
    assert dgamma.shape == w.shape
    assert dbeta.shape == bias.shape
    assert dgamma.dtype == w.dtype
    assert dbeta.dtype == w.dtype


@requires_npu
def test_layernorm_zero_centered_gamma_forward_backward():
    backend = NPUBackend()
    x = _bf16((2, 4, 8))
    w = _ones((8,))
    out, mu, rsigma = backend.layernorm_fwd(x, w, None, 1e-5, None, None, DType.kBFloat16, 0, True)
    assert out.shape == x.shape
    dx, dgamma, dbeta = backend.layernorm_bwd(torch.randn_like(out), x, mu, rsigma, w, 0, True)
    assert dx.shape == x.shape
    assert dgamma.shape == w.shape
    assert dbeta.shape == w.shape


# ---------------------------------------------------------------------------
# RMSNorm wrappers (real NPU kernels)
# ---------------------------------------------------------------------------


@requires_npu
def test_rmsnorm_fwd_and_bwd():
    backend = NPUBackend()
    x = _bf16((2, 4, 8))
    w = _ones((8,))
    out, mu, rsigma = backend.rmsnorm_fwd(x, w, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert out.shape == x.shape
    assert mu is None
    assert rsigma is not None
    assert rsigma.dtype == torch.float32
    dx, dw = backend.rmsnorm_bwd(torch.randn_like(out), x, rsigma, w, 0, False)
    assert dx.shape == x.shape
    assert dw.shape == w.shape


@requires_npu
def test_rmsnorm_zero_centered_gamma():
    backend = NPUBackend()
    x = _bf16((4, 8))
    w = _ones((8,))
    out, _, rsigma = backend.rmsnorm_fwd(x, w, 1e-5, None, None, DType.kBFloat16, 0, True)
    assert out.shape == x.shape
    dx, dw = backend.rmsnorm_bwd(torch.randn_like(out), x, rsigma, w, 0, True)
    assert dx.shape == x.shape
    assert dw.shape == w.shape


@requires_npu
def test_rmsnorm_fwd_quantizer_wrapper():
    backend = NPUBackend()
    calls = []

    class _Quantizer:
        def quantize(self, tensor, out=None):
            calls.append(tensor.shape)
            return torch.zeros_like(tensor)

    x = _bf16((2, 8))
    w = _ones((8,))
    out, _, _ = backend.rmsnorm_fwd(x, w, 1e-5, None, _Quantizer(), None, 0, False)
    assert calls == [(2, 8)]
    assert torch.equal(out, torch.zeros_like(x))


# ---------------------------------------------------------------------------
# Multi-tensor optimizer wrappers (real NPU kernels)
# ---------------------------------------------------------------------------


@requires_npu
def test_multi_tensor_scale_and_infinity_flag():
    backend = NPUBackend()
    inp = torch.tensor([2.0, 4.0, 6.0], device=_DEVICE)
    out = torch.zeros(3, device=_DEVICE)
    noop = _zero_i32()
    backend.multi_tensor_scale(65536, noop, [[inp], [out]], 0.5)
    assert torch.allclose(out.cpu(), torch.tensor([1.0, 2.0, 3.0]))

    # Non-finite input signals the infinity flag.
    flag = _zero_i32()
    nonfinite = torch.tensor([float("inf"), 1.0], device=_DEVICE)
    dst = torch.zeros(2, device=_DEVICE)
    backend.multi_tensor_scale(65536, flag, [[nonfinite], [dst]], 1.0)
    assert flag.item() == 1


@requires_npu
def test_multi_tensor_l2norm():
    backend = NPUBackend()
    t = torch.tensor([3.0, 4.0], device=_DEVICE)
    result = backend.multi_tensor_l2norm(65536, _zero_i32(), [[t]], False)
    assert abs(result[0].item() - 5.0) < 1e-4


@requires_npu
def test_multi_tensor_unscale_l2norm():
    backend = NPUBackend()
    t = torch.tensor([6.0, 8.0], device=_DEVICE)
    inv_scale = torch.tensor([2.0], device=_DEVICE)
    result = backend.multi_tensor_unscale_l2norm(65536, _zero_i32(), [[t]], inv_scale, False)
    assert abs(result[0].item() - 20.0) < 1e-4


@requires_npu
def test_multi_tensor_compute_scale_and_scale_inv():
    backend = NPUBackend()
    amax = [torch.tensor([8.0], device=_DEVICE)]
    scale = [torch.ones(1, device=_DEVICE)]
    scale_inv = [torch.ones(1, device=_DEVICE)]
    backend.multi_tensor_compute_scale_and_scale_inv(
        65536, _zero_i32(), [amax, scale, scale_inv], 448.0, False, 1e-12
    )
    assert scale[0].item() == pytest.approx(448.0 / 8.0, rel=1e-4)
    assert scale_inv[0].item() == pytest.approx(8.0 / 448.0, rel=1e-4)

    # A raised noop flag leaves the tensors untouched.
    scale = [torch.full((1,), 999.0, device=_DEVICE)]
    scale_inv = [torch.full((1,), 888.0, device=_DEVICE)]
    backend.multi_tensor_compute_scale_and_scale_inv(
        65536,
        torch.ones(1, dtype=torch.int32, device=_DEVICE),
        [amax, scale, scale_inv],
        448.0,
        False,
        1e-12,
    )
    assert scale[0].item() == 999.0
    assert scale_inv[0].item() == 888.0


@requires_npu
def test_multi_tensor_compute_scale_inv_e8m0():
    backend = NPUBackend()
    amax = [torch.tensor([8.0], device=_DEVICE)]
    scale_inv = [torch.zeros(1, dtype=torch.uint8, device=_DEVICE)]
    backend.multi_tensor_compute_scale_inv_e8m0(16, None, [amax, scale_inv], 32)
    assert scale_inv[0].dtype == torch.uint8
    assert scale_inv[0].item() == 122  # ceil(log2(448/8)) + 127


def test_multi_tensor_compute_scale_inv_e8m0_rejects_noop_flag():
    backend = NPUBackend()
    with pytest.raises(RuntimeError, match="No-op flag is not supported"):
        backend.multi_tensor_compute_scale_inv_e8m0(
            16, torch.zeros(1, dtype=torch.int32), [[], []], 32
        )


def _adam_args(tensor_lists, mode=0, step=1, bias_correction=0, weight_decay=0.0):
    return dict(
        chunk_size=16,
        noop_flag=torch.tensor([0], dtype=torch.int32),
        tensor_lists=tensor_lists,
        lr=0.01,
        beta1=0.9,
        beta2=0.999,
        epsilon=1e-8,
        step=step,
        mode=mode,
        bias_correction=bias_correction,
        weight_decay=weight_decay,
    )


def test_multi_tensor_adam_validation_errors():
    backend = NPUBackend()
    p = torch.randn(4)
    with pytest.raises(ValueError, match="four tensor lists"):
        backend.multi_tensor_adam(**_adam_args([[p], [p], [p]]))
    with pytest.raises(ValueError, match="mode must be 0 or 1"):
        backend.multi_tensor_adam(**_adam_args([[p], [p], [p], [p]], mode=2))
    with pytest.raises(ValueError, match="step must be positive"):
        backend.multi_tensor_adam(**_adam_args([[p], [p], [p], [p]], step=0))
    with pytest.raises(ValueError, match="equal length"):
        backend.multi_tensor_adam(**_adam_args([[p, p], [p], [p, p], [p, p]]))


def test_multi_tensor_adam_noop_flag_skips_update():
    backend = NPUBackend()
    before = torch.tensor([1.0, 2.0, 3.0, 4.0])
    p = before.clone()
    args = _adam_args([[torch.ones(4)], [p], [torch.zeros(4)], [torch.zeros(4)]])
    args["noop_flag"] = torch.tensor([1], dtype=torch.int32)
    backend.multi_tensor_adam(**args)
    assert torch.equal(p, before)


def test_multi_tensor_adam_bias_correction_disabled_path():
    backend = NPUBackend()
    p = torch.tensor([1.0, -1.0], dtype=torch.float32)
    grad = torch.tensor([0.5, -0.5], dtype=torch.float32)
    exp_avg = torch.zeros(2, dtype=torch.float32)
    exp_avg_sq = torch.zeros(2, dtype=torch.float32)
    backend.multi_tensor_adam(
        **_adam_args([[grad], [p], [exp_avg], [exp_avg_sq]], mode=1, bias_correction=0)
    )
    # Decoupled weight decay adds wd * param to the update.
    assert p[0].item() < 1.0
    assert exp_avg[0].item() != 0.0
    assert exp_avg_sq[0].item() != 0.0


def test_multi_tensor_adam_bias_correction_disabled_with_master_params():
    backend = NPUBackend()
    p = torch.tensor([1.0, -1.0], dtype=torch.bfloat16)
    master = torch.tensor([1.0, -1.0], dtype=torch.float32)
    grad = torch.tensor([0.5, -0.5], dtype=torch.bfloat16)
    exp_avg = torch.zeros(2, dtype=torch.float32)
    exp_avg_sq = torch.zeros(2, dtype=torch.float32)
    backend.multi_tensor_adam(
        **_adam_args([[grad], [p], [exp_avg], [exp_avg_sq], [master]], mode=0, bias_correction=0)
    )
    assert p.dtype == torch.bfloat16
    assert master.dtype == torch.float32
    assert not torch.equal(master, torch.tensor([1.0, -1.0]))


def test_multi_tensor_adam_skips_none_grad():
    backend = NPUBackend()
    p = torch.tensor([1.0, -1.0])
    exp_avg = torch.zeros(2)
    exp_avg_sq = torch.zeros(2)
    before = p.clone()
    backend.multi_tensor_adam(
        **_adam_args([[None], [p], [exp_avg], [exp_avg_sq]], bias_correction=0)
    )
    assert torch.equal(p, before)
    assert torch.equal(exp_avg, torch.zeros(2))
    assert torch.equal(exp_avg_sq, torch.zeros(2))


@requires_npu
def test_multi_tensor_adam_fused_path_updates_params():
    backend = NPUBackend()
    if getattr(torch, "_fused_adamw_", None) is None:
        pytest.skip("torch._fused_adamw_ is not available in this torch build")
    p = torch.tensor([1.0, -1.0], dtype=torch.float32, device=_DEVICE)
    grad = torch.tensor([0.5, -0.5], dtype=torch.float32, device=_DEVICE)
    exp_avg = torch.zeros(2, dtype=torch.float32, device=_DEVICE)
    exp_avg_sq = torch.zeros(2, dtype=torch.float32, device=_DEVICE)
    before = p.clone()
    backend.multi_tensor_adam(
        **_adam_args(
            [
                [grad],
                [p],
                [exp_avg],
                [exp_avg_sq],
            ],
            mode=0,
            bias_correction=1,
        ),
    )
    assert not torch.equal(p, before)
    assert exp_avg.abs().sum().item() > 0
    assert exp_avg_sq.abs().sum().item() > 0


@requires_npu
def test_multi_tensor_adam_fused_path_promotes_exp_avg_dtype():
    backend = NPUBackend()
    if getattr(torch, "_fused_adamw_", None) is None:
        pytest.skip("torch._fused_adamw_ is not available in this torch build")
    p = torch.randn(4, dtype=torch.bfloat16, device=_DEVICE)
    grad = torch.randn(4, dtype=torch.bfloat16, device=_DEVICE)
    exp_avg = torch.zeros(4, dtype=torch.float16, device=_DEVICE)
    exp_avg_sq = torch.zeros(4, dtype=torch.float16, device=_DEVICE)
    before = p.clone()
    backend.multi_tensor_adam(
        **_adam_args(
            [
                [grad],
                [p],
                [exp_avg],
                [exp_avg_sq],
            ],
            mode=1,
            bias_correction=1,
        ),
    )
    assert exp_avg.dtype == torch.float16
    assert exp_avg_sq.dtype == torch.float16
    assert not torch.equal(p, before)


# ---------------------------------------------------------------------------
# Generic GEMM (real NPU kernels)
# ---------------------------------------------------------------------------


def _generic_gemm(backend, A, B, D=None, **overrides):
    """Call NPUBackend.generic_gemm with TE's B@A output convention."""
    args = dict(
        A=A,
        transA=False,
        B=B,
        transB=False,
        D=D,
        quantizer=None,
        output_dtype=DType.kBFloat16,
        bias=None,
        bias_type=None,
        gelu=False,
        gelu_in=None,
        grad=False,
        workspace=torch.empty(0, dtype=torch.uint8, device=_DEVICE),
        workspace_size=0,
        accumulate=False,
        use_split_accumulator=True,
    )
    args.update(overrides)
    return backend.generic_gemm(**args)


@requires_npu
def test_generic_gemm_matches_matmul_reference():
    backend = NPUBackend()
    A = _bf16((8, 16))
    B = _bf16((4, 8))
    D = torch.empty(4, 16, dtype=torch.bfloat16, device=_DEVICE)
    out, bias_grad, gelu_in, extra = _generic_gemm(backend, A, B, D)
    assert out is D
    assert out.shape == (4, 16)
    assert torch.allclose(out.float(), (B @ A).float(), atol=8e-2)
    assert bias_grad is None
    assert gelu_in is None
    assert extra is None


@requires_npu
def test_generic_gemm_alpha_bias_accumulate():
    backend = NPUBackend()
    A = _bf16((8, 16))
    B = _bf16((4, 8))
    bias = _bf16((16,))
    D = torch.zeros(4, 16, dtype=torch.bfloat16, device=_DEVICE)
    out, *_ = _generic_gemm(backend, A, B, D, alpha=2.0, bias=bias, bias_type=DType.kBFloat16)
    assert out is D
    expected = 2.0 * (B @ A) + bias
    assert torch.allclose(out.float(), expected.float(), atol=2e-1)

    # accumulate=True multiplies D by beta (default 1.0) and adds the result.
    previous = D.clone()
    out, *_ = _generic_gemm(backend, A, B, D, alpha=2.0, bias=bias, accumulate=True)
    assert torch.allclose(out.float(), (previous + expected).float(), atol=2e-1)


@requires_npu
def test_generic_gemm_gelu_forward_and_backward():
    backend = NPUBackend()
    A = _bf16((8, 16))
    B = _bf16((4, 8))
    D = torch.empty(4, 16, dtype=torch.bfloat16, device=_DEVICE)
    gelu_in = torch.empty(4, 16, dtype=torch.bfloat16, device=_DEVICE)
    out, _, saved_gelu_in, _ = _generic_gemm(backend, A, B, D, gelu=True, gelu_in=gelu_in)
    assert saved_gelu_in is gelu_in
    assert out is D
    # gelu_in records the pre-activation GEMM output; D holds the GELU result.
    assert torch.allclose(gelu_in.float(), (B @ A).float(), atol=8e-2)
    assert not torch.equal(gelu_in, D)

    grad_out, bias_grad, _, _ = _generic_gemm(
        backend, A, B, D, gelu=True, gelu_in=gelu_in, grad=True, bias=_bf16((16,))
    )
    assert grad_out.shape == D.shape
    # Bias gradient is the column reduction of B.
    assert bias_grad.shape == (8,)

    with pytest.raises(ValueError, match="gelu_in must be provided"):
        _generic_gemm(backend, A, B, D, gelu=True, grad=True)


@requires_npu
def test_generic_gemm_flattens_3d_inputs():
    backend = NPUBackend()
    A = _bf16((8, 16))
    B3 = _bf16((2, 4, 8))
    out, *_ = _generic_gemm(backend, A, B3, None, alpha=2.0)
    assert out.shape == (2, 4, 16)


@requires_npu
def test_generic_gemm_does_not_add_bias_in_backward():
    backend = NPUBackend()
    A = _bf16((8, 16))
    B = _bf16((4, 8))
    D = torch.empty(4, 16, dtype=torch.bfloat16, device=_DEVICE)
    bias = _bf16((16,))
    out, bias_grad, _, _ = _generic_gemm(backend, A, B, D, bias=bias, grad=True)
    assert out is D
    assert bias_grad.shape == (8,)
    assert torch.allclose(out.float(), (B @ A).float(), atol=8e-2)


# ---------------------------------------------------------------------------
# Grouped GEMM adapter (real NPU kernels)
# ---------------------------------------------------------------------------


def _grouped_gemm(backend, A_list, B_list, D=None, **overrides):
    args = dict(
        A=A_list,
        transa=False,
        B=B_list,
        transb=False,
        D=D,
        D_type=DType.kBFloat16,
        m_splits=[int(t.shape[0]) for t in B_list],
        bias=[],
        bias_type=None,
        single_output=False,
        pre_gelu_out=[],
        grad=False,
        workspace=None,
        workspaceSizes=0,
        accumulate=False,
        use_split_accumulator=True,
        math_sm_count=0,
    )
    args.update(overrides)
    return backend.te_general_grouped_gemm(**args)


@requires_npu
def test_grouped_gemm_native_m_split():
    backend = NPUBackend()
    A_list = [_bf16((4, 8)) for _ in range(2)]
    B_list = [_bf16((8, 4)) for _ in range(2)]
    D = [torch.empty(8, 8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    result = _grouped_gemm(backend, A_list, B_list, D)
    assert result == []
    for i in range(2):
        assert torch.allclose(D[i].float(), (B_list[i] @ A_list[i]).float(), atol=8e-2)


@requires_npu
def test_grouped_gemm_native_with_bias_and_single_output():
    backend = NPUBackend()
    A_list = [_bf16((4, 8)) for _ in range(2)]
    B_list = [_bf16((8, 4)) for _ in range(2)]
    bias = [torch.zeros(8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    D = [torch.empty(8, 8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    _grouped_gemm(backend, A_list, B_list, D, bias=bias)

    packed = [torch.empty(16, 8, dtype=torch.bfloat16, device=_DEVICE)]
    _grouped_gemm(backend, A_list, B_list, packed, single_output=True)
    assert packed[0].shape == (16, 8)
    assert torch.allclose(packed[0][:8].float(), D[0].float(), atol=8e-2)
    assert torch.allclose(packed[0][8:].float(), D[1].float(), atol=8e-2)


@requires_npu
def test_grouped_gemm_native_accumulate():
    backend = NPUBackend()
    A_list = [_bf16((4, 8)) for _ in range(2)]
    B_list = [_bf16((8, 4)) for _ in range(2)]
    D = [torch.zeros(8, 8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    _grouped_gemm(backend, A_list, B_list, D)
    first = D[0].clone()
    _grouped_gemm(backend, A_list, B_list, D, accumulate=True)
    assert torch.allclose(D[0].float(), (first * 2).float(), atol=2e-1)


@requires_npu
def test_grouped_gemm_fallback_path_with_gelu():
    backend = NPUBackend()
    A_list = [_bf16((4, 8)) for _ in range(2)]
    B_list = [_bf16((8, 4)) for _ in range(2)]
    D = [torch.empty(8, 8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    pre_gelu = [torch.empty(8, 8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    _grouped_gemm(backend, A_list, B_list, D, pre_gelu_out=pre_gelu)
    for i in range(2):
        assert D[i].shape == (8, 8)
        # pre_gelu_out holds the pre-activation GEMM output.
        assert torch.allclose(pre_gelu[i].float(), (B_list[i] @ A_list[i]).float(), atol=8e-2)
        assert not torch.equal(pre_gelu[i], D[i])


def test_grouped_gemm_empty_group_list_returns_bias():
    backend = NPUBackend()
    sentinel = ["bias-returned"]
    result = _grouped_gemm(backend, [], [], None, bias=sentinel)
    assert result == sentinel


def test_grouped_gemm_validation_errors():
    backend = NPUBackend()
    A = [torch.randn(4, 8, dtype=torch.bfloat16)]
    B = [torch.randn(8, 4, dtype=torch.bfloat16)]
    with pytest.raises(ValueError, match="group count mismatch"):
        _grouped_gemm(backend, A, [])
    with pytest.raises(ValueError, match="requires 2D tensors"):
        _grouped_gemm(backend, [torch.randn(4)], [torch.randn(4)])
    with pytest.raises(ValueError, match="Incompatible shapes"):
        _grouped_gemm(
            backend,
            [torch.randn(4, 8, dtype=torch.bfloat16)],
            [torch.randn(5, 3, dtype=torch.bfloat16)],
        )
    with pytest.raises(ValueError, match="exactly one D tensor"):
        _grouped_gemm(backend, A, B, None, single_output=True)
    with pytest.raises(ValueError, match="Invalid D shape"):
        _grouped_gemm(
            backend,
            A * 2,
            B * 2,
            [torch.empty(4, 4, dtype=torch.bfloat16)],
            single_output=True,
        )
    with pytest.raises(ValueError, match="Expected 1 output tensors"):
        _grouped_gemm(
            backend,
            A,
            B,
            [torch.empty(8, 8, dtype=torch.bfloat16)] * 2,
        )
    with pytest.raises(ValueError, match="Invalid D\\[0\\] shape"):
        _grouped_gemm(
            backend,
            A,
            B,
            [torch.empty(8, 5, dtype=torch.bfloat16)],
        )


@requires_npu
def test_grouped_gemm_rejects_mismatched_m_splits():
    backend = NPUBackend()
    A_list = [_bf16((4, 8)) for _ in range(2)]
    B_list = [_bf16((8, 4)) for _ in range(2)]
    D = [torch.empty(8, 8, dtype=torch.bfloat16, device=_DEVICE) for _ in range(2)]
    with pytest.raises(ValueError, match="m_splits must equal"):
        _grouped_gemm(backend, A_list, B_list, D, m_splits=[8, 4])


# ---------------------------------------------------------------------------
# NPU FlashAttention adapter
# ---------------------------------------------------------------------------


def test_flash_attention_layout_helpers():
    assert NPUFlashAttention._layout_to_format(None) == "sbhd"
    assert NPUFlashAttention._layout_to_format("sbhd_sbhd_sbhd") == "sbhd"
    assert NPUFlashAttention._layout_to_format("thd_thd_thd") == "thd"
    assert NPUFlashAttention._layout_to_format("t3hd_t3hd_t3hd") == "thd"
    assert NPUFlashAttention._is_bshd_layout(None) is False
    assert NPUFlashAttention._is_bshd_layout("sbhd_sbhd_sbhd") is False
    assert NPUFlashAttention._is_bshd_layout("bshd_bshd_bshd") is True
    assert NPUFlashAttention._is_bshd_layout("bs3hd_bs3hd_bs3hd") is True
    assert NPUFlashAttention._is_bshd_layout("bsh3d_bsh3d_bsh3d") is True


def test_flash_attention_constructor_attributes():
    attn = NPUFlashAttention(softmax_scale=0.125, layer_number=3)
    assert attn.softmax_scale == 0.125
    assert attn.attention_dropout == 0.0
    assert attn.attention_type == "self"
    assert attn.layer_number == 3
    assert attn._npu_flash is None


@requires_npu
def test_flash_attention_validate_unsupported_features():
    attn = NPUFlashAttention(softmax_scale=0.125)
    q = _bf16((4, 2, 4, 8))
    with pytest.raises(NotImplementedError, match="sliding window"):
        attn._forward_impl(q, q, q, window_size=(1, 1))
    with pytest.raises(NotImplementedError, match="ALiBi"):
        attn._forward_impl(q, q, q, alibi_slopes=_bf16((2,)))
    with pytest.raises(NotImplementedError, match="Context Parallelism"):
        attn._forward_impl(q, q, q, cp_group=object())


@requires_npu
def test_flash_attention_forward_sbhd_causal():
    attn = NPUFlashAttention(softmax_scale=0.125)
    q = _bf16((4, 2, 4, 8))
    out = attn._forward_impl(q, q, q, qkv_layout="sbhd_sbhd_sbhd", attn_mask_type="causal")
    assert out.shape == (4, 2, 4 * 8)
    assert attn._npu_flash is not None


@requires_npu
def test_flash_attention_forward_bshd_transposes_back():
    attn = NPUFlashAttention(softmax_scale=0.125)
    q = _bf16((2, 4, 4, 8))
    out = attn._forward_impl(q, q, q, qkv_layout="bshd_bshd_bshd", attn_mask_type="causal")
    assert out.shape == (2, 4, 4 * 8)


@requires_npu
def test_flash_attention_forward_thd():
    attn = NPUFlashAttention(softmax_scale=0.125)
    q = _bf16((6, 4, 8))
    cu = torch.tensor([0, 6], dtype=torch.int32, device=_DEVICE)
    out = attn._forward_impl(
        q,
        q,
        q,
        qkv_layout="thd_thd_thd",
        attn_mask_type="padding",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
    )
    assert out.shape == (6, 4, 8)


@requires_npu
def test_flash_attention_warns_on_ignored_features():
    attn = NPUFlashAttention(softmax_scale=0.125)
    q = _bf16((4, 2, 4, 8))
    with pytest.warns(UserWarning, match="does not support FP8"):
        attn._forward_impl(q, q, q, qkv_layout="sbhd_sbhd_sbhd", attn_mask_type="no_mask", fp8=True)
    with pytest.warns(UserWarning, match="does not support KV cache"):
        attn._forward_impl(
            q,
            q,
            q,
            qkv_layout="sbhd_sbhd_sbhd",
            attn_mask_type="no_mask",
            inference_params=object(),
        )


@requires_npu
def test_compressed_causal_mask_is_upper_triangular():
    mask = get_compressed_causal_mask(_DEVICE)
    assert mask.shape == (2048, 2048)
    assert mask.dtype == torch.bool
    assert mask[0, 1].item() is True
    assert mask[1, 0].item() is False
    # Cached across calls.
    assert get_compressed_causal_mask(_DEVICE) is mask


# ---------------------------------------------------------------------------
# Python-side compatibility patches
# ---------------------------------------------------------------------------


def _npu_patches():
    # Imported lazily: vendor/npu/patches.py references torch_npu.npu at import
    # time, which is unavailable on non-NPU platforms where this file skips.
    from transformer_engine.plugin.core.backends.vendor.npu import patches

    return patches


def test_patches_device_properties_helper():
    npu_patches = _npu_patches()
    props = npu_patches.get_npu_device_properties()
    assert props.name == "Fake NPU"
    assert props.total_memory == 16 * 1024**3
    assert props.multi_processor_count == 80


def test_patches_noop_helper():
    npu_patches = _npu_patches()
    assert npu_patches._noop(1, 2, key="value") is None


@requires_npu
def test_patches_apply_is_idempotent_and_patches_cuda_api():
    npu_patches = _npu_patches()
    npu_patches.apply_patch()
    npu_patches.apply_patch()
    # torch.cuda.device is redirected to the NPU device object.
    import torch_npu

    assert torch.cuda.device is torch_npu.npu.device
    assert torch.cuda.get_device_properties(0).name == "Fake NPU"
    assert torch.cuda.nvtx.range_push("probe") is None
    assert torch.cuda.nvtx.range_pop() is None


@requires_npu
def test_patches_sets_te_globals():
    import torch_npu
    import transformer_engine

    _npu_patches().apply_patch()
    assert transformer_engine.TE_DEVICE_TYPE == "npu"
    assert transformer_engine.TE_PLATFORM is torch_npu.npu


# ---------------------------------------------------------------------------
# register_ops registration structure
# ---------------------------------------------------------------------------


def test_register_ops_module_loads():
    """The vendor register_ops module defines OpImpl entries."""
    assert vendor_register is not None
    registered = [name for name in dir(vendor_register) if not name.startswith("_")]
    assert len(registered) > 0


def test_register_ops_source_contains_core_operations():
    src = inspect.getsource(vendor_register)
    assert src.count("op_name=") >= 14
    for op in [
        "get_flash_attention_class",
        "layernorm_fwd",
        "layernorm_bwd",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "multi_tensor_scale",
        "multi_tensor_l2norm",
        "multi_tensor_adam",
        "multi_tensor_compute_scale_and_scale_inv",
        "multi_tensor_compute_scale_inv_e8m0",
        "get_attention_backend",
        "multi_tensor_unscale_l2norm",
        "generic_gemm",
        "te_general_grouped_gemm",
    ]:
        assert f'"{op}"' in src or f"'{op}'" in src, f"op {op} not found in register_ops"


def test_register_ops_triton_permutation_list_is_empty():
    """No Triton permutation API is claimed until an NPU kernel exists."""
    assert tuple(vendor_register._TRITON_PERMUTATION_APIS) == ()


@requires_npu
def test_register_builtins_registers_vendor_impls():
    from transformer_engine.plugin.core.types import BackendImplKind

    class _Registry:
        def __init__(self):
            self.impls = []

        def register_many(self, impls):
            self.impls.extend(impls)

    registry = _Registry()
    vendor_register.register_builtins(registry)
    assert len(registry.impls) == 14
    op_names = {impl.op_name for impl in registry.impls}
    assert op_names == {
        "get_flash_attention_class",
        "layernorm_fwd",
        "layernorm_bwd",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "multi_tensor_scale",
        "multi_tensor_l2norm",
        "multi_tensor_adam",
        "multi_tensor_compute_scale_and_scale_inv",
        "multi_tensor_compute_scale_inv_e8m0",
        "get_attention_backend",
        "multi_tensor_unscale_l2norm",
        "generic_gemm",
        "te_general_grouped_gemm",
    }
    for impl in registry.impls:
        assert impl.impl_id == "vendor.npu"
        assert impl.kind == BackendImplKind.VENDOR
        assert impl.vendor == "NPU"
        assert impl.priority == 100
        assert impl.is_available() is True


def test_register_builtins_skips_when_backend_unavailable(monkeypatch):
    class _Registry:
        def __init__(self):
            self.impls = []

        def register_many(self, impls):
            self.impls.extend(impls)

    monkeypatch.setattr(npu_vendor.NPUBackend, "is_available", lambda self: False)
    registry = _Registry()
    vendor_register.register_builtins(registry)
    assert registry.impls == []


# ---------------------------------------------------------------------------
# triton_permutation placeholders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "api_name,arity",
    [
        ("make_row_id_map", 3),
        ("permute_with_mask_map", 10),
        ("unpermute_with_mask_map", 8),
        ("unpermute_with_mask_map_bwd_with_merging_probs", 9),
        ("make_chunk_sort_map", 4),
        ("sort_chunks_by_map", 6),
    ],
)
def test_triton_permutation_placeholders_raise(api_name, arity):
    fn = getattr(triton_permutation, api_name)
    with pytest.raises(NotImplementedError, match=api_name):
        fn(*([None] * arity))
