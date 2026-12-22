# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the PPU (ZW810E, Taiji) backend paths.

PPU has no dedicated vendor directory: transformer_engine dispatches through
the FlagOS (default) backend under ``backends/flagos/`` and treats
``backends/vendor/cuda/`` as in-scope because PPU exposes CUDA-compatible
devices (applicable-scope omit in ppu.yml keeps vendor/cuda).  The compiled
CUDA extension is disabled at build time in the PPU CI image
(SKIP_CUDA_BUILD=True, TE_FL_SKIP_CUDA=1), so the CUDA adapter is exercised
through a recording fake ``tex`` object: this covers the thin forwarding
wrappers and the registration structure without requiring the NVIDIA ABI.

PPU-only: every other platform skips this file (PLATFORM guard below).
"""

import os
from types import SimpleNamespace

import pytest
import torch

_PPU_IMPORT_ERROR = None
try:
    from transformer_engine.plugin.core.backends import fa_utils
    from transformer_engine.plugin.core.backends.flagos import flagos as flagos_module
    from transformer_engine.plugin.core.backends.flagos.flagos import FlagOSBackend
    from transformer_engine.plugin.core.backends.flagos.impl import (
        fused_adam as flagos_fused_adam,
        gemm as flagos_gemm,
        softmax as flagos_softmax,
    )
    from transformer_engine.plugin.core.backends.flagos.impl.trition import (
        fused_rope as flagos_fused_rope,
    )
    from transformer_engine.plugin.core.backends.vendor import compat as vendor_compat
    from transformer_engine.plugin.core.backends.vendor.cuda import (
        register_ops as cuda_register_ops,
    )
    from transformer_engine.plugin.core.backends.vendor.cuda.cuda import CUDABackend
    from transformer_engine.plugin.core.backends.vendor.cuda.flash_attention import (
        FlashAttentionCUDA,
    )
    from transformer_engine.plugin.core.ops import (
        DType,
        NVTE_Fused_Attn_Backend,
        NVTE_Mask_Type,
        NVTE_QKV_Format,
    )
    from transformer_engine.plugin.core.registry import OpRegistry
except Exception as exc:  # pragma: no cover - platform dependency guard
    _PPU_IMPORT_ERROR = exc


def _on_platform():
    """Run only on PPU: require CI's PLATFORM declaration.

    Conservative default: skip when PLATFORM is unset or another platform,
    matching the other per-platform backend test files.
    """
    return os.environ.get("PLATFORM", "").lower() == "ppu"


pytestmark = pytest.mark.skipif(
    not _on_platform() or _PPU_IMPORT_ERROR is not None,
    reason=(
        "PPU backend tests require the ppu platform"
        if _PPU_IMPORT_ERROR is None
        else f"PPU backend test imports failed: {_PPU_IMPORT_ERROR}"
    ),
)

DEVICE = "cuda"


@pytest.fixture(autouse=True)
def _clear_compat_warnings():
    """Ensure each compat test observes its own upgrade warning."""
    vendor_compat._WARNED_OPERATIONS.clear()
    yield
    vendor_compat._WARNED_OPERATIONS.clear()


def _tensor(shape=(4, 8), dtype=torch.bfloat16):
    return torch.randn(*shape, dtype=dtype, device=DEVICE)


# ---------------------------------------------------------------------------
# FlagOS backend availability, interface surface and selection
# ---------------------------------------------------------------------------


def test_flagos_availability():
    backend = FlagOSBackend()
    assert flagos_module._check_flagos_available() is True
    assert FlagOSBackend.check_available() is True
    assert backend.is_available() is True


def test_flagos_version_and_stream_queries():
    backend = FlagOSBackend()
    assert backend.get_cublasLt_version() == 110000
    assert backend.get_cudnn_version() == 90000
    assert backend.get_num_cublas_streams() == 4


def test_flagos_flash_attention_class():
    cls = FlagOSBackend().get_flash_attention_class()
    assert cls.__name__ == "FlashAttentionFL"
    assert cls is flagos_attention_backends().FlashAttentionFL


def flagos_attention_backends():
    from transformer_engine.plugin.core.backends.flagos.attention.dot_product_attention import (
        backends,
    )

    return backends


def test_flagos_get_fused_attn_backend_returns_no_backend():
    backend = FlagOSBackend()
    result = backend.get_fused_attn_backend(
        is_training=True,
        q_dtype=DType.kBFloat16,
        kv_dtype=DType.kBFloat16,
        qkv_layout=None,
        bias_type=None,
        attn_mask_type=NVTE_Mask_Type.NVTE_NO_MASK,
        softmax_type=None,
        p_dropout=0.0,
        num_attn_heads=8,
        num_gqa_groups=8,
        max_seqlen_q=64,
        max_seqlen_kv=64,
        head_dim_qk=64,
        head_dim_v=64,
        window_size_left=-1,
        window_size_right=-1,
        return_max_logit=False,
    )
    assert result == NVTE_Fused_Attn_Backend.NVTE_No_Backend


@pytest.mark.parametrize(
    "env_flash, env_fused, env_unfused",
    [("1", "1", "1"), ("0", "0", "1"), ("1", "0", "0"), ("0", "0", "0")],
)
def test_flagos_attention_backend_env_matrix(monkeypatch, env_flash, env_fused, env_unfused):
    monkeypatch.setenv("NVTE_FLASH_ATTN", env_flash)
    monkeypatch.setenv("NVTE_FUSED_ATTN", env_fused)
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", env_unfused)
    result = FlagOSBackend().get_attention_backend(None)
    use_fa, fa_version, use_fused, fused_backend, use_unfused, available = result
    assert use_fa == int(env_flash)
    assert use_fused == int(env_fused)
    assert use_unfused == int(env_unfused)
    assert available == [int(env_flash), int(env_fused), int(env_unfused)]
    assert fused_backend == NVTE_Fused_Attn_Backend.NVTE_No_Backend
    if int(env_flash):
        assert str(fa_version) == "2.6.0"
    else:
        assert fa_version is None


def test_flagos_attention_backend_arbitrary_mask_disables_flash_and_fused(monkeypatch):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "1")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    params = SimpleNamespace(attn_mask_type="arbitrary")
    use_fa, fa_version, use_fused, _fused_backend, use_unfused, available = (
        FlagOSBackend().get_attention_backend(params)
    )
    assert use_fa == 0 and fa_version is None
    assert use_fused == 0
    assert use_unfused == 1
    assert available == [0, 0, 1]


def test_flagos_register_ops_structure():
    registry = OpRegistry()
    from transformer_engine.plugin.core.backends.flagos import register_ops

    register_ops.register_builtins(registry)
    snap = registry.snapshot()
    impls = [impl for op_impls in snap.impls_by_op.values() for impl in op_impls]
    assert len(impls) >= 25
    assert all(impl.impl_id == "default.flagos" for impl in impls)
    for op in (
        "layernorm_fwd",
        "layernorm_bwd",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "generic_gemm",
        "te_general_grouped_gemm",
        "multi_tensor_adam",
        "multi_tensor_adam_capturable_master",
        "scaled_masked_softmax_forward",
        "fused_rope_forward",
        "fused_qkv_rope_backward",
        "get_attention_backend",
    ):
        assert op in snap.impls_by_op, f"{op} not registered by FlagOS backend"


def test_flagos_default_impl_selected_by_manager():
    from transformer_engine.plugin.core.manager import get_default_manager

    manager = get_default_manager()
    for op in (
        "layernorm_fwd",
        "rmsnorm_fwd",
        "multi_tensor_adam",
        "scaled_masked_softmax_forward",
        "fused_rope_forward",
    ):
        assert manager.get_selected_impl_id(op) == "default.flagos"
    # generic_gemm may be overridden per-op, but must resolve to a built-in impl.
    assert manager.get_selected_impl_id("generic_gemm") in ("default.flagos", "reference.torch")


# ---------------------------------------------------------------------------
# FlagOS normalization operators (real kernels)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("zero_centered_gamma", [False, True])
def test_flagos_layernorm_fwd_bwd(zero_centered_gamma):
    backend = FlagOSBackend()
    x = _tensor((8, 32))
    weight = torch.ones(32, dtype=torch.bfloat16, device=DEVICE)
    bias = torch.zeros(32, dtype=torch.bfloat16, device=DEVICE)
    y, mean, rsigma = backend.layernorm_fwd(
        x, weight, bias, 1e-5, None, None, DType.kBFloat16, 0, zero_centered_gamma
    )
    assert y.shape == x.shape and y.dtype == x.dtype
    assert mean.shape == (8,) and rsigma.shape == (8,)
    dx, dw, db = backend.layernorm_bwd(
        torch.randn_like(x), x, mean, rsigma, weight, 0, zero_centered_gamma
    )
    assert dx.shape == x.shape and dw.shape == weight.shape and db.shape == bias.shape


@pytest.mark.parametrize("zero_centered_gamma", [False, True])
def test_flagos_rmsnorm_fwd_bwd(zero_centered_gamma):
    backend = FlagOSBackend()
    x = _tensor((8, 32))
    weight = torch.ones(32, dtype=torch.bfloat16, device=DEVICE)
    y, _none, rsigma = backend.rmsnorm_fwd(
        x, weight, 1e-5, None, None, DType.kBFloat16, 0, zero_centered_gamma
    )
    assert y.shape == x.shape
    assert rsigma.shape == (8,)
    dx, dw = backend.rmsnorm_bwd(torch.randn_like(x), x, rsigma, weight, 0, zero_centered_gamma)
    assert dx.shape == x.shape and dw.shape == weight.shape


# ---------------------------------------------------------------------------
# FlagOS generic GEMM
# ---------------------------------------------------------------------------


def _gemm_args(**overrides):
    args = dict(
        D=None,
        quantizer=None,
        output_dtype=DType.kBFloat16,
        bias=None,
        bias_type=DType.kBFloat16,
        gelu=False,
        gelu_in=None,
        grad=False,
        workspace=torch.empty(1, device=DEVICE),
        workspace_size=0,
        accumulate=False,
        use_split_accumulator=False,
    )
    args.update(overrides)
    return args


def test_flagos_generic_gemm_forward_matches_torch():
    backend = FlagOSBackend()
    weight = _tensor((64, 64))
    x = _tensor((8, 64))
    out = backend.generic_gemm(
        weight,
        True,
        x,
        False,
        **_gemm_args(D=torch.empty(8, 64, dtype=torch.bfloat16, device=DEVICE)),
    )
    assert out[0].shape == (8, 64)
    torch.testing.assert_close(out[0].float(), (x.float() @ weight.float().T), atol=0.5, rtol=0.05)


def test_flagos_generic_gemm_bias_accumulate_and_grad():
    backend = FlagOSBackend()
    weight = _tensor((64, 64))
    x = _tensor((8, 64))
    dy = _tensor((8, 64))
    bias = _tensor((64,))
    ws = torch.empty(1, device=DEVICE)
    # Forward with bias + accumulate into preallocated D.
    d_out = torch.zeros(8, 64, dtype=torch.bfloat16, device=DEVICE)
    backend.generic_gemm(weight, True, x, False, **_gemm_args(D=d_out, bias=bias))
    assert d_out.abs().sum() > 0
    backend.generic_gemm(weight, True, x, False, **_gemm_args(D=d_out, bias=bias, accumulate=True))
    # Input gradient keeps 2D shape.
    dx = backend.generic_gemm(weight, False, dy, False, **_gemm_args(grad=True))
    assert dx[0].shape == dy.shape
    # Weight gradient with grad_bias.
    dw = backend.generic_gemm(x, False, dy, True, **_gemm_args(bias=bias, grad=True))
    assert dw[0].shape == weight.shape
    assert dw[1].shape == bias.shape
    # 3D token batch forward and backward.
    x3 = _tensor((4, 2, 64))
    out3 = backend.generic_gemm(weight, True, x3, False, **_gemm_args())
    assert out3[0].shape == (4, 2, 64)
    dx3 = backend.generic_gemm(weight, False, x3, False, **_gemm_args(grad=True))
    assert dx3[0].shape == x3.shape
    assert ws.numel() == 1


def test_flagos_generic_gemm_rejects_unsupported_features():
    a = torch.zeros(4, 4, device=DEVICE)
    with pytest.raises(AssertionError, match="do not support gelu now"):
        flagos_gemm.generic_gemm_fl(
            a,
            False,
            a,
            False,
            None,
            None,
            None,
            None,
            None,
            gelu=True,
            gelu_in=a,
            grad=False,
            workspace=a,
            workspace_size=0,
            accumulate=False,
            use_split_accumulator=False,
        )
    with pytest.raises(AssertionError, match="do not support quantization now"):
        flagos_gemm.generic_gemm_fl(
            a,
            False,
            a,
            False,
            None,
            "q",
            None,
            None,
            None,
            gelu=False,
            gelu_in=None,
            grad=False,
            workspace=a,
            workspace_size=0,
            accumulate=False,
            use_split_accumulator=False,
        )
    with pytest.raises(ValueError, match="scale must be zero"):
        flagos_gemm.generic_gemm_fl(
            a,
            False,
            a,
            False,
            None,
            None,
            None,
            None,
            None,
            gelu=False,
            gelu_in=None,
            grad=False,
            workspace=a,
            workspace_size=0,
            accumulate=False,
            use_split_accumulator=False,
            alpha=1.0,
            beta=2.0,
        )


def test_flagos_gemm_dtype_helpers():
    assert flagos_gemm.validate_gemm_scale(None, True) == 1.0
    assert flagos_gemm.validate_gemm_scale(2.0, True) == 2.0
    assert flagos_gemm.validate_gemm_scale(None, False) == 0.0
    assert flagos_gemm._convert_dtype(None) is None
    assert flagos_gemm._convert_dtype(torch.float16) is torch.float16
    assert flagos_gemm._convert_dtype(6) is torch.bfloat16
    assert flagos_gemm._convert_dtype(4) is torch.float32
    assert flagos_gemm._convert_dtype(999) is None
    assert flagos_gemm._convert_dtype(SimpleNamespace(value=5)) is torch.float16


def test_flagos_grouped_gemm_forward_and_grad():
    backend = FlagOSBackend()
    # flag_gems.addmm requires M, N, K >= 16 on PPU.
    inputs = [_tensor((16, 16)), _tensor((16, 16))]
    weights = [_tensor((16, 16)), _tensor((16, 16))]
    outputs = [
        torch.zeros(16, 16, dtype=torch.bfloat16, device=DEVICE),
        torch.zeros(16, 16, dtype=torch.bfloat16, device=DEVICE),
    ]
    biases = [_tensor((16,)), _tensor((16,))]
    # Backend wrapper with square shapes (A and B swap is observable only for
    # non-square operands; see defect notes).
    returned = backend.te_general_grouped_gemm(
        inputs,
        False,
        weights,
        False,
        outputs,
        DType.kBFloat16,
        [16, 16],
        biases,
        DType.kBFloat16,
        False,
        [],
        False,
        [],
        0,
        False,
        False,
        0,
    )
    assert returned is biases
    assert outputs[0].abs().sum() > 0
    # Backward with bias grads and accumulate.
    output_grads = [_tensor((16, 16)), _tensor((16, 16))]
    weight_grads = [torch.zeros(16, 16, dtype=torch.bfloat16, device=DEVICE) for _ in range(2)]
    bias_grads = [torch.zeros(16, dtype=torch.bfloat16, device=DEVICE) for _ in range(2)]
    flagos_gemm.te_general_grouped_gemm_fl(
        B=output_grads,
        transb=True,
        A=inputs,
        transa=False,
        D=weight_grads,
        D_type=DType.kBFloat16,
        m_splits=[16, 16],
        bias=bias_grads,
        bias_type=DType.kBFloat16,
        single_output=False,
        pre_gelu_out=[],
        grad=True,
        workspace=[],
        workspaceSize=0,
        accumulate=True,
        use_split_accumulator=False,
        math_sm_count=0,
    )
    assert weight_grads[0].abs().sum() > 0
    assert bias_grads[0].abs().sum() > 0


def test_flagos_grouped_gemm_single_output_and_pre_gelu():
    backend = FlagOSBackend()
    inputs = [_tensor((16, 16))]
    weights = [_tensor((16, 16))]
    biases = [_tensor((16,))]
    pre_gelu = [torch.zeros(16, 16, dtype=torch.bfloat16, device=DEVICE)]
    single_out = [torch.zeros(16, 16, dtype=torch.bfloat16, device=DEVICE)]
    flagos_gemm.te_general_grouped_gemm_fl(
        B=weights,
        transb=False,
        A=inputs,
        transa=False,
        D=single_out,
        D_type=DType.kBFloat16,
        m_splits=[16],
        bias=biases,
        bias_type=DType.kBFloat16,
        single_output=True,
        pre_gelu_out=pre_gelu,
        grad=False,
        workspace=[],
        workspaceSize=0,
        accumulate=False,
        use_split_accumulator=False,
        math_sm_count=0,
    )
    assert single_out[0].abs().sum() > 0
    # Backward with dGELU epilogue.
    output_grads = [_tensor((16, 16))]
    weight_grads = [torch.zeros(16, 16, dtype=torch.bfloat16, device=DEVICE)]
    backend.te_general_grouped_gemm(
        inputs,
        False,
        output_grads,
        True,
        weight_grads,
        DType.kBFloat16,
        [16],
        biases,
        DType.kBFloat16,
        False,
        pre_gelu,
        True,
        [],
        0,
        False,
        False,
        0,
    )
    assert weight_grads[0].shape == (16, 16)


def test_flagos_grouped_gemm_zero_element_and_validation():
    with pytest.raises(ValueError, match="D should be allocated"):
        flagos_gemm.te_general_grouped_gemm_fl(
            B=[],
            transb=False,
            A=[],
            transa=False,
            D=None,
            D_type=None,
            m_splits=[],
            bias=[],
            bias_type=None,
            single_output=True,
            pre_gelu_out=[],
            grad=False,
            workspace=[],
            workspaceSize=0,
            accumulate=False,
            use_split_accumulator=False,
            math_sm_count=0,
        )
    empty_a = [torch.empty(0, 4, device=DEVICE)]
    empty_b = [torch.empty(4, 0, device=DEVICE)]
    d = [torch.empty(0, 0, device=DEVICE)]
    bias = [torch.zeros(4, device=DEVICE)]
    pre_gelu = [torch.empty(0, 0, device=DEVICE)]
    result = flagos_gemm.te_general_grouped_gemm_fl(
        B=empty_b,
        transb=False,
        A=empty_a,
        transa=False,
        D=d,
        D_type=None,
        m_splits=[0],
        bias=bias,
        bias_type=None,
        single_output=False,
        pre_gelu_out=pre_gelu,
        grad=True,
        workspace=[],
        workspaceSize=0,
        accumulate=False,
        use_split_accumulator=False,
        math_sm_count=0,
    )
    assert result is bias


# ---------------------------------------------------------------------------
# FlagOS softmax
# ---------------------------------------------------------------------------


def test_flagos_scaled_masked_softmax_int_mask_and_backward():
    backend = FlagOSBackend()
    inp = _tensor((4, 4, 16))
    mask = torch.zeros_like(inp, dtype=torch.int32)
    mask[..., 0] = 1
    out = backend.scaled_masked_softmax_forward(inp, mask, 1.0)
    assert out.shape == inp.shape and out.dtype == inp.dtype
    assert torch.isfinite(out).all()
    grad = backend.scaled_masked_softmax_backward(torch.randn_like(out), out, 1.0)
    assert grad.shape == out.shape


def test_flagos_scaled_masked_softmax_float_mask_expand_and_tensor_scale():
    inp = _tensor((2, 2, 4, 8))
    mask = torch.zeros(2, 1, 4, 8, dtype=torch.bfloat16, device=DEVICE)
    scale = torch.tensor(0.5, device=DEVICE)
    out = flagos_softmax.scaled_masked_softmax_forward_fl(inp, mask, scale)
    assert out.shape == inp.shape
    # Fully-masked row produces zeros instead of NaN.
    masked = torch.ones_like(inp, dtype=torch.int32)
    out_masked = flagos_softmax.scaled_masked_softmax_forward_fl(inp, masked, 1.0)
    assert torch.isfinite(out_masked).all()
    assert torch.all(out_masked == 0)
    # CPU mask is moved to the input device (device-mismatch branch).
    cpu_mask = torch.zeros(inp.shape, dtype=torch.int32)
    moved = flagos_softmax.scaled_masked_softmax_forward_fl(inp, cpu_mask, 1.0)
    assert moved.shape == inp.shape
    # Backward with tensor scale and float32 cast.
    grad = flagos_softmax.scaled_masked_softmax_backward_fl(
        torch.randn_like(out), out, torch.tensor(2.0, device=DEVICE)
    )
    assert grad.shape == out.shape and grad.dtype == out.dtype


# ---------------------------------------------------------------------------
# FlagOS multi-tensor ops
# ---------------------------------------------------------------------------


def test_flagos_multi_tensor_scale_and_l2norm():
    backend = FlagOSBackend()
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    src = [torch.ones(64, device=DEVICE), torch.full((32,), 2.0, device=DEVICE)]
    dst = [torch.zeros(64, device=DEVICE), torch.zeros(32, device=DEVICE)]
    backend.multi_tensor_scale(64, noop, [src, dst], 0.5)
    torch.testing.assert_close(dst[0], torch.full((64,), 0.5, device=DEVICE))
    torch.testing.assert_close(dst[1], torch.ones(32, device=DEVICE))
    backend.multi_tensor_scale_tensor(64, noop, [src, dst], torch.tensor(2.0, device=DEVICE))
    torch.testing.assert_close(dst[0], torch.full((64,), 2.0, device=DEVICE))
    total, dummy = backend.multi_tensor_l2norm(64, noop, [src], per_tensor=False)
    expected = torch.sqrt(torch.tensor(64 * 1.0 + 32 * 4.0, device=DEVICE))
    torch.testing.assert_close(total, expected)
    assert dummy.item() == 0.0
    total_pt, per_tensor = backend.multi_tensor_l2norm(64, noop, [src], per_tensor=True)
    torch.testing.assert_close(total_pt, expected)
    torch.testing.assert_close(per_tensor, torch.tensor([8.0, 8.0 * 2**0.5], device=DEVICE))
    # noop flag short-circuits.
    noop1 = torch.ones(1, dtype=torch.int32, device=DEVICE)
    before = [t.clone() for t in dst]
    backend.multi_tensor_scale(64, noop1, [src, dst], 3.0)
    for b, d in zip(before, dst):
        torch.testing.assert_close(b, d)
    z, z_dummy = backend.multi_tensor_l2norm(64, noop1, [src])
    assert z.item() == 0.0 and z_dummy.item() == 0.0
    # Inf/nan gradient sets the noop flag.
    noop_inf = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    nan_src = [torch.tensor([float("nan"), 1.0], device=DEVICE)]
    nan_dst = [torch.zeros(2, device=DEVICE)]
    backend.multi_tensor_scale(2, noop_inf, [nan_src, nan_dst], 1.0)
    assert noop_inf.item() == 1


def _adam_state(size=32, dtype=torch.float32):
    g = torch.full((size,), 0.5, dtype=dtype, device=DEVICE)
    p = torch.ones(size, dtype=dtype, device=DEVICE)
    m = torch.zeros(size, dtype=dtype, device=DEVICE)
    v = torch.zeros(size, dtype=dtype, device=DEVICE)
    return g, p, m, v


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("bias_correction", [0, 1])
def test_flagos_multi_tensor_adam_modes(mode, bias_correction):
    backend = FlagOSBackend()
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    g, p, m, v = _adam_state()
    before = p.clone()
    backend.multi_tensor_adam(
        32, noop, [[g], [p], [m], [v]], 0.01, 0.9, 0.99, 1e-8, 1, mode, bias_correction, 0.01
    )
    assert not torch.equal(p, before)
    assert torch.isfinite(p).all()


def test_flagos_multi_tensor_adam_master_strided_chunked_and_noop():
    backend = FlagOSBackend()
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    # 5-list master-weight update.
    g, p, m, v = _adam_state()
    master = torch.ones_like(p)
    backend.multi_tensor_adam(
        32, noop, [[g], [p], [m], [v], [master]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
    )
    torch.testing.assert_close(p, master)
    # Strided (non-contiguous) path.
    gs = torch.ones(64, device=DEVICE).view(8, 8).t()
    ps = torch.ones(64, device=DEVICE).view(8, 8).t()
    ms = torch.zeros(64, device=DEVICE).view(8, 8).t()
    vs = torch.zeros(64, device=DEVICE).view(8, 8).t()
    backend.multi_tensor_adam(
        64, noop, [[gs], [ps], [ms], [vs]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.01
    )
    assert ps.shape == (8, 8)
    # Chunked path (> 4M elements forces multiple chunks).
    big = (1 << 21) + 10
    g2 = torch.ones(big, device=DEVICE)
    p2 = torch.ones(big, device=DEVICE)
    m2 = torch.zeros(big, device=DEVICE)
    v2 = torch.zeros(big, device=DEVICE)
    backend.multi_tensor_adam(
        1024, noop, [[g2], [p2], [m2], [v2]], 0.01, 0.9, 0.99, 1e-8, 1, 1, 1, 0.01
    )
    assert torch.isfinite(p2[0])
    # noop skips update.
    noop1 = torch.ones(1, dtype=torch.int32, device=DEVICE)
    g, p, m, v = _adam_state()
    before = p.clone()
    backend.multi_tensor_adam(32, noop1, [[g], [p], [m], [v]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0)
    torch.testing.assert_close(p, before)


def test_flagos_multi_tensor_adam_validation_errors():
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    g, p, m, v = _adam_state()
    with pytest.raises(AssertionError, match="Expected 4 or 5 tensor lists"):
        flagos_fused_adam.multi_tensor_adam_fl(
            32, noop, [[g], [p], [m]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )
    with pytest.raises(AssertionError, match="No tensors provided"):
        flagos_fused_adam.multi_tensor_adam_fl(
            32, noop, [[], [], [], []], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )
    with pytest.raises(AssertionError, match="List 1 has 0 tensors"):
        flagos_fused_adam.multi_tensor_adam_fl(
            32, noop, [[g], [], [m], [v]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0
        )


def test_flagos_multi_tensor_adam_param_remainder():
    backend = FlagOSBackend()
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    g = torch.full((32,), 0.5, device=DEVICE)
    p16 = torch.ones(32, device=DEVICE).to(torch.bfloat16).view(torch.int16).clone()
    rem = torch.zeros(32, dtype=torch.int16, device=DEVICE)
    m = torch.zeros(32, device=DEVICE)
    v = torch.zeros(32, device=DEVICE)
    before = p16.clone()
    backend.multi_tensor_adam_param_remainder(
        32, noop, [[g], [p16], [m], [v], [rem]], 0.01, 0.9, 0.99, 1e-8, 2, 0, 1, 0.01
    )
    assert p16.dtype == torch.int16 and rem.dtype == torch.int16
    assert not torch.equal(p16, before)
    # noop returns early.
    noop1 = torch.ones(1, dtype=torch.int32, device=DEVICE)
    p_before = p16.clone()
    backend.multi_tensor_adam_param_remainder(
        32, noop1, [[g], [p16], [m], [v], [rem]], 0.01, 0.9, 0.99, 1e-8, 2, 1, 1, 0.01
    )
    assert torch.equal(p_before, p16)


def test_flagos_multi_tensor_adam_capturable_variants():
    backend = FlagOSBackend()
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    g, p, m, v = _adam_state()
    backend.multi_tensor_adam_capturable(
        32, noop, [[g], [p], [m], [v]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0, 1.0
    )
    assert torch.isfinite(p).all()
    g, p, m, v = _adam_state()
    master = torch.ones_like(p)
    backend.multi_tensor_adam_capturable_master(
        32, noop, [[g], [p], [m], [v], [master]], 0.01, 0.9, 0.99, 1e-8, 1, 0, 1, 0.0, 1.0
    )
    torch.testing.assert_close(p, master)


def test_flagos_multi_tensor_adam_fp8():
    backend = FlagOSBackend()
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    for fp8_dtype, torch_dtype in ((7, torch.float8_e4m3fn), (8, torch.float8_e5m2)):
        g = torch.full((32,), 0.5, device=DEVICE)
        param = torch.zeros(32, dtype=torch_dtype, device=DEVICE)
        m = torch.zeros(32, device=DEVICE)
        v = torch.zeros(32, device=DEVICE)
        master = torch.ones(32, device=DEVICE)
        scales = torch.ones(32, device=DEVICE)
        amaxes = torch.zeros(32, device=DEVICE)
        scale_invs = torch.ones(32, device=DEVICE)
        backend.multi_tensor_adam_fp8(
            32,
            noop,
            [[g], [param], [m], [v], [master], [scales], [amaxes], [scale_invs]],
            0.01,
            0.9,
            0.99,
            1e-8,
            1,
            0,
            1,
            0.0,
            fp8_dtype,
        )
        assert param.dtype == torch_dtype
        assert amaxes[0].item() > 0
        torch.testing.assert_close(scale_invs, scales.reciprocal())
    # uint8 backed storage path.
    g = torch.full((32,), 0.5, device=DEVICE)
    param_u8 = torch.zeros(32, dtype=torch.uint8, device=DEVICE)
    m = torch.zeros(32, device=DEVICE)
    v = torch.zeros(32, device=DEVICE)
    master = torch.ones(32, device=DEVICE)
    scales = torch.ones(32, device=DEVICE)
    amaxes = torch.zeros(32, device=DEVICE)
    scale_invs = torch.ones(32, device=DEVICE)
    backend.multi_tensor_adam_fp8(
        32,
        noop,
        [[g], [param_u8], [m], [v], [master], [scales], [amaxes], [scale_invs]],
        0.01,
        0.9,
        0.99,
        1e-8,
        1,
        0,
        1,
        0.0,
        7,
    )
    assert param_u8.dtype == torch.uint8
    with pytest.raises(ValueError, match="Unsupported FP8 dtype"):
        backend.multi_tensor_adam_fp8(
            32,
            noop,
            [[g], [param_u8], [m], [v], [master], [scales], [amaxes], [scale_invs]],
            0.01,
            0.9,
            0.99,
            1e-8,
            1,
            0,
            1,
            0.0,
            99,
        )


# ---------------------------------------------------------------------------
# FlagOS fused RoPE
# ---------------------------------------------------------------------------


def test_flagos_fused_rope_layouts_and_errors():
    backend = FlagOSBackend()
    s, b, h, d = 16, 2, 4, 16
    freqs = torch.randn(s, 1, 1, d // 2, dtype=torch.float32, device=DEVICE)
    start_positions = torch.arange(0, s, dtype=torch.int32, device=DEVICE)
    sbhd = _tensor((s, b, h, d))
    for inp, fmt in (
        (sbhd, NVTE_QKV_Format.NVTE_SBHD),
        (sbhd.permute(1, 0, 2, 3).contiguous(), NVTE_QKV_Format.NVTE_BSHD),
    ):
        out = backend.fused_rope_forward(inp, freqs, None, fmt, False, None, 1, 0)
        assert out.shape == inp.shape and out.dtype == inp.dtype
        grad = backend.fused_rope_backward(
            torch.randn_like(out), freqs, None, fmt, False, None, 1, 0
        )
        assert grad.shape == inp.shape
    # Interleaved + explicit start positions.
    out = backend.fused_rope_forward(
        sbhd, freqs, start_positions, NVTE_QKV_Format.NVTE_SBHD, True, None, 1, 0
    )
    assert out.shape == sbhd.shape
    # THD format with cu_seqlens.
    cu_seqlens = torch.tensor([0, 2, 4], dtype=torch.int32, device=DEVICE)
    thd = _tensor((4, h, d))
    thd_freqs = torch.randn(16, 1, 1, d // 2, dtype=torch.float32, device=DEVICE)
    out = backend.fused_rope_forward(
        thd, thd_freqs, None, NVTE_QKV_Format.NVTE_THD, False, cu_seqlens, 1, 0
    )
    assert out.shape == thd.shape
    # Validation errors.
    with pytest.raises(ValueError, match="THD"):
        flagos_fused_rope.fused_rope_forward_fl(
            sbhd, freqs, None, NVTE_QKV_Format.NVTE_THD, False, None, 1, 0
        )
    with pytest.raises(ValueError, match="3D tensor for THD"):
        flagos_fused_rope.fused_rope_forward_fl(
            sbhd, thd_freqs, None, NVTE_QKV_Format.NVTE_THD, False, cu_seqlens, 1, 0
        )
    with pytest.raises(ValueError, match="4D tensor"):
        flagos_fused_rope.fused_rope_forward_fl(
            thd, freqs, None, NVTE_QKV_Format.NVTE_SBHD, False, None, 1, 0
        )
    with pytest.raises(ValueError, match="last dimension"):
        flagos_fused_rope.fused_rope_forward_fl(
            thd,
            torch.randn(16, 1, 1, 32, dtype=torch.float32, device=DEVICE),
            None,
            NVTE_QKV_Format.NVTE_THD,
            False,
            cu_seqlens,
            1,
            0,
        )
    with pytest.raises(ValueError, match="sequence length is too short"):
        flagos_fused_rope.fused_rope_forward_fl(
            sbhd,
            torch.randn(4, 1, 1, d // 2, dtype=torch.float32, device=DEVICE),
            None,
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            None,
            1,
            0,
        )


def test_flagos_fused_qkv_rope_and_validation():
    backend = FlagOSBackend()
    s, b, h, d = 16, 2, 4, 16
    qkv = _tensor((s, b, h, 3 * d))
    q_freqs = torch.randn(s, 1, 1, d // 2, dtype=torch.float32, device=DEVICE)
    k_freqs = torch.randn(s, 1, 1, d // 2, dtype=torch.float32, device=DEVICE)
    q, k, v = backend.fused_qkv_rope_forward(
        qkv, q_freqs, k_freqs, None, [d, d, d], NVTE_QKV_Format.NVTE_SBHD, False, 1, 0
    )
    assert q.shape == (s, b, h, d)
    assert k.shape == (s, b, h, d)
    assert v.shape == (s, b, h, d)
    grad = backend.fused_qkv_rope_backward(
        _tensor((s, b, h, d)),
        _tensor((s, b, h, d)),
        _tensor((s, b, h, d)),
        q_freqs,
        k_freqs,
        [d, d, d],
        NVTE_QKV_Format.NVTE_SBHD,
        False,
        1,
        0,
    )
    assert grad.shape == (s, b, h, 3 * d)
    # Validation errors in helpers.
    with pytest.raises(ValueError, match="4D tensor"):
        flagos_fused_rope._check_freqs(torch.zeros(4, 1, 1), "freqs")
    with pytest.raises(ValueError, match="must have shape"):
        flagos_fused_rope._check_freqs(torch.zeros(4, 2, 1, 4), "freqs")
    with pytest.raises(TypeError, match="float32"):
        flagos_fused_rope._check_freqs(torch.zeros(4, 1, 1, 4, dtype=torch.float16), "freqs")
    with pytest.raises(ValueError, match="exactly three"):
        flagos_fused_rope._check_qkv_splits([4, 4])
    with pytest.raises(ValueError, match="must be positive"):
        flagos_fused_rope._check_qkv_splits([0, 4, 4])
    with pytest.raises(ValueError, match="equal K and V"):
        flagos_fused_rope._check_qkv_splits([4, 4, 8])
    with pytest.raises(ValueError, match="integer multiple"):
        flagos_fused_rope._check_qkv_splits([6, 4, 4])
    with pytest.raises(ValueError, match="sum of qkv split sizes"):
        backend.fused_qkv_rope_forward(
            qkv[..., : 2 * d].contiguous(),
            q_freqs,
            k_freqs,
            None,
            [d, d, d],
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            1,
            0,
        )
    with pytest.raises(ValueError, match="contiguous"):
        backend.fused_qkv_rope_forward(
            qkv.transpose(0, 1),
            q_freqs,
            k_freqs,
            None,
            [d, d, d],
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            1,
            0,
        )
    with pytest.raises(ValueError, match="4D tensor"):
        backend.fused_qkv_rope_forward(
            qkv.reshape(s * b, h, 3 * d),
            q_freqs,
            k_freqs,
            None,
            [d, d, d],
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            1,
            0,
        )
    with pytest.raises(ValueError, match="rotary dimension"):
        backend.fused_qkv_rope_forward(
            qkv,
            q_freqs,
            torch.randn(s, 1, 1, d, dtype=torch.float32, device=DEVICE),
            None,
            [d, d, d],
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            1,
            0,
        )
    with pytest.raises(ValueError, match="value split"):
        backend.fused_qkv_rope_forward(
            qkv,
            torch.randn(s, 1, 1, 32, dtype=torch.float32, device=DEVICE),
            torch.randn(s, 1, 1, 32, dtype=torch.float32, device=DEVICE),
            None,
            [d, d, d],
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            1,
            0,
        )


def test_flagos_rope_block_selection_helpers():
    assert flagos_fused_rope._next_power_of_2(7) == 8
    assert flagos_fused_rope._choose_block_d(256) == 128
    assert flagos_fused_rope._choose_block_d(8) == 16
    assert flagos_fused_rope._choose_rope_block_h(8) == 4
    assert flagos_fused_rope._choose_rope_block_h(16) == 8
    assert flagos_fused_rope._choose_qkv_block_h(4) == 4
    assert flagos_fused_rope._choose_qkv_block_h(32) == 8
    assert flagos_fused_rope._num_warps(4) == 4
    assert flagos_fused_rope._num_warps(32) == 8


# ---------------------------------------------------------------------------
# FlagOS FlashAttentionFL adapter (forward only; backward hits a FlagTree
# Triton compile error on PPU, tracked in the defect notes)
# ---------------------------------------------------------------------------


def test_flagos_flash_attention_adapter_metadata_and_hook():
    fa = flagos_attention_backends().FlashAttentionFL(softmax_scale=0.125)
    assert fa.backend_name == "flagos"
    assert fa.use_FAv2_bwd is False
    keys = torch.nn.modules.module._IncompatibleKeys(
        missing_keys=["fused_attention._extra_state"],
        unexpected_keys=["fused_attention._extra_state"],
    )
    for hook in fa._load_state_dict_post_hooks.values():
        hook(fa, keys)
    assert keys.missing_keys == [] and keys.unexpected_keys == []


def test_flagos_flash_attention_forward_matches_reference():
    FA = flagos_attention_backends().FlashAttentionFL
    fa = FA(softmax_scale=0.125)
    fa.train()
    s, b, h, d = 16, 2, 4, 16
    torch.manual_seed(0)
    q, k, v = _tensor((s, b, h, d)), _tensor((s, b, h, d)), _tensor((s, b, h, d))
    out = fa._forward_impl(q, k, v, qkv_layout="sbh3d", attn_mask_type="causal")
    assert out.shape == (s, b, h * d)
    ref = (
        torch.nn.functional.scaled_dot_product_attention(
            q.permute(1, 2, 0, 3),
            k.permute(1, 2, 0, 3),
            v.permute(1, 2, 0, 3),
            is_causal=True,
            scale=0.125,
        )
        .permute(2, 0, 1, 3)
        .reshape(s, b, h * d)
    )
    torch.testing.assert_close(out.float(), ref.float(), atol=0.05, rtol=0.05)
    # Non-causal path.
    out_nc = fa._forward_impl(q, k, v, qkv_layout="sbh3d", attn_mask_type="no_mask")
    ref_nc = (
        torch.nn.functional.scaled_dot_product_attention(
            q.permute(1, 2, 0, 3),
            k.permute(1, 2, 0, 3),
            v.permute(1, 2, 0, 3),
            is_causal=False,
            scale=0.125,
        )
        .permute(2, 0, 1, 3)
        .reshape(s, b, h * d)
    )
    torch.testing.assert_close(out_nc.float(), ref_nc.float(), atol=0.05, rtol=0.05)


def test_flagos_flash_attention_forward_validation_and_padding():
    FA = flagos_attention_backends().FlashAttentionFL
    fa = FA(softmax_scale=0.125)
    s, b, h, d = 16, 2, 4, 16
    q, k, v = _tensor((s, b, h, d)), _tensor((s, b, h, d)), _tensor((s, b, h, d))
    with pytest.raises(AssertionError, match="only supports FP16 and BF16"):
        fa._forward_impl(q.float(), k.float(), v.float(), qkv_layout="sbh3d")
    with pytest.raises(AssertionError, match="does not support qkv_layout"):
        fa._forward_impl(q, k, v, qkv_layout="bshd")
    with pytest.raises(RuntimeError, match="Please provide attention_mask"):
        fa._forward_impl(q, k, v, qkv_layout="sbh3d", attn_mask_type="padding")
    # Self-attention padding mask derives cu_seqlens.
    mask = torch.zeros(b, 1, 1, s, dtype=torch.bool, device=DEVICE)
    mask[..., : s // 2] = True
    out = fa._forward_impl(
        q, k, v, attention_mask=mask, qkv_layout="sbh3d", attn_mask_type="padding"
    )
    assert out.shape == (s, b, h * d)
    # Context parallelism is rejected.
    original = flagos_attention_backends().get_distributed_world_size
    flagos_attention_backends().get_distributed_world_size = lambda group: 2
    try:
        with pytest.raises(AssertionError, match="context parallel"):
            fa._forward_impl(q, k, v, qkv_layout="sbh3d", cp_group=[object()])
    finally:
        flagos_attention_backends().get_distributed_world_size = original


# ---------------------------------------------------------------------------
# Context-parallel mask / collective utilities (backends/fa_utils.py)
# ---------------------------------------------------------------------------


def test_fa_utils_masks_and_cp_info(monkeypatch):
    causal = fa_utils.create_cp_causal_mask(4, 8, 1, DEVICE, torch.float32)
    assert causal.shape == (4, 8)
    # Rank 1 starts at global query position 4; kv columns 0..4 stay visible.
    assert torch.isneginf(causal[0, 5]) and causal[0, 4] == 0
    window = fa_utils.create_cp_window_mask(4, 8, 0, (1, 1), DEVICE, torch.float32)
    assert torch.isneginf(window[2, 0]) and window[2, 1] == 0
    assert window[2, 3] == 0 and torch.isneginf(window[2, 4])
    unlimited = fa_utils.create_cp_window_mask(4, 8, 0, (-1, -1), DEVICE, torch.float32)
    assert unlimited.abs().max() == 0
    assert fa_utils.get_cp_info(None) == (1, 0, False)
    monkeypatch.setattr(fa_utils.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(fa_utils.dist, "get_rank", lambda group: 1)
    assert fa_utils.get_cp_info(object()) == (2, 1, True)


def test_fa_utils_collective_world_size_one(monkeypatch):
    monkeypatch.setattr(fa_utils.dist, "get_world_size", lambda group: 1)
    tensor = torch.randn(4, 2, 8, 16, device=DEVICE)
    assert fa_utils.all_gather_along_seq(tensor, None) is tensor
    assert fa_utils.reduce_scatter_along_seq(tensor, None) is tensor


def test_fa_utils_collective_roundtrip_with_mocked_dist(monkeypatch):
    monkeypatch.setattr(fa_utils.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(fa_utils.dist, "get_rank", lambda group: 0)

    def fake_all_gather(out_list, tensor, group=None):
        for idx, slot in enumerate(out_list):
            slot.copy_(tensor + idx)

    def fake_reduce_scatter(out, tensor, group=None):
        if isinstance(tensor, list):
            # dist.reduce_scatter(local_grad, grad_list): grad_list already
            # holds the per-chunk slices produced by torch.chunk.
            out.copy_(tensor[0] + tensor[1])
        else:
            chunks = tensor.chunk(2, dim=2)
            out.copy_(chunks[0] + chunks[1])

    monkeypatch.setattr(fa_utils.dist, "all_gather", fake_all_gather)
    monkeypatch.setattr(fa_utils.dist, "reduce_scatter", fake_reduce_scatter)
    monkeypatch.setattr(fa_utils.dist, "reduce_scatter_tensor", fake_reduce_scatter)
    tensor = torch.ones(4, 2, 8, 16, device=DEVICE, requires_grad=True)
    gathered = fa_utils.all_gather_along_seq(tensor, None, seq_dim=2)
    assert gathered.shape == (4, 2, 16, 16)
    torch.testing.assert_close(gathered[:, :, 8:], torch.full((4, 2, 8, 16), 2.0, device=DEVICE))
    gathered.sum().backward()
    assert tensor.grad.shape == tensor.shape
    reduced = fa_utils.reduce_scatter_along_seq(tensor.detach(), None, seq_dim=2)
    assert reduced.shape == (4, 2, 4, 16)
    torch.testing.assert_close(reduced, torch.full((4, 2, 4, 16), 2.0, device=DEVICE))


# ---------------------------------------------------------------------------
# CUDA vendor adapter (in PPU applicable scope) via a recording fake tex
# ---------------------------------------------------------------------------

_SENTINEL = object()


class _Recorder:
    """Callable namespace recording forwarded calls and attribute chains."""

    def __init__(self, name="tex"):
        self.name = name
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((self.name, args, kwargs))
        return _SENTINEL

    def __getattr__(self, item):
        child = _Recorder(f"{self.name}.{item}")
        self.calls.append((item, (), {}))
        return child


class _FakeEnum:
    def __init__(self, name):
        self.name = name

    def __call__(self, value):
        return (self.name, value)


class _CallableEnum:
    def __init__(self, name, **attrs):
        self.name = name
        for key, value in attrs.items():
            setattr(self, key, value)

    def __call__(self, value):
        return (self.name, value)


class _FakeTex(_Recorder):
    def __init__(self):
        super().__init__("tex")
        self.DType = _FakeEnum("DType")
        self.NVTE_QKV_Layout = _FakeEnum("NVTE_QKV_Layout")
        self.NVTE_Bias_Type = _FakeEnum("NVTE_Bias_Type")
        self.NVTE_Mask_Type = _FakeEnum("NVTE_Mask_Type")
        self.NVTE_Softmax_Type = _FakeEnum("NVTE_Softmax_Type")
        self.NVTE_QKV_Format = _FakeEnum("NVTE_QKV_Format")
        self.CommOverlapType = _CallableEnum("CommOverlapType", RS=("CommOverlapType", 0))

    def get_fused_attn_backend(self, *args, **kwargs):
        return 1


def _cuda_backend_with_fake_tex():
    backend = CUDABackend()
    backend._tex = _FakeTex()
    return backend


def test_cuda_backend_availability_disabled_in_ppu_image():
    # PPU CI image builds without the NVIDIA extension and sets TE_FL_SKIP_CUDA=1.
    assert CUDABackend.check_available() is False
    assert CUDABackend().is_available() is False


def test_cuda_backend_attention_and_flash_class():
    backend = _cuda_backend_with_fake_tex()
    cls = backend.get_flash_attention_class()
    assert cls is FlashAttentionCUDA
    from transformer_engine.pytorch.attention.dot_product_attention.utils import (
        AttentionParams,
    )

    params = AttentionParams(
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        batch_size=2,
        num_heads=4,
        num_gqa_groups=4,
        max_seqlen_q=16,
        max_seqlen_kv=16,
        head_dim_qk=16,
        head_dim_v=16,
        attn_mask_type="causal",
    )
    result = backend.get_attention_backend(params)
    assert len(result) == 6


def test_cuda_backend_quantization_wrappers():
    backend = _cuda_backend_with_fake_tex()
    quantizer = SimpleNamespace(dtype=7)
    assert backend.quantize(_tensor(), quantizer, None, None) is _SENTINEL
    assert quantizer.dtype == ("DType", 7)
    assert backend.bgrad_quantize(_tensor(), SimpleNamespace(dtype=7)) is _SENTINEL
    assert backend.group_quantize(_tensor(), SimpleNamespace(dtype=7), 2, [4, 4], None) is _SENTINEL
    assert backend.bgrad_group_quantize(_tensor(), None, 2, [4, 4], None) is _SENTINEL
    assert backend.dequantize(_tensor(), DType.kBFloat16) is _SENTINEL
    assert backend.dequantize(_tensor(), None) is _SENTINEL
    # Quantizer without dtype attribute is passed through untouched.
    assert backend.quantize(_tensor(), object(), None, None) is _SENTINEL


def test_cuda_backend_generic_gemm_forwarding():
    backend = _cuda_backend_with_fake_tex()
    result = backend.generic_gemm(
        _tensor(),
        True,
        _tensor(),
        False,
        _tensor(),
        None,
        DType.kBFloat16,
        None,
        DType.kBFloat16,
        False,
        None,
        False,
        torch.empty(1, device=DEVICE),
        0,
        False,
        False,
    )
    assert result is _SENTINEL
    result = backend.generic_gemm(
        _tensor(),
        True,
        _tensor(),
        False,
        _tensor(),
        None,
        DType.kBFloat16,
        None,
        DType.kBFloat16,
        False,
        None,
        False,
        torch.empty(1, device=DEVICE),
        0,
        False,
        False,
        comm_overlap=object(),
        comm_type=0,
        extra_output=None,
        bulk_overlap=False,
        alpha=1.0,
        beta=None,
    )
    assert result is _SENTINEL


def test_cuda_backend_activation_and_softmax_wrappers():
    backend = _cuda_backend_with_fake_tex()
    for name in (
        "glu",
        "gelu",
        "geglu",
        "qgelu",
        "qgeglu",
        "relu",
        "reglu",
        "srelu",
        "sreglu",
        "silu",
        "swiglu",
    ):
        assert getattr(backend, name)(_tensor(), None) is _SENTINEL
    assert backend.clamped_swiglu(_tensor(), None, 7.0, 1.702, 1.0) is _SENTINEL
    for name in (
        "dglu",
        "dgelu",
        "dgeglu",
        "dqgelu",
        "dqgeglu",
        "drelu",
        "dreglu",
        "dsrelu",
        "dsreglu",
        "dsilu",
        "dswiglu",
    ):
        assert getattr(backend, name)(_tensor(), _tensor(), None) is _SENTINEL
    assert backend.clamped_dswiglu(_tensor(), _tensor(), None) is _SENTINEL
    for name in (
        "dbias_dgelu",
        "dbias_dsilu",
        "dbias_drelu",
        "dbias_dqgelu",
        "dbias_dsrelu",
    ):
        assert getattr(backend, name)(_tensor(), _tensor(), None) is _SENTINEL
    for name in (
        "scaled_softmax_forward",
        "scaled_upper_triang_masked_softmax_forward",
        "scaled_aligned_causal_masked_softmax_forward",
    ):
        assert getattr(backend, name)(_tensor(), 1.0) is _SENTINEL
    for name in (
        "scaled_softmax_backward",
        "scaled_masked_softmax_backward",
        "scaled_upper_triang_masked_softmax_backward",
        "scaled_aligned_causal_masked_softmax_backward",
    ):
        assert getattr(backend, name)(_tensor(), _tensor(), 1.0) is _SENTINEL
    assert backend.scaled_masked_softmax_forward(_tensor(), _tensor(), 1.0) is _SENTINEL


def test_cuda_backend_moe_and_normalization_wrappers():
    backend = _cuda_backend_with_fake_tex()
    assert backend.moe_permute_fwd(_tensor(), DType.kBFloat16, None, 8, [], 32) is _SENTINEL
    assert backend.moe_permute_bwd(_tensor(), DType.kBFloat16, None, None, 8, 2) is _SENTINEL
    assert backend.moe_unpermute_fwd(_tensor(), DType.kBFloat16, None, None, 8, 2) is _SENTINEL
    assert backend.moe_unpermute_bwd(_tensor(), _tensor(), DType.kBFloat16, None, None) is _SENTINEL
    assert (
        backend.layernorm_fwd(
            _tensor(), _tensor(), None, 1e-5, None, None, DType.kBFloat16, 0, False
        )
        is _SENTINEL
    )
    assert (
        backend.layernorm_fwd(_tensor(), _tensor(), None, 1e-5, None, None, None, 0, False)
        is _SENTINEL
    )
    assert (
        backend.layernorm_bwd(_tensor(), _tensor(), _tensor(), _tensor(), _tensor(), 0, False)
        is _SENTINEL
    )
    assert (
        backend.rmsnorm_fwd(_tensor(), _tensor(), 1e-5, None, None, DType.kBFloat16, 0, False)
        is _SENTINEL
    )
    assert backend.rmsnorm_bwd(_tensor(), _tensor(), _tensor(), _tensor(), 0, False) is _SENTINEL
    assert (
        backend.rmsnorm_bwd_add(_tensor(), _tensor(), _tensor(), _tensor(), _tensor(), 0, False)
        is _SENTINEL
    )
    assert backend.multi_tensor_quantize([_tensor()], [None]) is _SENTINEL
    assert backend.split_quantize(_tensor(), [4], [None]) is _SENTINEL
    assert backend.fp8_transpose(_tensor(), DType.kFloat8E4M3) is _SENTINEL


def test_cuda_backend_grouped_gemm_and_layout_wrappers():
    backend = _cuda_backend_with_fake_tex()
    assert (
        backend.te_general_grouped_gemm(
            [_tensor()],
            False,
            [_tensor()],
            False,
            None,
            DType.kBFloat16,
            [4],
            [],
            DType.kBFloat16,
            False,
            [],
            False,
            [],
            0,
            False,
            False,
            0,
        )
        is _SENTINEL
    )
    assert (
        backend.te_general_grouped_gemm(
            [_tensor()],
            False,
            [_tensor()],
            False,
            None,
            None,
            [4],
            [],
            None,
            False,
            [],
            False,
            [],
            0,
            False,
            False,
            0,
        )
        is _SENTINEL
    )
    assert backend.te_general_grouped_gemm_for_grouped_tensor() is _SENTINEL
    assert backend.te_general_grouped_gemm_for_discrete_in() is _SENTINEL
    assert backend.te_general_grouped_gemm_for_discrete_out() is _SENTINEL
    assert backend.swap_first_dims(_tensor(), None) is _SENTINEL
    assert backend.nvfp4_data_transpose(_tensor()) is _SENTINEL
    assert backend.swizzle_scales_for_gemm_(_tensor()) is _SENTINEL
    assert backend.grouped_swizzle_for_gemm(_tensor(), True, True) is _SENTINEL
    assert backend.splits_to_offsets([4, 4], 64) is _SENTINEL
    assert (
        backend.splits_to_offsets_multi(
            [4], "cuda", strides=[1], include_leading_zero=True, dtypes=[6]
        )
        is _SENTINEL
    )
    assert backend.copy_data_ptrs_to_device([_tensor()], "cuda") is _SENTINEL
    assert backend.bulk_allocate([[4, 4]], [6]) is _SENTINEL
    assert backend.create_empty_quantized_tensor(None, [4, 4], 6, "cuda", False) is _SENTINEL
    assert backend.group_dequantize(_tensor(), None) is _SENTINEL
    assert backend.get_grouped_gemm_setup_workspace_size(2) is _SENTINEL
    assert backend.multi_tensor_pad_last_dim([_tensor()], 16) is _SENTINEL
    assert backend.multi_tensor_swizzle_scales_for_gemm_([_tensor()], True, True) is _SENTINEL
    assert backend.multi_tensor_transpose_to_bhsd([_tensor()], 0) is _SENTINEL
    assert backend.cusolvermp_ctx_create(0, 1, 0) is _SENTINEL
    assert backend.cusolvermp_ctx_destroy(0) is _SENTINEL
    assert backend.newton_schulz(0, 4, 4, _tensor(), 5, None) is _SENTINEL
    assert backend.nvfp4_quantize_with_amax(_tensor(), None, _tensor(), _tensor()) is _SENTINEL
    assert (
        backend.nvfp4_group_quantize_with_amax(_tensor(), None, 2, [4, 4], _tensor(), _tensor())
        is _SENTINEL
    )
    assert (
        backend.swizzle_scales_and_pack_ptrs_for_discrete_weights(
            [_tensor()], [_tensor()], 0, "cuda"
        )
        is _SENTINEL
    )


def test_cuda_backend_scaling_wrappers():
    backend = _cuda_backend_with_fake_tex()
    assert (
        backend.fused_amax_and_scale_update_after_reduction(
            _tensor(), [_tensor()], [_tensor()], "max", DType.kFloat8E4M3, 0.0
        )
        is _SENTINEL
    )
    assert (
        backend.fused_amax_and_scale_update_after_reduction(
            _tensor(), [_tensor()], [_tensor()], "max", None, 0.0
        )
        is _SENTINEL
    )
    assert (
        backend.fp8_block_scaling_compute_partial_amax(_tensor(), _tensor(), 4, 4, 0, 4)
        is _SENTINEL
    )
    assert (
        backend.fp8_block_scaling_partial_cast(
            _tensor(), _tensor(), _tensor(), 4, 4, 0, 4, DType.kFloat8E4M3
        )
        is _SENTINEL
    )
    assert backend.mxfp8_scaling_compute_partial_amax(_tensor(), _tensor(), 4, 4, 0, 4) is _SENTINEL
    assert (
        backend.mxfp8_scaling_partial_cast(
            _tensor(), _tensor(), _tensor(), 4, 4, 0, 4, DType.kFloat8E4M3
        )
        is _SENTINEL
    )
    assert backend.nvfp4_2d_compute_partial_amax(_tensor(), _tensor(), 4, 4, 0, 4) is _SENTINEL
    assert (
        backend.nvfp4_multi_tensor_compute_partial_amax(
            [_tensor()], [_tensor()], [_tensor()], [4], [4], [0], [4]
        )
        is _SENTINEL
    )
    assert backend.nvfp4_compute_global_scale(_tensor(), _tensor()) is _SENTINEL
    assert backend.nvfp4_compute_per_block_scale() is _SENTINEL
    assert backend.nvfp4_expand_scale_to_fp8() is _SENTINEL
    assert backend.nvfp4_fused_scale() is _SENTINEL
    assert (
        backend.nvfp4_multi_tensor_fused_scale(
            [_tensor()],
            [_tensor()],
            [_tensor()],
            [_tensor()],
            [_tensor()],
            [4],
            [4],
            [4],
            16,
        )
        is _SENTINEL
    )
    assert (
        backend.nvfp4_2d_partial_cast(_tensor(), _tensor(), _tensor(), _tensor(), 4, 4, 0, 4)
        is _SENTINEL
    )
    assert backend.nvfp4_multi_tensor_2d_partial_cast([_tensor()]) is _SENTINEL
    assert (
        backend.nvfp4_2d_multi_tensor_transpose(
            [_tensor()], [_tensor()], [_tensor()], [_tensor()], [4], [4]
        )
        is _SENTINEL
    )
    assert backend.compute_amax(_tensor(), _tensor()) is _SENTINEL


def test_cuda_backend_attention_and_router_wrappers():
    backend = _cuda_backend_with_fake_tex()
    result = backend.get_fused_attn_backend(
        True,
        DType.kBFloat16,
        DType.kBFloat16,
        9,
        0,
        2,
        0,
        0.0,
        8,
        8,
        64,
        64,
        64,
        64,
        -1,
        -1,
        False,
    )
    assert result == NVTE_Fused_Attn_Backend.NVTE_F16_arbitrary_seqlen
    result = backend.get_fused_attn_backend(
        True,
        None,
        None,
        None,
        None,
        None,
        None,
        0.0,
        8,
        8,
        64,
        64,
        64,
        64,
        -1,
        -1,
        False,
        cuda_graph=True,
        deterministic=True,
    )
    assert isinstance(result, NVTE_Fused_Attn_Backend)
    assert backend.fa_prepare_fwd(_tensor()) is _SENTINEL
    assert backend.fa_prepare_bwd(_tensor(), _tensor(), _tensor()) is _SENTINEL
    assert (
        backend.fused_attn_fwd(
            16,
            16,
            True,
            1.0,
            0.0,
            False,
            9,
            1,
            None,
            0,
            2,
            0,
            (-1, -1),
            0,
            None,
            None,
            _tensor(),
            _tensor(),
            _tensor(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            False,
            False,
        )
        is _SENTINEL
    )
    assert (
        backend.fused_attn_bwd(
            16,
            16,
            1.0,
            0.0,
            False,
            9,
            1,
            1,
            9,
            None,
            None,
            0,
            2,
            0,
            (-1, -1),
            0,
            False,
            None,
            None,
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
        )
        is _SENTINEL
    )
    assert (
        backend.fused_topk_with_score_function_fwd(
            _tensor(), 2, False, None, None, 1.0, "softmax", None
        )
        is _SENTINEL
    )
    assert (
        backend.fused_topk_with_score_function_bwd(
            _tensor(), _tensor(), _tensor(), _tensor(), 2, False, 1.0, "softmax", None
        )
        is _SENTINEL
    )
    assert backend.fused_score_for_moe_aux_loss_fwd(_tensor(), 2, "softmax") is _SENTINEL
    assert (
        backend.fused_score_for_moe_aux_loss_bwd(_tensor(), _tensor(), _tensor(), 2, "softmax")
        is _SENTINEL
    )
    assert backend.fused_moe_aux_loss_fwd(_tensor(), _tensor(), 8, 4, 8, 16, 2, 0.01) is _SENTINEL
    assert backend.fused_moe_aux_loss_bwd(_tensor(), _tensor(), 8, 16, _tensor()) is _SENTINEL


def test_cuda_backend_kv_cache_layout_and_rope_wrappers():
    backend = _cuda_backend_with_fake_tex()
    assert (
        backend.copy_to_kv_cache(
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            NVTE_QKV_Format.NVTE_SBHD,
            2,
            16,
            16,
            4,
            True,
        )
        is _SENTINEL
    )
    assert (
        backend.copy_to_kv_cache(
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            _tensor(),
            None,
            2,
            16,
            16,
            4,
            False,
        )
        is _SENTINEL
    )
    assert backend.convert_thd_to_bshd(_tensor(), _tensor(), 2, 16) is _SENTINEL
    assert backend.convert_bshd_to_thd(_tensor(), _tensor(), 8) is _SENTINEL
    freqs = torch.randn(16, 1, 1, 8, dtype=torch.float32, device=DEVICE)
    assert (
        backend.fused_rope_forward(
            _tensor(), freqs, None, NVTE_QKV_Format.NVTE_SBHD, False, None, 1, 0
        )
        is _SENTINEL
    )
    assert (
        backend.fused_rope_backward(
            _tensor(), freqs, None, NVTE_QKV_Format.NVTE_SBHD, False, None, 1, 0
        )
        is _SENTINEL
    )
    assert (
        backend.fused_qkv_rope_forward(
            _tensor(), freqs, freqs, None, [16, 16, 16], NVTE_QKV_Format.NVTE_SBHD, False, 1, 0
        )
        is _SENTINEL
    )
    assert (
        backend.fused_qkv_rope_backward(
            _tensor(),
            _tensor(),
            _tensor(),
            freqs,
            freqs,
            [16, 16, 16],
            NVTE_QKV_Format.NVTE_SBHD,
            False,
            1,
            0,
        )
        is _SENTINEL
    )


def test_cuda_backend_thd_nvshmem_and_optimizer_wrappers():
    backend = _cuda_backend_with_fake_tex()
    assert backend.dropout_fwd(_tensor(), 0.1) is _SENTINEL
    assert backend.dropout_bwd(_tensor(), _tensor(), 0.1) is _SENTINEL
    assert backend.get_cublasLt_version() is _SENTINEL
    assert backend.get_cudnn_version() is _SENTINEL
    assert backend.get_num_cublas_streams() is _SENTINEL
    assert backend.thd_read_half_tensor(_tensor(), _tensor(), 0) is _SENTINEL
    assert (
        backend.thd_second_half_lse_correction(_tensor(), _tensor(), _tensor(), False) is _SENTINEL
    )
    assert backend.thd_read_second_half_lse(_tensor(), _tensor(), False, 8) is _SENTINEL
    assert (
        backend.thd_out_correction(
            _tensor(), _tensor(), _tensor(), _tensor(), _tensor(), False, False
        )
        is _SENTINEL
    )
    assert (
        backend.thd_grad_correction(_tensor(), _tensor(), _tensor(), "first", "second") is _SENTINEL
    )
    assert backend.thd_get_partitioned_indices(_tensor(), 8, 2, 0) is _SENTINEL
    assert backend.init_nvshmem_backend(None) is _SENTINEL
    assert backend.create_nvshmem_tensor([4, 4], torch.float32) is _SENTINEL
    assert backend.nvshmem_send_on_current_stream(_tensor(), _tensor(), 0, _tensor()) is _SENTINEL
    assert backend.nvshmem_wait_on_current_stream(_tensor(), "set") is _SENTINEL
    assert backend.nvshmem_finalize() is _SENTINEL
    noop = torch.zeros(1, dtype=torch.int32, device=DEVICE)
    assert backend.multi_tensor_scale(32, noop, [[_tensor()], [_tensor()]], 1.0) is _SENTINEL
    assert (
        backend.multi_tensor_scale_tensor(32, noop, [[_tensor()], [_tensor()]], noop) is _SENTINEL
    )
    assert backend.multi_tensor_l2norm(32, noop, [[_tensor()]]) is _SENTINEL
    assert backend.multi_tensor_unscale_l2norm(32, noop, [[_tensor()]], noop) is _SENTINEL
    adam_args = (
        32,
        noop,
        [[_tensor()], [_tensor()], [_tensor()], [_tensor()]],
        0.01,
        0.9,
        0.99,
        1e-8,
        1,
        0,
        1,
        0.0,
    )
    assert backend.multi_tensor_adam(*adam_args) is _SENTINEL
    assert backend.multi_tensor_adam_param_remainder(*adam_args) is _SENTINEL
    assert backend.multi_tensor_adam_fp8(*adam_args, DType.kFloat8E4M3) is _SENTINEL
    assert backend.multi_tensor_adam_capturable(*adam_args, 1.0) is _SENTINEL
    assert backend.multi_tensor_adam_capturable_master(*adam_args, 1.0) is _SENTINEL
    assert (
        backend.multi_tensor_sgd(
            32, noop, [[_tensor()], [_tensor()]], 0.0, 0.0, 0.0, 0.01, False, True, False, 1.0
        )
        is _SENTINEL
    )
    assert (
        backend.multi_tensor_compute_scale_and_scale_inv(
            32, noop, [[_tensor()], [_tensor()]], 448.0, False, 1e-12
        )
        is _SENTINEL
    )
    assert backend.multi_tensor_compute_scale_inv_e8m0(32, noop, [[_tensor()]], 16) is _SENTINEL


def test_cuda_backend_comm_overlap_and_misc_wrappers():
    backend = _cuda_backend_with_fake_tex()
    assert backend.create_fp8_tensor_meta() is _SENTINEL
    assert backend.create_comm_overlap_helper() is _SENTINEL
    assert backend.create_comm_overlap([4, 4], torch.bfloat16, object(), 2) is _SENTINEL
    assert (
        backend.create_comm_overlap(
            [4, 4], torch.bfloat16, object(), 2, comm_type=0, use_cublasmp=False
        )
        is _SENTINEL
    )
    assert backend.create_comm_overlap_p2p([4, 4], torch.bfloat16, object(), 2, 0) is _SENTINEL
    assert (
        backend.create_comm_overlap_p2p(
            [4, 4], torch.bfloat16, object(), 2, None, use_cublasmp=True
        )
        is _SENTINEL
    )
    assert backend.device_supports_multicast() is _SENTINEL
    assert backend.ubuf_built_with_mpi() is _SENTINEL
    assert backend.get_stream_priority_range() is _SENTINEL
    assert backend.bulk_overlap_ag_with_external_gemm(None, None, None) is _SENTINEL
    assert backend.fused_multi_row_padding(_tensor(), _tensor(), [1], [1]) is _SENTINEL
    assert backend.fused_multi_row_unpadding(_tensor(), _tensor(), [1], [1]) is _SENTINEL


def test_cuda_backend_register_ops_skips_when_unavailable():
    registry = OpRegistry()
    cuda_register_ops.register_builtins(registry)
    assert registry.snapshot().impls_by_op == {}


def test_cuda_backend_register_ops_structure_when_available(monkeypatch):
    monkeypatch.setattr(CUDABackend, "is_available", lambda self: True)
    registry = OpRegistry()
    cuda_register_ops.register_builtins(registry)
    snap = registry.snapshot()
    impls = [impl for op_impls in snap.impls_by_op.values() for impl in op_impls]
    assert len(impls) >= 140
    assert all(impl.impl_id == "vendor.cuda" and impl.vendor == "CUDA" for impl in impls)
    sample = snap.impls_by_op["rmsnorm_fwd"][0]
    assert sample.kind.name == "VENDOR" and sample.priority == 100
    assert sample.is_available() is True
    for op in (
        "layernorm_fwd",
        "rmsnorm_fwd",
        "generic_gemm",
        "fused_attn_fwd",
        "copy_to_kv_cache",
        "multi_tensor_adam",
        "create_empty_quantized_tensor",
        "get_grouped_gemm_setup_workspace_size",
    ):
        assert op in snap.impls_by_op, f"CUDA backend missing op {op}"


def test_cuda_flash_attention_adapter_lazy_native_init(monkeypatch):
    import transformer_engine.pytorch.attention.dot_product_attention.backends as dpa_backends

    fa = FlashAttentionCUDA(softmax_scale=0.125, layer_number=3)
    assert fa.backend_name == "cuda"
    assert fa._init_params["softmax_scale"] == 0.125
    assert fa._init_params["layer_number"] == 3

    class _FakeNative:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(dpa_backends, "FlashAttention", _FakeNative)
    fa._ensure_native_flash_attn()
    assert isinstance(fa._native_flash_attn, _FakeNative)
    assert fa._native_flash_attn.kwargs["softmax_scale"] == 0.125

    monkeypatch.setattr(dpa_backends, "FlashAttention", None)
    broken = FlashAttentionCUDA(softmax_scale=0.25)
    with pytest.raises(RuntimeError, match="FlashAttention class is None"):
        broken._ensure_native_flash_attn()


# ---------------------------------------------------------------------------
# Vendor ABI compatibility bridge (backends/vendor/compat.py)
# ---------------------------------------------------------------------------


def test_vendor_compat_current_abi_passthrough():
    calls = []

    def current(*args, **kwargs):
        calls.append((args, kwargs))
        return "ok"

    compat = vendor_compat.VendorTECompat(SimpleNamespace(clamped_swiglu=current), "CUDA")
    assert compat.clamped_swiglu("x", None, 7.0, 1.702, 1.0) == "ok"
    assert len(calls) == 1
    # Non-upgraded operations are returned unchanged and need no wrapping.
    attribute = vendor_compat.VendorTECompat(SimpleNamespace(other=lambda: 1), "CUDA").other
    assert callable(attribute)


def test_vendor_compat_legacy_swiglu_and_router_shapes():
    seen = []

    def legacy_swiglu(*args):
        seen.append(args)
        if len(args) != 4:
            raise TypeError("positional arguments but only 4 expected")
        return "legacy"

    compat = vendor_compat.VendorTECompat(SimpleNamespace(clamped_swiglu=legacy_swiglu), "CUDA")
    with pytest.warns(RuntimeWarning, match="being upgraded"):
        assert compat.clamped_swiglu("x", None, 7.0, 1.702, 1.0) == "legacy"
    assert len(seen[1]) == 4

    # Non-1.0 offset keeps new semantics and is not silently dropped.
    def raises(*args):
        raise TypeError("incompatible function arguments")

    compat2 = vendor_compat.VendorTECompat(SimpleNamespace(clamped_dswiglu=raises), "CUDA")
    with pytest.warns(RuntimeWarning, match="being upgraded"), pytest.raises(TypeError):
        compat2.clamped_dswiglu("g", "x", None, 7.0, 1.702, 0.5)

    # Router backward restores the removed (rows, cols) dimensions.
    router_seen = []

    def router_bwd(*args):
        router_seen.append(args)
        # Legacy ABI prepends the removed (rows, cols) dimensions: 9 args.
        if len(args) != 9:
            raise TypeError("incompatible function arguments")
        return "routed"

    grad_logits = torch.empty(3, 5)
    compat3 = vendor_compat.VendorTECompat(
        SimpleNamespace(fused_topk_with_score_function_bwd=router_bwd), "CUDA"
    )
    with pytest.warns(RuntimeWarning, match="being upgraded"):
        assert (
            compat3.fused_topk_with_score_function_bwd(
                "map", "inter", "grad", grad_logits, 2, False, 1.0, 0
            )
            == "routed"
        )
    assert router_seen[1][:2] == (3, 5)


def test_vendor_compat_group_quantize_and_enflame_generic_gemm():
    seen = []

    def legacy(*args):
        seen.append(args)
        if len(args) != 2:
            raise TypeError("incompatible function arguments")
        return "legacy"

    compat = vendor_compat.VendorTECompat(SimpleNamespace(group_quantize=legacy), "Hygon")
    with pytest.warns(RuntimeWarning, match="being upgraded"):
        assert compat.group_quantize("a", "b", 4, [1, 2], None) == "legacy"
    assert seen[1] == ("a", "b")

    # Unknown vendor has no legacy candidate: the TypeError propagates.
    compat2 = vendor_compat.VendorTECompat(SimpleNamespace(group_quantize=legacy), "CUDA")
    with pytest.warns(RuntimeWarning, match="being upgraded"), pytest.raises(TypeError):
        compat2.group_quantize("a", "b", 4, [1, 2], None)

    gemm_seen = []

    def legacy_gemm(*args):
        gemm_seen.append(args)
        if len(args) != 17:
            raise TypeError("incompatible function arguments")
        return "gemm"

    args = tuple(range(22))
    compat3 = vendor_compat.VendorTECompat(SimpleNamespace(generic_gemm=legacy_gemm), "Enflame")
    with pytest.warns(RuntimeWarning, match="being upgraded"):
        assert compat3.generic_gemm(*args) == "gemm"
    assert gemm_seen[1] == (*args[:12], args[14], *args[18:])
