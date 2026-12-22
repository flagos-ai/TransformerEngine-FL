# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the Kunlun XPU vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/kunlunxin/).

Mirrors test_cuda_backend.py: KunLunXinBackend initialization and availability
paths, the thin tex forwarding wrappers running real XPU kernels, the
FlashAttentionTorch SDPA adapter, and the register_ops registration structure.
Kunlun XPU-platform only; every other backend skips this file (platform guard
below).
"""

import importlib.machinery
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from transformer_engine.plugin.core.backends.vendor.kunlunxin import kunlunxin as kx
from transformer_engine.plugin.core.backends.vendor.kunlunxin.flash_attention import (
    FlashAttentionTorch,
)
from transformer_engine.plugin.core.backends.vendor.kunlunxin.kunlunxin import (
    KunLunXinBackend,
)

try:
    import transformer_engine.plugin.core.backends.vendor.kunlunxin.register_ops as vendor_register
except ImportError:
    vendor_register = None


# Kunlun XPU device guard: this file only runs where kunlunxin devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        platform = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        return platform == "kunlunxin"
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Kunlun XPU backend tests require the kunlunxin platform"
)

# KunlunXin devices are exposed through the CUDA compatibility layer in the CI
# image; this alias matches what the rest of the TE-FL pytorch layer uses.
_DEV = "cuda"


def _bf16(*shape):
    return torch.randn(*shape, dtype=torch.bfloat16, device=_DEV)


def _noop():
    return torch.zeros(1, dtype=torch.int32, device=_DEV)


@pytest.fixture(scope="module")
def backend():
    return KunLunXinBackend()


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available():
    assert KunLunXinBackend.check_available() is True


def test_backend_availability(backend):
    assert backend.is_available() is True


def test_backend_get_tex(backend):
    tex = backend._get_tex()
    assert tex is not None
    # The KLX extension exposes the normalization/optimizer bindings.
    for attr in ("rmsnorm_fwd", "layernorm_fwd", "multi_tensor_adam", "generic_gemm"):
        assert hasattr(tex, attr)
    # _get_tex caches the module on the backend instance.
    assert backend._get_tex() is tex


def test_backend_get_cudnn_version(backend):
    # KunlunXin has no cuDNN; the adapter reports 0.
    assert backend.get_cudnn_version() == 0


def test_backend_get_flash_attention_class(backend):
    cls = backend.get_flash_attention_class()
    assert cls is FlashAttentionTorch


def test_backend_te_interface(backend):
    """The backend exposes the FL plugin interface methods."""
    for attr in (
        "get_attention_backend",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "layernorm_fwd",
        "layernorm_bwd",
        "multi_tensor_adam",
        "multi_tensor_scale",
        "multi_tensor_l2norm",
        "generic_gemm",
        "te_general_grouped_gemm",
    ):
        assert callable(getattr(backend, attr))


# ---------------------------------------------------------------------------
# Library loading failure paths
# ---------------------------------------------------------------------------


def test_load_kunlunxin_libs_missing_so(monkeypatch, tmp_path):
    """An importable klx package without any shared library yields False."""
    fake_spec = SimpleNamespace(origin=str(tmp_path / "__init__.py"))
    monkeypatch.setattr(
        importlib.machinery.PathFinder,
        "find_spec",
        classmethod(lambda cls, name, *args, **kwargs: fake_spec),
    )
    assert kx._load_kunlunxin_libs() is False


def test_load_kunlunxin_libs_import_error(monkeypatch):
    """A failing transformer_engine_klx_torch import yields False."""
    monkeypatch.setitem(sys.modules, "transformer_engine_klx_torch", None)
    assert kx._load_kunlunxin_libs() is False


def test_backend_unavailable_path(monkeypatch):
    """is_available/check_available propagate a failed library load."""
    monkeypatch.setattr(kx, "_ensure_kunlunxin_available", lambda: False)
    backend = KunLunXinBackend()
    assert backend.is_available() is False
    assert KunLunXinBackend.check_available() is False


# ---------------------------------------------------------------------------
# Normalization wrappers (real XPU kernels)
# ---------------------------------------------------------------------------


def test_rmsnorm_fwd(backend):
    x = _bf16(4, 64)
    w = _bf16(64)
    y, mu, rstd = backend.rmsnorm_fwd(x, w, 1e-5, None, None, None, 0, True)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert mu is None
    assert rstd.shape == (4, 1)
    ref = (
        x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + w.float())
    ).to(x.dtype)
    assert torch.allclose(y.float(), ref.float(), atol=5e-2, rtol=1e-2)


def test_rmsnorm_fwd_with_dtype_enum(backend):
    """A non-None DType enum is converted before calling tex."""
    from transformer_engine.plugin.core.ops import DType

    x = _bf16(4, 64)
    w = _bf16(64)
    out = backend.rmsnorm_fwd(x, w, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert len(out) == 3 and out[0].shape == x.shape


def test_rmsnorm_bwd(backend):
    x = _bf16(4, 64)
    w = _bf16(64)
    _, _, rstd = backend.rmsnorm_fwd(x, w, 1e-5, None, None, None, 0, True)
    dz = _bf16(4, 64)
    out = backend.rmsnorm_bwd(dz, x, rstd, w, 0, True)
    assert isinstance(out, list) and len(out) == 2
    assert out[0].shape == x.shape
    assert out[1].shape == w.shape


def test_layernorm_fwd_and_bwd(backend):
    from transformer_engine.plugin.core.ops import DType

    x = _bf16(4, 64)
    w = _bf16(64)
    b = _bf16(64)
    y, mu, rstd = backend.layernorm_fwd(x, w, b, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert y.shape == x.shape
    assert mu.shape == (4,)
    assert rstd.shape == (4,)
    ref = torch.nn.functional.layer_norm(x.float(), (64,), w.float(), b.float(), 1e-5)
    assert torch.allclose(y.float(), ref.to(x.dtype).float(), atol=5e-2, rtol=1e-2)

    dz = _bf16(4, 64)
    bwd = backend.layernorm_bwd(dz, x, mu, rstd, w, 0, False)
    assert len(bwd) == 3
    assert bwd[0].shape == x.shape
    assert bwd[1].shape == w.shape
    assert bwd[2].shape == b.shape


# ---------------------------------------------------------------------------
# Optimizer wrappers (real XPU kernels)
# ---------------------------------------------------------------------------


def test_multi_tensor_scale(backend):
    # TE contract: tensor_lists = [input_tensors, output_tensors]; out = in * scale.
    inp = torch.ones(16, dtype=torch.float32, device=_DEV) * 2.0
    out = torch.empty(16, dtype=torch.float32, device=_DEV)
    backend.multi_tensor_scale(1024, _noop(), [[inp], [out]], 0.5)
    assert torch.allclose(inp, torch.full_like(inp, 2.0))
    assert torch.allclose(out, torch.full_like(out, 1.0))


def test_multi_tensor_l2norm(backend):
    t = torch.ones(32, dtype=torch.float32, device=_DEV) * 3.0
    norm, _other = backend.multi_tensor_l2norm(1024, _noop(), [[t]], False)
    assert float(norm) == pytest.approx(3.0 * (32**0.5), rel=1e-4)

    per_norm, _other = backend.multi_tensor_l2norm(1024, _noop(), [[t]], True)
    assert float(per_norm) == pytest.approx(3.0 * (32**0.5), rel=1e-4)


def test_multi_tensor_adam(backend):
    p = torch.ones(16, dtype=torch.float32, device=_DEV)
    g = torch.ones(16, dtype=torch.float32, device=_DEV)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    backend.multi_tensor_adam(
        1024, _noop(), [[p], [g], [m], [v]], 1e-2, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0
    )
    # First step: m = 0.1, v = 0.001, p ~= 1.0 with lr 1e-2.
    assert torch.allclose(m, torch.full_like(m, 0.1), atol=1e-5)
    assert torch.allclose(v, torch.full_like(v, 0.001), atol=1e-5)


def test_multi_tensor_adam_capturable(backend):
    p = torch.ones(16, dtype=torch.float32, device=_DEV)
    g = torch.ones(16, dtype=torch.float32, device=_DEV)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    lr = torch.tensor(1e-2, dtype=torch.float32, device=_DEV)
    step = torch.tensor(1, dtype=torch.int32, device=_DEV)
    inv_scale = torch.tensor(1.0, dtype=torch.float32, device=_DEV)
    backend.multi_tensor_adam_capturable(
        1024,
        _noop(),
        [[p], [g], [m], [v]],
        lr,
        0.9,
        0.999,
        1e-8,
        step,
        0,
        1,
        0.0,
        inv_scale,
    )
    assert torch.allclose(m, torch.full_like(m, 0.1), atol=1e-5)


def test_multi_tensor_adam_capturable_master(backend):
    p = torch.ones(16, dtype=torch.float32, device=_DEV)
    g = torch.ones(16, dtype=torch.float32, device=_DEV)
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    master = torch.ones(16, dtype=torch.float32, device=_DEV)
    lr = torch.tensor(1e-2, dtype=torch.float32, device=_DEV)
    step = torch.tensor(1, dtype=torch.int32, device=_DEV)
    inv_scale = torch.tensor(1.0, dtype=torch.float32, device=_DEV)
    backend.multi_tensor_adam_capturable_master(
        1024,
        _noop(),
        [[p], [g], [m], [v], [master]],
        lr,
        0.9,
        0.999,
        1e-8,
        step,
        0,
        1,
        0.0,
        inv_scale,
    )
    assert torch.allclose(master, torch.full_like(master, 0.84), atol=1e-3)


def test_multi_tensor_compute_scale_and_scale_inv(backend):
    amax = torch.full((1,), 2.0, dtype=torch.float32, device=_DEV)
    scale = torch.empty(1, dtype=torch.float32, device=_DEV)
    scale_inv = torch.empty(1, dtype=torch.float32, device=_DEV)
    backend.multi_tensor_compute_scale_and_scale_inv(
        1024, _noop(), [[amax], [scale], [scale_inv]], 448.0, False, 0.0
    )
    assert float(scale) == pytest.approx(224.0)
    assert float(scale_inv) == pytest.approx(1.0 / 224.0)


# ---------------------------------------------------------------------------
# GEMM wrappers (real XPU kernels)
# ---------------------------------------------------------------------------


def test_generic_gemm_forward(backend):
    from transformer_engine.plugin.core.ops import DType

    # TE forward layout TN: A=weight [out, in], B=input [rows, in].
    weight = _bf16(8, 16)
    inp = _bf16(4, 16)
    out = torch.empty(4, 8, dtype=torch.bfloat16, device=_DEV)
    ws = torch.empty(1024, dtype=torch.int32, device=_DEV)
    result = backend.generic_gemm(
        weight,
        True,
        inp,
        False,
        out,
        None,
        DType.kBFloat16,
        None,
        DType.kBFloat16,
        False,
        None,
        False,
        ws,
        ws.numel(),
        False,
        False,
    )
    assert isinstance(result, tuple) and len(result) == 4
    assert out.shape == (4, 8)
    ref = inp @ weight.T
    assert torch.allclose(out.float(), ref.float(), atol=1e-1, rtol=1e-2)


def test_generic_gemm_bias_and_allocated_output(backend):
    from transformer_engine.plugin.core.ops import DType

    weight = _bf16(8, 16)
    inp = _bf16(4, 16)
    bias = _bf16(8)
    ws = torch.empty(1024, dtype=torch.int32, device=_DEV)
    result = backend.generic_gemm(
        weight,
        True,
        inp,
        False,
        None,
        None,
        DType.kBFloat16,
        bias,
        DType.kBFloat16,
        False,
        None,
        False,
        ws,
        ws.numel(),
        False,
        False,
    )
    out = result[0]
    assert out.shape == (4, 8)
    ref = inp @ weight.T + bias
    assert torch.allclose(out.float(), ref.float(), atol=1e-1, rtol=1e-2)


def test_te_general_grouped_gemm(backend):
    from transformer_engine.plugin.core.ops import DType

    torch.manual_seed(42)
    a0, a1 = _bf16(4, 8), _bf16(4, 6)
    b0, b1 = _bf16(16, 4), _bf16(16, 4)
    d0 = torch.zeros(16, 8, dtype=torch.bfloat16, device=_DEV)
    d1 = torch.zeros(16, 6, dtype=torch.bfloat16, device=_DEV)

    def empty():
        return torch.empty(0, dtype=torch.bfloat16, device=_DEV)

    result = backend.te_general_grouped_gemm(
        A=[a0, a1],
        transa=False,
        B=[b0, b1],
        transb=False,
        D=[d0, d1],
        D_type=DType.kBFloat16,
        m_splits=[16, 16],
        bias=[empty(), empty()],
        bias_type=DType.kBFloat16,
        single_output=False,
        pre_gelu_out=[empty(), empty()],
        grad=False,
        workspace=[torch.empty(0, dtype=torch.uint8, device=_DEV)],
        workspaceSizes=0,
        accumulate=False,
        use_split_accumulator=False,
        math_sm_count=0,
    )
    # KLX returns the (empty) bias list on the non-grad path.
    assert isinstance(result, list)
    assert torch.allclose(d0.float(), (b0.float() @ a0.float()), atol=1e-1, rtol=1e-2)
    assert torch.allclose(d1.float(), (b1.float() @ a1.float()), atol=1e-1, rtol=1e-2)


# ---------------------------------------------------------------------------
# Forwarding wrappers whose tex binding is missing / unsupported on the
# current KLX runtime. A fake tex object checks the argument forwarding so the
# adapter's contract stays pinned independent of the runtime gap.
# ---------------------------------------------------------------------------


class _FakeTex:
    """Records calls and returns sentinel values for forwarding tests."""

    class DType:
        def __init__(self, value):
            self.value = value

    def __init__(self):
        self.calls = []

    def _record(self, name, *args):
        self.calls.append((name, args))
        return (name, args)

    def __getattr__(self, name):
        def call(*args, **kwargs):
            return self._record(name, *args)

        return call


def test_cast_to_fp8_forwards_to_tex(monkeypatch, backend):
    fake = _FakeTex()
    monkeypatch.setattr(backend, "_tex", fake)
    result = backend.cast_to_fp8("inp", "scale", "amax", "sinv", 7, 1, 2, 3)
    assert result[0] == "cast_to_fp8"
    assert result[1] == ("inp", "scale", "amax", "sinv", 7, 1, 2, 3)


def test_cast_to_fp8_missing_tex_binding_raises(monkeypatch):
    # Pin the current runtime gap: transformer_engine_klx_torch has no
    # cast_to_fp8 attribute, so a real backend call raises AttributeError.
    real = KunLunXinBackend()
    if hasattr(real._get_tex(), "cast_to_fp8"):
        pytest.skip("KLX now exports cast_to_fp8")
    with pytest.raises(AttributeError):
        real.cast_to_fp8(
            _bf16(2, 8),
            torch.ones(1, dtype=torch.float32, device=_DEV),
            torch.zeros(1, dtype=torch.float32, device=_DEV),
            torch.ones(1, dtype=torch.float32, device=_DEV),
            0,
            0,
            0,
            0,
        )


def test_bulk_overlap_ag_forwards_to_tex(monkeypatch, backend):
    fake = _FakeTex()
    monkeypatch.setattr(backend, "_tex", fake)
    result = backend.bulk_overlap_ag_with_external_gemm("comm", "send", "recv")
    assert result[0] == "bulk_overlap_ag_with_external_gemm"
    assert result[1] == ("comm", "send", "recv")


def test_multi_tensor_adam_fp8_forwards_to_tex(monkeypatch, backend):
    from transformer_engine.plugin.core.ops import DType

    fake = _FakeTex()
    monkeypatch.setattr(backend, "_tex", fake)
    result = backend.multi_tensor_adam_fp8(
        1024, "noop", "lists", 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0, DType.kFloat8E4M3
    )
    assert result[0] == "multi_tensor_adam_fp8"
    assert result[1][0] == 1024
    assert result[1][-1].value == int(DType.kFloat8E4M3)


def test_multi_tensor_adam_fp8_none_dtype_forwards(monkeypatch, backend):
    fake = _FakeTex()
    monkeypatch.setattr(backend, "_tex", fake)
    result = backend.multi_tensor_adam_fp8(
        1024, "noop", "lists", 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0, None
    )
    assert result[1][-1] is None


def test_multi_tensor_compute_scale_inv_e8m0_forwards_to_tex(monkeypatch, backend):
    fake = _FakeTex()
    monkeypatch.setattr(backend, "_tex", fake)
    result = backend.multi_tensor_compute_scale_inv_e8m0(1024, "noop", "lists", 32)
    assert result[0] == "multi_tensor_compute_scale_inv_e8m0"
    assert result[1] == (1024, "noop", "lists", 32)


# ---------------------------------------------------------------------------
# Scaled masked softmax wrappers
# ---------------------------------------------------------------------------
# The KLX custom_ops softmax_with_mask kernel currently fails on this runtime
# (ValueError: softmax_with_mask custom kernel call Failed, ret=4). The
# wrapper argument plumbing is validated against a fake custom_ops namespace;
# the runtime failure is recorded as a platform defect in the coverage report.


class _FakeCustomOps:
    def __init__(self):
        self.calls = []

    def softmax_with_mask(self, inp, mask, scale, output):
        self.calls.append(("forward", inp, mask, scale))
        output.fill_(0.25)

    def softmax_with_mask_backward(self, grad, result, scale, d_input):
        self.calls.append(("backward", grad, result, scale))
        d_input.fill_(0.5)


def test_scaled_masked_softmax_forward_and_backward(monkeypatch, backend):
    fake_ops = _FakeCustomOps()
    monkeypatch.setattr(torch.ops, "custom_ops", fake_ops, raising=False)
    inp = _bf16(2, 4, 8, 16)
    mask = torch.zeros(2, 4, 8, 16, dtype=torch.bool, device=_DEV)

    out = backend.scaled_masked_softmax_forward(inp, mask, 1.0)
    assert out.shape == inp.shape and out.dtype == inp.dtype
    assert torch.all(out == 0.25)

    grad = _bf16(2, 4, 8, 16)
    d_input = backend.scaled_masked_softmax_backward(grad, out, 1.0)
    assert d_input.shape == inp.shape
    assert torch.all(d_input == 0.5)
    assert [call[0] for call in fake_ops.calls] == ["forward", "backward"]


# ---------------------------------------------------------------------------
# Attention backend adapter: get_attention_backend
# ---------------------------------------------------------------------------


def _attention_params(**overrides):
    from transformer_engine.pytorch.attention.dot_product_attention.utils import (
        AttentionParams,
    )

    defaults = dict(
        qkv_dtype=torch.bfloat16,
        qkv_layout="bshd_bshd_bshd",
        batch_size=2,
        num_heads=8,
        num_gqa_groups=8,
        max_seqlen_q=128,
        max_seqlen_kv=128,
        head_dim_qk=64,
        head_dim_v=64,
        attn_mask_type="causal",
    )
    defaults.update(overrides)
    return AttentionParams(**defaults)


def test_get_attention_backend_returns_six_tuple(backend):
    result = backend.get_attention_backend(_attention_params())
    assert isinstance(result, tuple) and len(result) == 6
    use_flash, _flash_backend, use_fused, _fused_backend, use_unfused, available = result
    assert use_flash in (False, True, 0, 1)
    assert use_fused in (False, True, 0, 1)
    assert use_unfused in (False, True, 0, 1)
    assert isinstance(available, list) and len(available) == 3


def test_get_attention_backend_respects_unfused_env(monkeypatch, backend):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    result = backend.get_attention_backend(_attention_params())
    # KLX forces fused attention off and honours the unfused env switch.
    assert result[0] == 0
    assert result[2] is False
    assert result[4] == 0
    assert result[5] == [False, False, 0]


# ---------------------------------------------------------------------------
# FlashAttentionTorch adapter
# ---------------------------------------------------------------------------


_FA_SCALE = 0.125


def _fa(softmax_scale=_FA_SCALE, **kwargs):
    return FlashAttentionTorch(softmax_scale=softmax_scale, **kwargs)


def test_flash_attention_metadata():
    adapter = _fa(attention_dropout=0.1, attention_type="cross", layer_number=3, deterministic=True)
    assert adapter.backend_name == "torch_sdpa"
    assert adapter.softmax_scale == _FA_SCALE
    assert adapter.attention_type == "cross"
    assert adapter.layer_number == 3
    assert adapter.training is True


def test_flash_attention_layout_conversion_to_bhsd():
    adapter = _fa()
    tensor = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)

    sbhd = adapter._convert_layout_to_bhsd(tensor, "sbhd")
    assert sbhd.shape == (3, 4, 2, 5)
    assert torch.equal(sbhd, tensor.permute(1, 2, 0, 3))

    bshd = adapter._convert_layout_to_bhsd(tensor, "bshd_bshd_bshd")
    assert bshd.shape == (2, 4, 3, 5)
    assert torch.equal(bshd, tensor.permute(0, 2, 1, 3))

    bhsd = adapter._convert_layout_to_bhsd(tensor, "bhsd")
    assert bhsd is tensor


def test_flash_attention_layout_conversion_to_layout():
    adapter = _fa()
    tensor = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).view(2, 3, 4, 5)

    sbhd = adapter._convert_bhsd_to_layout(tensor, "sbhd")
    assert sbhd.shape == (4, 2, 3, 5)
    assert torch.equal(sbhd, tensor.permute(2, 0, 1, 3))

    bshd = adapter._convert_bhsd_to_layout(tensor, "bshd")
    assert bshd.shape == (2, 4, 3, 5)
    assert torch.equal(bshd, tensor.permute(0, 2, 1, 3))

    bhsd = adapter._convert_bhsd_to_layout(tensor, "bhsd")
    assert bhsd is tensor


def test_flash_attention_layout_errors():
    adapter = _fa()
    tensor_4d = torch.zeros(2, 3, 4, 5)
    with pytest.raises(ValueError, match="thd layout requires 3D"):
        adapter._convert_layout_to_bhsd(tensor_4d, "thd")
    with pytest.raises(ValueError, match="Unsupported qkv_layout"):
        adapter._convert_layout_to_bhsd(tensor_4d, "zzzz")
    with pytest.raises(ValueError, match="thd layout requires 3D"):
        adapter._convert_bhsd_to_layout(tensor_4d, "thd")
    with pytest.raises(ValueError, match="Unsupported qkv_layout"):
        adapter._convert_bhsd_to_layout(tensor_4d, "zzzz")


def test_flash_attention_sliding_window_mask():
    adapter = _fa()
    mask = adapter._create_sliding_window_mask(8, 8, (2, 2), torch.device(_DEV), torch.bfloat16)
    assert mask.shape == (8, 8)
    # q=0 may only attend to kv <= 2 under left window 2.
    assert torch.isneginf(mask[0, 3])
    assert mask[0, 2] == 0.0
    # q=7 may not attend to kv=0 under left window 2.
    assert torch.isneginf(mask[7, 0])
    # Both windows disabled -> an all-zero mask.
    zeros = adapter._create_sliding_window_mask(4, 4, (-1, -1), torch.device(_DEV), torch.bfloat16)
    assert torch.count_nonzero(zeros) == 0
    # One-sided windows exercise each masked_fill branch.
    left_only = adapter._create_sliding_window_mask(
        8, 8, (2, -1), torch.device(_DEV), torch.bfloat16
    )
    assert torch.isneginf(left_only[7, 0])
    right_only = adapter._create_sliding_window_mask(
        8, 8, (-1, 2), torch.device(_DEV), torch.bfloat16
    )
    assert torch.isneginf(right_only[0, 3])


def test_flash_attention_unpack_pack_roundtrip():
    adapter = _fa()
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    packed = torch.randn(8, 4, 16, dtype=torch.bfloat16, device=_DEV)
    padded, padding_mask = adapter._unpack_tensor(packed, cu, 4)
    assert padded.shape == (2, 4, 4, 16)
    assert padding_mask.shape == (2, 4)
    assert not padding_mask.any()

    repacked = adapter._pack_tensor(padded, cu)
    assert torch.allclose(repacked, packed)


def test_flash_attention_unpack_4d_single_head():
    adapter = _fa()
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    packed_4d = torch.randn(8, 1, 4, 16, dtype=torch.bfloat16, device=_DEV)
    padded, padding_mask = adapter._unpack_tensor(packed_4d, cu, 4)
    assert padded.shape == (2, 4, 4, 16)
    assert not padding_mask.any()


def test_flash_attention_unpack_errors():
    adapter = _fa()
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    with pytest.raises(ValueError, match="Expected \\[total_tokens, 1"):
        adapter._unpack_tensor(torch.zeros(8, 2, 4, 16), cu, 4)
    with pytest.raises(ValueError, match="Expected tensor to be 3D"):
        adapter._unpack_tensor(torch.zeros(3, 3), cu, 4)
    with pytest.raises(ValueError, match="cu_seqlens indicates"):
        adapter._unpack_tensor(torch.zeros(6, 4, 16), cu, 4)


def test_flash_attention_forward_sbhd_matches_sdpa():
    adapter = _fa(attention_dropout=0.0)
    q = _bf16(8, 2, 4, 16)  # sbhd: [seq, batch, heads, dim]
    out = adapter._forward_impl(q, q, q, qkv_layout="sbhd", attn_mask_type="causal")
    assert out.shape == (8, 2, 64)
    assert out.dtype == q.dtype

    q_bhsd = q.permute(1, 2, 0, 3)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q_bhsd, q_bhsd, q_bhsd, is_causal=True, scale=_FA_SCALE
    )
    ref = ref.permute(2, 0, 1, 3).contiguous().view(8, 2, -1)
    assert torch.allclose(out.float(), ref.float().to(out.dtype).float(), atol=1e-2, rtol=1e-2)


def test_flash_attention_forward_bshd_and_3d_layouts():
    adapter = _fa()
    q_bshd = _bf16(2, 8, 4, 16)  # [batch, seq, heads, dim]
    for layout in ("bshd", "bsh3d", "bshd_bshd_bshd"):
        out = adapter._forward_impl(
            q_bshd, q_bshd, q_bshd, qkv_layout=layout, attn_mask_type="no_mask"
        )
        assert out.shape == (2, 8, 64)

    q_sbhd = _bf16(8, 2, 4, 16)
    out = adapter._forward_impl(
        q_sbhd, q_sbhd, q_sbhd, qkv_layout="sb3hd", attn_mask_type="no_mask"
    )
    assert out.shape == (8, 2, 64)


def test_flash_attention_forward_bhsd():
    adapter = _fa()
    q = _bf16(2, 4, 8, 16)  # [batch, heads, seq, dim]
    out = adapter._forward_impl(q, q, q, qkv_layout="bhsd", attn_mask_type="no_mask")
    assert out.shape == (2, 4, 128)
    ref = (
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=False, scale=_FA_SCALE)
        .contiguous()
        .view(2, 4, -1)
    )
    assert torch.allclose(out.float(), ref.float().to(out.dtype).float(), atol=1e-2, rtol=1e-2)


def test_flash_attention_forward_public_entry():
    adapter = _fa()
    q = _bf16(2, 4, 8, 16)
    # Public forward() dispatches to _forward_impl when no manager is set.
    out = adapter(q, q, q, qkv_layout="bhsd", attn_mask_type="causal")
    assert out.shape == (2, 4, 128)


def test_flash_attention_forward_gqa():
    adapter = _fa()
    q = _bf16(8, 2, 8, 16)  # sbhd
    kv = _bf16(8, 2, 2, 16)
    out = adapter._forward_impl(q, kv, kv, qkv_layout="sbhd", attn_mask_type="causal")
    assert out.shape == (8, 2, 128)
    # Invalid GQA ratios are rejected.
    q_bad = _bf16(8, 2, 5, 16)
    with pytest.raises(ValueError, match="must be divisible"):
        adapter._forward_impl(q_bad, kv, kv, qkv_layout="sbhd", attn_mask_type="causal")


def test_flash_attention_forward_thd_packed():
    adapter = _fa()
    q = _bf16(8, 4, 16)  # [total_tokens, heads, dim]
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    for mask_type in ("causal", "no_mask"):
        out = adapter._forward_impl(
            q,
            q,
            q,
            qkv_layout="thd",
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            max_seqlen_q=4,
            max_seqlen_kv=4,
            attn_mask_type=mask_type,
        )
        assert out.shape == (8, 4, 16)
        assert out.dtype == q.dtype


def test_flash_attention_forward_thd_query_packed_only():
    """3D packed query with a standard 4D key/value (cu_seqlens_kv=None)."""
    adapter = _fa()
    q = _bf16(8, 4, 16)
    kv = _bf16(2, 4, 4, 16)  # bhsd
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    out = adapter._forward_impl(
        q,
        kv,
        kv,
        qkv_layout="bhsd",
        cu_seqlens_q=cu,
        max_seqlen_q=4,
        attn_mask_type="no_mask",
    )
    assert out.shape == (8, 4, 16)


def test_flash_attention_forward_3d_query_branches():
    """3D query with cu_seqlens_kv only, and 3D query with no packing.

    A 3D query is treated as packed input: without cu_seqlens_q it goes through
    the per-tensor layout conversion (identity for bhsd) and then fails the
    expected-4D unpack. With no cu_seqlens at all it goes through the unpacked
    conversion branch for q/k/v before the same 4D unpack fails.
    """
    adapter = _fa()
    kv = _bf16(8, 4, 16)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    q_3d = _bf16(8, 4, 16)

    with pytest.raises(ValueError):
        adapter._forward_impl(
            q_3d,
            kv,
            kv,
            qkv_layout="bhsd",
            cu_seqlens_kv=cu,
            max_seqlen_kv=4,
            attn_mask_type="no_mask",
        )

    with pytest.raises(ValueError):
        adapter._forward_impl(q_3d, q_3d, q_3d, qkv_layout="bhsd", attn_mask_type="no_mask")


def test_flash_attention_forward_packed_window_and_explicit_mask():
    adapter = _fa()
    q = _bf16(8, 4, 16)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32, device=_DEV)
    # Packed padding mask combined with sliding window and an explicit mask.
    explicit = torch.zeros(2, 4, 4, dtype=torch.float32, device=_DEV)
    out = adapter._forward_impl(
        q,
        q,
        q,
        qkv_layout="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=4,
        max_seqlen_kv=4,
        attn_mask_type="no_mask",
        window_size=(2, 2),
        attention_mask=explicit,
    )
    assert out.shape == (8, 4, 16)


def test_flash_attention_forward_explicit_masks():
    adapter = _fa()
    q = _bf16(8, 2, 4, 16)  # sbhd

    # Built-in padding mask (3D) + window mask branch.
    out = adapter._forward_impl(
        q, q, q, qkv_layout="sbhd", attn_mask_type="no_mask", window_size=(2, 2)
    )
    assert out.shape == (8, 2, 64)

    # Explicit 2D bool mask.
    mask_bool = torch.ones(8, 8, dtype=torch.bool, device=_DEV)
    out = adapter._forward_impl(
        q, q, q, qkv_layout="sbhd", attn_mask_type="no_mask", attention_mask=mask_bool
    )
    assert out.shape == (8, 2, 64)

    # Explicit 3D float mask.
    mask_3d = torch.zeros(2, 8, 8, dtype=torch.float32, device=_DEV)
    out = adapter._forward_impl(
        q, q, q, qkv_layout="sbhd", attn_mask_type="no_mask", attention_mask=mask_3d
    )
    assert out.shape == (8, 2, 64)

    # Tuple mask (e.g. padding + causal) uses the first element.
    out = adapter._forward_impl(
        q,
        q,
        q,
        qkv_layout="sbhd",
        attn_mask_type="no_mask",
        attention_mask=(mask_bool, None),
    )
    assert out.shape == (8, 2, 64)

    # Causal mask type ignores an explicit attention_mask.
    out = adapter._forward_impl(
        q, q, q, qkv_layout="sbhd", attn_mask_type="causal", attention_mask=mask_bool
    )
    assert out.shape == (8, 2, 64)

    # Explicit mask combined with window mask.
    out = adapter._forward_impl(
        q,
        q,
        q,
        qkv_layout="sbhd",
        attn_mask_type="no_mask",
        attention_mask=mask_3d,
        window_size=(2, 2),
    )
    assert out.shape == (8, 2, 64)


def test_flash_attention_forward_dropout_train_and_eval():
    train_adapter = _fa(attention_dropout=0.1)
    train_adapter.train()
    q = _bf16(2, 4, 8, 16)
    out = train_adapter._forward_impl(q, q, q, qkv_layout="bhsd", attn_mask_type="causal")
    assert out.shape == (2, 4, 128)
    train_adapter.eval()
    out = train_adapter._forward_impl(q, q, q, qkv_layout="bhsd", attn_mask_type="causal")
    assert out.shape == (2, 4, 128)


def test_flash_attention_forward_fp8_cp_alibi_unsupported():
    adapter = _fa()
    q = _bf16(2, 4, 8, 16)
    with pytest.raises(NotImplementedError, match="FP8"):
        adapter._forward_impl(q, q, q, fp8=True)
    with pytest.raises(NotImplementedError, match="Context parallelism"):
        adapter._forward_impl(q, q, q, cp_group=object())
    with pytest.raises(NotImplementedError, match="ALiBi"):
        adapter._forward_impl(q, q, q, alibi_slopes=torch.zeros(4, device=_DEV))


def test_flash_attention_forward_invalid_layout():
    adapter = _fa()
    q = _bf16(2, 4, 8, 16)
    with pytest.raises(ValueError, match="Unsupported qkv_layout"):
        adapter._forward_impl(q, q, q, qkv_layout="zzzz", attn_mask_type="no_mask")


# ---------------------------------------------------------------------------
# register_ops structure
# ---------------------------------------------------------------------------


class _RecordingRegistry:
    def __init__(self):
        self.impls = []

    def register_many(self, impls):
        self.impls.extend(impls)


@pytest.mark.skipif(vendor_register is None, reason="register_ops not importable")
def test_register_ops_module_loads():
    """The vendor register_ops module defines OpImpl entries."""
    assert vendor_register is not None
    registered = [name for name in dir(vendor_register) if not name.startswith("_")]
    assert len(registered) > 0


@pytest.mark.skipif(vendor_register is None, reason="register_ops not importable")
def test_register_builtins_registers_kunlunxin_ops():
    from transformer_engine.plugin.core.types import BackendImplKind

    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    assert len(registry.impls) == 21
    for impl in registry.impls:
        assert impl.impl_id == "vendor.kunlunxin"
        assert impl.kind == BackendImplKind.VENDOR
        assert impl.vendor == "KUNLUNXIN"
        assert callable(impl.fn)
        assert impl.fn._is_available() is True


@pytest.mark.skipif(vendor_register is None, reason="register_ops not importable")
def test_register_builtins_contains_platform_ops():
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    names = {impl.op_name for impl in registry.impls}
    expected = {
        "get_flash_attention_class",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "layernorm_fwd",
        "layernorm_bwd",
        "multi_tensor_adam",
        "multi_tensor_scale",
        "multi_tensor_l2norm",
        "multi_tensor_adam_fp8",
        "multi_tensor_adam_capturable",
        "multi_tensor_adam_capturable_master",
        "cast_to_fp8",
        "bulk_overlap_ag_with_external_gemm",
        "get_cudnn_version",
        "get_attention_backend",
        "scaled_masked_softmax_forward",
        "scaled_masked_softmax_backward",
        "multi_tensor_compute_scale_and_scale_inv",
        "multi_tensor_compute_scale_inv_e8m0",
        "generic_gemm",
        "te_general_grouped_gemm",
    }
    assert names == expected


@pytest.mark.skipif(vendor_register is None, reason="register_ops not importable")
def test_register_builtins_skips_when_unavailable(monkeypatch):
    monkeypatch.setattr(kx, "_ensure_kunlunxin_available", lambda: False)
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    assert registry.impls == []
