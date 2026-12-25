# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the MetaX vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/metax/).

Mirrors test_cuda_backend.py: MetaxBackend initialization and availability
paths, representative activation kernels running real MetaX kernels, the
attention-backend adapter, and the register_ops registration structure.
In addition, thin tex-forwarding wrappers are driven against a recording
fake tex object so platform-only ABI conversions and wrapper bodies are
covered without depending on every vendor kernel being present.
MetaX-platform only; every other backend skips this file (device guard below).
"""

import os
import sys
import types
from contextlib import nullcontext

import pytest
import torch

from transformer_engine.plugin.core.ops import (
    DType,
    NVTE_Bias_Type,
    NVTE_Fused_Attn_Backend,
    NVTE_Mask_Type,
    NVTE_QKV_Format,
    NVTE_QKV_Layout,
    NVTE_Softmax_Type,
)
from transformer_engine.plugin.core.backends.vendor.metax import metax as metax_module
from transformer_engine.plugin.core.backends.vendor.metax import (
    register_ops as vendor_register,
)
from transformer_engine.plugin.core.backends.vendor.metax.flash_attention import (
    FlashAttentionMETAX,
)
from transformer_engine.plugin.core.backends.vendor.metax.metax import MetaxBackend


# MetaX device guard: this file only runs where metax devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        platform = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        if platform not in ("metax", "metax"):
            return False
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="MetaX backend tests require the metax platform"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bf16(rows, cols=64):
    return torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")


_backend = MetaxBackend()


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available():
    assert MetaxBackend.check_available() is True


def test_backend_instantiation():
    backend = MetaxBackend()
    assert backend.is_available() is True


def test_backend_get_tex():
    tex = _backend._get_tex()
    assert tex is not None
    assert hasattr(tex, "glu")  # tex exposes the activation bindings
    assert hasattr(tex, "DType")


def test_check_available_disabled_by_skip_env(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine.plugin.core._build_config",
        types.SimpleNamespace(SKIP_METAX_BUILD=True),
    )
    assert metax_module._check_metax_available() is False


def test_check_available_disabled_by_legacy_skip_env(monkeypatch):
    # Force the ImportError branch of the build-config probe and set the
    # legacy env switch that guards vendor builds without a build config.
    monkeypatch.setitem(sys.modules, "transformer_engine.plugin.core._build_config", None)
    monkeypatch.setenv("TE_FL_SKIP_METAX", "1")
    assert metax_module._check_metax_available() is False


def test_check_available_requires_cuda(monkeypatch):
    monkeypatch.setattr(metax_module.torch.cuda, "is_available", lambda: False)
    assert metax_module._check_metax_available() is False


def test_check_available_false_when_libs_missing(monkeypatch):
    monkeypatch.setattr(metax_module, "_ensure_metax_libs", lambda: False)
    assert metax_module._check_metax_available() is False


def test_check_available_false_on_import_error(monkeypatch):
    def raise_import():
        raise ImportError("boom")

    monkeypatch.setattr(metax_module, "_ensure_metax_libs", lambda: True)
    monkeypatch.setattr(metax_module, "_import_tex_module", raise_import)
    assert metax_module._check_metax_available() is False


def _hide_legacy_package(monkeypatch):
    """Make find_spec("transformer_engine_metax") report absent."""
    real_find_spec = metax_module.importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "transformer_engine_metax":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(metax_module.importlib.util, "find_spec", fake_find_spec)


def test_load_metax_libs_layout2(monkeypatch):
    # Hide the legacy package so the vanilla wheel layout is exercised.
    _hide_legacy_package(monkeypatch)
    home = os.environ.get("TE_METAX_TE_HOME", "")
    if not home:
        pytest.skip("TE_METAX_TE_HOME is not configured on this runner")
    assert metax_module._load_metax_libs() is True


def test_load_metax_libs_missing_layouts(monkeypatch, tmp_path):
    _hide_legacy_package(monkeypatch)
    monkeypatch.setenv("TE_METAX_TE_HOME", str(tmp_path))
    assert metax_module._load_metax_libs() is False
    monkeypatch.delenv("TE_METAX_TE_HOME", raising=False)
    assert metax_module._load_metax_libs() is False


def test_import_tex_module_errors(monkeypatch, tmp_path):
    _hide_legacy_package(monkeypatch)
    monkeypatch.delitem(sys.modules, "transformer_engine_torch_metax", raising=False)

    monkeypatch.delenv("TE_METAX_TE_HOME", raising=False)
    with pytest.raises(ImportError, match="TE_METAX_TE_HOME"):
        metax_module._import_tex_module()

    monkeypatch.setenv("TE_METAX_TE_HOME", str(tmp_path))
    with pytest.raises(ImportError, match="no transformer_engine_torch"):
        metax_module._import_tex_module()


def test_import_tex_module_vanilla_layout_loads_extension(monkeypatch):
    """The vanilla wheel path loads the .so and preserves the dispatch
    module bound to ``transformer_engine_torch`` in sys.modules."""
    _hide_legacy_package(monkeypatch)
    monkeypatch.delitem(sys.modules, "transformer_engine_torch_metax", raising=False)
    home = os.environ.get("TE_METAX_TE_HOME", "")
    if not home:
        pytest.skip("TE_METAX_TE_HOME is not configured on this runner")
    monkeypatch.setenv("TE_METAX_TE_HOME", home)
    sentinel = types.ModuleType("transformer_engine_torch")
    owner = sys.modules.get("transformer_engine_torch")
    sys.modules["transformer_engine_torch"] = sentinel
    try:
        loaded = metax_module._import_tex_module()
        assert loaded is not None
        assert hasattr(loaded, "quantize")
        assert sys.modules.get("transformer_engine_torch") is sentinel
    finally:
        sys.modules.pop("transformer_engine_torch_metax", None)
        if owner is not None:
            sys.modules["transformer_engine_torch"] = owner
        else:
            sys.modules.pop("transformer_engine_torch", None)


def test_import_tex_module_vanilla_layout_without_saved_owner(monkeypatch):
    _hide_legacy_package(monkeypatch)
    monkeypatch.delitem(sys.modules, "transformer_engine_torch_metax", raising=False)
    home = os.environ.get("TE_METAX_TE_HOME", "")
    if not home:
        pytest.skip("TE_METAX_TE_HOME is not configured on this runner")
    monkeypatch.setenv("TE_METAX_TE_HOME", home)
    owner = sys.modules.pop("transformer_engine_torch", None)
    try:
        loaded = metax_module._import_tex_module()
        assert loaded is not None
        # With no prior dispatch owner the extension must not leave its
        # PyInit module aliased under the dispatch name.
        assert sys.modules.get("transformer_engine_torch") is None
    finally:
        sys.modules.pop("transformer_engine_torch_metax", None)
        if owner is not None:
            sys.modules["transformer_engine_torch"] = owner


# ---------------------------------------------------------------------------
# Activation function wrappers (real MetaX kernels)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,cols,out_cols",
    [
        ("glu", 128, 64),
        ("gelu", 64, 64),
        ("geglu", 128, 64),
        ("qgelu", 64, 64),
        ("qgeglu", 128, 64),
        ("relu", 64, 64),
        ("reglu", 128, 64),
        ("srelu", 64, 64),
        ("sreglu", 128, 64),
        ("silu", 64, 64),
        ("swiglu", 128, 64),
    ],
)
def test_activation_forward(method, cols, out_cols):
    inp = _bf16(2, cols)
    out = getattr(_backend, method)(inp, None)
    assert out.shape == (2, out_cols)
    assert out.dtype == inp.dtype


def test_activation_clamped_swiglu():
    inp = _bf16(2, 128)
    out = _backend.clamped_swiglu(inp, None)
    assert out.shape == (2, 64)
    assert out.dtype == inp.dtype


@pytest.mark.parametrize(
    "method",
    ["dgelu", "dqgelu", "drelu", "dsrelu", "dsilu"],
)
def test_activation_backward_elementwise(method):
    grad = _bf16(4, 64)
    inp = _bf16(4, 64)
    out = getattr(_backend, method)(grad, inp, None)
    assert out.shape == grad.shape
    assert out.dtype == grad.dtype


@pytest.mark.parametrize(
    "method",
    ["dglu", "dgeglu", "dqgeglu", "dreglu", "dsreglu", "dswiglu"],
)
def test_activation_backward_gated(method):
    # Gated backward takes a half-width gradient against the full-width input.
    grad = _bf16(2, 64)
    inp = _bf16(2, 128)
    out = getattr(_backend, method)(grad, inp, None)
    assert out.shape == inp.shape
    assert out.dtype == inp.dtype


def test_activation_clamped_dswiglu():
    grad = _bf16(2, 64)
    inp = _bf16(2, 128)
    out = _backend.clamped_dswiglu(grad, inp, None)
    assert out.shape == inp.shape


def test_dropout_forward_and_backward():
    inp = _bf16(4, 64)
    result = _backend.dropout_fwd(inp, 0.0, None)
    out, mask = result[0], result[1]
    assert out.shape == inp.shape
    grad_input = _backend.dropout_bwd(inp, mask, 0.0)
    assert grad_input.shape == inp.shape


# ---------------------------------------------------------------------------
# Utility method wrappers
# ---------------------------------------------------------------------------


def test_get_cublaslt_version():
    assert isinstance(_backend.get_cublasLt_version(), int)
    assert _backend.get_cublasLt_version() > 0


def test_get_cudnn_version():
    assert isinstance(_backend.get_cudnn_version(), int)


def test_get_num_cublas_streams():
    assert isinstance(_backend.get_num_cublas_streams(), int)


def test_get_flash_attention_class():
    cls = _backend.get_flash_attention_class()
    assert cls is FlashAttentionMETAX


def test_runtime_capability_queries():
    assert isinstance(_backend.device_supports_multicast(), bool)
    assert isinstance(_backend.ubuf_built_with_mpi(), bool)
    priority = _backend.get_stream_priority_range()
    assert isinstance(priority, tuple) and len(priority) == 2


def test_create_fp8_tensor_meta():
    meta = _backend.create_fp8_tensor_meta()
    assert meta is not None


def test_comm_overlap_rejects_cublasmp():
    for method, extra in [
        ("create_comm_overlap", ()),
        ("create_comm_overlap_p2p", (Object(),)),
    ]:
        with pytest.raises(NotImplementedError, match="cuBLASMp"):
            getattr(_backend, method)(
                [16, 16], torch.bfloat16, Object(), 2, *extra, use_cublasmp=True
            )


def test_legacy_ub_type_helper():
    class NativeBulk:
        def __init__(self, *args):
            self.args = args

    subclass = metax_module._legacy_ub_type(NativeBulk)
    assert subclass is metax_module._legacy_ub_type(NativeBulk)
    assert hasattr(subclass, "with_cublasmp")
    assert subclass().with_cublasmp() is False

    class ModernBulk:
        def with_cublasmp(self):
            return True

    assert metax_module._legacy_ub_type(ModernBulk) is ModernBulk


class Object:
    """Opaque sentinel argument for wrappers that never inspect it."""

    def item(self):
        return 2.0


# ---------------------------------------------------------------------------
# Attention backend adapter and FlashAttentionMETAX
# ---------------------------------------------------------------------------


def _attention_params():
    from transformer_engine_metax.pytorch.attention.dot_product_attention.utils import (
        AttentionParams,
    )

    return AttentionParams(
        qkv_type=torch.float16,
        qkv_dtype=torch.bfloat16,
        qkv_layout="sbh3d",
        batch_size=2,
        num_heads=4,
        num_gqa_groups=4,
        max_seqlen_q=16,
        max_seqlen_kv=16,
        head_dim_qk=64,
        head_dim_v=64,
        attn_mask_type="no_mask",
        window_size=(-1, -1),
        is_training=True,
        attention_dropout=0.0,
    )


def test_get_attention_backend():
    result = _backend.get_attention_backend(_attention_params())
    assert isinstance(result, tuple)
    assert len(result) >= 4


def test_get_attention_backend_import_error(monkeypatch):
    params = _attention_params()
    import transformer_engine_metax.pytorch.attention.dot_product_attention as metax_dpa

    monkeypatch.setitem(
        sys.modules,
        "transformer_engine_metax.pytorch.attention.dot_product_attention.utils",
        None,
    )
    monkeypatch.delattr(metax_dpa, "utils", raising=False)
    with pytest.raises(RuntimeError, match="Failed to import metax FlashAttention"):
        _backend.get_attention_backend(params)


def test_get_attention_backend_error_without_attention_params():
    # A None attention_params hits the vendor's AttributeError; the wrapper
    # then raises RuntimeError and its message formats self.attention_params
    # which MetaxBackend does not define (documented defect finding).
    with pytest.raises(Exception):
        _backend.get_attention_backend(None)


def test_get_fused_attn_backend_returns_enum():
    result = _backend.get_fused_attn_backend(
        True,
        DType.kFloat16,
        DType.kFloat16,
        NVTE_QKV_Layout.NVTE_SB3HD,
        NVTE_Bias_Type.NVTE_NO_BIAS,
        NVTE_Mask_Type.NVTE_NO_MASK,
        NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
        0.0,
        4,
        4,
        16,
        16,
        64,
        64,
        -1,
        -1,
        False,
    )
    assert isinstance(result, NVTE_Fused_Attn_Backend)


def test_flash_attention_init_params():
    ctx = nullcontext()
    fa = FlashAttentionMETAX(
        softmax_scale=0.125,
        attention_dropout=0.1,
        attention_dropout_ctx=ctx,
        attention_type="cross",
        layer_number=2,
        deterministic=True,
    )
    assert fa.backend_name == "metax"
    assert fa.softmax_scale == 0.125
    assert fa.attention_type == "cross"
    assert fa.layer_number == 2
    assert fa.deterministic is True
    assert fa._init_params["attention_dropout_ctx"] is ctx
    assert fa._metax_flash_attn is None


def test_flash_attention_default_dropout_ctx():
    fa = FlashAttentionMETAX(softmax_scale=0.125)
    assert fa._init_params["attention_dropout_ctx"] is nullcontext


def test_flash_attention_lazy_load_is_idempotent():
    fa = FlashAttentionMETAX(softmax_scale=0.125, layer_number=1)
    fa._ensure_metax_flash_attn()
    loaded = fa._metax_flash_attn
    assert loaded is not None
    fa._ensure_metax_flash_attn()
    assert fa._metax_flash_attn is loaded


def test_flash_attention_forward_causal_window():
    s, b, h, d = 64, 2, 4, 16
    q = torch.randn(s, b, h, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    fa = FlashAttentionMETAX(softmax_scale=d**-0.5, layer_number=1)
    out = fa(q, k, v, attn_mask_type="causal", window_size=(-1, 0))
    assert out.dtype == q.dtype
    assert out.numel() == q.numel()
    assert out.shape[0] == s


def test_flash_attention_init_error_wraps_vendor_class(monkeypatch):
    backends_mod = types.SimpleNamespace(FlashAttention=None)
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine_metax.pytorch.attention.dot_product_attention.backends",
        backends_mod,
    )
    fa = FlashAttentionMETAX(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="Failed to initialize metax FlashAttention"):
        fa._ensure_metax_flash_attn()


def test_flash_attention_import_error_wraps_importerror(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "transformer_engine_metax.pytorch.attention.dot_product_attention.backends",
        None,
    )
    fa = FlashAttentionMETAX(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="Failed to (import|initialize) metax FlashAttention"):
        fa._ensure_metax_flash_attn()


# ---------------------------------------------------------------------------
# Real kernel smoke tests for selected wrappers
# ---------------------------------------------------------------------------


def test_layernorm_rmsnorm_wrappers():
    x = _bf16(16, 64)
    w = torch.ones(64, dtype=torch.bfloat16, device="cuda")
    b = torch.zeros(64, dtype=torch.bfloat16, device="cuda")
    dz = _bf16(16, 64)
    rs = torch.ones(16, 1, dtype=torch.float32, device="cuda")
    mu = torch.zeros(16, 1, dtype=torch.float32, device="cuda")

    rms = _backend.rmsnorm_fwd(x, w, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert isinstance(rms, list) and len(rms) > 0
    assert _backend.rmsnorm_bwd(dz, x, rs, w, 0, False) is not None
    assert _backend.rmsnorm_bwd_add(dz, x, x, rs, w, 0, False) is not None

    ln = _backend.layernorm_fwd(x, w, b, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert isinstance(ln, list) and len(ln) > 0
    assert _backend.layernorm_bwd(dz, x, mu, rs, w, 0, False) is not None


def test_scaled_softmax_wrappers():
    x = torch.randn(2, 2, 16, 16, dtype=torch.bfloat16, device="cuda")
    out = _backend.scaled_softmax_forward(x, 1.0)
    assert out.shape == x.shape
    assert _backend.scaled_softmax_backward(x, out, 1.0).shape == x.shape

    mask = torch.zeros(1, 1, 16, 16, dtype=torch.bool, device="cuda")
    masked = _backend.scaled_masked_softmax_forward(x, mask, 1.0)
    assert masked.shape == x.shape
    assert _backend.scaled_masked_softmax_backward(x, masked, 1.0).shape == x.shape

    aligned_x = torch.randn(2, 2, 8, 16, dtype=torch.bfloat16, device="cuda")
    aligned = _backend.scaled_aligned_causal_masked_softmax_forward(aligned_x, 1.0)
    assert aligned.shape == aligned_x.shape
    assert (
        _backend.scaled_aligned_causal_masked_softmax_backward(aligned_x, aligned, 1.0).shape
        == aligned_x.shape
    )


def test_convert_thd_bshd_roundtrip():
    cu = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    thd = torch.randn(4, 2, 3, dtype=torch.bfloat16, device="cuda")
    bshd = _backend.convert_thd_to_bshd(thd, cu, 2, 3)
    assert bshd.shape == (2, 3, 2, 3)
    back = _backend.convert_bshd_to_thd(bshd, cu, 4)
    assert back.shape == thd.shape


def test_copy_to_kv_cache_smoke():
    # Numerical parity is a known C550 limitation (probe-skip in the shared
    # inference tests); this smoke test only covers the wrapper/ABI path.
    new_k = torch.randn(1, 2, 2, 4, dtype=torch.bfloat16, device="cuda")
    new_v = torch.randn_like(new_k)
    k_cache = torch.zeros(1, 4, 2, 4, dtype=torch.bfloat16, device="cuda")
    v_cache = torch.zeros_like(k_cache)
    page = torch.zeros(1, dtype=torch.int32, device="cuda")
    cu_new = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    cu_cached = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    assert (
        _backend.copy_to_kv_cache(
            new_k,
            new_v,
            k_cache,
            v_cache,
            page,
            cu_new,
            cu_cached,
            NVTE_QKV_Format.NVTE_BSHD,
            1,
            2,
            2,
            1,
            True,
        )
        is None
    )


def test_quantize_float8_roundtrip_output():
    import transformer_engine.pytorch as te

    tex = _backend._get_tex()
    x = torch.randn(16, 32, dtype=torch.bfloat16, device="cuda")
    q = te.Float8Quantizer(
        torch.ones(1, dtype=torch.float32, device="cuda"),
        torch.zeros(1, dtype=torch.float32, device="cuda"),
        tex.DType.kFloat8E4M3,
    )
    quantized = _backend.quantize(x, q)
    assert quantized.shape == x.shape


def test_generic_gemm_smoke():
    a = torch.ones(16, 32, dtype=torch.bfloat16, device="cuda")
    b = torch.ones(32, 16, dtype=torch.bfloat16, device="cuda")
    workspace = torch.zeros(16 * 16, device="cuda")
    result = _backend.generic_gemm(
        a,
        False,
        b,
        False,
        None,
        None,
        DType.kBFloat16,
        None,
        DType.kFloat32,
        False,
        None,
        False,
        workspace,
        16 * 16,
        False,
        False,
        None,
        None,
        None,
        False,
        1.0,
        None,
    )
    assert isinstance(result, list) and len(result) > 0


def test_router_ops():
    logits = torch.randn(16, 8, dtype=torch.float32, device="cuda")
    routing_map, intermediate, probs = _backend.fused_topk_with_score_function_fwd(
        logits, 2, False, None, None, None, "softmax", None, 0
    )
    assert routing_map.shape == logits.shape
    _backend.fused_topk_with_score_function_bwd(
        routing_map, probs, probs, logits, 2, False, None, "softmax", 0
    )
    aux_intermediate, aux_probs, _ = _backend.fused_score_for_moe_aux_loss_fwd(
        logits, 2, "softmax", 0
    )
    _backend.fused_score_for_moe_aux_loss_bwd(aux_intermediate, aux_probs, logits, 2, "softmax")


def test_moe_aux_loss_ops():
    probs = torch.rand(16, 4, dtype=torch.float32, device="cuda")
    tokens_per_expert = torch.tensor([8, 8, 8, 8], dtype=torch.int32, device="cuda")
    const_buf, aux = _backend.fused_moe_aux_loss_fwd(probs, tokens_per_expert, 16, 4, 16, 4, 2, 0.1)
    grad = _backend.fused_moe_aux_loss_bwd(
        const_buf, tokens_per_expert, 16, 4, torch.tensor(1.0, device="cuda")
    )
    assert grad.shape == probs.shape


def test_multi_tensor_wrappers():
    x = torch.randn(64, dtype=torch.float32, device="cuda")
    noop = torch.zeros(1, device="cuda")
    _backend.multi_tensor_scale(64, noop, [[x], [x]], 1.0)
    _backend.multi_tensor_scale_tensor(64, noop, [[x], [x]], torch.tensor(2.0, device="cuda"))
    norm, _ = _backend.multi_tensor_l2norm(64, noop, [[x]], False)
    assert norm.shape == (1,)
    _backend.multi_tensor_unscale_l2norm(64, noop, [[x]], torch.tensor(2.0, device="cuda"), False)
    _backend.multi_tensor_adam(64, noop, [[x], [x], [x], [x]], 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0)
    _backend.multi_tensor_adam_capturable(
        64,
        noop,
        [[x], [x], [x], [x]],
        torch.tensor(1e-3, device="cuda"),
        0.9,
        0.999,
        1e-8,
        torch.tensor(1, device="cuda"),
        0,
        1,
        0.0,
        torch.tensor(1.0, device="cuda"),
    )
    _backend.multi_tensor_sgd(
        64, noop, [[x], [x], [x]], 0.0, 0.9, 0.0, 1e-3, False, True, False, 1.0
    )
    _backend.multi_tensor_compute_scale_and_scale_inv(64, noop, [[x], [x], [x]], 448.0, False, 0.0)


def test_fused_multi_row_padding_unpadding():
    inp = torch.randn(4, 8, dtype=torch.bfloat16, device="cuda")
    padded = torch.zeros(8, 8, dtype=torch.bfloat16, device="cuda")
    unpadded = torch.zeros(4, 8, dtype=torch.bfloat16, device="cuda")
    _backend.fused_multi_row_padding(inp, padded, [4], [8])
    _backend.fused_multi_row_unpadding(padded, unpadded, [8], [4])


def test_thd_helpers_real():
    cu = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    tensor = torch.randn(4, 2, 4, dtype=torch.bfloat16, device="cuda")
    half = _backend.thd_read_half_tensor(tensor, cu, 0)
    assert half.shape[-1] == tensor.shape[-1]
    lse = torch.randn(2, 2, 4, dtype=torch.float32, device="cuda")
    corrected = _backend.thd_read_second_half_lse(lse, cu, False, 2)
    assert corrected is not None
    indices = _backend.thd_get_partitioned_indices(cu, 4, 1, 0)
    assert indices.numel() == 4


# ---------------------------------------------------------------------------
# Fake-tex forwarding coverage for thin wrappers
# ---------------------------------------------------------------------------


class _FakeCommOverlapType:
    AG = 0
    RS = 1

    def __new__(cls, value=0):
        return int(value)


class _FakeBulk:
    recorder = []

    def __init__(self, *args):
        self.args = args
        type(self).recorder.append(("create_comm_overlap", args, {}))


class _FakeP2P(_FakeBulk):
    def __init__(self, *args):
        self.args = args
        type(self).recorder.append(("create_comm_overlap_p2p", args, {}))


class _FakeModule:
    def __init__(self, *args, **kwargs):
        self.args = args


class _FakeTex:
    """Recording stand-in for the MetaX torch extension.

    Every unknown attribute is a callable that records the call. Attribute
    conversions in MetaxBackend (``tex.DType(int(...))`` and friends) map to
    the shared FL enums, which accept the same integer values.
    """

    def __init__(self):
        self.calls = []
        self.DType = DType
        self.NVTE_QKV_Layout = NVTE_QKV_Layout
        self.NVTE_Bias_Type = NVTE_Bias_Type
        self.NVTE_Mask_Type = NVTE_Mask_Type
        self.NVTE_Softmax_Type = NVTE_Softmax_Type
        self.NVTE_QKV_Format = NVTE_QKV_Format
        self.CommOverlapType = _FakeCommOverlapType
        self.FP8TensorMeta = lambda *a, **kw: self._record_class(
            "create_fp8_tensor_meta", _FakeModule, a, kw
        )
        self.CommOverlapHelper = lambda *a, **kw: self._record_class(
            "create_comm_overlap_helper", _FakeModule, a, kw
        )
        self.CommOverlap = _FakeBulk
        self.CommOverlapP2P = _FakeP2P
        _FakeBulk.recorder = self.calls
        _FakeP2P.recorder = self.calls

    def _record_class(self, name, cls, args, kwargs):
        self.calls.append((name, args, kwargs))
        return cls(*args)

    def get_fused_attn_backend(self, *args):
        self.calls.append(("get_fused_attn_backend", args, {}))
        return int(NVTE_Fused_Attn_Backend.NVTE_No_Backend)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            return ("fake", name)

        setattr(self, name, call)
        return call


class _FakeQuantizer:
    def __init__(self, dtype=DType.kFloat8E4M3):
        self.dtype = dtype


_O = Object()


def _fake_tex(monkeypatch):
    fake = _FakeTex()
    backend = MetaxBackend()
    monkeypatch.setattr(backend, "_get_tex", lambda: fake)
    return backend, fake


def _wrapper_calls():
    """(method_name, positional_args) for every thin tex-forwarding wrapper."""
    enum_fmt = NVTE_QKV_Format.NVTE_BSHD
    enum_layout = NVTE_QKV_Layout.NVTE_SB3HD
    return [
        ("quantize", (_O, _FakeQuantizer(), None, None)),
        ("quantize", (_O, None)),
        ("dequantize", (_O, DType.kBFloat16)),
        ("dequantize", (_O, None)),
        ("bgrad_quantize", (_O, _FakeQuantizer())),
        ("bgrad_quantize", (_O, None)),
        ("group_quantize", (_O, _FakeQuantizer(), 2, [4, 4], None)),
        ("group_quantize", (_O, None, 2, [4, 4], None)),
        ("bgrad_group_quantize", (_O, _FakeQuantizer(), 2, [4, 4], None)),
        ("bgrad_group_quantize", (_O, None, 2, [4, 4], None)),
        (
            "generic_gemm",
            (
                _O,
                False,
                _O,
                False,
                _O,
                None,
                DType.kBFloat16,
                None,
                DType.kFloat32,
                False,
                None,
                False,
                _O,
                16,
                False,
                False,
                None,
                None,
                None,
                False,
                1.0,
                None,
            ),
        ),
        ("glu", (_O, None)),
        ("gelu", (_O, None)),
        ("geglu", (_O, None)),
        ("qgelu", (_O, None)),
        ("qgeglu", (_O, None)),
        ("relu", (_O, None)),
        ("reglu", (_O, None)),
        ("srelu", (_O, None)),
        ("sreglu", (_O, None)),
        ("silu", (_O, None)),
        ("swiglu", (_O, None)),
        ("clamped_swiglu", (_O, None)),
        ("dglu", (_O, _O, None)),
        ("dgelu", (_O, _O, None)),
        ("dgeglu", (_O, _O, None)),
        ("dqgelu", (_O, _O, None)),
        ("dqgeglu", (_O, _O, None)),
        ("drelu", (_O, _O, None)),
        ("dreglu", (_O, _O, None)),
        ("dsrelu", (_O, _O, None)),
        ("dsreglu", (_O, _O, None)),
        ("dsilu", (_O, _O, None)),
        ("dswiglu", (_O, _O, None)),
        ("clamped_dswiglu", (_O, _O, None)),
        ("dbias_dgelu", (_O, _O, None)),
        ("dbias_dsilu", (_O, _O, None)),
        ("dbias_drelu", (_O, _O, None)),
        ("dbias_dqgelu", (_O, _O, None)),
        ("dbias_dsrelu", (_O, _O, None)),
        ("moe_permute_fwd", (_O, DType.kBFloat16, _O, 4, [], 4)),
        ("moe_permute_fwd", (_O, None, _O, 4, [], 4)),
        ("moe_permute_bwd", (_O, DType.kBFloat16, _O, _O, 4, 2)),
        ("moe_permute_bwd", (_O, None, _O, _O, 4, 2)),
        ("moe_unpermute_fwd", (_O, DType.kBFloat16, _O, _O, 4, 2)),
        ("moe_unpermute_fwd", (_O, None, _O, _O, 4, 2)),
        ("moe_unpermute_bwd", (_O, _O, DType.kBFloat16, _O, _O)),
        ("moe_unpermute_bwd", (_O, _O, None, _O, _O)),
        ("scaled_softmax_forward", (_O, 1.0)),
        ("scaled_softmax_backward", (_O, _O, 1.0)),
        ("scaled_masked_softmax_forward", (_O, _O, 1.0)),
        ("scaled_masked_softmax_backward", (_O, _O, 1.0)),
        ("scaled_upper_triang_masked_softmax_forward", (_O, 1.0)),
        ("scaled_upper_triang_masked_softmax_backward", (_O, _O, 1.0)),
        ("scaled_aligned_causal_masked_softmax_forward", (_O, 1.0)),
        ("scaled_aligned_causal_masked_softmax_backward", (_O, _O, 1.0)),
        ("layernorm_fwd", (_O, _O, _O, 1e-5, None, None, DType.kBFloat16, 0, False)),
        ("layernorm_fwd", (_O, _O, None, 1e-5, None, None, None, 0, False)),
        ("layernorm_bwd", (_O, _O, _O, _O, _O, 0, False)),
        ("rmsnorm_fwd", (_O, _O, 1e-5, None, None, DType.kBFloat16, 0, False)),
        ("rmsnorm_fwd", (_O, _O, 1e-5, None, None, None, 0, False)),
        ("rmsnorm_bwd", (_O, _O, _O, _O, 0, False)),
        ("rmsnorm_bwd_add", (_O, _O, _O, _O, _O, 0, False)),
        ("multi_tensor_quantize", ([_O], [_FakeQuantizer()])),
        ("split_quantize", (_O, [2, 2], [_FakeQuantizer(), _FakeQuantizer()], False)),
        ("split_quantize", (_O, [2, 2], [], True)),
        (
            "te_general_grouped_gemm",
            (
                [_O],
                False,
                [_O],
                False,
                [_O],
                DType.kBFloat16,
                [1],
                [_O],
                DType.kFloat32,
                False,
                [_O],
                False,
                [_O],
                0,
                False,
                False,
                0,
            ),
        ),
        (
            "te_general_grouped_gemm",
            (
                [],
                False,
                [],
                False,
                None,
                None,
                [],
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
            ),
        ),
        ("te_general_grouped_gemm_for_grouped_tensor", (_O,)),
        ("te_general_grouped_gemm_for_discrete_in", (_O,)),
        ("te_general_grouped_gemm_for_discrete_out", (_O,)),
        ("fp8_transpose", (_O, DType.kFloat8E4M3)),
        ("fp8_transpose", (_O, None, _O)),
        ("swap_first_dims", (_O, None)),
        ("nvfp4_data_transpose", (_O, None)),
        ("swizzle_scales_for_gemm_", (_O,)),
        ("grouped_swizzle_for_gemm", (_O, True, False)),
        ("splits_to_offsets", ([2, 3], 10)),
        (
            "get_fused_attn_backend",
            (
                True,
                DType.kFloat16,
                DType.kFloat16,
                enum_layout,
                NVTE_Bias_Type.NVTE_NO_BIAS,
                NVTE_Mask_Type.NVTE_NO_MASK,
                NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
                0.0,
                4,
                4,
                16,
                16,
                64,
                64,
                -1,
                -1,
                False,
                False,
                False,
            ),
        ),
        (
            "get_fused_attn_backend",
            (
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                0.0,
                4,
                4,
                16,
                16,
                64,
                64,
                -1,
                -1,
                False,
            ),
        ),
        ("compute_amax", (_O, _O)),
        (
            "fused_amax_and_scale_update_after_reduction",
            (_O, [_O], [_O], "max", DType.kFloat8E4M3, 0.0),
        ),
        (
            "fused_amax_and_scale_update_after_reduction",
            (_O, [], [], "max", None, 0.0),
        ),
        ("fp8_block_scaling_compute_partial_amax", (_O, _O, 16, 16, 0, 128)),
        (
            "fp8_block_scaling_partial_cast",
            (_O, _O, _O, 16, 16, 0, 128, DType.kFloat8E4M3),
        ),
        ("fp8_block_scaling_partial_cast", (_O, _O, _O, 16, 16, 0, 128, None)),
        ("mxfp8_scaling_compute_partial_amax", (_O, _O, 16, 16, 0, 128)),
        ("mxfp8_scaling_partial_cast", (_O, _O, _O, 16, 16, 0, 128, DType.kFloat8E4M3)),
        ("mxfp8_scaling_partial_cast", (_O, _O, _O, 16, 16, 0, 128, None)),
        ("nvfp4_2d_compute_partial_amax", (_O, _O, 16, 16, 0)),
        (
            "nvfp4_multi_tensor_compute_partial_amax",
            ([_O], [_O], [_O], [16], [16], [0]),
        ),
        ("nvfp4_compute_global_scale", (_O, _O)),
        ("nvfp4_compute_per_block_scale", (_O,)),
        ("nvfp4_expand_scale_to_fp8", (_O,)),
        ("nvfp4_fused_scale", (_O,)),
        (
            "nvfp4_multi_tensor_fused_scale",
            ([_O], [_O], [_O], [_O], [_O], [16], [16], [16], 16),
        ),
        ("nvfp4_2d_partial_cast", (_O, _O, _O, _O, 16, 16, 0)),
        ("nvfp4_multi_tensor_2d_partial_cast", ([_O],)),
        ("nvfp4_2d_multi_tensor_transpose", ([_O], [_O], [_O], [_O], [16], [16])),
        ("fused_multi_row_padding", (_O, _O, [4], [8])),
        ("fused_multi_row_unpadding", (_O, _O, [8], [4])),
        ("fa_prepare_fwd", (_O,)),
        ("fa_prepare_bwd", (_O, _O, _O)),
        (
            "fused_attn_fwd",
            (
                16,
                16,
                True,
                0.125,
                0.0,
                False,
                enum_layout,
                enum_fmt,
                enum_fmt,
                NVTE_Bias_Type.NVTE_NO_BIAS,
                NVTE_Mask_Type.NVTE_NO_MASK,
                NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
                [-1, -1],
                False,
                _O,
                _O,
                _O,
                _O,
                _O,
                torch.bfloat16,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1,
                False,
            ),
        ),
        (
            "fused_attn_fwd",
            (
                16,
                16,
                True,
                0.125,
                0.0,
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                [-1, -1],
                False,
                _O,
                _O,
                _O,
                _O,
                _O,
                torch.bfloat16,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1,
                False,
            ),
        ),
        (
            "fused_attn_bwd",
            (
                16,
                16,
                0.125,
                0.0,
                False,
                enum_layout,
                enum_fmt,
                enum_fmt,
                enum_layout,
                enum_fmt,
                enum_fmt,
                NVTE_Bias_Type.NVTE_NO_BIAS,
                NVTE_Mask_Type.NVTE_NO_MASK,
                NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
                [-1, 0],
                False,
                False,
                _O,
                _O,
                _O,
                _O,
                _O,
                _O,
                _O,
                torch.bfloat16,
                [_O],
                None,
                None,
                None,
                None,
                None,
                False,
            ),
        ),
        (
            "fused_attn_bwd",
            (
                16,
                16,
                0.125,
                0.0,
                False,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                [-1, 0],
                False,
                False,
                _O,
                _O,
                _O,
                _O,
                _O,
                _O,
                _O,
                torch.bfloat16,
                [_O],
                None,
                None,
                None,
                None,
                None,
                False,
            ),
        ),
        (
            "copy_to_kv_cache",
            (_O, _O, _O, _O, _O, _O, _O, enum_fmt, 1, 2, 2, 1, True),
        ),
        ("copy_to_kv_cache", (_O, _O, _O, _O, _O, _O, _O, None, 1, 2, 2, 1, False)),
        ("convert_thd_to_bshd", (_O, _O, 2, 4)),
        ("convert_bshd_to_thd", (_O, _O, 4)),
        ("fused_rope_forward", (_O, _O, None, enum_fmt, False, None, 1, 0)),
        ("fused_rope_forward", (_O, _O, None, None, False, None, 1, 0)),
        ("fused_rope_backward", (_O, _O, None, enum_fmt, False, None, 1, 0)),
        ("fused_rope_backward", (_O, _O, None, None, False, None, 1, 0)),
        (
            "fused_qkv_rope_forward",
            (_O, _O, _O, None, [1, 2, 2], enum_fmt, False, 1, 0),
        ),
        ("fused_qkv_rope_forward", (_O, _O, _O, None, [1, 2, 2], None, False, 1, 0)),
        (
            "fused_qkv_rope_backward",
            (_O, _O, _O, _O, _O, [1, 2, 2], enum_fmt, False, 1, 0),
        ),
        ("fused_qkv_rope_backward", (_O, _O, _O, _O, _O, [1, 2, 2], None, False, 1, 0)),
        (
            "fused_topk_with_score_function_fwd",
            (_O, 2, False, None, None, None, "softmax", None, 0),
        ),
        (
            "fused_topk_with_score_function_bwd",
            (_O, _O, _O, _O, 2, False, None, "softmax", 0),
        ),
        ("fused_score_for_moe_aux_loss_fwd", (_O, 2, "softmax", 0)),
        ("fused_score_for_moe_aux_loss_bwd", (_O, _O, _O, 2, "softmax")),
        ("fused_moe_aux_loss_fwd", (_O, _O, 16, 4, 16, 4, 2, 0.1)),
        ("fused_moe_aux_loss_bwd", (_O, _O, 16, 4, _O)),
        ("dropout_fwd", (_O, 0.0, None)),
        ("dropout_bwd", (_O, _O, 0.0, None)),
        ("get_cublasLt_version", ()),
        ("get_cudnn_version", ()),
        ("get_num_cublas_streams", ()),
        ("thd_read_half_tensor", (_O, _O, 0)),
        ("thd_second_half_lse_correction", (_O, _O, _O, False)),
        ("thd_read_second_half_lse", (_O, _O, False, 2)),
        ("thd_out_correction", (_O, _O, _O, _O, _O, False, False)),
        ("thd_grad_correction", (_O, _O, _O, "first", "second")),
        ("thd_get_partitioned_indices", (_O, 16, 2, 0)),
        ("init_nvshmem_backend", (_O,)),
        ("create_nvshmem_tensor", ([4, 4], torch.bfloat16)),
        ("nvshmem_send_on_current_stream", (_O, _O, 1, _O)),
        ("nvshmem_wait_on_current_stream", (_O, "wait")),
        ("nvshmem_finalize", ()),
        ("multi_tensor_scale", (64, _O, [[_O]], 1.0)),
        ("multi_tensor_scale_tensor", (64, _O, [[_O]], _O)),
        ("multi_tensor_l2norm", (64, _O, [[_O]], False)),
        ("multi_tensor_unscale_l2norm", (64, _O, [[_O]], _O, False)),
        ("multi_tensor_adam", (64, _O, [[_O]], 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0)),
        (
            "multi_tensor_adam_param_remainder",
            (64, _O, [[_O]], 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0),
        ),
        (
            "multi_tensor_adam_fp8",
            (64, _O, [[_O]], 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0, DType.kFloat8E4M3),
        ),
        (
            "multi_tensor_adam_fp8",
            (64, _O, [[_O]], 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0, None),
        ),
        (
            "multi_tensor_adam_capturable",
            (64, _O, [[_O]], _O, 0.9, 0.999, 1e-8, _O, 0, 1, 0.0, _O),
        ),
        (
            "multi_tensor_adam_capturable_master",
            (64, _O, [[_O]], _O, 0.9, 0.999, 1e-8, _O, 0, 1, 0.0, _O),
        ),
        (
            "multi_tensor_sgd",
            (64, _O, [[_O]], 0.0, 0.9, 0.0, 1e-3, False, True, False, 1.0),
        ),
        (
            "multi_tensor_compute_scale_and_scale_inv",
            (64, _O, [[_O]], 448.0, False, 0.0),
        ),
        ("multi_tensor_compute_scale_inv_e8m0", (64, _O, [[_O]], 16)),
        ("device_supports_multicast", ()),
        ("device_supports_multicast", (3,)),
        ("ubuf_built_with_mpi", ()),
        ("get_stream_priority_range", ()),
        ("get_stream_priority_range", (3,)),
        ("bulk_overlap_ag_with_external_gemm", (_O, _O, _O)),
        ("create_fp8_tensor_meta", ()),
        ("create_comm_overlap_helper", ()),
        ("create_comm_overlap_helper", (_O, _O)),
    ]


# Wrappers that delegate to a differently named tex entry point.
_DELEGATED_TEX_NAMES = {
    "multi_tensor_scale_tensor": "multi_tensor_scale",
}


@pytest.mark.parametrize(
    "method,args",
    _wrapper_calls(),
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_tex_forwarding_wrappers(monkeypatch, method, args):
    backend, fake = _fake_tex(monkeypatch)
    getattr(backend, method)(*args)
    tex_name = _DELEGATED_TEX_NAMES.get(method, method)
    assert any(name == tex_name for name, _, _ in fake.calls)


def test_wrapper_enum_conversion(monkeypatch):
    backend, fake = _fake_tex(monkeypatch)
    backend.rmsnorm_fwd(_O, _O, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert fake.calls[-1][0] == "rmsnorm_fwd"
    assert fake.calls[-1][1][5] == DType.kBFloat16

    backend.convert_thd_to_bshd(_O, _O, 2, 4)
    assert fake.calls[-1][0] == "convert_thd_to_bshd"

    quantizer = _FakeQuantizer(DType.kFloat8E4M3)
    backend.quantize(_O, quantizer)
    assert fake.calls[-1][0] == "quantize"
    assert quantizer.dtype == DType.kFloat8E4M3

    result = backend.get_fused_attn_backend(
        True,
        None,
        None,
        None,
        None,
        None,
        None,
        0.0,
        4,
        4,
        16,
        16,
        64,
        64,
        -1,
        -1,
        False,
    )
    assert result is NVTE_Fused_Attn_Backend.NVTE_No_Backend


def test_create_comm_overlap_uses_legacy_adapter(monkeypatch):
    backend, fake = _fake_tex(monkeypatch)
    result = backend.create_comm_overlap([16, 16], torch.bfloat16, _O, 2)
    assert isinstance(result, _FakeBulk)
    assert result.with_cublasmp() is False
    assert any(name == "create_comm_overlap" for name, _, _ in fake.calls)

    p2p = backend.create_comm_overlap_p2p([16, 16], torch.bfloat16, _O, 2, 0)
    assert isinstance(p2p, _FakeP2P)
    assert p2p.args[4] == 0
    assert any(name == "create_comm_overlap_p2p" for name, _, _ in fake.calls)


# ---------------------------------------------------------------------------
# register_ops structure
# ---------------------------------------------------------------------------


def test_register_ops_counts():
    import inspect

    src = inspect.getsource(vendor_register)
    count = src.count("op_name=")
    assert count >= 138  # 138 registered ops at the time of writing


def test_register_ops_contains_core_operations():
    import inspect

    src = inspect.getsource(vendor_register)
    for op in [
        "quantize",
        "generic_gemm",
        "layernorm_fwd",
        "layernorm_bwd",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "fused_attn_fwd",
        "fused_attn_bwd",
        "copy_to_kv_cache",
        "convert_thd_to_bshd",
        "convert_bshd_to_thd",
        "fused_rope_forward",
        "multi_tensor_scale",
        "multi_tensor_adam",
        "dropout_fwd",
        "create_comm_overlap",
        "create_comm_overlap_p2p",
        "get_flash_attention_class",
        "get_attention_backend",
    ]:
        assert f'"{op}"' in src or f"'{op}'" in src, f"op {op} not found in register_ops"


def test_register_ops_contains_v2_17_ops():
    import inspect

    src = inspect.getsource(vendor_register)
    for op in [
        "clamped_swiglu",
        "clamped_dswiglu",
        "fused_qkv_rope_forward",
        "fused_qkv_rope_backward",
        "split_quantize",
        "bulk_overlap_ag_with_external_gemm",
        "nvfp4_2d_partial_cast",
    ]:
        assert f'"{op}"' in src or f"'{op}'" in src, f"op {op} not found in register_ops"


class _RegistryCapture:
    def __init__(self):
        self.impls = []

    def register_many(self, impls):
        self.impls.extend(impls)


def test_register_builtins_registers_all_ops():
    registry = _RegistryCapture()
    vendor_register.register_builtins(registry)
    assert len(registry.impls) == 138
    assert len({impl.op_name for impl in registry.impls}) == 138
    assert {impl.impl_id for impl in registry.impls} == {"vendor.metax"}
    assert {impl.vendor for impl in registry.impls} == {"METAX"}
    # Every registered callable is bound to the availability probe.
    for impl in registry.impls:
        assert impl.fn._is_available() is True


def test_register_builtins_skips_when_unavailable(monkeypatch):
    registry = _RegistryCapture()
    monkeypatch.setattr(MetaxBackend, "is_available", lambda self: False)
    vendor_register.register_builtins(registry)
    assert registry.impls == []


def test_overlap_ops_gate_on_maca_runtime_identity(monkeypatch):
    registry = _RegistryCapture()
    vendor_register.register_builtins(registry)
    overlap_ops = {
        "device_supports_multicast",
        "ubuf_built_with_mpi",
        "get_stream_priority_range",
    }
    impls = [impl for impl in registry.impls if impl.op_name in overlap_ops]
    assert len(impls) == 3
    # On the MACA PyTorch build the overlap capability queries are available.
    assert all(impl.fn._is_available() for impl in impls)

    # Without a MACA runtime version the three queries are gated off.
    monkeypatch.setattr(vendor_register.torch.version, "maca", None)
    assert all(not impl.fn._is_available() for impl in impls)


def test_metax_overlap_available_helper(monkeypatch):
    monkeypatch.setattr(vendor_register.torch.version, "maca", "3.7.2.0")
    assert vendor_register._metax_overlap_available(lambda: True) is True
    assert vendor_register._metax_overlap_available(lambda: False) is False
    monkeypatch.setattr(vendor_register.torch.version, "maca", "")
    assert vendor_register._metax_overlap_available(lambda: True) is False
