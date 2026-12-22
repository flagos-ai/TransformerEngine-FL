# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the Enflame GCU vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/enflame/).

Mirrors test_cuda_backend.py and test_metax_backend.py: EnflameBackend
initialization and availability paths, migration-provider resolution, the
activation and attention adapters, the vendor patches, and the register_ops
registration structure. Thin tex-forwarding wrappers are driven against a
recording fake tex object so platform-only ABI conversions and wrapper bodies
are covered without depending on every vendor kernel being present.
Enflame GCU-platform only; every other backend skips this file (device guard
below).
"""

import inspect
import os
import sys
import types
from contextlib import nullcontext

import pytest
import torch
import transformer_engine

from transformer_engine.plugin.core.ops import (
    CommOverlapType,
    DType,
    NVTE_Bias_Type,
    NVTE_Fused_Attn_Backend,
    NVTE_Mask_Type,
    NVTE_QKV_Format,
    NVTE_QKV_Layout,
    NVTE_Softmax_Type,
)
from transformer_engine.plugin.core.backends.vendor.enflame import (
    enflame as enflame_module,
)
from transformer_engine.plugin.core.backends.vendor.enflame import (
    flash_attention as flash_attention_module,
)
from transformer_engine.plugin.core.backends.vendor.enflame import (
    patches as vendor_patches,
)
from transformer_engine.plugin.core.backends.vendor.enflame import (
    register_ops as vendor_register,
)
from transformer_engine.plugin.core.backends.vendor.enflame.enflame import (
    EnflameBackend,
)
from transformer_engine.plugin.core.backends.vendor.enflame.flash_attention import (
    FlashAttentionENFLAME,
)


# Enflame GCU device guard: this file only runs where enflame devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        platform = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        if platform not in ("enflame", "gcu"):
            return False
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Enflame GCU backend tests require the enflame platform"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Object:
    """Opaque sentinel argument for wrappers that never inspect it."""

    def item(self):
        return 2.0


_O = _Object()


class _FakeQuantizer:
    def __init__(self, dtype=DType.kFloat8E4M3):
        self.dtype = dtype


class _Provider:
    """Stand-in for the migration provider registered on transformer_engine."""

    def __init__(self, module, submodules=None):
        self._module = module
        self._submodules = dict(submodules or {})

    def module(self):
        return self._module

    def get_submodule(self, relative_name):
        if relative_name not in self._submodules:
            raise ImportError(relative_name)
        return self._submodules[relative_name]


def _provider_attr():
    return enflame_module._PATCH_PROVIDER_ATTR


def _install_provider(monkeypatch, provider):
    monkeypatch.setattr(transformer_engine, _provider_attr(), provider, raising=False)


def _reset_enflame_libs(monkeypatch):
    monkeypatch.setattr(enflame_module, "_enflame_libs_loaded", False)
    monkeypatch.setattr(enflame_module, "_enflame_libs_load_error", None)


class _FakeClass:
    """Callable class stand-in that records constructor invocations."""

    def __init__(self, owner, name):
        self._owner = owner
        self._name = name

    def __call__(self, *args, **kwargs):
        self._owner.calls.append((self._name, args, kwargs))
        return types.SimpleNamespace(name=self._name, args=args, kwargs=kwargs)


class _FakeTex:
    """Recording stand-in for the Enflame GCU torch extension.

    Every unknown attribute is a callable that records the call. Attribute
    conversions in EnflameBackend (``tex.DType(int(...))`` and friends) map to
    the shared FL enums, which accept the same integer values.
    """

    def __init__(self):
        self.calls = []
        self.DType = lambda value: DType(int(value))
        self.NVTE_QKV_Layout = NVTE_QKV_Layout
        self.NVTE_Bias_Type = NVTE_Bias_Type
        self.NVTE_Mask_Type = NVTE_Mask_Type
        self.NVTE_Softmax_Type = NVTE_Softmax_Type
        self.NVTE_QKV_Format = NVTE_QKV_Format
        self.CommOverlapType = lambda value: int(value)
        self.FP8TensorMeta = _FakeClass(self, "create_fp8_tensor_meta")
        self.CommOverlapHelper = _FakeClass(self, "create_comm_overlap_helper")
        self.CommOverlap = _FakeClass(self, "create_comm_overlap")
        self.CommOverlapP2P = _FakeClass(self, "create_comm_overlap_p2p")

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


def _fake_backend(monkeypatch):
    fake = _FakeTex()
    backend = EnflameBackend()
    monkeypatch.setattr(backend, "_get_tex", lambda: fake)
    return backend, fake


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available():
    assert EnflameBackend.check_available() is True


def test_backend_instantiation():
    backend = EnflameBackend()
    assert backend.is_available() is True
    assert backend._tex is None


def test_check_available_requires_torch_gcu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_gcu", None)
    assert enflame_module._check_enflame_available() is False


def test_check_available_requires_cuda(monkeypatch):
    monkeypatch.setattr(enflame_module.torch.cuda, "is_available", lambda: False)
    assert enflame_module._check_enflame_available() is False


# ---------------------------------------------------------------------------
# Migration provider resolution
# ---------------------------------------------------------------------------


def test_get_migration_provider_missing(monkeypatch):
    # ``transformer_engine`` may not define the attribute at all; delete only
    # when present so the monkeypatch undo records the right state.
    if hasattr(transformer_engine, _provider_attr()):
        monkeypatch.delattr(transformer_engine, _provider_attr())
    with pytest.raises(RuntimeError, match="Migration patch provider is not available"):
        enflame_module._get_migration_provider()


def test_get_migration_helpers_delegate_to_provider(monkeypatch):
    ext = types.SimpleNamespace(glu=lambda *a: "ok")
    utils = types.SimpleNamespace(name="utils")
    provider = _Provider(ext, {"pytorch.attention.dot_product_attention.utils": utils})
    _install_provider(monkeypatch, provider)

    assert enflame_module._get_migration_provider() is provider
    assert enflame_module._get_migration_te() is ext
    assert (
        enflame_module._get_migration_module("pytorch.attention.dot_product_attention.utils")
        is utils
    )
    with pytest.raises(ImportError):
        enflame_module._get_migration_module("missing.module")


def test_ensure_enflame_libs_success_caches(monkeypatch, capsys):
    ext = types.SimpleNamespace(glu=lambda *a: "ok")
    _install_provider(monkeypatch, _Provider(ext))
    _reset_enflame_libs(monkeypatch)

    assert enflame_module._ensure_enflame_libs() is True
    assert enflame_module._enflame_libs_load_error is None
    # Cached second call must not re-run the provider lookup.
    assert enflame_module._ensure_enflame_libs() is True
    assert "[Enflame] Successfully loaded Enflame libs" in capsys.readouterr().out
    assert enflame_module._get_tex() is ext


def test_ensure_enflame_libs_failure_records_error(monkeypatch):
    monkeypatch.delattr(transformer_engine, _provider_attr(), raising=False)
    _reset_enflame_libs(monkeypatch)

    assert enflame_module._ensure_enflame_libs() is False
    assert isinstance(enflame_module._enflame_libs_load_error, RuntimeError)
    with pytest.raises(RuntimeError, match="Failed to load Enflame Transformer Engine extension"):
        enflame_module._get_tex()


def test_backend_get_tex_wraps_extension_with_compat(monkeypatch):
    fake = _FakeTex()
    monkeypatch.setattr(enflame_module, "_get_tex", lambda: fake)
    backend = EnflameBackend()

    tex = backend._get_tex()
    assert backend._get_tex() is tex  # cached on the instance
    assert type(tex).__name__ == "VendorTECompat"
    assert backend.glu(_O, None) == ("fake", "glu")
    assert fake.calls[-1][0] == "glu"


def test_backend_get_tex_real_image_reports_missing_provider(monkeypatch):
    """Image-level defect guard: the GCU CI image installs no migration
    provider on transformer_engine, so EnflameBackend cannot resolve the
    vendor extension. Remove this test once the image registers a provider."""
    if hasattr(transformer_engine, _provider_attr()):
        pytest.skip("migration provider is registered in this environment")
    _reset_enflame_libs(monkeypatch)
    monkeypatch.delattr(transformer_engine, _provider_attr(), raising=False)
    with pytest.raises(RuntimeError, match="Migration patch provider is not available"):
        EnflameBackend()._get_tex()


# ---------------------------------------------------------------------------
# Attention backend adapter
# ---------------------------------------------------------------------------


def test_get_attention_backend_delegates(monkeypatch):
    calls = []

    def fake_get_attention_backend(params):
        calls.append(params)
        return ("backend", 1)

    utils = types.SimpleNamespace(get_attention_backend=fake_get_attention_backend)
    monkeypatch.setattr(enflame_module, "_get_migration_module", lambda name: utils)

    params = _O
    assert EnflameBackend().get_attention_backend(params) == ("backend", 1)
    assert calls == [params]


def test_get_attention_backend_import_error_wrapped(monkeypatch):
    def raise_import(name):
        raise ImportError("no submodule")

    monkeypatch.setattr(enflame_module, "_get_migration_module", raise_import)
    with pytest.raises(RuntimeError, match="Failed to import enflame FlashAttention"):
        EnflameBackend().get_attention_backend()


def test_get_attention_backend_generic_error_wrapped(monkeypatch):
    def raise_boom(name):
        raise ValueError("boom")

    monkeypatch.setattr(enflame_module, "_get_migration_module", raise_boom)
    with pytest.raises(RuntimeError, match="Failed to get_attention_backend"):
        EnflameBackend().get_attention_backend()


# ---------------------------------------------------------------------------
# Activation function wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [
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
    ],
)
def test_activation_forward(monkeypatch, method):
    backend, fake = _fake_backend(monkeypatch)
    inp = _O
    result = getattr(backend, method)(inp, None)
    assert result == ("fake", method)
    name, args, _ = fake.calls[-1]
    assert name == method
    assert args == (inp, None)


@pytest.mark.parametrize(
    "method",
    [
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
    ],
)
def test_activation_backward(monkeypatch, method):
    backend, fake = _fake_backend(monkeypatch)
    grad, inp = _O, _O
    assert getattr(backend, method)(grad, inp, None) == ("fake", method)
    assert fake.calls[-1][1] == (grad, inp, None)


@pytest.mark.parametrize(
    "method",
    ["dbias_dgelu", "dbias_dsilu", "dbias_drelu", "dbias_dqgelu", "dbias_dsrelu"],
)
def test_activation_dbias(monkeypatch, method):
    backend, fake = _fake_backend(monkeypatch)
    assert getattr(backend, method)(_O, _O, None) == ("fake", method)


def test_clamped_swiglu_defaults(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.clamped_swiglu(_O, None)
    name, args, _ = fake.calls[-1]
    assert name == "clamped_swiglu"
    assert args[2:] == (7.0, 1.702, 1.0)


def test_clamped_dswiglu_defaults(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.clamped_dswiglu(_O, _O, None)
    name, args, _ = fake.calls[-1]
    assert name == "clamped_dswiglu"
    assert args[3:] == (7.0, 1.702, 1.0)


# ---------------------------------------------------------------------------
# Quantizer conversions and utility wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,args_prefix",
    [
        ("quantize", (_O,)),
        ("bgrad_quantize", (_O,)),
        ("group_quantize", (_O,)),
        ("bgrad_group_quantize", (_O,)),
    ],
)
def test_quantizer_dtype_normalization(monkeypatch, method, args_prefix):
    backend, fake = _fake_backend(monkeypatch)
    quantizer = _FakeQuantizer(DType.kFloat8E4M3)
    if method in ("quantize", "bgrad_quantize"):
        getattr(backend, method)(*args_prefix, quantizer)
    else:
        getattr(backend, method)(*args_prefix, quantizer, 2, [4, 4])
    assert fake.calls[-1][0] == method
    assert quantizer.dtype == DType.kFloat8E4M3


@pytest.mark.parametrize("method", ["quantize", "bgrad_quantize"])
def test_quantizer_none_quantizer(monkeypatch, method):
    backend, fake = _fake_backend(monkeypatch)
    assert getattr(backend, method)(_O, None) == ("fake", method)


def test_dequantize_converts_otype(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    assert backend.dequantize(_O, DType.kBFloat16) == ("fake", "dequantize")
    assert fake.calls[-1][1][1] == DType.kBFloat16
    backend.dequantize(_O, None)
    assert fake.calls[-1][1][1] is None


def test_generic_gemm_converts_enums(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    args = _required_args("generic_gemm")
    backend.generic_gemm(*args)
    name, call_args, _ = fake.calls[-1]
    assert name == "generic_gemm"
    assert call_args[6] == DType.kBFloat16  # output_dtype converted
    assert isinstance(call_args[8], DType)  # bias_type converted


def test_generic_gemm_none_conversions(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    args = list(_required_args("generic_gemm"))
    args[6] = None  # output_dtype
    args[8] = None  # bias_type
    # Append the optional trailing arguments through ``comm_type``.
    while len(args) < 18:
        args.append(None)
    args[17] = CommOverlapType.AG  # comm_type
    backend.generic_gemm(*args)
    name, call_args, _ = fake.calls[-1]
    assert name == "generic_gemm"
    assert call_args[6] is None
    assert call_args[8] is None
    assert call_args[17] == CommOverlapType.AG


# ---------------------------------------------------------------------------
# register_ops structure
# ---------------------------------------------------------------------------


def test_register_ops_count():
    """The Enflame backend registers a substantial op set."""
    src = inspect.getsource(vendor_register)
    count = src.count("op_name=")
    assert count == 135  # registered ops at the time of writing


def test_register_ops_contains_core_operations():
    src = inspect.getsource(vendor_register)
    for op in [
        "quantize",
        "dequantize",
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
    src = inspect.getsource(vendor_register)
    for op in [
        "clamped_swiglu",
        "clamped_dswiglu",
        "fused_qkv_rope_forward",
        "fused_qkv_rope_backward",
        "split_quantize",
        "bulk_overlap_ag_with_external_gemm",
        "nvfp4_2d_partial_cast",
        "rmsnorm_bwd_add",
    ]:
        assert f'"{op}"' in src or f"'{op}'" in src, f"op {op} not found in register_ops"


def test_bind_is_available_wraps_function():
    def sample(value):
        return value + 1

    wrapped = vendor_register._bind_is_available(sample, lambda: True)
    assert wrapped(1) == 2
    assert wrapped.__name__ == "sample"
    assert wrapped._is_available() is True


class _RegistryCapture:
    def __init__(self):
        self.impls = []

    def register_many(self, impls):
        self.impls.extend(impls)

    def register_impl(self, impl):
        self.impls.append(impl)


def test_register_builtins_registers_all_ops():
    registry = _RegistryCapture()
    vendor_register.register_builtins(registry)
    assert len(registry.impls) == 135
    assert len({impl.op_name for impl in registry.impls}) == 135
    assert {impl.impl_id for impl in registry.impls} == {"vendor.enflame"}
    assert {impl.vendor for impl in registry.impls} == {"ENFLAME"}
    assert {impl.priority for impl in registry.impls} == {100}
    for impl in registry.impls:
        assert callable(impl.fn)
        assert impl.fn._is_available() is True
        # Every registered op delegates to an EnflameBackend method.
        assert hasattr(EnflameBackend, impl.op_name)


def test_register_builtins_skips_when_unavailable(monkeypatch):
    registry = _RegistryCapture()
    monkeypatch.setattr(EnflameBackend, "is_available", lambda self: False)
    vendor_register.register_builtins(registry)
    assert registry.impls == []


def test_all_backend_entry_points_are_registered():
    registered = set()
    registry = _RegistryCapture()
    vendor_register.register_builtins(registry)
    registered.update(impl.op_name for impl in registry.impls)

    public_methods = {
        name
        for name, member in EnflameBackend.__dict__.items()
        if callable(member) and not name.startswith("_")
    }
    assert public_methods - registered == {"check_available", "is_available"}
    assert registered <= public_methods


def test_register_builtins_works_with_real_registry():
    from transformer_engine.plugin.core.registry import OpRegistry

    registry = OpRegistry()
    vendor_register.register_builtins(registry)
    snap = registry.snapshot()
    assert len(snap.impls_by_op) == 135
    impl = registry.get_implementation("rmsnorm_fwd", "vendor.enflame")
    assert impl.fn.__name__ == "rmsnorm_fwd"
    assert impl.is_available() is True


# ---------------------------------------------------------------------------
# FlashAttentionENFLAME
# ---------------------------------------------------------------------------


class _FakeVendorFlashAttention:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.forward_kwargs = None

    def __call__(self, **kwargs):
        self.forward_kwargs = kwargs
        return kwargs["query_layer"]


def test_flash_attention_init_params():
    ctx = nullcontext()
    fa = FlashAttentionENFLAME(
        softmax_scale=0.125,
        attention_dropout=0.1,
        attention_dropout_ctx=ctx,
        attention_type="cross",
        layer_number=2,
        deterministic=True,
    )
    assert fa.backend_name == "enflame"
    assert fa.softmax_scale == 0.125
    assert fa.attention_dropout == 0.1
    assert fa.attention_type == "cross"
    assert fa.layer_number == 2
    assert fa.deterministic is True
    assert fa._init_params["attention_dropout_ctx"] is ctx
    assert fa._enflame_flash_attn is None


def test_flash_attention_default_dropout_ctx():
    fa = FlashAttentionENFLAME(softmax_scale=0.125)
    assert fa._init_params["attention_dropout_ctx"] is nullcontext
    assert fa.deterministic is False


def _install_fake_flash_attn(monkeypatch, module):
    monkeypatch.setattr(flash_attention_module, "_get_migration_module", lambda name: module)


def test_flash_attention_lazy_load_is_idempotent(monkeypatch):
    _install_fake_flash_attn(
        monkeypatch, types.SimpleNamespace(FlashAttention=_FakeVendorFlashAttention)
    )
    fa = FlashAttentionENFLAME(softmax_scale=0.125, layer_number=1)
    fa._ensure_enflame_flash_attn()
    loaded = fa._enflame_flash_attn
    assert isinstance(loaded, _FakeVendorFlashAttention)
    assert loaded.init_kwargs["softmax_scale"] == 0.125
    assert loaded.init_kwargs["layer_number"] == 1
    fa._ensure_enflame_flash_attn()
    assert fa._enflame_flash_attn is loaded


def test_flash_attention_none_class_error(monkeypatch):
    _install_fake_flash_attn(monkeypatch, types.SimpleNamespace(FlashAttention=None))
    fa = FlashAttentionENFLAME(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="FlashAttention class is None"):
        fa._ensure_enflame_flash_attn()


def test_flash_attention_import_error_wrapped(monkeypatch):
    def raise_import(name):
        raise ImportError("no backend module")

    monkeypatch.setattr(flash_attention_module, "_get_migration_module", raise_import)
    fa = FlashAttentionENFLAME(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="Failed to import enflame FlashAttention"):
        fa._ensure_enflame_flash_attn()


def test_flash_attention_init_error_wrapped(monkeypatch):
    class _Broken:
        def __init__(self, **kwargs):
            raise ValueError("boom")

    _install_fake_flash_attn(monkeypatch, types.SimpleNamespace(FlashAttention=_Broken))
    fa = FlashAttentionENFLAME(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="Failed to initialize enflame FlashAttention"):
        fa._ensure_enflame_flash_attn()


def test_flash_attention_forward_forwards_all_arguments(monkeypatch):
    _install_fake_flash_attn(
        monkeypatch, types.SimpleNamespace(FlashAttention=_FakeVendorFlashAttention)
    )
    fa = FlashAttentionENFLAME(softmax_scale=0.125, layer_number=1)
    q = torch.zeros(2, 4, 2, 8)
    k = torch.zeros(2, 4, 2, 8)
    v = torch.zeros(2, 4, 2, 8)

    out = fa(q, k, v, attn_mask_type="causal", window_size=(-1, 0))
    assert out is q
    forwarded = fa._enflame_flash_attn.forward_kwargs
    assert forwarded["query_layer"] is q
    assert forwarded["key_layer"] is k
    assert forwarded["value_layer"] is v
    assert forwarded["attn_mask_type"] == "causal"
    assert forwarded["window_size"] == (-1, 0)
    assert forwarded["qkv_layout"] == "sbh3d"
    assert forwarded["num_splits"] == 1


# ---------------------------------------------------------------------------
# Vendor patches
# ---------------------------------------------------------------------------


_CUDA_API_PATCH_TARGETS = (
    (torch.cuda, "get_device_properties"),
    (torch.cuda, "device"),
    (torch.cuda, "current_device"),
    (torch.cuda, "synchronize"),
    (torch.cuda, "is_current_stream_capturing"),
    (torch.cuda.nvtx, "range_push"),
    (torch.cuda.nvtx, "range_pop"),
)


def _preserve_cuda_apis(monkeypatch):
    for parent, attr in _CUDA_API_PATCH_TARGETS:
        if hasattr(parent, attr):
            monkeypatch.setattr(parent, attr, getattr(parent, attr))


def test_patches_noop():
    assert vendor_patches._noop(1, two=2) is None


def test_apply_patch_skips_unavailable_backend(monkeypatch):
    monkeypatch.setattr(EnflameBackend, "is_available", lambda self: False)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "sentinel")
    before = torch.cuda.nvtx.range_push
    vendor_patches.apply_patch()
    assert transformer_engine.TE_DEVICE_TYPE == "sentinel"
    assert torch.cuda.nvtx.range_push is before


def test_apply_patch_maps_cuda_apis_to_gcu(monkeypatch):
    _preserve_cuda_apis(monkeypatch)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "cuda")
    monkeypatch.setattr(transformer_engine, "TE_PLATFORM", "sentinel")

    vendor_patches.apply_patch()

    assert transformer_engine.TE_DEVICE_TYPE == "gcu"
    assert transformer_engine.TE_PLATFORM is torch.gcu
    assert torch.cuda.nvtx.range_push is vendor_patches._noop
    assert torch.cuda.nvtx.range_pop is vendor_patches._noop
    assert torch.cuda.device is torch.gcu.device
    assert torch.cuda.current_device is torch.gcu.current_device
    assert torch.cuda.synchronize is torch.gcu.synchronize


def test_apply_patch_skips_unexpected_device_type(monkeypatch):
    _preserve_cuda_apis(monkeypatch)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "xpu")
    monkeypatch.setattr(transformer_engine, "TE_PLATFORM", "sentinel")
    before = torch.cuda.nvtx.range_push

    vendor_patches.apply_patch()

    assert transformer_engine.TE_DEVICE_TYPE == "xpu"
    assert torch.cuda.nvtx.range_push is before


def test_apply_patch_returns_without_torch_gcu(monkeypatch):
    _preserve_cuda_apis(monkeypatch)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "cuda")
    monkeypatch.delattr(torch, "gcu")
    before = torch.cuda.nvtx.range_push

    vendor_patches.apply_patch()

    assert not hasattr(torch, "gcu")
    assert torch.cuda.nvtx.range_push is before


# ---------------------------------------------------------------------------
# Fake-tex coverage for every thin forwarding wrapper
# ---------------------------------------------------------------------------

# Wrappers handled by dedicated tests because they apply extra logic.
_SPECIAL_METHODS = {
    "check_available",
    "is_available",
    "get_attention_backend",
    "get_flash_attention_class",
    "create_fp8_tensor_meta",
    "create_comm_overlap_helper",
    "create_comm_overlap",
    "create_comm_overlap_p2p",
}

# Parameter values converted via ``tex.<Enum>(int(value))`` inside wrappers.
_ENUM_PARAM_VALUES = {
    "otype": DType.kBFloat16,
    "output_dtype": DType.kBFloat16,
    "dtype": DType.kBFloat16,
    "D_type": DType.kBFloat16,
    "q_dtype": DType.kBFloat16,
    "kv_dtype": DType.kBFloat16,
    "fp8_dtype": DType.kFloat8E4M3,
    "out_dtype": DType.kBFloat16,
    "bias_type": NVTE_Bias_Type.NVTE_NO_BIAS,
    "comm_type": CommOverlapType.RS,
    "qkv_layout": NVTE_QKV_Layout.NVTE_SB3HD,
    "dqkv_layout": NVTE_QKV_Layout.NVTE_SB3HD,
    "attn_mask_type": NVTE_Mask_Type.NVTE_NO_MASK,
    "softmax_type": NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
    "qkv_format": NVTE_QKV_Format.NVTE_BSHD,
    "o_format": NVTE_QKV_Format.NVTE_BSHD,
    "do_format": NVTE_QKV_Format.NVTE_BSHD,
    "qkv_scale_inv_format": NVTE_QKV_Format.NVTE_BSHD,
    "do_scale_inv_format": NVTE_QKV_Format.NVTE_BSHD,
}

# Wrappers whose tex entry point has a different name.
_DELEGATED_TEX_NAMES = {}


def _arg_for_param(name):
    if name in _ENUM_PARAM_VALUES:
        return _ENUM_PARAM_VALUES[name]
    if name in ("quantizer", "quantizer_list"):
        return _FakeQuantizer()
    if name == "comm_overlap":
        return None
    return _O


def _required_args(method_name):
    sig = inspect.signature(getattr(EnflameBackend, method_name))
    args = []
    for param in sig.parameters.values():
        if param.name == "self":
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.default is not param.empty:
            continue
        args.append(_arg_for_param(param.name))
    return tuple(args)


def _forwarding_methods():
    names = []
    for name, member in EnflameBackend.__dict__.items():
        if name.startswith("_") or name in _SPECIAL_METHODS:
            continue
        if callable(member):
            names.append(name)
    return sorted(names)


@pytest.mark.parametrize("method", _forwarding_methods())
def test_tex_forwarding_wrapper(monkeypatch, method):
    backend, fake = _fake_backend(monkeypatch)
    args = _required_args(method)
    getattr(backend, method)(*args)
    assert fake.calls, f"{method} did not call the vendor extension"
    tex_name = _DELEGATED_TEX_NAMES.get(method, method)
    assert fake.calls[-1][0] == tex_name


def test_get_fused_attn_backend_returns_enum(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    args = _required_args("get_fused_attn_backend")
    result = backend.get_fused_attn_backend(*args)
    assert isinstance(result, NVTE_Fused_Attn_Backend)
    assert result is NVTE_Fused_Attn_Backend.NVTE_No_Backend
    name, call_args, _ = fake.calls[-1]
    assert name == "get_fused_attn_backend"
    assert call_args[1] == DType.kBFloat16  # q_dtype converted
    assert call_args[3] == NVTE_QKV_Layout.NVTE_SB3HD  # qkv_layout converted


def test_get_fused_attn_backend_none_conversions(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    args = [None] * 17
    args[0] = True
    result = backend.get_fused_attn_backend(*args)
    assert result is NVTE_Fused_Attn_Backend.NVTE_No_Backend
    name, call_args, _ = fake.calls[-1]
    assert name == "get_fused_attn_backend"
    assert call_args[1] is None
    assert call_args[4] is None


def test_get_flash_attention_class():
    assert EnflameBackend().get_flash_attention_class() is FlashAttentionENFLAME


def test_create_fp8_tensor_meta(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    meta = backend.create_fp8_tensor_meta()
    assert meta.name == "create_fp8_tensor_meta"
    assert fake.calls[-1][0] == "create_fp8_tensor_meta"


def test_create_comm_overlap_helper(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    helper = backend.create_comm_overlap_helper("world", "node")
    assert helper.name == "create_comm_overlap_helper"
    assert helper.args == ("world", "node")


def test_create_comm_overlap_forwards_legacy_args(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    result = backend.create_comm_overlap([16, 16], torch.bfloat16, _O, 2)
    name, args, _ = fake.calls[-1]
    assert name == "create_comm_overlap"
    assert result.name == "create_comm_overlap"
    # buffer_shape, dtype, helper, tp_size, num_splits(3), num_max_streams(3),
    # comm_cga_size(2), gemm_priority(0), comm_priority(0), num_comm_sm(16),
    # set_sm_margin(True), atomic_gemm(False), rs_overlap_first_gemm(False)
    assert len(args) == 13
    assert args[3:] == (2, 3, 3, 2, 0, 0, 16, True, False, False)


def test_create_comm_overlap_p2p_forwards_legacy_args(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    result = backend.create_comm_overlap_p2p([16, 16], torch.bfloat16, _O, 2, CommOverlapType.AG)
    name, args, _ = fake.calls[-1]
    assert name == "create_comm_overlap_p2p"
    assert result.name == "create_comm_overlap_p2p"
    # ..., comm_type, num_max_streams(3), comm_cga_size(1), gemm_priority(0),
    # comm_priority(0), num_comm_sm(1), set_sm_margin(False), atomic_gemm(False),
    # use_ce(True), aggregate(False)
    assert len(args) == 14
    assert args[3:6] == (2, CommOverlapType.AG, 3)
    assert args[6:] == (1, 0, 0, 1, False, False, True, False)


@pytest.mark.parametrize("p2p", [False, True])
def test_comm_overlap_rejects_cublasmp(monkeypatch, p2p):
    backend, fake = _fake_backend(monkeypatch)
    args = ([16, 16], torch.bfloat16, _O, 2)
    factory = backend.create_comm_overlap
    if p2p:
        args += (CommOverlapType.AG,)
        factory = backend.create_comm_overlap_p2p
    with pytest.raises(NotImplementedError, match="does not support cuBLASMp"):
        factory(*args, use_cublasmp=True)
    assert fake.calls == []


def test_wrapper_enum_conversion_quantize(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.quantize(_O, _FakeQuantizer(DType.kFloat8E4M3))
    assert fake.calls[-1][0] == "quantize"

    backend.layernorm_fwd(_O, _O, None, 1e-5, None, None, DType.kBFloat16, 0, False)
    assert fake.calls[-1][0] == "layernorm_fwd"
    assert fake.calls[-1][1][6] == DType.kBFloat16

    backend.rmsnorm_fwd(_O, _O, 1e-5, None, None, None, 0, False)
    assert fake.calls[-1][0] == "rmsnorm_fwd"
    assert fake.calls[-1][1][5] is None
