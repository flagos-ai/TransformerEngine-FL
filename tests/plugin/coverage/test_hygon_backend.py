# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the Hygon DCU vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/hygon/).

Mirrors test_cuda_backend.py: HygonBackend initialization and availability
paths, the thin tex forwarding wrappers, the attention-backend adapter, the
FlashAttentionHYGON wrapper, and the register_ops registration structure.

The Hygon CI image currently ships the reference/FlagOS path only: the vendor
extension module ``transformer_engine_torch_hygon`` is not built into the
image. The forwarding wrappers are therefore pinned against a recording fake
extension object instead of real DCU kernels, while the library-loading,
extension-availability and registration paths are exercised through
monkeypatched specs/modules.

Hygon DCU-platform only; every other backend skips this file (platform guard
below).
"""

import builtins
import ctypes
import importlib.util
import os
import platform
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

import transformer_engine.plugin.core.backends.vendor.hygon.hygon as hygon_module
import transformer_engine.plugin.core.backends.vendor.hygon.register_ops as vendor_register
from transformer_engine.plugin.core.backends.vendor.compat import VendorTECompat
from transformer_engine.plugin.core.backends.vendor.hygon.flash_attention import (
    FlashAttentionHYGON,
)
from transformer_engine.plugin.core.backends.vendor.hygon.hygon import HygonBackend
from transformer_engine.plugin.core.ops import (
    DType,
    NVTE_Bias_Type,
    NVTE_Fused_Attn_Backend,
    NVTE_Mask_Type,
    NVTE_QKV_Format,
    NVTE_QKV_Layout,
    NVTE_Softmax_Type,
)
from transformer_engine.plugin.core.types import BackendImplKind, OpImpl

_FA_BACKENDS = "transformer_engine.pytorch.attention.dot_product_attention.backends"
_HYGON_EXT = "transformer_engine_torch_hygon"
_HYGON_PKG = "transformer_engine_hygon"


# Hygon DCU device guard: this file only runs where hygon devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        platform_name = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        if platform_name not in ("hygon", "hygon"):
            return False
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Hygon DCU backend tests require the hygon platform"
)


# ---------------------------------------------------------------------------
# Helpers: recording fake vendor extension
# ---------------------------------------------------------------------------


class _FakeTex:
    """Records calls and returns sentinel values for forwarding tests."""

    class DType:
        def __init__(self, value):
            self.value = value

        def __repr__(self):
            return f"DType({self.value})"

    def __init__(self):
        self.calls = []
        self.results = {}

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name in self.results:
                return self.results[name]
            return ("result", name, args, kwargs)

        return call

    def last(self):
        return self.calls[-1]

    def called_names(self):
        return [name for name, _, _ in self.calls]


@pytest.fixture()
def backend_with_fake_tex(monkeypatch):
    fake = _FakeTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    return backend, fake


@pytest.fixture()
def backend():
    return HygonBackend()


def _sample_fa_fwd_args(**overrides):
    """Return positional args for HygonBackend.fused_attn_fwd."""
    base = dict(
        max_seqlen_q=16,
        max_seqlen_kv=16,
        is_training=True,
        attn_scale=0.5,
        p_dropout=0.0,
        set_zero=False,
        qkv_layout=NVTE_QKV_Layout.NVTE_SBH3D,
        o_format=NVTE_QKV_Format.NVTE_SBHD,
        qkv_scale_inv_format=NVTE_QKV_Format.NVTE_SBHD,
        bias_type=NVTE_Bias_Type.NVTE_NO_BIAS,
        attn_mask_type=NVTE_Mask_Type.NVTE_CAUSAL_MASK,
        softmax_type=NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
        window_size=[-1, -1],
        bottom_right_diagonal=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        Q="Q",
        K="K",
        V="V",
        fake_dtype=torch.bfloat16,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
        page_table_k=None,
        page_table_v=None,
        s_quantizer=None,
        o_quantizer=None,
        Bias=None,
        SoftmaxOffset=None,
        rng_gen=None,
        rng_elts_per_thread=0,
        return_max_logit=False,
    )
    base.update(overrides)
    order = [
        "max_seqlen_q",
        "max_seqlen_kv",
        "is_training",
        "attn_scale",
        "p_dropout",
        "set_zero",
        "qkv_layout",
        "o_format",
        "qkv_scale_inv_format",
        "bias_type",
        "attn_mask_type",
        "softmax_type",
        "window_size",
        "bottom_right_diagonal",
        "cu_seqlens_q",
        "cu_seqlens_kv",
        "Q",
        "K",
        "V",
        "fake_dtype",
        "cu_seqlens_q_padded",
        "cu_seqlens_kv_padded",
        "page_table_k",
        "page_table_v",
        "s_quantizer",
        "o_quantizer",
        "Bias",
        "SoftmaxOffset",
        "rng_gen",
        "rng_elts_per_thread",
        "return_max_logit",
    ]
    return [base[name] for name in order]


def _sample_fa_bwd_args(**overrides):
    """Return positional args for HygonBackend.fused_attn_bwd."""
    base = dict(
        max_seqlen_q=16,
        max_seqlen_kv=16,
        attn_scale=0.5,
        p_dropout=0.0,
        set_zero=False,
        qkv_layout=NVTE_QKV_Layout.NVTE_SBH3D,
        o_format=NVTE_QKV_Format.NVTE_SBHD,
        do_format=NVTE_QKV_Format.NVTE_SBHD,
        dqkv_layout=NVTE_QKV_Layout.NVTE_SBH3D,
        qkv_scale_inv_format=NVTE_QKV_Format.NVTE_SBHD,
        do_scale_inv_format=NVTE_QKV_Format.NVTE_SBHD,
        bias_type=NVTE_Bias_Type.NVTE_NO_BIAS,
        attn_mask_type=NVTE_Mask_Type.NVTE_CAUSAL_MASK,
        softmax_type=NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
        window_size=[-1, -1],
        bottom_right_diagonal=None,
        deterministic=False,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        Q="Q",
        K="K",
        V="V",
        O="O",
        dO="dO",
        fake_dtype=torch.bfloat16,
        Aux_CTX_Tensors=[],
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
        s_quantizer=None,
        dp_quantizer=None,
        dqkv_quantizer=None,
    )
    base.update(overrides)
    order = [
        "max_seqlen_q",
        "max_seqlen_kv",
        "attn_scale",
        "p_dropout",
        "set_zero",
        "qkv_layout",
        "o_format",
        "do_format",
        "dqkv_layout",
        "qkv_scale_inv_format",
        "do_scale_inv_format",
        "bias_type",
        "attn_mask_type",
        "softmax_type",
        "window_size",
        "bottom_right_diagonal",
        "deterministic",
        "cu_seqlens_q",
        "cu_seqlens_kv",
        "Q",
        "K",
        "V",
        "O",
        "dO",
        "fake_dtype",
        "Aux_CTX_Tensors",
        "cu_seqlens_q_padded",
        "cu_seqlens_kv_padded",
        "s_quantizer",
        "dp_quantizer",
        "dqkv_quantizer",
    ]
    return [base[name] for name in order]


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available_true(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: True)
    assert HygonBackend.check_available() is True


def test_backend_check_available_false(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: False)
    assert HygonBackend.check_available() is False


def test_backend_availability(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: True)
    backend = HygonBackend()
    assert backend._tex is None
    assert backend.is_available() is True


def test_backend_unavailable_path(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: False)
    backend = HygonBackend()
    assert backend.is_available() is False


def test_backend_te_interface():
    """The backend exposes the FL plugin interface methods."""
    backend = HygonBackend()
    for attr in (
        "get_attention_backend",
        "get_flash_attention_class",
        "get_fused_attn_backend",
        "generic_gemm",
        "layernorm_fwd",
        "rmsnorm_fwd",
        "multi_tensor_adam",
        "multi_tensor_scale",
        "quantize",
        "dequantize",
        "fused_attn_fwd",
        "fused_attn_bwd",
    ):
        assert callable(getattr(backend, attr))


def test_backend_get_tex_wraps_and_caches(monkeypatch):
    extension = object()
    monkeypatch.setattr(hygon_module, "_get_tex", lambda: extension)
    backend = HygonBackend()
    first = backend._get_tex()
    assert isinstance(first, VendorTECompat)
    assert backend._tex is first
    assert backend._get_tex() is first


def test_backend_get_flash_attention_class(backend):
    assert backend.get_flash_attention_class() is FlashAttentionHYGON


# ---------------------------------------------------------------------------
# Library loading helpers
# ---------------------------------------------------------------------------


def test_load_hygon_libs_skip_env(monkeypatch):
    monkeypatch.setenv("TE_FL_SKIP_HYGON", "1")
    assert hygon_module._load_hygon_libs() is False


def test_load_hygon_libs_skip_env_invalid_falls_through(monkeypatch):
    monkeypatch.setenv("TE_FL_SKIP_HYGON", "not-an-int")
    assert hygon_module._load_hygon_libs() is False


def test_load_hygon_libs_missing_spec(monkeypatch):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert hygon_module._load_hygon_libs() is False


def _stub_cdll_and_loader(monkeypatch):
    cdll_calls = []
    monkeypatch.setattr(ctypes, "CDLL", lambda *args, **kwargs: cdll_calls.append(args))
    loaded = []

    class _Loader:
        def exec_module(self, module):
            loaded.append(module)

    fake_spec = SimpleNamespace(loader=_Loader())
    monkeypatch.setattr(importlib.util, "spec_from_file_location", lambda n, p: fake_spec)
    monkeypatch.setattr(importlib.util, "module_from_spec", lambda s: types.ModuleType("solib"))
    return cdll_calls, loaded


def test_load_hygon_libs_darwin_extension(monkeypatch, tmp_path):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    pkg = tmp_path / _HYGON_PKG
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "libtransformer_engine.dylib").write_text("")
    (pkg / "transformer_engine_torch_hygon.dylib").write_text("")
    spec = SimpleNamespace(origin=str(pkg / "__init__.py"), submodule_search_locations=None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    cdll_calls, loaded = _stub_cdll_and_loader(monkeypatch)
    existed = _HYGON_EXT in sys.modules
    try:
        assert hygon_module._load_hygon_libs() is True
        assert len(cdll_calls) == 1
        assert len(loaded) == 1
    finally:
        if not existed:
            sys.modules.pop(_HYGON_EXT, None)


def test_load_hygon_libs_windows_extension(monkeypatch, tmp_path):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    pkg = tmp_path / _HYGON_PKG
    pkg.mkdir()
    (pkg / "libtransformer_engine.dll").write_text("")
    (pkg / "transformer_engine_torch_hygon.dll").write_text("")
    spec = SimpleNamespace(origin=None, submodule_search_locations=[str(pkg)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    cdll_calls, loaded = _stub_cdll_and_loader(monkeypatch)
    existed = _HYGON_EXT in sys.modules
    try:
        assert hygon_module._load_hygon_libs() is True
        assert len(cdll_calls) == 1
        assert len(loaded) == 1
    finally:
        if not existed:
            sys.modules.pop(_HYGON_EXT, None)


def test_load_hygon_libs_unsupported_os(monkeypatch):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Plan9")
    assert hygon_module._load_hygon_libs() is False


def test_load_hygon_libs_origin_none_and_empty_locations(monkeypatch, tmp_path):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    spec = SimpleNamespace(origin=None, submodule_search_locations=[])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert hygon_module._load_hygon_libs() is False


def _make_hygon_package(tmp_path, common=True, csrc=True):
    pkg = tmp_path / _HYGON_PKG
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    if common:
        (pkg / "libtransformer_engine.so").write_text("")
    if csrc:
        (pkg / "transformer_engine_torch_hygon.so").write_text("")
    return pkg


def test_load_hygon_libs_missing_common(monkeypatch, tmp_path):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    pkg = _make_hygon_package(tmp_path, common=False, csrc=True)
    spec = SimpleNamespace(origin=None, submodule_search_locations=[str(pkg)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert hygon_module._load_hygon_libs() is False


def test_load_hygon_libs_missing_csrc(monkeypatch, tmp_path):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    pkg = _make_hygon_package(tmp_path, common=True, csrc=False)
    spec = SimpleNamespace(origin=None, submodule_search_locations=[str(pkg)])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert hygon_module._load_hygon_libs() is False


@pytest.mark.parametrize("use_locations", [False, True])
def test_load_hygon_libs_success(monkeypatch, tmp_path, use_locations):
    monkeypatch.delenv("TE_FL_SKIP_HYGON", raising=False)
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    pkg = _make_hygon_package(tmp_path)
    if use_locations:
        spec = SimpleNamespace(origin=None, submodule_search_locations=[str(pkg)])
    else:
        spec = SimpleNamespace(origin=str(pkg / "__init__.py"), submodule_search_locations=None)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)

    cdll_calls, loaded = _stub_cdll_and_loader(monkeypatch)
    existed = _HYGON_EXT in sys.modules
    try:
        assert hygon_module._load_hygon_libs() is True
        assert len(cdll_calls) == 1
        assert len(loaded) == 1
        assert _HYGON_EXT in sys.modules
    finally:
        if not existed:
            sys.modules.pop(_HYGON_EXT, None)


def test_ensure_hygon_libs_caches(monkeypatch):
    calls = []

    def fake_load():
        calls.append(1)
        return True

    monkeypatch.setattr(hygon_module, "_load_hygon_libs", fake_load)
    monkeypatch.setattr(hygon_module, "_hygon_libs_loaded", False)
    assert hygon_module._ensure_hygon_libs() is True
    assert hygon_module._ensure_hygon_libs() is True
    assert len(calls) == 1


def test_check_hygon_available_paths(monkeypatch):
    monkeypatch.setattr(hygon_module, "_ensure_hygon_libs", lambda: False)
    assert hygon_module._check_hygon_available() is False

    fake_ext = types.ModuleType(_HYGON_EXT)
    monkeypatch.setattr(hygon_module, "_ensure_hygon_libs", lambda: True)
    monkeypatch.setitem(sys.modules, _HYGON_EXT, fake_ext)
    assert hygon_module._check_hygon_available() is True

    monkeypatch.setitem(sys.modules, _HYGON_EXT, None)
    assert hygon_module._check_hygon_available() is False


def test_get_tex_module_function(monkeypatch):
    fake_ext = types.ModuleType(_HYGON_EXT)
    monkeypatch.setattr(hygon_module, "_ensure_hygon_libs", lambda: True)
    monkeypatch.setitem(sys.modules, _HYGON_EXT, fake_ext)
    assert hygon_module._get_tex() is fake_ext


# ---------------------------------------------------------------------------
# Attention backend selection
# ---------------------------------------------------------------------------


def test_get_attention_backend_defaults(monkeypatch, backend):
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.delenv(name, raising=False)
    result = backend.get_attention_backend()
    assert result == (
        1,
        result[1],
        1,
        NVTE_Fused_Attn_Backend.NVTE_No_Backend,
        1,
        [1, 1, 1],
    )
    assert str(result[1]) == "2.6.0"


def test_get_attention_backend_all_disabled(monkeypatch, backend):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "0")
    result = backend.get_attention_backend(attention_params={"unused": 1})
    assert result == (
        0,
        None,
        0,
        NVTE_Fused_Attn_Backend.NVTE_No_Backend,
        0,
        [0, 0, 0],
    )


def test_get_attention_backend_mixed(monkeypatch, backend):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    monkeypatch.setenv("NVTE_FUSED_ATTN", "0")
    monkeypatch.setenv("NVTE_UNFUSED_ATTN", "1")
    result = backend.get_attention_backend()
    assert result[0] == 1
    assert result[2] == 0
    assert result[4] == 1
    assert result[5] == [1, 0, 1]


# ---------------------------------------------------------------------------
# Quantize / dequantize wrappers
# ---------------------------------------------------------------------------


def test_quantize_normalizes_quantizer_dtype(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    quantizer = SimpleNamespace(dtype=7)
    backend.quantize("tensor", quantizer, "out", "noop")
    assert isinstance(quantizer.dtype, fake.DType)
    assert quantizer.dtype.value == 7
    assert fake.last() == ("quantize", ("tensor", quantizer, "out", "noop"), {})


def test_quantize_handles_none_and_broken_quantizer(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex

    class _BrokenQuantizer:
        @property
        def dtype(self):
            raise RuntimeError("no dtype")

    backend.quantize("tensor", None, None, None)
    backend.quantize("tensor", SimpleNamespace(dtype=None))
    backend.quantize("tensor", _BrokenQuantizer())
    assert fake.called_names() == ["quantize", "quantize", "quantize"]


def test_dequantize_converts_dtype(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.dequantize("inp", DType.kBFloat16)
    name, args, _ = fake.last()
    assert name == "dequantize"
    assert isinstance(args[1], fake.DType)
    assert args[1].value == int(DType.kBFloat16)
    backend.dequantize("inp", None)
    assert fake.last() == ("dequantize", ("inp", None), {})


def test_bgrad_quantize_normalizes_dtype(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    quantizer = SimpleNamespace(dtype=int(DType.kFloat8E4M3))
    backend.bgrad_quantize("inp", quantizer)
    assert isinstance(quantizer.dtype, fake.DType)
    assert fake.last() == ("bgrad_quantize", ("inp", quantizer), {})
    backend.bgrad_quantize("inp", None)
    assert fake.last() == ("bgrad_quantize", ("inp", None), {})

    class _BrokenQuantizer:
        @property
        def dtype(self):
            raise RuntimeError("no dtype")

    backend.bgrad_quantize("inp", _BrokenQuantizer())
    assert fake.last()[0] == "bgrad_quantize"


@pytest.mark.parametrize("method_name", ["group_quantize", "bgrad_group_quantize"])
def test_group_quantize_wrappers(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    quantizer = SimpleNamespace(dtype=7)
    method = getattr(backend, method_name)
    method("tensor", quantizer, 2, [1, 1], None)
    assert isinstance(quantizer.dtype, fake.DType)
    assert fake.last()[0] == method_name
    assert fake.last()[1] == ("tensor", quantizer, 2, [1, 1], None)
    method("tensor", None, 2, [1, 1], "offsets")
    assert fake.last()[1] == ("tensor", None, 2, [1, 1], "offsets")


def test_group_quantize_swallows_broken_quantizer(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex

    class _BrokenQuantizer:
        @property
        def dtype(self):
            raise RuntimeError("no dtype")

    for method_name in ("group_quantize", "bgrad_group_quantize"):
        getattr(backend, method_name)("tensor", _BrokenQuantizer(), 1, [2])
    assert fake.called_names() == ["group_quantize", "bgrad_group_quantize"]


def test_generic_gemm_converts_enums(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    args = ["A", True, "B", False, "D", None, DType.kBFloat16, None, DType.kFloat32]
    args += [False, None, False, "ws", 128, False, True]
    backend.generic_gemm(*args)
    first = fake.last()[1]
    assert isinstance(first[6], fake.DType)
    assert isinstance(first[8], fake.DType)
    assert first[0] == "A" and first[14] is False
    assert first[12] == "ws" and first[13] == 128
    assert first[16:22] == (None, None, None, False, 1.0, None)
    assert fake.last()[2] == {}
    # Positional enums convert; the keyword-only tail is forwarded unchanged.
    backend.generic_gemm(
        *args[:6],
        None,
        *args[7:],
        comm_type=1,
        extra_output="extra",
        bulk_overlap=True,
        alpha=2.0,
        beta=0.5,
    )
    last_args = fake.last()[1]
    assert isinstance(last_args[8], fake.DType)
    assert last_args[6] is None
    assert last_args[16] is None
    assert last_args[18] == "extra"
    assert last_args[19] is True
    assert last_args[20] == 2.0 and last_args[21] == 0.5
    assert fake.last()[2] == {}


def test_generic_gemm_none_dtypes(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.generic_gemm(
        "A",
        False,
        "B",
        False,
        "D",
        None,
        None,
        None,
        None,
        False,
        None,
        False,
        "ws",
        64,
        False,
        False,
        comm_type=1,
    )
    gemm_calls = [call for call in fake.calls if call[0] == "generic_gemm"]
    assert len(gemm_calls) == 1
    args = gemm_calls[0][1]
    assert len(args) == 22
    assert args[6] is None and args[8] is None
    assert args[16] is None
    # _FakeTex has no CommOverlapType enum, so the kwarg is forwarded as the
    # generic recorder result; only the absence of the positional dtypes and
    # the unchanged layout are asserted here.
    assert args[17][0] == "result"
    assert args[18] is None


# ---------------------------------------------------------------------------
# Activation wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method_name",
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
def test_activation_forward_wrappers(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    result = getattr(backend, method_name)("input", "quantizer")
    assert fake.last() == (method_name, ("input", "quantizer"), {})
    assert result[0] == "result"


def test_clamped_swiglu_defaults_and_overrides(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.clamped_swiglu("input", "quantizer")
    assert fake.last() == ("clamped_swiglu", ("input", "quantizer", 7.0, 1.702, 1.0), {})
    backend.clamped_swiglu("input", "quantizer", 6.0, 1.5, 0.5)
    assert fake.last() == ("clamped_swiglu", ("input", "quantizer", 6.0, 1.5, 0.5), {})


@pytest.mark.parametrize(
    "method_name",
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
def test_activation_backward_wrappers(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    result = getattr(backend, method_name)("grad", "fwd_input", "quantizer")
    assert fake.last() == (method_name, ("grad", "fwd_input", "quantizer"), {})
    assert result[0] == "result"


def test_clamped_dswiglu_defaults_and_overrides(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.clamped_dswiglu("grad", "fwd", "quantizer")
    assert fake.last() == (
        "clamped_dswiglu",
        ("grad", "fwd", "quantizer", 7.0, 1.702, 1.0),
        {},
    )
    backend.clamped_dswiglu("grad", "fwd", "quantizer", 5.0, 1.2, 0.0)
    assert fake.last()[1][-3:] == (5.0, 1.2, 0.0)


@pytest.mark.parametrize(
    "method_name",
    ["dbias_dgelu", "dbias_dsilu", "dbias_drelu", "dbias_dqgelu", "dbias_dsrelu"],
)
def test_dbias_activation_wrappers(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    result = getattr(backend, method_name)("grad", "fwd_input", "quantizer")
    assert fake.last() == (method_name, ("grad", "fwd_input", "quantizer"), {})
    assert result[0] == "result"


# ---------------------------------------------------------------------------
# MoE permutation and softmax wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method_name", "args", "expected_args"),
    [
        (
            "moe_permute_fwd",
            ("input", DType.kBFloat16, "indices", 8, ["ws"], 16),
            ("input", DType.kBFloat16, "indices", 8, ["ws"], 16),
        ),
        (
            "moe_permute_bwd",
            ("input", DType.kBFloat16, "row_id_map", "prob", 8, 2),
            ("input", DType.kBFloat16, "row_id_map", "prob", 8, 2),
        ),
        (
            "moe_unpermute_fwd",
            ("input", DType.kBFloat16, "row_id_map", "prob", 8, 2),
            ("input", DType.kBFloat16, "row_id_map", "prob", 8, 2),
        ),
        (
            "moe_unpermute_bwd",
            ("input_bwd", "input_fwd", DType.kBFloat16, "row_id_map", "prob"),
            ("input_bwd", "input_fwd", DType.kBFloat16, "row_id_map", "prob"),
        ),
    ],
)
def test_moe_wrappers_convert_dtype(backend_with_fake_tex, method_name, args, expected_args):
    backend, fake = backend_with_fake_tex
    getattr(backend, method_name)(*args)
    name, call_args, _ = fake.last()
    assert name == method_name
    dtype_index = 2 if method_name == "moe_unpermute_bwd" else 1
    assert call_args[dtype_index] is not args[dtype_index]
    assert isinstance(call_args[dtype_index], fake.DType)
    assert call_args[dtype_index].value == int(DType.kBFloat16)
    assert call_args[0] == expected_args[0]
    assert call_args[dtype_index + 1 :] == expected_args[dtype_index + 1 :]


@pytest.mark.parametrize(
    "method_name", ["moe_permute_fwd", "moe_permute_bwd", "moe_unpermute_fwd", "moe_unpermute_bwd"]
)
def test_moe_wrappers_none_dtype(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    if method_name == "moe_unpermute_bwd":
        backend.moe_unpermute_bwd("a", "b", None, "c", "d")
    elif method_name in ("moe_permute_bwd", "moe_unpermute_fwd"):
        getattr(backend, method_name)("input", None, "row_id_map", "prob", 8, 2)
    else:
        backend.moe_permute_fwd("input", None, "indices", 8, ["ws"], 16)
    assert fake.last()[1][1 if method_name != "moe_unpermute_bwd" else 2] is None


_SOFTMAX_CASES = [
    ("scaled_softmax_forward", ("input", 0.5)),
    ("scaled_softmax_backward", ("out_grad", "softmax", 0.5)),
    ("scaled_masked_softmax_forward", ("input", "mask", 0.5)),
    ("scaled_masked_softmax_backward", ("out_grad", "softmax", 0.5)),
    ("scaled_upper_triang_masked_softmax_forward", ("input", 0.5)),
    ("scaled_upper_triang_masked_softmax_backward", ("out_grad", "softmax", 0.5)),
    ("scaled_aligned_causal_masked_softmax_forward", ("input", 0.5)),
    ("scaled_aligned_causal_masked_softmax_backward", ("out_grad", "softmax", 0.5)),
]


@pytest.mark.parametrize(("method_name", "args"), _SOFTMAX_CASES)
def test_softmax_wrappers(backend_with_fake_tex, method_name, args):
    backend, fake = backend_with_fake_tex
    getattr(backend, method_name)(*args)
    assert fake.last() == (method_name, args, {})


# ---------------------------------------------------------------------------
# Normalization wrappers
# ---------------------------------------------------------------------------


def test_layernorm_fwd_converts_dtype(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.layernorm_fwd("x", "w", "b", 1e-5, "ln_out", "q", DType.kBFloat16, 0, True)
    name, args, _ = fake.last()
    assert name == "layernorm_fwd"
    assert isinstance(args[6], fake.DType)
    assert args[0:6] == ("x", "w", "b", 1e-5, "ln_out", "q")
    assert args[7:] == (0, True)
    backend.layernorm_fwd("x", "w", None, 1e-5, None, None, None, 0, False)
    assert fake.last()[1][6] is None
    assert fake.last()[1][2] is None


def test_layernorm_bwd(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.layernorm_bwd("dz", "x", "mu", "rsigma", "gamma", 0, True)
    assert fake.last() == ("layernorm_bwd", ("dz", "x", "mu", "rsigma", "gamma", 0, True), {})


def test_rmsnorm_fwd_bwd_and_add(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.rmsnorm_fwd("x", "w", 1e-5, None, None, DType.kBFloat16, 0, True)
    name, args, _ = fake.last()
    assert name == "rmsnorm_fwd"
    assert isinstance(args[5], fake.DType)
    assert args[1] == "w" and args[6:] == (0, True)
    backend.rmsnorm_fwd("x", "w", 1e-5, None, None, None, 0, False)
    assert fake.last()[1][5] is None

    backend.rmsnorm_bwd("dz", "x", "rsigma", "gamma", 0, True)
    assert fake.last() == ("rmsnorm_bwd", ("dz", "x", "rsigma", "gamma", 0, True), {})

    backend.rmsnorm_bwd_add("dz", "x", "add", "rsigma", "gamma", 0, False)
    assert fake.last() == (
        "rmsnorm_bwd_add",
        ("dz", "x", "add", "rsigma", "gamma", 0, False),
        {},
    )


# ---------------------------------------------------------------------------
# Quantization helpers and grouped GEMM wrappers
# ---------------------------------------------------------------------------


def test_multi_tensor_quantize_and_split_quantize(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.multi_tensor_quantize(["t1"], ["q1"])
    assert fake.last() == ("multi_tensor_quantize", (["t1"], ["q1"]), {})
    backend.split_quantize("tensor", [2, 2], ["q"], True)
    assert fake.last() == ("split_quantize", ("tensor", [2, 2], ["q"], True), {})
    backend.split_quantize("tensor", [4], ["q"])
    assert fake.last() == ("split_quantize", ("tensor", [4], ["q"], False), {})


def test_te_general_grouped_gemm_converts_dtypes(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    args = (
        ["A"],
        True,
        ["B"],
        False,
        ["D"],
        DType.kBFloat16,
        [2],
        ["bias"],
        DType.kFloat32,
        False,
        ["pre"],
        False,
        ["ws"],
        128,
        False,
        True,
        4,
    )
    backend.te_general_grouped_gemm(*args)
    name, call_args, _ = fake.last()
    assert name == "te_general_grouped_gemm"
    assert isinstance(call_args[5], fake.DType)
    assert isinstance(call_args[8], fake.DType)
    assert call_args[0] == ["A"] and call_args[-1] == 4
    backend.te_general_grouped_gemm(*args[:5], None, *args[6:8], None, *args[9:])
    assert fake.last()[1][5] is None
    assert fake.last()[1][8] is None


@pytest.mark.parametrize(
    "method_name",
    [
        "te_general_grouped_gemm_for_grouped_tensor",
        "te_general_grouped_gemm_for_discrete_in",
        "te_general_grouped_gemm_for_discrete_out",
    ],
)
def test_te_general_grouped_gemm_variants(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    getattr(backend, method_name)("a", b=2)
    assert fake.last() == (method_name, ("a",), {"b": 2})


def test_tensor_utility_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.fp8_transpose("input", DType.kFloat8E4M3, out="out")
    name, args, kwargs = fake.last()
    assert name == "fp8_transpose"
    assert isinstance(args[1], fake.DType) and args[0] == "input"
    assert kwargs == {"out": "out"}
    backend.fp8_transpose("input", None)
    assert fake.last()[1][1] is None
    assert fake.calls[-1][2] == {"out": None}

    backend.swap_first_dims("tensor", "out")
    assert fake.last() == ("swap_first_dims", ("tensor", "out"), {})

    backend.nvfp4_data_transpose("input", out="out")
    assert fake.last() == ("nvfp4_data_transpose", ("input",), {"out": "out"})

    backend.swizzle_scales_for_gemm_("tensor")
    assert fake.last() == ("swizzle_scales_for_gemm_", ("tensor",), {})

    backend.grouped_swizzle_for_gemm("tensor", True, False)
    assert fake.last() == ("grouped_swizzle_for_gemm", ("tensor", True, False), {})

    backend.splits_to_offsets([2, 2], 8)
    assert fake.last() == ("splits_to_offsets", ([2, 2], 8), {})


# ---------------------------------------------------------------------------
# Fused attention backend selection
# ---------------------------------------------------------------------------


def test_get_fused_attn_backend_converts_and_maps_enum(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    fake.results["get_fused_attn_backend"] = int(NVTE_Fused_Attn_Backend.NVTE_F16_arbitrary_seqlen)
    result = backend.get_fused_attn_backend(
        True,
        DType.kBFloat16,
        DType.kBFloat16,
        NVTE_QKV_Layout.NVTE_SBH3D,
        NVTE_Bias_Type.NVTE_NO_BIAS,
        NVTE_Mask_Type.NVTE_CAUSAL_MASK,
        NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
        0.0,
        8,
        8,
        16,
        16,
        64,
        64,
        -1,
        -1,
        False,
    )
    assert result == NVTE_Fused_Attn_Backend.NVTE_F16_arbitrary_seqlen
    name, args, _ = fake.last()
    assert name == "get_fused_attn_backend"
    assert args[1].value == int(DType.kBFloat16)
    assert args[2].value == int(DType.kBFloat16)
    assert args[3].value == int(NVTE_QKV_Layout.NVTE_SBH3D)
    assert args[4].value == int(NVTE_Bias_Type.NVTE_NO_BIAS)
    assert args[5].value == int(NVTE_Mask_Type.NVTE_CAUSAL_MASK)
    assert args[6].value == int(NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX)
    assert args[0] is True and args[7] == 0.0 and args[8] == 8
    assert args[16] is False


def test_get_fused_attn_backend_none_enums(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    fake.results["get_fused_attn_backend"] = int(NVTE_Fused_Attn_Backend.NVTE_No_Backend)
    result = backend.get_fused_attn_backend(
        False,
        None,
        None,
        None,
        None,
        None,
        None,
        0.1,
        4,
        4,
        8,
        8,
        32,
        32,
        -1,
        -1,
        True,
        cuda_graph=True,
        deterministic=True,
    )
    assert result == NVTE_Fused_Attn_Backend.NVTE_No_Backend
    args = fake.last()[1]
    assert args[1:7] == (None, None, None, None, None, None)
    assert args[17:] == (True, True)


class _EnumTex(_FakeTex):
    """Fake extension exposing the enum wrapper classes HygonBackend uses."""

    def __init__(self):
        super().__init__()
        self.enum_calls = []

        for enum_name in (
            "DType",
            "NVTE_QKV_Layout",
            "NVTE_QKV_Format",
            "NVTE_Bias_Type",
            "NVTE_Mask_Type",
            "NVTE_Softmax_Type",
            "CommOverlapType",
        ):
            self._install_enum(enum_name)

    def _install_enum(self, enum_name):
        outer = self

        class _Wrapper:
            def __init__(self, value):
                self.value = value
                outer.enum_calls.append((enum_name, value))

        setattr(self, enum_name, _Wrapper)


def test_fused_attn_enum_wrappers_use_tex_enums(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    fake.results["get_fused_attn_backend"] = int(NVTE_Fused_Attn_Backend.NVTE_FP8)
    result = backend.get_fused_attn_backend(
        True,
        DType.kFloat8E4M3,
        DType.kFloat8E4M3,
        NVTE_QKV_Layout.NVTE_SBH3D,
        NVTE_Bias_Type.NVTE_POST_SCALE_BIAS,
        NVTE_Mask_Type.NVTE_PADDING_CAUSAL_MASK,
        NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX,
        0.0,
        8,
        4,
        16,
        32,
        64,
        64,
        -1,
        -1,
        True,
    )
    assert result == NVTE_Fused_Attn_Backend.NVTE_FP8
    used = [name for name, _ in fake.enum_calls]
    assert used.count("DType") == 2
    assert used.count("NVTE_QKV_Layout") == 1
    assert used.count("NVTE_Bias_Type") == 1
    assert used.count("NVTE_Mask_Type") == 1
    assert used.count("NVTE_Softmax_Type") == 1


def test_enum_tex_normal_kernels_forward_converted_enums(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)

    backend.generic_gemm(
        "A",
        False,
        "B",
        False,
        "D",
        None,
        DType.kBFloat16,
        None,
        DType.kFloat32,
        False,
        None,
        False,
        "ws",
        64,
        False,
        False,
        comm_type=1,
    )
    args = fake.last()[1]
    assert args[6].value == int(DType.kBFloat16)
    assert args[8].value == int(DType.kFloat32)
    assert args[17].value == 1

    backend.layernorm_fwd("x", "w", None, 1e-5, None, None, DType.kBFloat16, 0, True)
    assert fake.last()[1][6].value == int(DType.kBFloat16)

    backend.rmsnorm_fwd("x", "w", 1e-5, None, None, DType.kBFloat16, 0, True)
    assert fake.last()[1][5].value == int(DType.kBFloat16)

    backend.moe_permute_fwd("x", DType.kBFloat16, "idx", 8, [], 16)
    assert fake.last()[1][1].value == int(DType.kBFloat16)

    backend.fp8_transpose("x", DType.kFloat8E4M3)
    assert fake.last()[1][1].value == int(DType.kFloat8E4M3)

    backend.fused_amax_and_scale_update_after_reduction(
        "buf", [], [], "max", DType.kFloat8E4M3, 0.0
    )
    assert fake.last()[1][4].value == int(DType.kFloat8E4M3)

    backend.fp8_block_scaling_partial_cast("inp", "out", "scale", 2, 4, 0, 4, DType.kFloat8E4M3)
    assert fake.last()[1][7].value == int(DType.kFloat8E4M3)

    backend.mxfp8_scaling_partial_cast("inp", "out", "scale", 2, 4, 0, 4, DType.kFloat8E5M2)
    assert fake.last()[1][7].value == int(DType.kFloat8E5M2)

    backend.fused_rope_forward("inp", "freqs", None, NVTE_QKV_Format.NVTE_SBHD, False, None, 1, 0)
    assert fake.last()[1][3].value == int(NVTE_QKV_Format.NVTE_SBHD)

    backend.copy_to_kv_cache(
        "k", "v", "kc", "vc", "pt", "nl", "cl", NVTE_QKV_Format.NVTE_BSHD, 1, 4, 8, 2, True
    )
    assert fake.last()[1][7].value == int(NVTE_QKV_Format.NVTE_BSHD)

    backend.multi_tensor_adam_fp8(
        1, "noop", [], 0.1, 0.9, 0.95, 1e-8, 1, 0, 1, 0.0, DType.kFloat8E4M3
    )
    assert fake.last()[1][-1].value == int(DType.kFloat8E4M3)

    backend.te_general_grouped_gemm(
        [],
        False,
        [],
        False,
        [],
        DType.kBFloat16,
        [],
        [],
        DType.kFloat32,
        False,
        [],
        False,
        [],
        0,
        False,
        False,
        0,
    )
    assert fake.last()[1][5].value == int(DType.kBFloat16)
    assert fake.last()[1][8].value == int(DType.kFloat32)

    backend.generic_gemm(
        "A",
        False,
        "B",
        False,
        "D",
        None,
        None,
        None,
        None,
        False,
        None,
        False,
        "ws",
        64,
        False,
        False,
        comm_type=None,
    )
    assert fake.last()[1][6] is None
    assert fake.last()[1][8] is None
    assert fake.last()[1][17] is None


def test_fused_attn_fwd_forwards_and_converts(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    args = _sample_fa_fwd_args()
    backend.fused_attn_fwd(*args)
    name, call_args, _ = fake.last()
    assert name == "fused_attn_fwd"
    assert call_args[6].value == int(NVTE_QKV_Layout.NVTE_SBH3D)
    assert call_args[7].value == int(NVTE_QKV_Format.NVTE_SBHD)
    assert call_args[8].value == int(NVTE_QKV_Format.NVTE_SBHD)
    assert call_args[9].value == int(NVTE_Bias_Type.NVTE_NO_BIAS)
    assert call_args[10].value == int(NVTE_Mask_Type.NVTE_CAUSAL_MASK)
    assert call_args[11].value == int(NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX)
    assert call_args[0] == 16 and call_args[2] is True
    assert call_args[16] == "Q" and call_args[-1] is False


def test_fused_attn_fwd_none_enums(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    args = _sample_fa_fwd_args(
        qkv_layout=None,
        o_format=None,
        qkv_scale_inv_format=None,
        bias_type=None,
        attn_mask_type=None,
        softmax_type=None,
    )
    backend.fused_attn_fwd(*args)
    call_args = fake.last()[1]
    assert call_args[6:12] == (None, None, None, None, None, None)


def test_fused_attn_bwd_forwards_and_converts(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    backend.fused_attn_bwd(*_sample_fa_bwd_args())
    name, call_args, _ = fake.last()
    assert name == "fused_attn_bwd"
    assert call_args[5].value == int(NVTE_QKV_Layout.NVTE_SBH3D)
    assert call_args[6].value == int(NVTE_QKV_Format.NVTE_SBHD)
    assert call_args[7].value == int(NVTE_QKV_Format.NVTE_SBHD)
    assert call_args[8].value == int(NVTE_QKV_Layout.NVTE_SBH3D)
    assert call_args[9].value == int(NVTE_QKV_Format.NVTE_SBHD)
    assert call_args[10].value == int(NVTE_QKV_Format.NVTE_SBHD)
    assert call_args[11].value == int(NVTE_Bias_Type.NVTE_NO_BIAS)
    assert call_args[12].value == int(NVTE_Mask_Type.NVTE_CAUSAL_MASK)
    assert call_args[13].value == int(NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX)
    assert call_args[16] is False
    # Positional slots: ... cu_seqlens_q(17), cu_seqlens_kv(18), Q(19),
    # K(20), V(21), O(22), dO(23).
    assert call_args[17] is None and call_args[18] is None
    assert call_args[19] == "Q" and call_args[20] == "K" and call_args[21] == "V"
    assert call_args[22] == "O" and call_args[23] == "dO"


def test_fused_attn_bwd_none_enums(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    args = _sample_fa_bwd_args(
        qkv_layout=None,
        o_format=None,
        do_format=None,
        dqkv_layout=None,
        qkv_scale_inv_format=None,
        do_scale_inv_format=None,
        bias_type=None,
        attn_mask_type=None,
        softmax_type=None,
    )
    backend.fused_attn_bwd(*args)
    call_args = fake.last()[1]
    assert call_args[5:14] == (None,) * 9


def test_fa_prepare_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.fa_prepare_fwd("qkvi")
    assert fake.last() == ("fa_prepare_fwd", ("qkvi",), {})
    backend.fa_prepare_bwd("q", "k", "v")
    assert fake.last() == ("fa_prepare_bwd", ("q", "k", "v"), {})


def test_kv_cache_and_layout_conversion_wrappers(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    backend.copy_to_kv_cache(
        "k", "v", "kc", "vc", "pt", "nl", "cl", NVTE_QKV_Format.NVTE_BSHD, 1, 4, 8, 2, True
    )
    assert fake.last()[0] == "copy_to_kv_cache"
    assert fake.last()[1][8:] == (1, 4, 8, 2, True)

    backend.convert_thd_to_bshd("tensor", "cu", 2, 8)
    assert fake.last() == ("convert_thd_to_bshd", ("tensor", "cu", 2, 8), {})
    backend.convert_bshd_to_thd("tensor", "cu", 16)
    assert fake.last() == ("convert_bshd_to_thd", ("tensor", "cu", 16), {})


# ---------------------------------------------------------------------------
# amax / scaling / transpose helpers
# ---------------------------------------------------------------------------


def test_amax_and_scale_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.compute_amax("input", "amax")
    assert fake.last() == ("compute_amax", ("input", "amax"), {})
    backend.fp8_block_scaling_compute_partial_amax("t", "a", 2, 4, 0, 4)
    assert fake.last() == (
        "fp8_block_scaling_compute_partial_amax",
        ("t", "a", 2, 4, 0, 4),
        {},
    )
    backend.mxfp8_scaling_compute_partial_amax("t", "a", 2, 4, 0, 4)
    assert fake.last() == ("mxfp8_scaling_compute_partial_amax", ("t", "a", 2, 4, 0, 4), {})
    backend.nvfp4_2d_compute_partial_amax("t", "a", 2, 4, 0)
    assert fake.last() == ("nvfp4_2d_compute_partial_amax", ("t", "a", 2, 4, 0, 16), {})
    backend.nvfp4_2d_compute_partial_amax("t", "a", 2, 4, 0, 8)
    assert fake.last()[1][-1] == 8

    backend.nvfp4_multi_tensor_compute_partial_amax(["w"], ["p"], ["g"], [2], [4], [0])
    assert fake.last() == (
        "nvfp4_multi_tensor_compute_partial_amax",
        (["w"], ["p"], ["g"], [2], [4], [0], 16),
        {},
    )
    backend.nvfp4_compute_global_scale("amaxes", "scale")
    assert fake.last() == ("nvfp4_compute_global_scale", ("amaxes", "scale"), {})

    backend.nvfp4_multi_tensor_fused_scale([], [], [], [], [], [1], [2], [3], 16)
    assert fake.last()[0] == "nvfp4_multi_tensor_fused_scale"
    assert fake.last()[1][-1] == 16

    backend.nvfp4_2d_partial_cast("inp", "out", "scale", "gs", 2, 4, 0)
    assert fake.last() == (
        "nvfp4_2d_partial_cast",
        ("inp", "out", "scale", "gs", 2, 4, 0, 16),
        {},
    )
    backend.nvfp4_2d_partial_cast("inp", "out", "scale", "gs", 2, 4, 0, 8)
    assert fake.last()[1][-1] == 8

    backend.nvfp4_2d_multi_tensor_transpose(["rd"], ["cd"], ["rs"], ["cs"], [2], [4])
    assert fake.last() == (
        "nvfp4_2d_multi_tensor_transpose",
        (["rd"], ["cd"], ["rs"], ["cs"], [2], [4]),
        {},
    )


@pytest.mark.parametrize(
    "method_name",
    [
        "nvfp4_compute_per_block_scale",
        "nvfp4_expand_scale_to_fp8",
        "nvfp4_fused_scale",
        "nvfp4_multi_tensor_2d_partial_cast",
    ],
)
def test_nvfp4_vararg_wrappers(backend_with_fake_tex, method_name):
    backend, fake = backend_with_fake_tex
    getattr(backend, method_name)("a", flag=True)
    assert fake.last() == (method_name, ("a",), {"flag": True})


def test_fp8_and_block_scaling_partial_cast_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.fp8_block_scaling_partial_cast("inp", "out", "scale", 2, 4, 0, 4, DType.kFloat8E4M3)
    name, args, _ = fake.last()
    assert name == "fp8_block_scaling_partial_cast"
    assert isinstance(args[7], fake.DType)
    backend.fp8_block_scaling_partial_cast("inp", "out", "scale", 2, 4, 0, 4, None)
    assert fake.last()[1][7] is None
    backend.mxfp8_scaling_partial_cast("inp", "out", "scale", 2, 4, 0, 4, DType.kFloat8E5M2)
    assert isinstance(fake.last()[1][7], fake.DType)
    backend.mxfp8_scaling_partial_cast("inp", "out", "scale", 2, 4, 0, 4, None)
    assert fake.last()[1][7] is None


def test_fused_multi_row_padding_and_unpadding(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.fused_multi_row_padding("inp", "out", [1, 2], [2, 2])
    assert fake.last() == ("fused_multi_row_padding", ("inp", "out", [1, 2], [2, 2]), {})
    backend.fused_multi_row_unpadding("inp", "out", [1, 2], [2, 2])
    assert fake.last() == ("fused_multi_row_unpadding", ("inp", "out", [1, 2], [2, 2]), {})


# ---------------------------------------------------------------------------
# Rope, router, dropout and THD wrappers
# ---------------------------------------------------------------------------


def test_fused_rope_wrappers(monkeypatch):
    fake = _EnumTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    backend.fused_rope_forward("inp", "freqs", "pos", NVTE_QKV_Format.NVTE_SBHD, True, "cu", 2, 1)
    name, args, _ = fake.last()
    assert name == "fused_rope_forward"
    assert args[0] == "inp" and args[4] is True and args[6:] == (2, 1)
    assert args[3].value == int(NVTE_QKV_Format.NVTE_SBHD)

    backend.fused_rope_backward("grad", "freqs", None, NVTE_QKV_Format.NVTE_THD, False, None, 1, 0)
    name, args, _ = fake.last()
    assert name == "fused_rope_backward"
    assert args[3].value == int(NVTE_QKV_Format.NVTE_THD)
    assert args[2] is None and args[5] is None

    backend.fused_qkv_rope_forward(
        "qkv", "qf", "kf", "pos", [1, 2, 3], NVTE_QKV_Format.NVTE_BSHD, False, 2, 0
    )
    name, args, _ = fake.last()
    assert name == "fused_qkv_rope_forward"
    assert args[4] == [1, 2, 3]
    assert args[5].value == int(NVTE_QKV_Format.NVTE_BSHD)

    backend.fused_qkv_rope_backward(
        "qg", "kg", "vg", "qf", "kf", [1, 2, 3], NVTE_QKV_Format.NVTE_BSHD, True, 1, 0
    )
    name, args, _ = fake.last()
    assert name == "fused_qkv_rope_backward"
    assert args[6].value == int(NVTE_QKV_Format.NVTE_BSHD)


def test_rope_wrappers_none_format(monkeypatch):
    backend = HygonBackend()
    fake = _FakeTex()
    monkeypatch.setattr(backend, "_tex", fake)
    cases = [
        ("fused_rope_forward", ("inp", "f", None, None, False, None, 1, 0), 3),
        ("fused_rope_backward", ("g", "f", None, None, False, None, 1, 0), 3),
        ("fused_qkv_rope_forward", ("qkv", "qf", "kf", None, [], None, False, 1, 0), 5),
        ("fused_qkv_rope_backward", ("q", "k", "v", "qf", "kf", [], None, False, 1, 0), 6),
    ]
    for method, args, fmt_index in cases:
        getattr(backend, method)(*args)
        name, call_args, _ = fake.last()
        assert name == method
        assert call_args[fmt_index] is None


def test_fused_router_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.fused_topk_with_score_function_fwd("logits", 2, True, 4, 2, 1.0, "softmax", "bias")
    assert fake.last() == (
        "fused_topk_with_score_function_fwd",
        ("logits", 2, True, 4, 2, 1.0, "softmax", "bias", 0),
        {},
    )
    backend.fused_topk_with_score_function_fwd(
        "logits", 2, False, None, None, None, "sigmoid", None, routing_map_format=1
    )
    assert fake.last()[1][-1] == 1

    backend.fused_topk_with_score_function_bwd("rm", "inter", "gp", "gl", 2, True, 1.0, "softmax")
    assert fake.last()[0] == "fused_topk_with_score_function_bwd"
    assert fake.last()[1][-1] == 0
    backend.fused_topk_with_score_function_bwd(
        "rm", "inter", "gp", "gl", 2, False, None, "sigmoid", routing_map_format=1
    )
    assert fake.last()[1][-1] == 1

    backend.fused_score_for_moe_aux_loss_fwd("logits", 2, "softmax")
    assert fake.last() == (
        "fused_score_for_moe_aux_loss_fwd",
        ("logits", 2, "softmax", 0),
        {},
    )
    backend.fused_score_for_moe_aux_loss_bwd("inter", "gs", "gl", 2, "sigmoid")
    assert fake.last() == (
        "fused_score_for_moe_aux_loss_bwd",
        ("inter", "gs", "gl", 2, "sigmoid"),
        {},
    )

    backend.fused_moe_aux_loss_fwd("probs", "tpe", 16, 4, 2, 4, 2, 0.01)
    assert fake.last() == (
        "fused_moe_aux_loss_fwd",
        ("probs", "tpe", 16, 4, 2, 4, 2, 0.01),
        {},
    )
    backend.fused_moe_aux_loss_bwd("cbuf", "tpe", 2, 4, "grad")
    assert fake.last() == ("fused_moe_aux_loss_bwd", ("cbuf", "tpe", 2, 4, "grad"), {})


def test_dropout_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.dropout_fwd("inp", 0.1, out="out")
    assert fake.last() == ("dropout_fwd", ("inp", 0.1, "out"), {})
    backend.dropout_fwd("inp", 0.1)
    assert fake.last() == ("dropout_fwd", ("inp", 0.1, None), {})
    backend.dropout_bwd("grad", "mask", 0.1, grad_input="gi")
    assert fake.last() == ("dropout_bwd", ("grad", "mask", 0.1, "gi"), {})
    backend.dropout_bwd("grad", "mask", 0.1)
    assert fake.last() == ("dropout_bwd", ("grad", "mask", 0.1, None), {})


def test_version_getters(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    assert backend.get_cublasLt_version()[0] == "result"
    assert fake.last() == ("get_cublasLt_version", (), {})
    assert backend.get_cudnn_version()[0] == "result"
    assert fake.last() == ("get_cudnn_version", (), {})
    assert backend.get_num_cublas_streams()[0] == "result"
    assert fake.last() == ("get_num_cublas_streams", (), {})


def test_thd_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.thd_read_half_tensor("t", "cu", 1)
    assert fake.last() == ("thd_read_half_tensor", ("t", "cu", 1), {})
    backend.thd_second_half_lse_correction("lse", "lse_per", "cu", True)
    assert fake.last() == ("thd_second_half_lse_correction", ("lse", "lse_per", "cu", True), {})
    backend.thd_read_second_half_lse("lse", "cu", False, 8)
    assert fake.last() == ("thd_read_second_half_lse", ("lse", "cu", False, 8), {})
    backend.thd_out_correction("out", "out_per", "lse", "lse_per", "cu", True, False)
    assert fake.last() == (
        "thd_out_correction",
        ("out", "out_per", "lse", "lse_per", "cu", True, False),
        {},
    )
    backend.thd_grad_correction("grad", "grad_per", "cu", "first", "second")
    assert fake.last() == ("thd_grad_correction", ("grad", "grad_per", "cu", "first", "second"), {})
    backend.thd_get_partitioned_indices("cu", 128, 2, 1)
    assert fake.last() == ("thd_get_partitioned_indices", ("cu", 128, 2, 1), {})


def test_nvshmem_wrappers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.init_nvshmem_backend("group")
    assert fake.last() == ("init_nvshmem_backend", ("group",), {})
    backend.create_nvshmem_tensor([2, 2], torch.bfloat16)
    assert fake.last() == ("create_nvshmem_tensor", ([2, 2], torch.bfloat16), {})
    backend.nvshmem_send_on_current_stream("src", "dst", 1, "signal")
    assert fake.last() == ("nvshmem_send_on_current_stream", ("src", "dst", 1, "signal"), {})
    backend.nvshmem_wait_on_current_stream("signal", "kind")
    assert fake.last() == ("nvshmem_wait_on_current_stream", ("signal", "kind"), {})
    backend.nvshmem_finalize()
    assert fake.last() == ("nvshmem_finalize", (), {})


# ---------------------------------------------------------------------------
# Multi-tensor optimizer wrappers
# ---------------------------------------------------------------------------


def test_multi_tensor_scale(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.multi_tensor_scale(4, "noop", [["t1"]], 2.0)
    assert fake.last() == ("multi_tensor_scale", (4, "noop", [["t1"]], 2.0), {})


def test_multi_tensor_scale_tensor_prefers_tensor_binding(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    scale = torch.tensor(2.0)
    backend.multi_tensor_scale_tensor(4, "noop", [["t1"]], scale)
    assert fake.last() == ("multi_tensor_scale_tensor", (4, "noop", [["t1"]], scale), {})


class _LegacyScaleTex(_FakeTex):
    """Older Hygon extension exposing only scalar multi_tensor_scale."""

    def __init__(self):
        super().__init__()

    def __getattr__(self, name):
        if name == "multi_tensor_scale_tensor":
            raise AttributeError(name)
        return super().__getattr__(name)


def test_multi_tensor_scale_tensor_legacy_scalar_fallback(monkeypatch):
    fake = _LegacyScaleTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)
    backend.multi_tensor_scale_tensor(4, "noop", [["t1"]], torch.tensor(2.0))
    assert fake.last() == ("multi_tensor_scale", (4, "noop", [["t1"]], 2.0), {})
    backend.multi_tensor_scale_tensor(4, "noop", [["t1"]], 3.5)
    assert fake.last() == ("multi_tensor_scale", (4, "noop", [["t1"]], 3.5), {})


def test_multi_tensor_l2norm_and_unscale(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.multi_tensor_l2norm(4, "noop", [["t1"]])
    assert fake.last() == ("multi_tensor_l2norm", (4, "noop", [["t1"]], False), {})
    backend.multi_tensor_l2norm(4, "noop", [["t1"]], per_tensor=True)
    assert fake.last() == ("multi_tensor_l2norm", (4, "noop", [["t1"]], True), {})
    backend.multi_tensor_unscale_l2norm(4, "noop", [["t1"]], "inv")
    assert fake.last() == ("multi_tensor_unscale_l2norm", (4, "noop", [["t1"]], "inv", False), {})
    backend.multi_tensor_unscale_l2norm(4, "noop", [["t1"]], "inv", per_tensor=True)
    assert fake.last() == ("multi_tensor_unscale_l2norm", (4, "noop", [["t1"]], "inv", True), {})


def test_multi_tensor_adam_variants(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.multi_tensor_adam(4, "noop", [["t"]], 0.1, 0.9, 0.95, 1e-8, 1, 0, 1, 0.01)
    assert fake.last()[0] == "multi_tensor_adam"
    assert fake.last()[1][0] == 4 and fake.last()[1][-1] == 0.01

    backend.multi_tensor_adam_param_remainder(
        4, "noop", [["t"]], 0.1, 0.9, 0.95, 1e-8, 1, 0, 1, 0.01
    )
    assert fake.last()[0] == "multi_tensor_adam_param_remainder"
    assert fake.last()[1][-1] == 0.01

    backend.multi_tensor_adam_capturable(
        4, "noop", [["t"]], "lr", 0.9, 0.95, 1e-8, "step", 0, 1, 0.01, "inv"
    )
    assert fake.last() == (
        "multi_tensor_adam_capturable",
        (4, "noop", [["t"]], "lr", 0.9, 0.95, 1e-8, "step", 0, 1, 0.01, "inv"),
        {},
    )
    backend.multi_tensor_adam_capturable_master(
        4, "noop", [["t"]], "lr", 0.9, 0.95, 1e-8, "step", 0, 1, 0.01, "inv"
    )
    assert fake.last()[0] == "multi_tensor_adam_capturable_master"

    backend.multi_tensor_sgd(4, "noop", [["t"]], 0.0, 0.0, 0.0, 0.1, False, True, False, 1.0)
    assert fake.last()[0] == "multi_tensor_sgd"
    assert fake.last()[1][6:] == (0.1, False, True, False, 1.0)

    backend.multi_tensor_compute_scale_and_scale_inv(4, "noop", [["t"]], 448.0, True, 0.0)
    assert fake.last()[0] == "multi_tensor_compute_scale_and_scale_inv"
    assert fake.last()[1][-3:] == (448.0, True, 0.0)

    backend.multi_tensor_compute_scale_inv_e8m0(4, "noop", [["t"]], 16)
    assert fake.last() == (
        "multi_tensor_compute_scale_inv_e8m0",
        (4, "noop", [["t"]], 16),
        {},
    )


def test_multi_tensor_adam_fp8_converts_dtype(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.multi_tensor_adam_fp8(
        4, "noop", [["t"]], 0.1, 0.9, 0.95, 1e-8, 1, 0, 1, 0.01, DType.kFloat8E4M3
    )
    name, args, _ = fake.last()
    assert name == "multi_tensor_adam_fp8"
    assert isinstance(args[-1], fake.DType)
    assert args[-1].value == int(DType.kFloat8E4M3)
    backend.multi_tensor_adam_fp8(4, "noop", [["t"]], 0.1, 0.9, 0.95, 1e-8, 1, 0, 1, 0.01, None)
    assert fake.last()[1][-1] is None


def test_bulk_overlap_ag_with_external_gemm(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.bulk_overlap_ag_with_external_gemm("comm", "send", "recv")
    assert fake.last() == (
        "bulk_overlap_ag_with_external_gemm",
        ("comm", "send", "recv"),
        {},
    )


def test_class_level_tex_helpers(backend_with_fake_tex):
    backend, fake = backend_with_fake_tex
    backend.create_fp8_tensor_meta()
    assert fake.last() == ("FP8TensorMeta", (), {})
    backend.create_comm_overlap_helper("world", "intra")
    assert fake.last() == ("CommOverlapHelper", ("world", "intra"), {})
    backend.device_supports_multicast()
    assert fake.last() == ("device_supports_multicast", (-1,), {})
    backend.device_supports_multicast(3)
    assert fake.last() == ("device_supports_multicast", (3,), {})
    backend.ubuf_built_with_mpi()
    assert fake.last() == ("ubuf_built_with_mpi", (), {})
    backend.get_stream_priority_range()
    assert fake.last() == ("get_stream_priority_range", (-1,), {})
    backend.get_stream_priority_range(1)
    assert fake.last() == ("get_stream_priority_range", (1,), {})


def test_create_comm_overlap_and_p2p(monkeypatch):
    fake = _FakeTex()
    backend = HygonBackend()
    monkeypatch.setattr(backend, "_tex", fake)

    backend.create_comm_overlap(["shape"], torch.bfloat16, "helper", 2)
    name, args, _ = fake.last()
    assert name == "CommOverlap"
    assert args == (["shape"], torch.bfloat16, "helper", 2, 3, 3, 2, 0, 0, 16, True, False, False)
    backend.create_comm_overlap(
        ["shape"],
        torch.bfloat16,
        "helper",
        2,
        num_splits=1,
        num_comm_sm=4,
        set_sm_margin=False,
        atomic_gemm=True,
        rs_overlap_first_gemm=True,
        comm_type=1,
        use_cublasmp=False,
    )
    assert fake.last()[0] == "CommOverlap"

    with pytest.raises(NotImplementedError, match="cuBLASMp"):
        backend.create_comm_overlap([], None, None, 1, use_cublasmp=True)

    backend.create_comm_overlap_p2p(["shape"], torch.bfloat16, "helper", 2, None)
    name, args, _ = fake.last()
    assert name == "CommOverlapP2P"
    assert args == (
        ["shape"],
        torch.bfloat16,
        "helper",
        2,
        None,
        3,
        1,
        0,
        0,
        1,
        False,
        False,
        True,
        False,
    )

    fake2 = _EnumTex()
    backend._tex = fake2
    backend.create_comm_overlap_p2p(["shape"], torch.bfloat16, "helper", 2, 1)
    args = fake2.last()[1]
    assert args[4].value == 1

    with pytest.raises(NotImplementedError, match="cuBLASMp"):
        backend.create_comm_overlap_p2p([], None, None, 1, None, use_cublasmp=True)


# ---------------------------------------------------------------------------
# FlashAttentionHYGON adapter
# ---------------------------------------------------------------------------


class _FakeNativeFlashAttention:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return "native_result"


def _install_fake_fa_backends(monkeypatch, native_cls):
    module = types.ModuleType(_FA_BACKENDS)
    module.FlashAttention = native_cls
    monkeypatch.setitem(sys.modules, _FA_BACKENDS, module)
    return module


def test_flash_attention_init_and_metadata():
    fa = FlashAttentionHYGON(0.125)
    assert fa.backend_name == "hygon"
    assert fa.softmax_scale == 0.125
    assert fa.attention_dropout == 0.0
    assert fa.attention_type == "self"
    assert fa.layer_number == 1
    assert fa.deterministic is False
    assert fa._native_flash_attn is None
    assert fa._init_params["softmax_scale"] == 0.125
    assert fa._init_params["attention_dropout_ctx"] is nullcontext
    assert fa._init_params["layer_number"] is None


def test_flash_attention_init_with_explicit_context():
    ctx = lambda: nullcontext()
    fa = FlashAttentionHYGON(
        0.5,
        attention_dropout=0.1,
        attention_dropout_ctx=ctx,
        attention_type="cross",
        layer_number=3,
        deterministic=True,
    )
    assert fa.attention_dropout == 0.1
    assert fa.attention_type == "cross"
    assert fa.layer_number == 3
    assert fa.deterministic is True
    assert fa._init_params["attention_dropout_ctx"] is ctx


def test_flash_attention_ensure_native_success(monkeypatch):
    _install_fake_fa_backends(monkeypatch, _FakeNativeFlashAttention)
    fa = FlashAttentionHYGON(0.5, layer_number=2)
    fa._ensure_native_flash_attn()
    assert isinstance(fa._native_flash_attn, _FakeNativeFlashAttention)
    assert fa._native_flash_attn.kwargs["softmax_scale"] == 0.5
    assert fa._native_flash_attn.kwargs["layer_number"] == 2
    first = fa._native_flash_attn
    fa._ensure_native_flash_attn()
    assert fa._native_flash_attn is first


def test_flash_attention_ensure_native_none_class(monkeypatch):
    _install_fake_fa_backends(monkeypatch, None)
    fa = FlashAttentionHYGON(0.5)
    with pytest.raises(RuntimeError, match="FlashAttention class is None"):
        fa._ensure_native_flash_attn()


def test_flash_attention_ensure_native_import_error(monkeypatch):
    monkeypatch.setitem(sys.modules, _FA_BACKENDS, None)
    fa = FlashAttentionHYGON(0.5)
    with pytest.raises(RuntimeError, match="Failed to import native FlashAttention"):
        fa._ensure_native_flash_attn()


def test_flash_attention_ensure_native_init_error(monkeypatch):
    class _Boom:
        def __init__(self, **kwargs):
            raise ValueError("boom")

    _install_fake_fa_backends(monkeypatch, _Boom)
    fa = FlashAttentionHYGON(0.5)
    with pytest.raises(RuntimeError, match="Failed to initialize native FlashAttention"):
        fa._ensure_native_flash_attn()


def test_flash_attention_forward_impl_forwards(monkeypatch):
    native = _FakeNativeFlashAttention()
    fa = FlashAttentionHYGON(0.5)
    fa._native_flash_attn = native
    result = fa._forward_impl(
        "q",
        "k",
        "v",
        attention_mask="mask",
        qkv_layout="sbh3d",
        attn_mask_type="causal",
        fp8=True,
        fp8_meta={"m": 1},
        quantizers="quant",
        pad_between_seqs=True,
        num_splits=2,
        cu_seqlens_q_padded="qpad",
        cu_seqlens_kv_padded="kvpad",
    )
    assert result == "native_result"
    call = native.calls[0]
    assert call["query_layer"] == "q"
    assert call["key_layer"] == "k"
    assert call["value_layer"] == "v"
    assert call["attention_mask"] == "mask"
    assert call["fp8"] is True
    assert call["fp8_meta"] == {"m": 1}
    assert call["quantizers"] == "quant"
    assert call["pad_between_seqs"] is True
    assert call["num_splits"] == 2
    assert call["cu_seqlens_q_padded"] == "qpad"
    assert call["cu_seqlens_kv_padded"] == "kvpad"


# ---------------------------------------------------------------------------
# register_ops structure
# ---------------------------------------------------------------------------


class _RecordingRegistry:
    def __init__(self):
        self.impls = []

    def register_many(self, impls):
        self.impls.extend(impls)


EXPECTED_HYGON_OPS = 130


def test_register_ops_module_loads():
    """The vendor register_ops module defines OpImpl entries."""
    assert vendor_register is not None
    registered = [name for name in dir(vendor_register) if not name.startswith("_")]
    assert "register_builtins" in registered
    assert callable(vendor_register._bind_is_available)


def test_bind_is_available_marks_wrapper():
    marker = lambda: True
    wrapped = vendor_register._bind_is_available(lambda x: x + 1, marker)
    assert wrapped(2) == 3
    assert wrapped._is_available is marker
    assert wrapped.__name__ == "<lambda>"


def test_register_ops_source_op_count():
    import inspect

    source = inspect.getsource(vendor_register)
    assert source.count("op_name=") == EXPECTED_HYGON_OPS
    assert source.count('impl_id="vendor.hygon"') == EXPECTED_HYGON_OPS
    assert source.count('vendor="HYGON"') == EXPECTED_HYGON_OPS


@pytest.mark.parametrize(
    "op_name",
    [
        "quantize",
        "dequantize",
        "generic_gemm",
        "layernorm_fwd",
        "layernorm_bwd",
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "fused_rope_forward",
        "multi_tensor_scale",
        "multi_tensor_adam",
        "dropout_fwd",
        "copy_to_kv_cache",
        "convert_thd_to_bshd",
        "convert_bshd_to_thd",
        "get_attention_backend",
        "get_flash_attention_class",
        "splits_to_offsets",
        "fused_topk_with_score_function_fwd",
        "fused_moe_aux_loss_fwd",
        "nvfp4_compute_global_scale",
    ],
)
def test_register_ops_source_contains_core_op(op_name):
    import inspect

    source = inspect.getsource(vendor_register)
    assert f'"{op_name}"' in source or f"'{op_name}'" in source


def test_register_builtins_registers_all_ops(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: True)
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    assert len(registry.impls) == EXPECTED_HYGON_OPS
    names = [impl.op_name for impl in registry.impls]
    assert len(set(names)) == EXPECTED_HYGON_OPS
    for impl in registry.impls:
        assert isinstance(impl, OpImpl)
        assert impl.impl_id == "vendor.hygon"
        assert impl.kind == BackendImplKind.VENDOR
        assert impl.vendor == "HYGON"
        assert impl.priority == 100
        assert callable(impl.fn)
        assert impl.fn._is_available() is True
        assert impl.is_available() is True


def test_register_builtins_skips_when_unavailable(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: False)
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    assert registry.impls == []


def test_register_builtins_contains_platform_ops(monkeypatch):
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: True)
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    names = {impl.op_name for impl in registry.impls}
    expected = {
        "rmsnorm_fwd",
        "rmsnorm_bwd",
        "rmsnorm_bwd_add",
        "layernorm_fwd",
        "layernorm_bwd",
        "generic_gemm",
        "te_general_grouped_gemm",
        "quantize",
        "dequantize",
        "bgrad_quantize",
        "group_quantize",
        "bgrad_group_quantize",
        "split_quantize",
        "glu",
        "swiglu",
        "clamped_swiglu",
        "dswiglu",
        "dbias_dgelu",
        "scaled_softmax_forward",
        "moe_permute_fwd",
        "fa_prepare_fwd",
        "copy_to_kv_cache",
        "fused_rope_forward",
        "fused_qkv_rope_backward",
        "fused_topk_with_score_function_fwd",
        "fused_moe_aux_loss_bwd",
        "dropout_fwd",
        "fp8_transpose",
        "splits_to_offsets",
        "compute_amax",
        "fused_amax_and_scale_update_after_reduction",
        "nvfp4_compute_global_scale",
        "nvfp4_2d_multi_tensor_transpose",
        "fused_multi_row_padding",
        "get_cublasLt_version",
        "get_cudnn_version",
        "get_num_cublas_streams",
        "thd_read_half_tensor",
        "multi_tensor_quantize",
        "multi_tensor_scale",
        "multi_tensor_scale_tensor",
        "multi_tensor_adam",
        "multi_tensor_adam_fp8",
        "multi_tensor_sgd",
        "multi_tensor_compute_scale_and_scale_inv",
        "multi_tensor_compute_scale_inv_e8m0",
        "bulk_overlap_ag_with_external_gemm",
        "create_fp8_tensor_meta",
        "create_comm_overlap_helper",
        "create_comm_overlap",
        "create_comm_overlap_p2p",
        "device_supports_multicast",
        "ubuf_built_with_mpi",
        "get_stream_priority_range",
        "get_flash_attention_class",
        "get_attention_backend",
    }
    assert expected <= names


def test_register_builtins_uses_bound_backend_methods(monkeypatch):
    """Every registered wrapper keeps the source method name."""
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: True)
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    by_name = {impl.op_name: impl for impl in registry.impls}
    assert by_name["glu"].fn.__name__ == "glu"
    assert by_name["quantize"].fn.__name__ == "quantize"
    assert by_name["fused_qkv_rope_backward"].fn.__name__ == "fused_qkv_rope_backward"


def test_register_builtins_wrapper_invokes_backend_method(monkeypatch):
    """Calling a registered wrapper dispatches into the backend/tex."""
    fake = _FakeTex()
    monkeypatch.setattr(hygon_module, "_check_hygon_available", lambda: True)
    monkeypatch.setattr(hygon_module, "_get_tex", lambda: fake)
    registry = _RecordingRegistry()
    vendor_register.register_builtins(registry)
    impl = {impl.op_name: impl for impl in registry.impls}["glu"]
    assert impl.fn("input", "quantizer")[0] == "result"
    assert fake.last() == ("glu", ("input", "quantizer"), {})


# NOTE (hygon defect tracking): unlike CUDA, the hygon register_ops set omits
# fused_attn_fwd, fused_attn_bwd, get_fused_attn_backend and the five nvshmem
# ops even though HygonBackend implements them. Recorded in the coverage
# report for the backend maintainers; do not treat as a test gap.
