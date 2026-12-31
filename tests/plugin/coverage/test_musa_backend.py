# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the Moore Threads MUSA vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/musa/).

Mirrors test_cuda_backend.py: MUSABackend initialization and availability paths,
the register_ops registration structure, the Python-side compatibility patches,
the FlashAttentionMUSA adapter, and real MUSA kernels that the S5000 runtime
supports. Thin tex-forwarding wrappers are driven against a recording fake tex
object so platform-only ABI conversions and wrapper bodies are covered without
depending on every vendor kernel being present.
Moore Threads MUSA-platform only; every other backend skips this file
(device guard below).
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

# Vendor MUSA modules are imported lazily: ``vendor.musa.patches`` evaluates
# ``torch.musa.*`` at import time, which only exists on MUSA-enabled torch
# builds. Importing them at module scope would break collection on every
# non-MUSA platform even though the tests below are skipped there.
MUSABackend = None
FlashAttentionMUSA = None
musa_module = None
vendor_patches = None
vendor_register = None
_vendor_modules_loaded = False


def _load_vendor_modules():
    """Import and cache the MUSA vendor backend modules (MUSA platform only)."""
    global MUSABackend, FlashAttentionMUSA, musa_module, vendor_patches, vendor_register
    global _vendor_modules_loaded
    if _vendor_modules_loaded:
        return
    from transformer_engine.plugin.core.backends.vendor.musa import (
        musa as _musa_module,
    )
    from transformer_engine.plugin.core.backends.vendor.musa import (
        patches as _vendor_patches,
    )
    from transformer_engine.plugin.core.backends.vendor.musa import (
        register_ops as _vendor_register,
    )
    from transformer_engine.plugin.core.backends.vendor.musa.flash_attention import (
        FlashAttentionMUSA as _FlashAttentionMUSA,
    )
    from transformer_engine.plugin.core.backends.vendor.musa.musa import (
        MUSABackend as _MUSABackend,
    )

    musa_module = _musa_module
    vendor_patches = _vendor_patches
    vendor_register = _vendor_register
    FlashAttentionMUSA = _FlashAttentionMUSA
    MUSABackend = _MUSABackend
    _vendor_modules_loaded = True


# Moore Threads MUSA device guard: this file only runs where musa devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        platform = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        if platform not in ("musa", "mthreads"):
            return False
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Moore Threads MUSA backend tests require the musa platform"
)

if _on_platform():
    _load_vendor_modules()


def _musa_device_available():
    try:
        return bool(getattr(torch, "musa", None) and torch.musa.is_available())
    except Exception:
        return False


requires_musa = pytest.mark.skipif(
    not _musa_device_available(), reason="MUSA device is not available"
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


class _FakeClass:
    """Callable class stand-in that records constructor invocations."""

    def __init__(self, owner, name):
        self._owner = owner
        self._name = name

    def __call__(self, *args, **kwargs):
        self._owner.calls.append((self._name, args, kwargs))
        return types.SimpleNamespace(name=self._name, args=args, kwargs=kwargs)


class _FakeTex:
    """Recording stand-in for the MUSA torch extension.

    Every unknown attribute is a callable that records the call. Attribute
    conversions in MUSABackend (``tex.DType(int(...))`` and friends) map to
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
    backend = MUSABackend()
    monkeypatch.setattr(backend, "_get_tex", lambda: fake)
    return backend, fake


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available():
    assert MUSABackend.check_available() is True


def test_backend_instantiation():
    backend = MUSABackend()
    assert backend.is_available() is True
    assert backend._tex is None


def test_check_available_requires_torch_musa(monkeypatch):
    monkeypatch.delattr(torch, "musa")
    assert musa_module._check_musa_available() is False


def test_check_available_requires_musa_runtime(monkeypatch):
    monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    assert musa_module._check_musa_available() is False


def test_check_available_swallows_probe_errors(monkeypatch):
    def raise_boom():
        raise RuntimeError("boom")

    monkeypatch.setattr(torch.musa, "is_available", raise_boom)
    assert musa_module._check_musa_available() is False


def test_ensure_musa_libs_caches_result(monkeypatch, capsys):
    monkeypatch.setattr(musa_module, "_musa_libs_loaded", False)
    calls = []

    def fake_load():
        calls.append(1)
        return True

    monkeypatch.setattr(musa_module, "_load_musa_libs", fake_load)
    assert musa_module._ensure_musa_libs() is True
    assert musa_module._ensure_musa_libs() is True
    assert calls == [1]
    assert "[MUSA] Successfully loaded MUSA libs" in capsys.readouterr().out


def test_ensure_musa_libs_failure_is_quiet(monkeypatch, capsys):
    monkeypatch.setattr(musa_module, "_musa_libs_loaded", False)
    monkeypatch.setattr(musa_module, "_load_musa_libs", lambda: False)
    assert musa_module._ensure_musa_libs() is False
    assert capsys.readouterr().out == ""


def test_backend_get_tex_wraps_extension_with_compat(monkeypatch):
    fake = _FakeTex()
    monkeypatch.setattr(musa_module, "_get_tex", lambda: fake)
    backend = MUSABackend()

    tex = backend._get_tex()
    assert backend._get_tex() is tex  # cached on the instance
    assert type(tex).__name__ == "VendorTECompat"
    assert backend.glu(_O, None) == ("fake", "glu")
    assert fake.calls[-1][0] == "glu"


def test_module_get_tex_imports_vendor_packages(monkeypatch):
    fake_tex = types.SimpleNamespace(name="raw-tex")
    monkeypatch.setitem(sys.modules, "transformer_engine_musa", types.ModuleType("m"))
    monkeypatch.setitem(sys.modules, "transformer_engine_musa_torch", fake_tex)
    monkeypatch.setattr(musa_module, "_ensure_musa_libs", lambda: True)
    assert musa_module._get_tex() is fake_tex


# ---------------------------------------------------------------------------
# Attention backend adapter
# ---------------------------------------------------------------------------


def test_get_attention_backend_delegates(monkeypatch):
    calls = []

    def fake_get_attention_backend(params):
        calls.append(params)
        return ("backend", 1)

    module = types.ModuleType("transformer_engine_musa.pytorch.attention")
    module.get_attention_backend = fake_get_attention_backend
    monkeypatch.setitem(sys.modules, "transformer_engine_musa.pytorch.attention", module)

    params = _O
    assert MUSABackend().get_attention_backend(params) == ("backend", 1)
    assert calls == [params]


def test_get_attention_backend_missing_vendor_module():
    sys.modules.pop("transformer_engine_musa.pytorch.attention", None)
    with pytest.raises(ModuleNotFoundError):
        MUSABackend().get_attention_backend(None)


# ---------------------------------------------------------------------------
# Activation function wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [
        "glu",
        "gelu",
        "qgelu",
        "qgeglu",
        "relu",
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


def test_geglu_and_reglu_reshape_matrix(monkeypatch):
    """Non-quantized >=3D inputs are flattened to a matrix then restored."""
    backend, fake = _fake_backend(monkeypatch)
    for name in ("geglu", "reglu"):

        def make(name):
            def call(x, q):
                fake.calls.append((name, (x, q), {}))
                return torch.zeros(x.shape[0], x.shape[-1] // 2)

            return call

        setattr(fake, name, make(name))
    inp = torch.randn(2, 3, 8)
    out = backend.geglu(inp, None)
    assert tuple(out.shape) == (2, 3, 4)
    call_args = fake.calls[-1][1]
    assert call_args[0].shape == (6, 8)

    out = backend.reglu(inp, None)
    assert tuple(out.shape) == (2, 3, 4)
    assert fake.calls[-1][1][0].shape == (6, 8)


def test_geglu_and_reglu_matrix_passthrough(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    inp = torch.randn(8, 8)
    assert backend.geglu(inp, None) == ("fake", "geglu")
    assert fake.calls[-1][1][0] is inp
    assert backend.reglu(inp, None) == ("fake", "reglu")
    assert fake.calls[-1][1][0] is inp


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
# Attention, THD, multi-tensor and comm-overlap wrappers
# ---------------------------------------------------------------------------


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


def test_fused_attn_wrappers_convert_formats(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.fused_attn_fwd(*_required_args("fused_attn_fwd"))
    name, call_args, _ = fake.calls[-1]
    assert name == "fused_attn_fwd"
    assert call_args[6] == NVTE_QKV_Layout.NVTE_SB3HD
    assert call_args[7] == NVTE_QKV_Format.NVTE_BSHD
    assert call_args[9] == NVTE_Bias_Type.NVTE_NO_BIAS
    assert call_args[10] == NVTE_Mask_Type.NVTE_NO_MASK
    assert call_args[11] == NVTE_Softmax_Type.NVTE_VANILLA_SOFTMAX

    backend.fused_attn_bwd(*_required_args("fused_attn_bwd"))
    name, call_args, _ = fake.calls[-1]
    assert name == "fused_attn_bwd"
    assert call_args[5] == NVTE_QKV_Layout.NVTE_SB3HD
    assert call_args[6] == NVTE_QKV_Format.NVTE_BSHD
    assert call_args[7] == NVTE_QKV_Format.NVTE_BSHD
    assert call_args[8] == NVTE_QKV_Layout.NVTE_SB3HD


def test_copy_to_kv_cache_converts_qkv_format(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.copy_to_kv_cache(*_required_args("copy_to_kv_cache"))
    name, call_args, _ = fake.calls[-1]
    assert name == "copy_to_kv_cache"
    assert call_args[7] == NVTE_QKV_Format.NVTE_BSHD


def test_fused_rope_wrappers_convert_format(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.fused_rope_forward(*_required_args("fused_rope_forward"))
    assert fake.calls[-1][0] == "fused_rope_forward"
    assert fake.calls[-1][1][3] == NVTE_QKV_Format.NVTE_BSHD
    backend.fused_rope_backward(*_required_args("fused_rope_backward"))
    assert fake.calls[-1][0] == "fused_rope_backward"
    assert fake.calls[-1][1][3] == NVTE_QKV_Format.NVTE_BSHD
    backend.fused_qkv_rope_forward(*_required_args("fused_qkv_rope_forward"))
    assert fake.calls[-1][1][5] == NVTE_QKV_Format.NVTE_BSHD
    backend.fused_qkv_rope_backward(*_required_args("fused_qkv_rope_backward"))
    assert fake.calls[-1][1][6] == NVTE_QKV_Format.NVTE_BSHD


def test_moe_wrappers_convert_dtype(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    for method, dtype_index in (
        ("moe_permute_fwd", 1),
        ("moe_permute_bwd", 1),
        ("moe_unpermute_fwd", 1),
        ("moe_unpermute_bwd", 2),
    ):
        getattr(backend, method)(*_required_args(method))
        assert fake.calls[-1][0] == method
        assert isinstance(fake.calls[-1][1][dtype_index], DType)


def test_moe_none_dtype_passthrough(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    args = list(_required_args("moe_permute_bwd"))
    args[1] = None
    backend.moe_permute_bwd(*args)
    assert fake.calls[-1][1][1] is None


def test_fp8_transpose_converts_dtype(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.fp8_transpose(_O, DType.kFloat8E4M3, out=_O)
    name, call_args, kwargs = fake.calls[-1]
    assert name == "fp8_transpose"
    assert call_args[1] == DType.kFloat8E4M3
    assert kwargs == {"out": _O}
    backend.fp8_transpose(_O, None)
    assert fake.calls[-1][1][1] is None


def test_fp8_scaling_wrappers_convert_dtypes(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.fp8_block_scaling_partial_cast(*_required_args("fp8_block_scaling_partial_cast"))
    name, call_args, _ = fake.calls[-1]
    assert name == "fp8_block_scaling_partial_cast"
    assert call_args[7] == DType.kBFloat16
    backend.mxfp8_scaling_partial_cast(*_required_args("mxfp8_scaling_partial_cast"))
    assert fake.calls[-1][1][7] == DType.kBFloat16
    backend.fused_amax_and_scale_update_after_reduction(
        *_required_args("fused_amax_and_scale_update_after_reduction")
    )
    assert fake.calls[-1][1][4] == DType.kFloat8E4M3
    backend.multi_tensor_adam_fp8(*_required_args("multi_tensor_adam_fp8"))
    assert fake.calls[-1][1][11] == DType.kFloat8E4M3


def test_layernorm_rmsnorm_convert_otype(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    backend.layernorm_fwd(*_required_args("layernorm_fwd"))
    assert fake.calls[-1][0] == "layernorm_fwd"
    assert fake.calls[-1][1][6] == DType.kBFloat16
    backend.rmsnorm_fwd(*_required_args("rmsnorm_fwd"))
    assert fake.calls[-1][0] == "rmsnorm_fwd"
    assert fake.calls[-1][1][5] == DType.kBFloat16
    backend.layernorm_fwd(
        *(_required_args("layernorm_fwd")[:6] + (None,) + _required_args("layernorm_fwd")[7:])
    )
    assert fake.calls[-1][1][6] is None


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
    assert len(args) == 13
    assert args[3:] == (2, 3, 3, 2, 0, 0, 16, True, False, False)


def test_create_comm_overlap_p2p_forwards_legacy_args(monkeypatch):
    backend, fake = _fake_backend(monkeypatch)
    result = backend.create_comm_overlap_p2p([16, 16], torch.bfloat16, _O, 2, CommOverlapType.AG)
    name, args, _ = fake.calls[-1]
    assert name == "create_comm_overlap_p2p"
    assert result.name == "create_comm_overlap_p2p"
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


# ---------------------------------------------------------------------------
# register_ops structure
# ---------------------------------------------------------------------------


def test_register_ops_count():
    """The MUSA backend registers a substantial op set."""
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
    assert {impl.impl_id for impl in registry.impls} == {"vendor.musa"}
    assert {impl.vendor for impl in registry.impls} == {"MUSA"}
    assert {impl.priority for impl in registry.impls} == {100}
    for impl in registry.impls:
        assert callable(impl.fn)
        assert impl.fn._is_available() is True
        # Every registered op delegates to a MUSABackend method.
        assert hasattr(MUSABackend, impl.op_name)


def test_register_builtins_skips_when_unavailable(monkeypatch):
    registry = _RegistryCapture()
    monkeypatch.setattr(MUSABackend, "is_available", lambda self: False)
    vendor_register.register_builtins(registry)
    assert registry.impls == []


def test_all_backend_entry_points_are_registered():
    registered = set()
    registry = _RegistryCapture()
    vendor_register.register_builtins(registry)
    registered.update(impl.op_name for impl in registry.impls)

    public_methods = {
        name
        for name, member in MUSABackend.__dict__.items()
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
    impl = registry.get_implementation("rmsnorm_fwd", "vendor.musa")
    assert impl.fn.__name__ == "rmsnorm_fwd"
    assert impl.is_available() is True


# ---------------------------------------------------------------------------
# FlashAttentionMUSA adapter
# ---------------------------------------------------------------------------


class _FakeVendorFlashAttention:
    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.forward_kwargs = None

    def __call__(self, **kwargs):
        self.forward_kwargs = kwargs
        return kwargs["query_layer"]


def _install_fake_musa_attention(monkeypatch, **attrs):
    module = types.ModuleType("transformer_engine_musa.pytorch.attention")
    for name, value in attrs.items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, "transformer_engine_musa.pytorch.attention", module)


def test_flash_attention_init_params():
    ctx = nullcontext()
    fa = FlashAttentionMUSA(
        softmax_scale=0.125,
        attention_dropout=0.1,
        attention_dropout_ctx=ctx,
        attention_type="cross",
        layer_number=2,
        deterministic=True,
    )
    assert fa.backend_name == "musa"
    assert fa.softmax_scale == 0.125
    assert fa.attention_dropout == 0.1
    assert fa.attention_type == "cross"
    assert fa.layer_number == 2
    assert fa.deterministic is True
    assert fa._init_params["attention_dropout_ctx"] is ctx
    assert fa._musa_flash_attn is None


def test_flash_attention_default_dropout_ctx():
    fa = FlashAttentionMUSA(softmax_scale=0.125)
    assert fa._init_params["attention_dropout_ctx"] is nullcontext
    assert fa.deterministic is False


def test_flash_attention_lazy_load_is_idempotent(monkeypatch):
    _install_fake_musa_attention(monkeypatch, FlashAttention=_FakeVendorFlashAttention)
    fa = FlashAttentionMUSA(softmax_scale=0.125, layer_number=1)
    fa._ensure_musa_flash_attn()
    loaded = fa._musa_flash_attn
    assert isinstance(loaded, _FakeVendorFlashAttention)
    assert loaded.init_kwargs["softmax_scale"] == 0.125
    assert loaded.init_kwargs["layer_number"] == 1
    fa._ensure_musa_flash_attn()
    assert fa._musa_flash_attn is loaded


def test_flash_attention_none_class_error(monkeypatch):
    _install_fake_musa_attention(monkeypatch, FlashAttention=None)
    fa = FlashAttentionMUSA(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="FlashAttention class is None"):
        fa._ensure_musa_flash_attn()


def test_flash_attention_import_error_wrapped(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformer_engine_musa.pytorch.attention", None)
    fa = FlashAttentionMUSA(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="Failed to import musa FlashAttention"):
        fa._ensure_musa_flash_attn()


def test_flash_attention_init_error_wrapped(monkeypatch):
    class _Broken:
        def __init__(self, **kwargs):
            raise ValueError("boom")

    _install_fake_musa_attention(monkeypatch, FlashAttention=_Broken)
    fa = FlashAttentionMUSA(softmax_scale=0.125)
    with pytest.raises(RuntimeError, match="Failed to initialize musa FlashAttention"):
        fa._ensure_musa_flash_attn()


def test_flash_attention_forward_forwards_all_arguments(monkeypatch):
    _install_fake_musa_attention(monkeypatch, FlashAttention=_FakeVendorFlashAttention)
    fa = FlashAttentionMUSA(softmax_scale=0.125, layer_number=1)
    q = torch.zeros(2, 4, 2, 8)
    k = torch.zeros(2, 4, 2, 8)
    v = torch.zeros(2, 4, 2, 8)

    out = fa(q, k, v, attn_mask_type="causal", window_size=(-1, 0))
    assert out is q
    forwarded = fa._musa_flash_attn.forward_kwargs
    assert forwarded["query_layer"] is q
    assert forwarded["key_layer"] is k
    assert forwarded["value_layer"] is v
    assert forwarded["attn_mask_type"] == "causal"
    assert forwarded["window_size"] == (-1, 0)
    assert forwarded["qkv_layout"] == "sbh3d"
    assert forwarded["num_splits"] == 1


def test_get_flash_attention_class_import_defect():
    """DEFECT GUARD (2026-12-22): musa.py imports ``FlashAttentionMusa`` but the
    module defines ``FlashAttentionMUSA`` (capitalization mismatch), so
    ``MUSABackend.get_flash_attention_class()`` raises ImportError on the real
    image. Flip this assertion once the product bug is fixed."""
    try:
        cls = MUSABackend().get_flash_attention_class()
    except ImportError as exc:
        assert "FlashAttentionMusa" in str(exc)
    else:
        assert cls is FlashAttentionMUSA


# ---------------------------------------------------------------------------
# Vendor patches
# ---------------------------------------------------------------------------


def _preserve_cuda_apis(monkeypatch):
    targets = (
        (torch.cuda, "get_device_properties"),
        (torch.cuda, "device"),
        (torch.cuda, "current_device"),
        (torch.cuda, "synchronize"),
        (torch.cuda, "is_current_stream_capturing"),
        (torch.cuda, "manual_seed"),
        (torch.cuda.nvtx, "range_push"),
        (torch.cuda.nvtx, "range_pop"),
    )
    for parent, attr in targets:
        if hasattr(parent, attr):
            monkeypatch.setattr(parent, attr, getattr(parent, attr))


def test_patches_noop():
    assert vendor_patches._noop(1, two=2) is None


def test_sync_cuda_default_generators(monkeypatch):
    monkeypatch.setattr(torch.cuda, "default_generators", "sentinel", raising=False)
    vendor_patches._sync_cuda_default_generators()
    assert torch.cuda.default_generators is torch.musa.default_generators


def test_musa_lazy_init_uses_musa_lazy_init(monkeypatch):
    monkeypatch.setattr(torch.cuda, "default_generators", "sentinel", raising=False)
    calls = []
    monkeypatch.setattr(torch.musa, "_lazy_init", lambda: calls.append(1), raising=False)
    vendor_patches._musa_lazy_init()
    assert calls == [1]
    assert torch.cuda.default_generators is torch.musa.default_generators


def test_musa_lazy_call_uses_musa_lazy_call(monkeypatch):
    monkeypatch.setattr(torch.cuda, "default_generators", "sentinel", raising=False)
    seen = []
    monkeypatch.setattr(
        torch.musa,
        "_lazy_call",
        lambda callback, **kwargs: seen.append(("lazy_call", kwargs)),
        raising=False,
    )
    callback_calls = []
    vendor_patches._musa_lazy_call(lambda: callback_calls.append(1), some="arg")
    assert seen == [("lazy_call", {"some": "arg"})]
    assert callback_calls == []


def test_musa_lazy_call_init_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "default_generators", "sentinel", raising=False)
    calls = []
    monkeypatch.setattr(torch.musa, "init", lambda: calls.append("init"), raising=False)
    monkeypatch.setattr(torch.musa, "_lazy_init", None, raising=False)
    callback_calls = []
    vendor_patches._musa_lazy_call(lambda: callback_calls.append(1))
    assert calls == ["init"]
    assert callback_calls == [1]


def test_apply_patch_skips_unavailable_backend(monkeypatch):
    monkeypatch.setattr(MUSABackend, "is_available", lambda self: False)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "sentinel")
    before = torch.cuda.nvtx.range_push
    vendor_patches.apply_patch()
    assert transformer_engine.TE_DEVICE_TYPE == "sentinel"
    assert torch.cuda.nvtx.range_push is before


def test_apply_patch_maps_cuda_apis_to_musa(monkeypatch):
    _preserve_cuda_apis(monkeypatch)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "cuda")
    monkeypatch.setattr(transformer_engine, "TE_PLATFORM", "sentinel")

    vendor_patches.apply_patch()

    assert transformer_engine.TE_DEVICE_TYPE == "musa"
    assert transformer_engine.TE_PLATFORM is torch.musa
    assert torch.cuda.nvtx.range_push is vendor_patches._noop
    assert torch.cuda.nvtx.range_pop is vendor_patches._noop
    assert torch.cuda.device is torch.musa.device
    assert torch.cuda.current_device is torch.musa.current_device
    assert torch.cuda.synchronize is torch.musa.synchronize
    assert torch.cuda.manual_seed is torch.musa.manual_seed
    assert torch.cuda._lazy_init is vendor_patches._musa_lazy_init
    assert torch.cuda._lazy_call is vendor_patches._musa_lazy_call


def test_apply_patch_returns_without_torch_musa(monkeypatch):
    class _NoMusaBackend:
        def is_available(self):
            return False

    monkeypatch.setattr(musa_module, "MUSABackend", _NoMusaBackend)
    monkeypatch.setattr(transformer_engine, "TE_DEVICE_TYPE", "cuda")
    before = torch.cuda.nvtx.range_push
    vendor_patches.apply_patch()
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
    "geglu",
    "reglu",
    "quantize",
    "bgrad_quantize",
    "group_quantize",
    "bgrad_group_quantize",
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
    if name == "input":
        return torch.zeros(2, 2)
    return _O


def _required_args(method_name):
    sig = inspect.signature(getattr(MUSABackend, method_name))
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
    if MUSABackend is None:
        # Non-MUSA platforms: tests are skipped via pytestmark, so no
        # parametrization is needed (collection must not touch vendor modules).
        return []
    names = []
    for name, member in MUSABackend.__dict__.items():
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


# ---------------------------------------------------------------------------
# Real MUSA kernels supported by the S5000 runtime
# ---------------------------------------------------------------------------


@requires_musa
def test_activation_geglu_missing_te_internal_module():
    """DEFECT GUARD (2026-12-22): the S5000 extension links against the
    pre-v2.17 TE module layout (it imports
    ``transformer_engine.pytorch.tensor._internal``, which no longer exists in
    the v2.17 source tree), so every quantizer/activation kernel that
    takes quantizers raises ModuleNotFoundError on the clean image. Remove this
    test once the extension is rebuilt against the current tensor layout."""
    backend = MUSABackend()
    inp = torch.randn(2, 8, dtype=torch.bfloat16, device="musa")
    with pytest.raises(ModuleNotFoundError, match="tensor._internal"):
        backend.geglu(inp, None)


@requires_musa
def test_extension_utility_versions():
    backend = MUSABackend()
    tex = backend._get_tex()
    assert hasattr(tex, "gelu")
    assert backend.get_cublasLt_version() > 0
    assert backend.get_cudnn_version() >= 0
    # DEFECT (2026-12-22): the MUSA extension exposes `_num_cublas_streams`
    # only, so the wrapper raises AttributeError on the real image.
    with pytest.raises(AttributeError):
        backend.get_num_cublas_streams()


@requires_musa
def test_multi_tensor_scale_real_kernel():
    backend = MUSABackend()
    noop = torch.zeros(1, dtype=torch.int32, device="musa")
    src = torch.full((4, 8), 3.0, device="musa")
    dst = torch.zeros_like(src)
    assert backend.multi_tensor_scale(1024, noop, [[src], [dst]], 2.0) is None
    assert torch.allclose(dst, torch.full_like(src, 6.0))


@requires_musa
def test_multi_tensor_l2norm_real_kernel():
    backend = MUSABackend()
    noop = torch.zeros(1, dtype=torch.int32, device="musa")
    src = torch.ones((4, 8), device="musa")
    norms, per_tensor = backend.multi_tensor_l2norm(1024, noop, [[src]], True)
    assert norms.shape == (1,)
    assert per_tensor.shape == (1,)
    assert torch.allclose(norms, torch.tensor([32.0**0.5], device="musa"), atol=1e-4)
    assert torch.allclose(per_tensor, norms, atol=1e-4)


@requires_musa
def test_multi_tensor_unscale_l2norm_real_kernel():
    backend = MUSABackend()
    noop = torch.zeros(1, dtype=torch.int32, device="musa")
    src = torch.ones((4, 8), device="musa")
    norms, _ = backend.multi_tensor_unscale_l2norm(
        1024, noop, [[src]], torch.tensor(2.0, device="musa"), True
    )
    assert torch.allclose(norms, torch.tensor([2.0 * (32**0.5)], device="musa"), atol=1e-3)


@requires_musa
def test_multi_tensor_adam_real_kernel():
    backend = MUSABackend()
    noop = torch.zeros(1, dtype=torch.int32, device="musa")
    param = torch.ones((4, 8), device="musa")
    grad = torch.full((4, 8), 0.5, device="musa")
    exp_avg = torch.zeros_like(param)
    exp_avg_sq = torch.zeros_like(param)
    backend.multi_tensor_adam(
        1024, noop, [[grad], [param], [exp_avg], [exp_avg_sq]], 1e-3, 0.9, 0.999, 1e-8, 1, 0, 1, 0.0
    )
    assert torch.allclose(param, torch.tensor(0.999), atol=1e-4)
    assert torch.allclose(exp_avg, torch.tensor(0.05), atol=1e-4)
    assert torch.allclose(exp_avg_sq, torch.tensor(0.00025), atol=1e-6)


@requires_musa
def test_multi_tensor_compute_scale_and_scale_inv_real_kernel():
    backend = MUSABackend()
    noop = torch.zeros(1, dtype=torch.int32, device="musa")
    amax = torch.tensor([2.0], device="musa")
    scale = torch.zeros(1, device="musa")
    scale_inv = torch.zeros(1, device="musa")
    backend.multi_tensor_compute_scale_and_scale_inv(
        1024, noop, [[amax], [scale], [scale_inv]], 448.0, False, 1e-12
    )
    assert torch.allclose(scale, torch.tensor([224.0], device="musa"), atol=1e-3)
    assert torch.allclose(scale_inv, torch.tensor([1.0 / 224.0], device="musa"), atol=1e-6)

    amax = torch.tensor([2.0], device="musa")
    backend.multi_tensor_compute_scale_and_scale_inv(
        1024, noop, [[amax], [scale], [scale_inv]], 448.0, True, 1e-12
    )
    # force_pow_2_scales rounds the scale down to a power of two
    assert torch.allclose(scale, torch.tensor([128.0], device="musa"), atol=1e-3)
    assert torch.allclose(scale_inv, torch.tensor([1.0 / 128.0], device="musa"), atol=1e-6)


@requires_musa
def test_fp8_transpose_real_kernel():
    backend = MUSABackend()
    src = torch.randn(4, 8, dtype=torch.bfloat16, device="musa")
    out = backend.fp8_transpose(src, DType.kFloat8E4M3)
    assert tuple(out.shape) == (8, 4)
    assert out.dtype == torch.uint8


@requires_musa
def test_fused_multi_row_padding_real_kernel():
    backend = MUSABackend()
    inp = torch.arange(8, dtype=torch.float32, device="musa").reshape(2, 4)
    out = torch.zeros(4, 4, dtype=torch.float32, device="musa")
    backend.fused_multi_row_padding(inp, out, [2, 2], [3, 3])
    # The kernel only writes the padded rows; untouched rows are not zeroed.
    assert out[:2].tolist() == inp.tolist()


@requires_musa
def test_thd_get_partitioned_indices_real_kernel():
    backend = MUSABackend()
    cu = torch.tensor([0, 8, 12], dtype=torch.int32, device="musa")
    rank0 = backend.thd_get_partitioned_indices(cu, 12, 2, 0)
    rank1 = backend.thd_get_partitioned_indices(cu, 12, 2, 1)
    assert sorted(rank0.tolist() + rank1.tolist()) == list(range(12))
    assert set(rank0.tolist()).isdisjoint(rank1.tolist())


@requires_musa
def test_scaled_softmax_backward_real_kernel():
    backend = MUSABackend()
    x = torch.randn(1, 2, 8, 8, dtype=torch.bfloat16, device="musa")
    out = backend.scaled_softmax_backward(x, torch.randn_like(x), 1.0)
    assert tuple(out.shape) == (1, 2, 8, 8)
    assert out.dtype == x.dtype


@requires_musa
def test_unavailable_wrappers_report_missing_extension_symbols():
    """DEFECT GUARD (2026-12-22): the 2.14 MUSA extension lacks symbols that
    musa.py forwards directly (compute_amax, dropout_fwd, swap_first_dims,
    convert_thd_to_bshd, splits_to_offsets, multi_tensor_quantize,
    split_quantize, ...). Every registered op that maps to them raises
    AttributeError at call time. Remove once the runtime matches the v2.17 ABI."""
    backend = MUSABackend()
    x = torch.empty(2, 4, dtype=torch.bfloat16, device="musa")
    missing = [
        lambda: backend.compute_amax(x, torch.empty(1, device="musa")),
        lambda: backend.dropout_fwd(x, 0.1),
        lambda: backend.swap_first_dims(x, None),
        lambda: backend.splits_to_offsets([2, 2], 4),
        lambda: backend.multi_tensor_quantize([x], []),
        lambda: backend.split_quantize(x, [2], []),
    ]
    for call in missing:
        with pytest.raises(AttributeError):
            call()
