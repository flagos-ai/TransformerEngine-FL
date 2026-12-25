# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the CUDA vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/cuda/).

CUDABackend wraps the compiled transformer_engine_torch (tex) bindings
behind the FL plugin interface. Most methods are thin forwarders; these
tests cover the initialization and availability paths, a representative
set of activation-function wrappers running real CUDA kernels, the
attention-backend adapter, and the register_ops structure.

CUDA-platform only: skip on every other backend (ascend/enflame/...
expose their devices through CUDA-compatibility layers, so
torch.cuda.is_available() alone is not sufficient — verify the device
is a genuine NVIDIA CUDA device instead).
"""

import pytest
import torch

_cuda_ok = False
try:
    _cuda_ok = (
        torch.cuda.is_available()
        and torch.cuda.device_count() > 0
        and "nvidia" in torch.cuda.get_device_name(0).lower()
    )
except Exception:
    _cuda_ok = False

pytestmark = pytest.mark.skipif(
    not _cuda_ok, reason="CUDA vendor backend tests require a genuine NVIDIA CUDA device"
)

import transformer_engine.plugin.core.backends.vendor.cuda.register_ops as cuda_register
from transformer_engine.plugin.core.backends.vendor.cuda.cuda import CUDABackend


# ---------------------------------------------------------------------------
# CUDABackend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_check_available():
    assert CUDABackend.check_available() is True


def test_backend_instantiation():
    backend = CUDABackend()
    assert backend.is_available() is True


def test_backend_get_tex():
    backend = CUDABackend()
    tex = backend._get_tex()
    assert tex is not None
    assert hasattr(tex, "glu")  # tex exposes the activation bindings


# ---------------------------------------------------------------------------
# Activation function wrappers (real CUDA kernels)
# ---------------------------------------------------------------------------


def _bf16(rows, cols=64):
    return torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")


_backend = CUDABackend()


def test_activation_glu():
    inp = _bf16(2, 128)
    out = _backend.glu(inp, None)
    assert out.shape[-1] == inp.shape[-1] // 2
    assert out.dtype == inp.dtype


def test_activation_gelu():
    inp = _bf16(4, 64)
    out = _backend.gelu(inp, None)
    assert out.shape == inp.shape


def test_activation_swiglu():
    inp = _bf16(2, 128)
    out = _backend.swiglu(inp, None)
    assert out.shape[-1] == inp.shape[-1] // 2


def test_activation_relu():
    inp = _bf16(4, 64)
    out = _backend.relu(inp, None)
    assert out.shape == inp.shape


def test_activation_silu():
    inp = _bf16(4, 64)
    out = _backend.silu(inp, None)
    assert out.shape == inp.shape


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
    assert cls is not None  # flash_attn is installed in the CI image


# ---------------------------------------------------------------------------
# register_ops structure
# ---------------------------------------------------------------------------


def test_register_ops_counts():
    """The CUDA backend registers a substantial op set."""
    # Count OpImpl entries by counting the op_name= occurrences.
    import inspect

    src = inspect.getsource(cuda_register)
    count = src.count("op_name=")
    assert count >= 140  # 140 registered ops at the time of writing


def test_register_ops_contains_core_operations():
    """Spot-check that critical ops are in the registration source."""
    import inspect

    src = inspect.getsource(cuda_register)
    for op in [
        "quantize",
        "dequantize",
        "generic_gemm",
        "layernorm_fwd",
        "layernorm_bwd",
        "rmsnorm_fwd",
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


def test_register_ops_contains_v2_17_ops():
    """The two ops that PR #105's 3c2a9e2 explicitly registered are present."""
    import inspect

    src = inspect.getsource(cuda_register)
    assert "get_grouped_gemm_setup_workspace_size" in src
    assert "create_empty_quantized_tensor" in src


# NOTE (2026-12-15 defect report): 13 v2.17 ops (splits_to_offsets_multi,
# copy_data_ptrs_to_device, bulk_allocate, group_dequantize, newton_schulz,
# etc.) are bound in cuda.py but missing from register_ops.py. Tracked in the
# defect report handed to TE-FL backend maintainers; once the registration
# fix lands, this comment can be removed and the ops spot-checked here.
