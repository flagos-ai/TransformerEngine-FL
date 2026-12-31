# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the utility surface of
transformer_engine/pytorch/ops/fused/grouped_mlp.py.

The fused grouped-MLP kernels (the _GroupedMLP_CuTeGEMMBase class and
its subclasses) need expert routing and grouped GEMM infrastructure.
These tests cover the pure-logic helpers: version checks, dimension
validation, activation predicates and environment-gated flags.
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine.pytorch.ops.fused.grouped_mlp import (
    _cudnn_frontend_geglu_runtime_params,
    _cudnn_frontend_supports_grouped_gemm_srelu,
    _cudnn_frontend_version_at_least,
    _cudnn_frontend_version_supported,
    _nvidia_cudnn_frontend_supports_wgrad,
    _use_tmem_post_rht_amax,
    is_glu_activation,
    validate_grouped_mlp_dims,
)
from transformer_engine.pytorch.ops import (
    ScaledClampedQGeGLU,
    ScaledSwiGLU,
    SwiGLU,
    ReLU,
    SReLU,
)


# ---------------------------------------------------------------------------
# cuDNN frontend version checks
# ---------------------------------------------------------------------------


def test_cudnn_frontend_version_at_least_returns_bool():
    result = _cudnn_frontend_version_at_least("1.0.0")
    assert isinstance(result, bool)


def test_cudnn_frontend_version_at_least_high_threshold():
    # A very high version requirement should be False (or True if the
    # package is missing entirely, in which case it returns False).
    result = _cudnn_frontend_version_at_least("99.0.0")
    assert result is False


def test_cudnn_frontend_version_supported():
    result = _cudnn_frontend_version_supported()
    assert isinstance(result, bool)


def test_cudnn_frontend_geglu_runtime_params():
    result = _cudnn_frontend_geglu_runtime_params()
    assert isinstance(result, bool)


def test_cudnn_frontend_supports_grouped_gemm_srelu():
    result = _cudnn_frontend_supports_grouped_gemm_srelu()
    assert isinstance(result, bool)


def test_nvidia_cudnn_frontend_supports_wgrad():
    result = _nvidia_cudnn_frontend_supports_wgrad()
    assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# Environment-gated flags
# ---------------------------------------------------------------------------


def test_use_tmem_post_rht_amax_default(monkeypatch):
    _use_tmem_post_rht_amax.cache_clear()  # lru_cache bypass
    monkeypatch.delenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP_FC1_GLU_RHT_AMAX_TMEM", raising=False)
    assert _use_tmem_post_rht_amax() is False


def test_use_tmem_post_rht_amax_enabled(monkeypatch):
    _use_tmem_post_rht_amax.cache_clear()  # lru_cache bypass
    monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP_FC1_GLU_RHT_AMAX_TMEM", "1")
    assert _use_tmem_post_rht_amax() is True


# ---------------------------------------------------------------------------
# is_glu_activation
# ---------------------------------------------------------------------------


def test_is_glu_activation_swiglu():
    assert is_glu_activation(ScaledSwiGLU()) is True


def test_is_glu_activation_clamped_qgeglu():
    assert is_glu_activation(ScaledClampedQGeGLU()) is True


def test_is_glu_activation_plain_swiglu_not_supported():
    """Plain SwiGLU is not a ScaledSwiGLU; the fused path rejects it."""
    assert is_glu_activation(SwiGLU()) is False


def test_is_glu_activation_relu():
    assert is_glu_activation(ReLU()) is False


def test_is_glu_activation_srelu():
    assert is_glu_activation(SReLU()) is False


# ---------------------------------------------------------------------------
# validate_grouped_mlp_dims
# ---------------------------------------------------------------------------


def _fc1(num_groups, in_features, out_features):
    return SimpleNamespace(
        num_groups=num_groups, in_features=in_features, out_features=out_features
    )


def _fc2(num_groups, in_features, out_features):
    return SimpleNamespace(
        num_groups=num_groups, in_features=in_features, out_features=out_features
    )


def test_validate_dims_swiglu_valid():
    """FC1 out = 2 * FC2 in, GLU with 32-wide interleaving."""
    act = ScaledSwiGLU(glu_interleave_size=32)
    fc1 = _fc1(4, 128, 256)  # 2 * 128 = 256
    fc2 = _fc2(4, 128, 64)
    validate_grouped_mlp_dims(fc1, act, fc2)  # no raise


def test_validate_dims_fc1_indivisible_raises():
    fc1 = _fc1(4, 65, 256)  # 65 % 64 != 0
    fc2 = _fc2(4, 128, 64)
    act = ScaledSwiGLU(glu_interleave_size=32)
    with pytest.raises(ValueError, match="Unsupported dims for FC1"):
        validate_grouped_mlp_dims(fc1, act, fc2)


def test_validate_dims_fc2_indivisible_raises():
    fc1 = _fc1(4, 128, 256)
    fc2 = _fc2(4, 65, 64)  # 65 % 64 != 0
    act = ScaledSwiGLU(glu_interleave_size=32)
    with pytest.raises(ValueError, match="Unsupported dims for FC2"):
        validate_grouped_mlp_dims(fc1, act, fc2)


def test_validate_dims_wrong_fc1_out_features_raises():
    fc1 = _fc1(4, 128, 192)  # GLU requires 2 * 128 = 256, not 192
    fc2 = _fc2(4, 128, 64)
    act = ScaledSwiGLU(glu_interleave_size=32)
    with pytest.raises(ValueError, match="do not match"):
        validate_grouped_mlp_dims(fc1, act, fc2)


def test_validate_dims_group_mismatch_raises():
    fc1 = _fc1(4, 128, 256)
    fc2 = _fc2(8, 128, 64)  # 8 groups != 4 groups
    act = ScaledSwiGLU(glu_interleave_size=32)
    with pytest.raises(ValueError, match="do not match"):
        validate_grouped_mlp_dims(fc1, act, fc2)


def test_validate_dims_wrong_interleave_size_raises():
    fc1 = _fc1(4, 128, 256)
    fc2 = _fc2(4, 128, 64)
    act = ScaledSwiGLU(glu_interleave_size=16)  # fused kernel requires 32
    with pytest.raises(ValueError, match="32-wide GLU interleaving"):
        validate_grouped_mlp_dims(fc1, act, fc2)


def test_validate_dims_unsupported_activation_raises():
    fc1 = _fc1(4, 128, 256)
    fc2 = _fc2(4, 128, 64)
    with pytest.raises(TypeError, match="Unsupported grouped MLP activation"):
        validate_grouped_mlp_dims(fc1, ReLU(), fc2)
