# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/quantization.py.

These tests cover the pure-logic quantization framework surface:
QuantizerRole string representation, recipe dtype/format/max-value
resolution, alignment sizes, availability checks (A100 has no FP8
execution), and the global state manager's key helpers.
"""

import pytest
import torch

from transformer_engine.pytorch.quantization import (
    FP8GlobalStateManager,
    QuantizerRole,
    get_align_size_for_quantization,
    get_fp8_max,
    get_fp8_te_dtype,
    get_fp8_torch_dtype,
    is_fp8_available,
    is_mxfp8_available,
    is_nvfp4_available,
)
from transformer_engine.common.recipe import DelayedScaling, Float8CurrentScaling, Format


# ---------------------------------------------------------------------------
# QuantizerRole
# ---------------------------------------------------------------------------


def test_quantizer_role_str_all_fields():
    role = QuantizerRole(module_type="linear", tensor_type="input", name="fc1")
    s = str(role)
    assert "module_type=linear" in s
    assert "tensor_type=input" in s
    assert "name=fc1" in s
    assert "|" in s


def test_quantizer_role_str_empty():
    assert str(QuantizerRole()) == "QuantizerRole()"


def test_quantizer_role_str_partial():
    s = str(QuantizerRole(module_type="dpa"))
    assert "module_type=dpa" in s
    assert "tensor_type" not in s


def test_quantizer_role_defaults():
    role = QuantizerRole()
    assert role.module_type == ""
    assert role.tensor_type == ""
    assert role.name == ""


# ---------------------------------------------------------------------------
# Recipe dtype / format / max-value resolution
# ---------------------------------------------------------------------------


def test_get_fp8_torch_dtype_e4m3():
    recipe = DelayedScaling(fp8_format=Format.E4M3)
    assert get_fp8_torch_dtype(recipe, fprop_tensor=True) == torch.float8_e4m3fn
    assert get_fp8_torch_dtype(recipe, fprop_tensor=False) == torch.float8_e4m3fn


def test_get_fp8_torch_dtype_hybrid_fwd_e4m3():
    recipe = DelayedScaling(fp8_format=Format.HYBRID)
    assert get_fp8_torch_dtype(recipe, fprop_tensor=True) == torch.float8_e4m3fn


def test_get_fp8_torch_dtype_hybrid_bwd_e5m2():
    recipe = DelayedScaling(fp8_format=Format.HYBRID)
    assert get_fp8_torch_dtype(recipe, fprop_tensor=False) == torch.float8_e5m2


def test_get_fp8_te_dtype_e4m3():
    from transformer_engine.pytorch.constants import DType

    recipe = DelayedScaling(fp8_format=Format.E4M3)
    assert get_fp8_te_dtype(recipe, fprop_tensor=True) == DType.kFloat8E4M3


def test_get_fp8_te_dtype_hybrid_bwd_e5m2():
    from transformer_engine.pytorch.constants import DType

    recipe = DelayedScaling(fp8_format=Format.HYBRID)
    assert get_fp8_te_dtype(recipe, fprop_tensor=False) == DType.kFloat8E5M2


def test_get_fp8_max_e4m3():
    recipe = DelayedScaling(fp8_format=Format.E4M3)
    max_val = get_fp8_max(recipe, fprop_tensor=True)
    assert max_val > 0  # E4M3 max is ~448


def test_get_fp8_max_hybrid_bwd_e5m2():
    recipe = DelayedScaling(fp8_format=Format.HYBRID)
    max_val = get_fp8_max(recipe, fprop_tensor=False)
    assert max_val > 0  # E5M2 max is ~57344


# ---------------------------------------------------------------------------
# Alignment sizes
# ---------------------------------------------------------------------------


def test_align_size_delayed_scaling():
    recipe = DelayedScaling()
    assert get_align_size_for_quantization(recipe) == 16


def test_align_size_current_scaling():
    recipe = Float8CurrentScaling()
    assert get_align_size_for_quantization(recipe) == 16


# ---------------------------------------------------------------------------
# Availability checks (A100: no FP8 execution)
# ---------------------------------------------------------------------------


def test_is_fp8_available_no_reason():
    result = is_fp8_available()
    assert isinstance(result, bool)


def test_is_fp8_available_with_reason():
    available, reason = is_fp8_available(return_reason=True)
    assert isinstance(available, bool)
    assert isinstance(reason, str)
    # Some platforms (hygon, PR #180) report available=True with an empty
    # reason string; only unavailable results must carry a reason.
    assert available or len(reason) > 0


def test_is_mxfp8_available_with_reason():
    available, reason = is_mxfp8_available(return_reason=True)
    assert isinstance(available, bool)
    assert isinstance(reason, str)


def test_is_nvfp4_available_with_reason():
    available, reason = is_nvfp4_available(return_reason=True)
    assert isinstance(available, bool)
    assert isinstance(reason, str)


# ---------------------------------------------------------------------------
# FP8GlobalStateManager key helpers
# ---------------------------------------------------------------------------


def test_global_state_manager_meta_tensor_key_fwd():
    assert FP8GlobalStateManager.get_meta_tensor_key(forward=True) == "scaling_fwd"


def test_global_state_manager_meta_tensor_key_bwd():
    assert FP8GlobalStateManager.get_meta_tensor_key(forward=False) == "scaling_bwd"


def test_global_state_manager_fwd_bwd_key():
    assert FP8GlobalStateManager.get_fwd_bwd_key(forward=True) == "forward"
    assert FP8GlobalStateManager.get_fwd_bwd_key(forward=False) == "backward"
