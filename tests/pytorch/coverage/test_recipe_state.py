# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the pure-Python recipe-state machinery in
transformer_engine/pytorch/quantization.py.

Covers RecipeState.create dispatch across recipes, QuantizerRole length
validation, _slot_role / _slot_tensor_type resolution and positional
fallback, role-list handling in DelayedScalingRecipeState, and
inherit_state_from buffer rebinding. These paths do not require FP8
execution and run on any CUDA device.
"""

import pytest
import torch

from transformer_engine import te_device_type

from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8BlockScaling,
    Float8CurrentScaling,
    MXFP8BlockScaling,
    NVFP4BlockScaling,
)
from transformer_engine.pytorch.quantization import (
    QuantizerRole,
    RecipeState,
)
from transformer_engine.pytorch.quantization import (
    DelayedScalingRecipeState,
    Float8BlockScalingRecipeState,
    Float8CurrentScalingRecipeState,
    CustomRecipeState,
    MXFP8BlockScalingRecipeState,
    NVFP4BlockScalingRecipeState,
)


ROLES_FWD = [
    QuantizerRole(tensor_type="input", module_type="linear"),
    QuantizerRole(tensor_type="weight", module_type="linear"),
    QuantizerRole(tensor_type="output", module_type="linear"),
    QuantizerRole(tensor_type="grad_output", module_type="linear"),
]


# ---------------------------------------------------------------------------
# RecipeState.create dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recipe,cls",
    [
        (DelayedScaling(), DelayedScalingRecipeState),
        (Float8CurrentScaling(), Float8CurrentScalingRecipeState),
        (Float8BlockScaling(), Float8BlockScalingRecipeState),
        (MXFP8BlockScaling(), MXFP8BlockScalingRecipeState),
        (NVFP4BlockScaling(), NVFP4BlockScalingRecipeState),
    ],
)
def test_recipe_state_create_dispatch(recipe, cls):
    st = RecipeState.create(recipe, mode="forward", num_quantizers=1, device=te_device_type())
    assert type(st) is cls
    assert st.mode == "forward"
    assert st.num_quantizers == 1


def test_recipe_state_create_backward_mode():
    st = RecipeState.create(
        DelayedScaling(), mode="backward", num_quantizers=2, device=te_device_type()
    )
    assert st.mode == "backward"
    assert st.num_quantizers == 2


def test_recipe_state_create_unknown_recipe_rejected():
    class FakeRecipe:
        def delayed(self):
            return False

        def mxfp8(self):
            return False

        def float8_current_scaling(self):
            return False

        def float8_block_scaling(self):
            return False

        def nvfp4(self):
            return False

        def custom(self):
            return False

    with pytest.raises(ValueError, match="not supported"):
        RecipeState.create(FakeRecipe(), mode="forward", device=te_device_type())


# ---------------------------------------------------------------------------
# roles validation
# ---------------------------------------------------------------------------


def test_recipe_state_roles_length_mismatch_rejected():
    roles = ROLES_FWD[:2]
    with pytest.raises(ValueError, match="roles to match num_quantizers"):
        RecipeState.create(
            DelayedScaling(), mode="forward", num_quantizers=4, device=te_device_type(), roles=roles
        )


def test_recipe_state_roles_none_ok():
    st = RecipeState.create(
        DelayedScaling(), mode="forward", num_quantizers=3, device=te_device_type()
    )
    assert st.roles is None


# ---------------------------------------------------------------------------
# _slot_role / _slot_tensor_type resolution
# ---------------------------------------------------------------------------


def test_slot_role_returns_provided_role():
    st = RecipeState.create(
        DelayedScaling(),
        mode="forward",
        num_quantizers=2,
        device=te_device_type(),
        roles=ROLES_FWD[:2],
    )
    r = st._slot_role(0)
    assert r.tensor_type == "input"
    assert r.module_type == "linear"


def test_slot_role_falls_back_to_bare_default():
    """Missing roles list (or None slot) yields a bare QuantizerRole."""
    st = RecipeState.create(
        DelayedScaling(), mode="forward", num_quantizers=1, device=te_device_type()
    )
    r = st._slot_role(0)
    assert isinstance(r, QuantizerRole)
    assert r.tensor_type == ""


def test_slot_tensor_type_positional_fallback_forward():
    st = RecipeState.create(
        DelayedScaling(), mode="forward", num_quantizers=1, device=te_device_type()
    )
    # no roles -> positional defaults (forward): input, weight, output;
    # idx wraps modulo len (idx 3 -> input again)
    assert st._slot_tensor_type(0) == "input"
    assert st._slot_tensor_type(1) == "weight"
    assert st._slot_tensor_type(2) == "output"
    assert st._slot_tensor_type(3) == "input"  # 3 % len((input,weight,output)) == 0


def test_slot_tensor_type_positional_fallback_backward():
    st = RecipeState.create(
        DelayedScaling(), mode="backward", num_quantizers=1, device=te_device_type()
    )
    assert st._slot_tensor_type(0) == "grad_output"
    assert st._slot_tensor_type(1) == "grad_input"


def test_slot_tensor_type_non_canonical_falls_back():
    """A role carrying a non-canonical tensor_type (e.g. DPA 'qkv') falls
    back to the positional default rather than passing it through."""
    role = QuantizerRole(tensor_type="qkv")
    st = RecipeState.create(
        DelayedScaling(), mode="forward", num_quantizers=1, device=te_device_type(), roles=[role]
    )
    assert st._slot_tensor_type(0) == "input"  # positional fallback


def test_slot_tensor_type_canonical_role_used():
    role = QuantizerRole(tensor_type="weight")
    st = RecipeState.create(
        DelayedScaling(), mode="forward", num_quantizers=1, device=te_device_type(), roles=[role]
    )
    assert st._slot_tensor_type(0) == "weight"


# ---------------------------------------------------------------------------
# DelayedScalingRecipeState buffers
# ---------------------------------------------------------------------------


def test_delayed_state_buffer_shapes():
    recipe = DelayedScaling()
    st = DelayedScalingRecipeState(
        recipe, mode="forward", num_quantizers=4, device=te_device_type(), roles=ROLES_FWD
    )
    assert st.scale.shape == (4,)
    assert st.amax_history.shape == (recipe.amax_history_len, 4)
    assert st.dtype is not None


def test_delayed_state_make_quantizers():
    recipe = DelayedScaling()
    st = DelayedScalingRecipeState(
        recipe, mode="forward", num_quantizers=2, device=te_device_type()
    )
    qs = st.make_quantizers()
    assert len(qs) == 2
    assert all(q is not None for q in qs)


# ---------------------------------------------------------------------------
# inherit_state_from
# ---------------------------------------------------------------------------


def test_inherit_state_rejects_different_class():
    a = DelayedScalingRecipeState(
        DelayedScaling(), mode="forward", num_quantizers=1, device=te_device_type()
    )
    b = Float8CurrentScalingRecipeState(
        Float8CurrentScaling(), mode="forward", num_quantizers=1, device=te_device_type()
    )
    assert a.inherit_state_from(b) is False


def test_inherit_state_rejects_mismatched_shapes():
    r = DelayedScaling()
    a = DelayedScalingRecipeState(r, mode="forward", num_quantizers=2, device=te_device_type())
    b = DelayedScalingRecipeState(r, mode="forward", num_quantizers=4, device=te_device_type())
    assert a.inherit_state_from(b) is False


def test_inherit_state_rebinds_buffers():
    r = DelayedScaling()
    a = DelayedScalingRecipeState(r, mode="forward", num_quantizers=2, device=te_device_type())
    b = DelayedScalingRecipeState(r, mode="forward", num_quantizers=2, device=te_device_type())
    scale_before = b.scale
    assert a.inherit_state_from(b) is True
    # buffers are rebound (same objects), not copied
    assert a.scale is scale_before
