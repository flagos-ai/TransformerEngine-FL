# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the state-management surface of
``TransformerEngineBaseModule`` (transformer_engine/pytorch/module/base.py).

The UserBuffer infrastructure and the FP8 meta-tensor machinery need
distributed/FP8 environments and are out of scope for this batch; these
tests target the module lifecycle every TE module shares: attribute
handling, quantizer-role properties, activation dtype resolution, tensor
parallel group registration, extra-state checkpoint guards, deferred
parameter initialization and the wgrad hook registry.
"""

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch.module.base import TransformerEngineBaseModule


class _MinimalTEModule(TransformerEngineBaseModule):
    """Smallest concrete subclass: only the abstract forward is implemented."""

    def forward(self, x):
        return x


def _make_module():
    return _MinimalTEModule()


# ---------------------------------------------------------------------------
# __init__ / attribute handling
# ---------------------------------------------------------------------------


def test_init_default_state():
    m = _make_module()
    assert m.fp8 is False
    assert m.fp8_calibration is False
    assert m.fp8_meta["fp8_checkpoint"] is False
    assert m.fp8_meta["fp8_group"] is None
    assert m.tp_size == 1
    assert m.sequence_parallel is False
    assert m.activation_dtype is None
    assert m.quantizers == {"scaling_fwd": [], "scaling_bwd": []}
    assert m.wgrad_accumulation_and_reduce_hooks == []
    assert m.output_quantizer_role is None
    assert m.grad_input_quantizer_role is None


def test_init_assigns_default_layer_name():
    m = _make_module()
    assert m.name is not None and m.name.startswith("Layer_")


def test_init_keeps_explicit_name():
    m = _MinimalTEModule(name="my-layer")
    assert m.name == "my-layer"


def test_fast_setattr_bypasses_module_machinery():
    m = _make_module()
    m.fast_setattr("some_flag", 42)
    assert m.__dict__["some_flag"] == 42
    assert m.some_flag == 42
    assert "some_flag" not in m._parameters
    assert "some_flag" not in m._buffers


def test_module_setattr_registers_parameter():
    m = _make_module()
    param = torch.nn.Parameter(torch.zeros(3, 4))
    m.module_setattr("weight", param)
    assert "weight" in dict(m.named_parameters())
    assert m.weight is param


# ---------------------------------------------------------------------------
# quantizer role properties
# ---------------------------------------------------------------------------


def test_output_quantizer_role_set_and_reset_side_effect():
    m = _make_module()
    m.fast_setattr("fp8_meta_tensors_initialized", True)

    m.output_quantizer_role = "role-a"
    assert m.output_quantizer_role == "role-a"
    # Changing the role invalidates the initialized meta tensors.
    assert m.fp8_meta_tensors_initialized is False

    m.output_quantizer_role = "role-b"
    assert m.output_quantizer_role == "role-b"

    # Setting the same value is a no-op (early return).
    before = m.__dict__.get("_output_quantizer_role")
    m.output_quantizer_role = "role-b"
    assert m._output_quantizer_role is before


def test_grad_input_quantizer_role_set_and_reset_side_effect():
    m = _make_module()
    m.fast_setattr("fp8_meta_tensors_initialized", True)

    m.grad_input_quantizer_role = "role-x"
    assert m.grad_input_quantizer_role == "role-x"
    assert m.fp8_meta_tensors_initialized is False


def test_warn_missing_output_quantizer_role_is_quiet_for_builtin_recipes():
    # The warning only fires under custom recipes; with the default
    # (built-in) recipe the method must return without warning.
    m = _make_module()
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m._warn_missing_output_quantizer_role(fp8_output=True, fp8_grad=True)
    assert caught == []


# ---------------------------------------------------------------------------
# set_activation_dtype
# ---------------------------------------------------------------------------


def test_set_activation_dtype_autocast_has_priority():
    # prepare_forward normally presets this attribute; a bare module
    # outside that lifecycle does not have it (hit on vendor platforms).
    m = _make_module()
    m.fast_setattr("allow_different_data_and_param_types", False)
    inp = torch.zeros(2, 2, dtype=torch.float32, device=te_device_type())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if not torch.is_autocast_enabled():
            # This platform's autocast is inert (ascend/enflame, PR #180
            # run 50822872448): the code falls back to the input dtype.
            m.set_activation_dtype(inp)
            assert m.activation_dtype == torch.float32
            return
        # autocast active: it has priority over the input dtype.
        m.set_activation_dtype(inp)
        assert m.activation_dtype == torch.bfloat16


def test_set_activation_dtype_takes_input_dtype():
    m = _make_module()
    # prepare_forward normally sets this attribute before the first
    # forward; a bare module outside that lifecycle does not have it.
    m.fast_setattr("allow_different_data_and_param_types", False)
    inp = torch.zeros(2, 2, dtype=torch.float32, device=te_device_type())
    m.set_activation_dtype(inp)
    assert m.activation_dtype == torch.float32


def test_set_activation_dtype_same_dtype_is_noop():
    m = _make_module()
    m.fast_setattr("allow_different_data_and_param_types", False)
    inp = torch.zeros(2, 2, dtype=torch.float32, device=te_device_type())
    m.set_activation_dtype(inp)
    m.set_activation_dtype(inp)  # early return: param dtype never checked
    assert m.activation_dtype == torch.float32


def test_set_activation_dtype_param_mismatch_raises():
    m = _make_module()
    m.fast_setattr("allow_different_data_and_param_types", False)
    m.module_setattr("weight", torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32)))
    bf16_inp = torch.zeros(2, 2, dtype=torch.bfloat16, device=te_device_type())
    with pytest.raises(TypeError, match="Data types for parameters must match"):
        m.set_activation_dtype(bf16_inp)


def test_set_activation_dtype_param_mismatch_allowed():
    m = _make_module()
    m.fast_setattr("allow_different_data_and_param_types", True)
    m.module_setattr("weight", torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.float32)))
    bf16_inp = torch.zeros(2, 2, dtype=torch.bfloat16, device=te_device_type())
    m.set_activation_dtype(bf16_inp)
    assert m.activation_dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# tensor-parallel group / fsdp
# ---------------------------------------------------------------------------


def test_set_tensor_parallel_group():
    m = _make_module()
    m.set_tensor_parallel_group("fake-group")
    assert m.tp_group == "fake-group"
    assert m.tp_group_initialized is True


def test_is_fsdp2_false_without_fsdp_and_cached():
    m = _make_module()
    # is_fsdp2 is a property: the check runs on attribute access.
    assert m.is_fsdp2 is False
    assert m.__dict__["_is_fsdp2"] is False  # result cached after first check


# ---------------------------------------------------------------------------
# extra state (checkpoint) guards
# ---------------------------------------------------------------------------


def test_get_extra_state_without_fp8_is_empty_tensor():
    m = _make_module()
    state = m.get_extra_state()
    assert state.dtype == torch.uint8
    assert state.numel() == 0


def test_set_extra_state_none_and_empty_are_noops():
    m = _make_module()
    m.set_extra_state(None)  # backwards-compat path
    m.set_extra_state(torch.empty(0, dtype=torch.uint8))
    assert m.fp8_meta["fp8_checkpoint"] is False  # untouched


def test_set_extra_state_unsupported_format_raises():
    m = _make_module()
    with pytest.raises(RuntimeError, match="Unsupported checkpoint format"):
        m.set_extra_state(12345)


# ---------------------------------------------------------------------------
# register_parameter / reset_parameters (deferred init)
# ---------------------------------------------------------------------------


def test_register_parameter_stashes_init_meta_once():
    m = _make_module()

    def init_fn(param):
        param.zero_()

    m.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, 4)), init_fn=init_fn)
    assert m.param_init_meta["weight"].init_fn is init_fn
    assert m.param_init_meta["weight"].get_rng_state_tracker is None

    # FSDP2 re-registration (e.g. to a DTensor) must not reset the stash.
    m.register_parameter("weight", torch.nn.Parameter(torch.zeros(4, 4)))
    assert m.param_init_meta["weight"].init_fn is init_fn


def test_reset_parameters_defer_init_is_early_return():
    m = _make_module()
    meta_param = torch.nn.Parameter(torch.empty(4, 4, device="meta"))
    m.register_parameter("weight", meta_param, init_fn=lambda p: p.zero_())
    m.reset_parameters(defer_init=True)
    # Deferred: the parameter is still on the meta device, untouched.
    assert dict(m.named_parameters())["weight"].device == torch.device("meta")


def test_reset_parameters_materializes_meta_and_runs_init_fn():
    m = _make_module()
    meta_param = torch.nn.Parameter(torch.empty(4, 4, device="meta"))
    m.register_parameter("weight", meta_param, init_fn=lambda p: p.fill_(3.0))
    m.reset_parameters()
    weight = dict(m.named_parameters())["weight"]
    assert weight.device.type == te_device_type()  # materialized off the meta device
    assert torch.equal(weight.detach(), torch.full((4, 4), 3.0, device=weight.device))


# ---------------------------------------------------------------------------
# wgrad hook registry
# ---------------------------------------------------------------------------


def test_wgrad_hooks_registry_and_trigger():
    m = _make_module()
    calls = []
    m.register_wgrad_accumulation_and_reduce_hooks(lambda: calls.append(1))
    m.register_wgrad_accumulation_and_reduce_hooks(lambda: calls.append(2))
    assert len(m.wgrad_accumulation_and_reduce_hooks) == 2

    m._trigger_wgrad_accumulation_and_reduce_hooks()
    assert calls == [1, 2]


def test_need_backward_dw_false_without_wgrad_store():
    m = _make_module()
    assert m.wgrad_store is None
    assert m.need_backward_dw() is False
