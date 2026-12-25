# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the non-distributed FP8/state surface of
``TransformerEngineBaseModule`` (transformer_engine/pytorch/module/base.py).

These tests exercise the parts of base.py that are not covered by
``test_module_base.py``: extra-state checkpoint save/load (including TE 1.x
compatibility), FP8 meta-tensor lifecycle across all built-in recipes,
``init_fp8_metadata`` calibration branches, ``grad_output_preprocess``
non-FP8 / FP8 / debug paths, ``reset_parameters`` RNG-tracker and
primary-FP8-weight paths, ``quantize_weight`` workspace caching, Userbuffers
``initialize_ub`` validation and single-rank (gloo) setup, and weight/recipe
correspondence checks.

Single-GPU tests use a 1-rank gloo process group where distributed state is
required; no NCCL or multi-GPU setup is needed.
"""

import tempfile
import warnings

import pytest
import torch

from transformer_engine import te_device_type


# FP8-quantizer paths in this file assume the CUDA vendor backend semantics;
# on other platforms the quantizer/op contract differs (metax: no
# Float8CurrentScalingQuantizer.scale, DType enum cast, UB naming).
def _cuda_only_platform():
    try:
        return (
            torch.cuda.is_available()
            and torch.cuda.device_count() > 0
            and "nvidia" in torch.cuda.get_device_name(0).lower()
        )
    except Exception:
        return False


_cuda_only = pytest.mark.skipif(
    not _cuda_only_platform(),
    reason="FP8 quantizer state semantics assume the CUDA vendor backend",
)


# ---------------------------------------------------------------------------
# Device-op capability guards
#
# base.py's initialize_ub() calls tex.device_supports_multicast(), which not
# every vendor backend registers (hygon/musa/ascend/iluvatar/kunlunxin/ppu/
# enflame: AttributeError), and NVFP4 quantizers cannot be constructed on
# backends whose torch lacks the bit-shift ops used for the RHT sign mask
# (ascend, kunlunxin).  Probe once and skip the affected cases.
# ---------------------------------------------------------------------------


def _device_supports_multicast_available():
    try:
        import transformer_engine_torch as tex

        return hasattr(tex, "device_supports_multicast")
    except Exception:
        return False


def _nvfp4_available():
    try:
        from transformer_engine.pytorch.constants import DType as _DType
        from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

        NVFP4Quantizer(fp4_dtype=_DType.kFloat4E2M1)
        return True
    except Exception:
        return False


_has_multicast_op = _device_supports_multicast_available()
_has_nvfp4 = _nvfp4_available()

_skip_no_multicast_op = pytest.mark.skipif(
    not _has_multicast_op,
    reason="tex.device_supports_multicast is not available on this backend",
)
_skip_no_nvfp4 = pytest.mark.skipif(
    not _has_nvfp4,
    reason="NVFP4 quantizer construction is not supported on this backend",
)


import transformer_engine.pytorch as te
from transformer_engine.common import recipe
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.module.base import (
    TransformerEngineBaseModule,
    UserBufferQuantizationMode,
    _is_weight_workspace_valid,
    destroy_ub,
    fill_userbuffers_buffer_for_all_gather,
    get_dummy_wgrad,
    get_ub,
    initialize_ub,
    is_ub_initialized,
    quantize_weight,
    using_cublasmp_backend,
)
from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer


class _MinimalTEModule(TransformerEngineBaseModule):
    def forward(self, x):
        return x


def _fp8_linear(amax_history_len=4):
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    lin.fp8_meta["num_gemms"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lin.init_fp8_meta_tensors(recipe.DelayedScaling(amax_history_len=amax_history_len))
    return lin


# ---------------------------------------------------------------------------
# get_extra_state / set_extra_state
# ---------------------------------------------------------------------------


def test_extra_state_delayed_roundtrip():
    lin = _fp8_linear(amax_history_len=4)
    lin.fp8_meta["recipe"] = recipe.DelayedScaling(amax_history_len=4)
    lin.fp8_meta["fp8_checkpoint"] = True
    with torch.no_grad():
        lin.fp8_meta["scaling_fwd"].scale.fill_(2.0)
        lin.fp8_meta["scaling_fwd"].amax_history.fill_(7.0)
        lin.fp8_meta["scaling_bwd"].scale.fill_(3.0)
        lin.fp8_meta["scaling_bwd"].amax_history.fill_(6.0)

    state = lin.get_extra_state()
    assert state.dtype == torch.uint8 and state.numel() > 0

    target = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    target.fp8_meta["num_gemms"] = 1
    target.set_extra_state(state)
    assert torch.allclose(
        target.fp8_meta["scaling_fwd"].scale,
        torch.full_like(target.fp8_meta["scaling_fwd"].scale, 2.0),
    )
    assert torch.allclose(
        target.fp8_meta["scaling_fwd"].amax_history,
        torch.full_like(target.fp8_meta["scaling_fwd"].amax_history, 7.0),
    )
    assert torch.allclose(
        target.fp8_meta["scaling_bwd"].scale,
        torch.full_like(target.fp8_meta["scaling_bwd"].scale, 3.0),
    )
    assert torch.allclose(
        target.fp8_meta["scaling_bwd"].amax_history,
        torch.full_like(target.fp8_meta["scaling_bwd"].amax_history, 6.0),
    )


def test_extra_state_te1_compatibility_state():
    import pickle

    lin = _fp8_linear(amax_history_len=1024)
    legacy = {
        "scale_fwd": torch.ones(3),
        "amax_history_fwd": torch.zeros(1024, 3),
        "scale_bwd": torch.ones(2),
        "amax_history_bwd": torch.zeros(1024, 2),
        "extra_fp8_variables": {"fp8_checkpoint": True, "num_gemms": 1},
        "scale_inv_fwd": torch.ones(3),
    }
    state = torch.frombuffer(bytearray(pickle.dumps(legacy)), dtype=torch.uint8)
    target = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    target.fp8_meta["num_gemms"] = 1
    target.set_extra_state(state)
    # TE 1.x state has no recipe: delayed scaling is restored and the legacy
    # scale_inv entry is dropped from fp8_meta.
    assert isinstance(target.fp8_meta["recipe"], recipe.DelayedScaling)
    assert "scale_inv_fwd" not in target.fp8_meta
    assert target.fp8_meta["scaling_fwd"].amax_history.shape == (1024, 3)
    assert target.fp8_meta["scaling_bwd"].amax_history.shape == (1024, 2)


def test_load_state_dict_restores_fp8_extra_state_for_primary_weights():
    lin = _fp8_linear(amax_history_len=4)
    lin.fp8_meta["recipe"] = recipe.DelayedScaling(amax_history_len=4)
    lin.fp8_meta["fp8_checkpoint"] = True
    with torch.no_grad():
        lin.fp8_meta["scaling_fwd"].amax_history.fill_(3.0)
    state = lin.get_extra_state()

    target = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    target.fp8_meta["num_gemms"] = 1
    target.primary_weights_in_fp8 = True
    sd = target.state_dict()
    sd["_extra_state"] = state
    target.load_state_dict(sd, strict=False)
    assert torch.allclose(
        target.fp8_meta["scaling_fwd"].amax_history,
        torch.full_like(target.fp8_meta["scaling_fwd"].amax_history, 3.0),
    )


# ---------------------------------------------------------------------------
# FP8 meta-tensor lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rec,state_cls",
    [
        (recipe.DelayedScaling(), "DelayedScalingRecipeState"),
        (recipe.Float8CurrentScaling(), "Float8CurrentScalingRecipeState"),
        (recipe.MXFP8BlockScaling(), "MXFP8BlockScalingRecipeState"),
        (recipe.Float8BlockScaling(), "Float8BlockScalingRecipeState"),
        (recipe.NVFP4BlockScaling(), "NVFP4BlockScalingRecipeState"),
    ],
)
def test_init_fp8_meta_tensors_recipe_state_types(rec, state_cls):
    if state_cls == "NVFP4BlockScalingRecipeState" and not _has_nvfp4:
        pytest.skip("NVFP4 quantizer construction is not supported on this backend")
    m = _MinimalTEModule()
    m.fp8_meta["num_gemms"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.init_fp8_meta_tensors(rec)
        # Re-initializing with the same recipe takes the early-return path.
        m.set_meta_tensor(True, rec)
        m.set_meta_tensor(False, rec)
    assert type(m.fp8_meta["scaling_fwd"]).__name__ == state_cls
    assert len(m.quantizers["scaling_fwd"]) == 3
    assert len(m.quantizers["scaling_bwd"]) == 2


def test_meta_tensor_save_restore_and_amax_history_resize():
    lin = _fp8_linear(amax_history_len=4)
    saved = lin.get_fp8_meta_tensors()
    assert set(saved.keys()) == {"scaling_fwd", "scaling_bwd"}
    assert len(saved["scaling_fwd"]) == 2

    with torch.no_grad():
        lin.fp8_meta["scaling_fwd"].amax_history.fill_(5.0)
    lin.reset_fp8_meta_tensors(saved)
    assert lin.fp8_meta["scaling_fwd"].amax_history.abs().max().item() == 0.0

    # Shrink then grow the delayed scaling history window.
    lin.adjust_amax_history_length(2)
    assert lin.fp8_meta["scaling_fwd"].amax_history.shape[0] == 2
    lin.adjust_amax_history_length(8)
    assert lin.fp8_meta["scaling_fwd"].amax_history.shape[0] == 8
    # Same length is a no-op.
    lin.adjust_amax_history_length(8)
    assert lin.fp8_meta["scaling_fwd"].amax_history.shape[0] == 8
    # Resetting with no snapshot restores identity scale / zero history.
    lin.reset_fp8_meta_tensors()
    assert torch.allclose(
        lin.fp8_meta["scaling_fwd"].scale,
        torch.ones_like(lin.fp8_meta["scaling_fwd"].scale),
    )
    assert lin.fp8_meta["scaling_fwd"].amax_history.abs().max().item() == 0.0


def test_reset_fp8_meta_tensors_missing_key_error():
    lin = _fp8_linear(amax_history_len=4)
    with pytest.raises(TypeError):
        lin.reset_fp8_meta_tensors({"scaling_fwd": None})


def test_get_fp8_meta_tensors_without_meta_returns_none():
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    assert lin.get_fp8_meta_tensors() is None


def test_set_meta_tensor_rebuilds_state_when_recipe_changes():
    lin = _fp8_linear(amax_history_len=4)
    lin.fast_setattr("fp8_meta_tensors_initialized", True)
    # Same delayed recipe: adjusts the history length in place.
    lin.set_meta_tensor(True, recipe.DelayedScaling(amax_history_len=8))
    assert lin.fp8_meta["scaling_fwd"].amax_history.shape[0] == 8
    # Different recipe family: state is rebuilt to the new recipe state type.
    lin.set_meta_tensor(True, recipe.Float8CurrentScaling())
    assert type(lin.fp8_meta["scaling_fwd"]).__name__ == "Float8CurrentScalingRecipeState"
    lin.set_meta_tensor(False, recipe.Float8CurrentScaling())
    assert type(lin.fp8_meta["scaling_bwd"]).__name__ == "Float8CurrentScalingRecipeState"
    # A stale initialized flag with an existing state rebuilds and inherits.
    lin.fast_setattr("fp8_meta_tensors_initialized", False)
    lin.set_meta_tensor(True, recipe.DelayedScaling(amax_history_len=4))
    assert type(lin.fp8_meta["scaling_fwd"]).__name__ == "DelayedScalingRecipeState"


def test_init_fp8_metadata_disabled_and_calibrating_paths():
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    lin.fp8_meta["num_gemms"] = 1
    lin.init_fp8_metadata(num_gemms=1)
    assert (lin.fp8, lin.fp8_calibration, lin.fp8_initialized) == (False, False, False)
    assert lin.fp8_meta["fp8_checkpoint"] is False

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with te.autocast(
            enabled=False, calibrating=True, recipe=recipe.DelayedScaling(amax_history_len=4)
        ):
            lin.init_fp8_metadata(num_gemms=1)
            lin.init_fp8_metadata(num_gemms=1)  # early return: same recipe
        with te.autocast(enabled=False, calibrating=True, recipe=recipe.MXFP8BlockScaling()):
            lin.init_fp8_metadata(num_gemms=1)
    assert lin.fp8 is False and lin.fp8_calibration is True
    assert lin.fp8_meta["fp8_checkpoint"] is True
    assert type(lin.fp8_meta["scaling_bwd"]).__name__ == "MXFP8BlockScalingRecipeState"
    assert any("Recipe type changed" in str(w.message) for w in caught)


# ---------------------------------------------------------------------------
# grad_output_preprocess
# ---------------------------------------------------------------------------


class _BwdCtx:
    sequence_parallel = False
    fp8 = False
    backward_override = None
    debug = False
    ub_overlap_ag = False
    use_bias = False
    tp_group = None


def test_grad_output_preprocess_non_fp8():
    ctx = _BwdCtx()
    go = torch.randn(2, 4, 16, device=te_device_type())
    out, bias = TransformerEngineBaseModule.grad_output_preprocess(ctx, go, False, None)
    assert out.shape == (8, 16)
    assert bias is None


@_cuda_only
def test_grad_output_preprocess_fp8_paths():
    q = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    go = torch.randn(2, 4, 16, device=te_device_type())

    ctx = _BwdCtx()
    ctx.fp8 = True
    out, bias = TransformerEngineBaseModule.grad_output_preprocess(ctx, go, False, q)
    assert type(out).__name__ == "Float8Tensor" and bias is None

    ctx_bias = _BwdCtx()
    ctx_bias.fp8 = True
    ctx_bias.use_bias = True
    out_b, bias_b = TransformerEngineBaseModule.grad_output_preprocess(ctx_bias, go, False, q)
    assert type(out_b).__name__ == "Float8Tensor"
    expected_bias = go.reshape(-1, go.shape[-1]).sum(dim=0)
    assert torch.allclose(bias_b.float(), expected_bias, rtol=1e-2, atol=1e-2)

    ctx_debug = _BwdCtx()
    ctx_debug.debug = True
    ctx_debug.use_bias = True
    out_d, bias_d = TransformerEngineBaseModule.grad_output_preprocess(ctx_debug, go, False, q)
    assert type(out_d).__name__ == "Float8Tensor"
    assert torch.allclose(bias_d.float(), expected_bias, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# reset_parameters / weight quantizers / recipe checks
# ---------------------------------------------------------------------------


def test_reset_parameters_with_rng_state_tracker():
    import contextlib

    class _Tracker:
        def __init__(self):
            self.calls = []

        @contextlib.contextmanager
        def fork(self, *args):
            self.calls.append(args)
            yield

    tracker = _Tracker()
    m = _MinimalTEModule()
    m.fast_setattr("rng_tracker_name", None)
    m.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(4, 4), requires_grad=False),
        init_fn=lambda p: p.fill_(1.0),
        get_rng_state_tracker=lambda: tracker,
    )
    m.reset_parameters()
    assert tracker.calls == [()]

    m2 = _MinimalTEModule()
    m2.fast_setattr("rng_tracker_name", "model-parallel-rng")
    m2.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(4, 4), requires_grad=False),
        init_fn=lambda p: p.fill_(2.0),
        get_rng_state_tracker=lambda: tracker,
    )
    m2.reset_parameters()
    assert tracker.calls[-1] == ("model-parallel-rng",)


@_cuda_only
def test_reset_parameters_primary_fp8_high_precision_init_val():
    m = _MinimalTEModule()
    m.fp8_meta["num_gemms"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.init_fp8_meta_tensors(recipe.DelayedScaling())
    m.primary_weights_in_fp8 = True
    m.preserve_high_precision_init_val = True
    m.quantizers["scaling_fwd"][0] = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    m.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(8, 16, device="meta"), requires_grad=False),
        init_fn=lambda p: p.fill_(2.0),
        fp8_meta_index=0,
    )
    m.reset_parameters()
    weight = m.weight
    assert type(weight).__name__ == "Float8Tensor"
    hp = weight.get_high_precision_init_val()
    assert hp is not None and hp.shape == (8, 16)
    weight.clear_high_precision_init_val()
    assert weight.get_high_precision_init_val() is None


def test_reset_parameters_primary_fp8_missing_quantizer_raises():
    m = _MinimalTEModule()
    m.primary_weights_in_fp8 = True
    m.quantizers["scaling_fwd"] = [None]
    m.register_parameter(
        "weight",
        torch.nn.Parameter(torch.empty(4, 4), requires_grad=False),
        init_fn=lambda p: p.fill_(1.0),
        fp8_meta_index=0,
    )
    with pytest.raises(RuntimeError, match="Weight quantizer has not been initialized"):
        m.reset_parameters()


@_cuda_only
def test_update_weight_quantizers_ok_and_mismatch():
    m = _MinimalTEModule()
    q = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    q.set_usage(rowwise=True, columnwise=True)
    m.module_setattr("weight", q(torch.randn(16, 32, device=te_device_type())))
    m._get_weight_tensors = lambda: [m.weight]
    m._get_weight_quantizers = lambda: [q]
    m._update_weight_quantizers()
    assert type(m.weight).__name__ == "Float8Tensor"

    bad = _MinimalTEModule()
    bad._get_weight_tensors = lambda: [
        torch.zeros(4, 4, device=te_device_type()),
        torch.zeros(4, 4, device=te_device_type()),
    ]
    bad._get_weight_quantizers = lambda: [q]
    with pytest.raises(ValueError, match="Number of weight tensors"):
        bad._update_weight_quantizers()


def test_base_weight_helpers_raise_not_implemented():
    m = _MinimalTEModule()
    with pytest.raises(NotImplementedError, match="_get_weight_tensors"):
        m._get_weight_tensors()
    with pytest.raises(NotImplementedError, match="_get_weight_quantizers"):
        m._get_weight_quantizers()


@_cuda_only
def test_check_weight_tensor_recipe_correspondence():
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    q = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    q.set_usage(rowwise=True, columnwise=True)
    wt = q(torch.randn(16, 16, device=te_device_type()))
    lin.module_setattr("weight", torch.nn.Parameter(wt, requires_grad=False))
    lin.weight_names = ["weight"]
    lin.fp8 = True
    lin.primary_weights_in_fp8 = True
    lin.fp8_meta["recipe"] = recipe.MXFP8BlockScaling()
    with pytest.raises(RuntimeError, match="Recipe mismatch"):
        lin._check_weight_tensor_recipe_correspondence()
    lin.fp8_meta["recipe"] = recipe.Float8CurrentScaling()
    lin._check_weight_tensor_recipe_correspondence()
    lin.fp8 = False
    lin._check_weight_tensor_recipe_correspondence()


def test_missing_output_quantizer_role_warnings_for_custom_recipe():
    from transformer_engine.common.recipe import CustomRecipe
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    m = _MinimalTEModule()
    rec = CustomRecipe(qfactory=lambda role: None)
    old = FP8GlobalStateManager.quantization_state.fp8_recipe
    FP8GlobalStateManager.quantization_state.fp8_recipe = rec
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m._warn_missing_output_quantizer_role(fp8_output=True, fp8_grad=False)
            assert len(caught) == 1
            m._warn_missing_output_quantizer_role(fp8_output=False, fp8_grad=True)
            assert len(caught) == 2
        assert m.no_debug_features_active([]) is True
    finally:
        FP8GlobalStateManager.quantization_state.fp8_recipe = old


# ---------------------------------------------------------------------------
# quantize_weight and workspace validity
# ---------------------------------------------------------------------------


@_cuda_only
def test_quantize_weight_cache_hit_miss_and_update_flags():
    q = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    q.set_usage(rowwise=True, columnwise=False)
    wt = torch.randn(48, 64, device=te_device_type())
    out, ws = quantize_weight(tensor=wt, quantizer=q, cache=True)
    assert ws is out
    # Cache hit updates in place and returns the same workspace.
    out2, ws2 = quantize_weight(tensor=wt * 2, quantizer=q, workspace=out)
    assert out2 is out and ws2 is None
    # update_workspace=False leaves values untouched.
    out3, _ = quantize_weight(tensor=wt, quantizer=q, workspace=out, update_workspace=False)
    assert out3 is out
    # skip_update_flag forces an update.
    flag = torch.tensor([1.0], device=te_device_type())
    out4, _ = quantize_weight(
        tensor=wt, quantizer=q, workspace=out, update_workspace=False, skip_update_flag=flag
    )
    assert out4 is out

    # Already-quantized tensor passes through.
    ft = q(torch.randn(16, 32, device=te_device_type()))
    out5, ws5 = quantize_weight(tensor=ft, quantizer=q, cache=False)
    assert out5 is ft and ws5 is None

    # Missing tensor/quantizer raises.
    with pytest.raises(ValueError, match="tensor and quantizer kwargs"):
        quantize_weight(tensor=None, quantizer=q)
    with pytest.raises(ValueError, match="tensor and quantizer kwargs"):
        quantize_weight(tensor=wt, quantizer=None)

    # A row-only workspace is invalid for a quantizer that requires a
    # columnwise transpose (when non-TN GEMMs are unsupported).
    from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import (
        Float8TensorStorage,
    )

    ws_row_only = Float8TensorStorage(
        data=torch.zeros(16, 32, dtype=torch.uint8, device=te_device_type()),
        fp8_scale_inv=torch.ones(1, device=te_device_type()),
        fp8_dtype=DType.kFloat8E4M3,
        fake_dtype=torch.float32,
        quantizer=q,
    )
    q_col = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    q_col.set_usage(rowwise=True, columnwise=True)
    assert _is_weight_workspace_valid(ws_row_only, q_col) is False
    q_row = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    q_row.set_usage(rowwise=True, columnwise=False)
    assert _is_weight_workspace_valid(ws_row_only, q_row) is True


@_skip_no_nvfp4
def test_is_weight_workspace_valid_storage_variants():
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer
    from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
    from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage

    mxq = MXFP8Quantizer(fp8_dtype=DType.kFloat8E4M3)
    mxq.rowwise_usage = True
    mxq.columnwise_usage = False
    ws_mx = MXFP8TensorStorage(
        rowwise_data=torch.zeros(16, 32, dtype=torch.uint8, device=te_device_type()),
        rowwise_scale_inv=torch.zeros(16, 1, device=te_device_type()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=DType.kFloat8E4M3,
        quantizer=mxq,
        with_gemm_swizzled_scales=False,
    )
    assert _is_weight_workspace_valid(ws_mx, mxq) is True
    mxq.rowwise_usage = False
    mxq.columnwise_usage = True
    assert _is_weight_workspace_valid(ws_mx, mxq) is False

    nvq = NVFP4Quantizer(fp4_dtype=DType.kFloat4E2M1)
    nvq.rowwise_usage = True
    nvq.columnwise_usage = False
    ws_nv = NVFP4TensorStorage(
        rowwise_data=torch.zeros(16, 32, dtype=torch.uint8, device=te_device_type()),
        rowwise_scale_inv=torch.zeros(16, 2, device=te_device_type()),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp4_dtype=DType.kFloat4E2M1,
        quantizer=nvq,
        with_gemm_swizzled_scales=False,
        amax_rowwise=None,
        amax_columnwise=None,
    )
    assert _is_weight_workspace_valid(ws_nv, nvq) is True
    nvq.rowwise_usage = False
    nvq.columnwise_usage = True
    assert _is_weight_workspace_valid(ws_nv, nvq) is False


# ---------------------------------------------------------------------------
# prepare_forward / end_forward / get_dummy_wgrad
# ---------------------------------------------------------------------------


def test_prepare_forward_ctx_tp_checks_and_recompute_phase():
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32, device=te_device_type())
    x = torch.randn(4, 16, device=te_device_type())
    with lin.prepare_forward_ctx(x) as inp:
        assert inp.shape == (4, 16)
    lin.end_forward()

    tp_lin = te.Linear(
        16, 16, bias=False, params_dtype=torch.float32, tp_size=2, device=te_device_type()
    )
    tp_lin.fast_setattr("tp_group_initialized", False)
    with pytest.raises(RuntimeError, match="Tensor parallel group not initialized"):
        tp_lin.prepare_forward(x)
    tp_lin.set_tensor_parallel_group(None)
    assert tp_lin.prepare_forward(x).shape == (4, 16)

    import transformer_engine.pytorch.module.base as base_mod

    m = _MinimalTEModule()
    m.fp8 = True
    m.fp8_meta["recipe"] = recipe.DelayedScaling()
    old = base_mod.in_fp8_activation_recompute_phase
    base_mod.in_fp8_activation_recompute_phase = lambda: True
    try:
        with pytest.raises(KeyError):
            m.prepare_forward(torch.randn(4, 4, device=te_device_type()))
    finally:
        base_mod.in_fp8_activation_recompute_phase = old


def test_get_dummy_wgrad_caches_and_zeroes():
    d = get_dummy_wgrad([4, 8], torch.float32)
    assert d.shape == (4, 8) and d.dtype == torch.float32
    assert get_dummy_wgrad([4, 8], torch.float32).data_ptr() == d.data_ptr()
    zeroed = get_dummy_wgrad([4, 8], torch.float32, zero=True)
    assert zeroed.abs().sum().item() == 0.0


# ---------------------------------------------------------------------------
# Userbuffers: validation, single-rank gloo setup, buffer fill
# ---------------------------------------------------------------------------


@_skip_no_multicast_op
def test_initialize_ub_validation_errors(monkeypatch):
    monkeypatch.setenv("UB_SKIPMC", "1")
    destroy_ub()
    with pytest.raises(TypeError, match="quantization_modes must be a list"):
        initialize_ub([16, 32], 1, quantization_modes="fp8")
    with pytest.raises(TypeError, match="list of UserBufferQuantizationMode"):
        initialize_ub([16, 32], 1, quantization_modes=["fp8"])
    with pytest.raises(ValueError, match="Number of ub_cfgs settings"):
        initialize_ub(
            [16, 32],
            1,
            quantization_modes=[UserBufferQuantizationMode.FP8],
            ub_cfgs=[{}, {}],
        )
    with pytest.raises(RuntimeError, match="torch.distributed must be initialized"):
        initialize_ub([16, 32], 1)
    destroy_ub()
    assert is_ub_initialized() is False
    with pytest.raises(RuntimeError, match="UB manager is not initialized"):
        get_ub("qkv_fprop", False)


@pytest.fixture
def single_rank_gloo(monkeypatch):
    """1-rank gloo process group so Userbuffers bootstrap can run."""
    import torch.distributed as dist

    monkeypatch.setenv("UB_SKIPMC", "1")
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group("gloo", init_method=f"file://{tmp}/init", rank=0, world_size=1)
        try:
            destroy_ub()
            yield
        finally:
            destroy_ub()
            dist.destroy_process_group()


@_cuda_only
def test_initialize_ub_single_rank_config_paths(single_rank_gloo):
    import warnings

    with pytest.raises(ValueError, match="Invalid torch.distributed backend"):
        initialize_ub([16, 32], 1, bootstrap_backend="bogus")
    destroy_ub()

    # Default configuration creates communicators for all standard layers.
    initialize_ub([16, 32], 1, bootstrap_backend="gloo")
    assert is_ub_initialized() is True
    assert using_cublasmp_backend() is False
    comm = get_ub("qkv_fprop", False)
    assert type(comm).__name__ == "CommOverlapP2P"
    with pytest.raises(KeyError):
        get_ub("missing_layer", False)
    # Unquantized fill populates the shared buffer and its local shard.
    local = torch.randn(16, 32, device=te_device_type(), dtype=torch.bfloat16)
    global_t, local_t = fill_userbuffers_buffer_for_all_gather(comm, local, None, None)
    assert global_t.shape == (16, 32) and local_t.shape == (16, 32)
    assert torch.allclose(global_t, local)
    # FP8 quantizer against a non-FP8 Userbuffers buffer is rejected.
    q = Float8CurrentScalingQuantizer(
        fp8_dtype=DType.kFloat8E4M3, device=torch.device(te_device_type())
    )
    with pytest.raises(RuntimeError, match="not initialized with FP8 buffers"):
        fill_userbuffers_buffer_for_all_gather(comm, local, q, None)
    destroy_ub()

    # User configuration for a dgrad non-bulk overlap reroutes wgrad and
    # moves the dgrad layer into the requested method.
    initialize_ub(
        [16, 32],
        1,
        bootstrap_backend="gloo",
        ub_cfgs={
            "qkv_dgrad": {"method": "ring_exchange", "num_sm": 1, "cga_size": 1, "num_splits": 1}
        },
    )
    destroy_ub()

    # Conflict: a matching wgrad layer may not stay configured when its dgrad
    # overlap uses a non-bulk method.
    with pytest.raises(ValueError, match="Cannot specify user UB config"):
        initialize_ub(
            [16, 32],
            1,
            bootstrap_backend="gloo",
            ub_cfgs={
                "qkv_dgrad": {"method": "ring_exchange"},
                "qkv_wgrad": {"method": "bulk"},
            },
        )
    destroy_ub()

    # Atomic GEMM is FP8-only; non-FP8 quantization mode raises.
    with pytest.raises(ValueError, match="Atomic GEMM overlap supported only for FP8"):
        initialize_ub(
            [16, 32],
            1,
            bootstrap_backend="gloo",
            ub_cfgs={"qkv_fprop": {"atomic_gemm": True}},
        )
    destroy_ub()

    # Pipeline overlap is rejected for an AllGather layer.
    with pytest.raises(ValueError, match="pipeline.*not supported for AllGather"):
        initialize_ub(
            [16, 32],
            1,
            bootstrap_backend="gloo",
            ub_cfgs={"qkv_fprop": {"method": "pipeline", "is_reduce_scatter": False}},
        )
    destroy_ub()

    # Atomic GEMM on a bulk overlap falls back to non-atomic with a warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        initialize_ub(
            [16, 32],
            1,
            bootstrap_backend="gloo",
            quantization_modes=[UserBufferQuantizationMode.FP8],
            ub_cfgs={"qkv_dgrad": {"atomic_gemm": True, "method": "bulk"}},
        )
    assert any("atomic GEMM not is supported" in str(w.message) for w in caught)
    destroy_ub()

    # External GEMM layers require the ring_exchange method from their partner.
    with pytest.raises(ValueError, match="external.*overlap method is specified"):
        initialize_ub(
            [16, 32],
            1,
            bootstrap_backend="gloo",
            ub_cfgs={"proj_wgrad": {"method": "bulk"}},
        )
    destroy_ub()
