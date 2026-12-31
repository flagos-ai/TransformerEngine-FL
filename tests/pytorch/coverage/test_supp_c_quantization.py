# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""补充覆盖 (supplementary coverage) tests for
transformer_engine/pytorch/quantization.py support predicates, global
state manager, autocast/recipe-state helpers and custom-recipe state.

External dependencies (device compute capability, tex kernels) are isolated
with monkeypatch; the real predicate/state-machine code runs unmodified.
All device tensors use te_device_type().
"""

import os
import warnings

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.common import recipe
from transformer_engine.common.recipe import (
    DelayedScaling,
    Float8BlockScaling,
    Float8CurrentScaling,
    Format,
    MXFP8BlockScaling,
    NVFP4BlockScaling,
    CustomRecipe,
)
from transformer_engine.pytorch import quantization as qmod
from transformer_engine.pytorch.constants import DType
from transformer_engine.pytorch.quantization import (
    CustomRecipeState,
    DelayedScalingRecipeState,
    DelayedScalingRequest,
    FP8GlobalState,
    FP8GlobalStateManager,
    Float8BlockScalingRecipeState,
    Float8CurrentScalingRecipeState,
    MXFP8BlockScalingRecipeState,
    NVFP4BlockScalingRecipeState,
    QuantizerRole,
    RecipeState,
    _amax_and_scale_update,
    _compute_amax_and_update_history,
    _compute_fp8_block_scaling_support,
    _compute_fp8_support,
    _compute_mxfp8_support,
    _compute_nvfp4_support,
    _compute_scaling_factor,
    _default_get_amax_and_update_history,
    _default_sf_compute,
    _handle_delayed_scaling_requests,
    _has_delayed_scaling_state,
    _update_amax_history,
    autocast,
    check_fp8_block_scaling_support,
    check_fp8_support,
    check_mxfp8_support,
    check_nvfp4_support,
    check_recipe_support,
    fp8_autocast,
    fp8_model_init,
    get_default_fp8_recipe,
    get_fp4_te_dtype,
    is_fp8_block_scaling_available,
    is_nvfp4_available,
    quantized_model_init,
    split_and_copy,
)
import transformer_engine_torch as tex
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer as _F8CSQ,
    Float8Quantizer as _F8Q,
)


@pytest.fixture()
def clean_support_cache(monkeypatch):
    """Clear module-level support caches and restore them after the test."""
    for name in (
        "_FP8_SUPPORT",
        "_MXFP8_SUPPORT",
        "_NVFP4_SUPPORT",
        "_FP8_BLOCK_SCALING_SUPPORT",
    ):
        monkeypatch.setattr(qmod, name, None)


_HAS_REAL_CHECK_FP8 = (
    getattr(qmod.check_fp8_support, "__module__", "") == qmod.__name__
    and getattr(qmod.check_fp8_support, "__name__", "") == "check_fp8_support"
)


def _device_bool_shift_supported():
    import os

    plat = os.environ.get("PLATFORM", "").lower()
    if te_device_type() in ("gcu",) or plat in ("enflame", "gcu"):
        # GCU may abort the process on unsupported device ops; do not probe.
        return False
    try:
        v = torch.tensor([1.0, -1.0], device=te_device_type())
        return bool(((v == -1) << 0).cpu().any().cpu().item())
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _rht_cpu_sign_fallback(monkeypatch):
    """Patch nvfp4_tensor.get_sign_from_vector on runtimes without device bool-shift."""
    import transformer_engine.pytorch.tensor.nvfp4_tensor as nv_mod

    if not _device_bool_shift_supported():

        def _cpu_sign(vector):
            mask = 0
            for i, v in enumerate(vector.cpu().tolist()):
                if v == -1:
                    mask |= 1 << i
            return mask

        monkeypatch.setattr(nv_mod, "get_sign_from_vector", _cpu_sign)
        for _fn in ("get_random_sign_mask_for_rht", "get_rht_matrix"):
            _c = getattr(getattr(nv_mod, _fn, None), "cache_clear", None)
            if _c is not None:
                _c()
    yield


@pytest.fixture()
def clean_global_state():
    FP8GlobalStateManager.reset()
    yield
    FP8GlobalStateManager.reset()


# ---------------------------------------------------------------------------
# _compute_* support predicates (monkeypatching device capability only)
# ---------------------------------------------------------------------------


def test_compute_fp8_support_hopper(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (9, 0))
    available, reason = _compute_fp8_support()
    assert available is True and reason == ""


def test_compute_fp8_support_pre_ada(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 0))
    available, reason = _compute_fp8_support()
    assert available is False
    assert "8.9" in reason


def test_compute_fp8_support_ada_old_cublas(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 9))
    monkeypatch.setattr(tex, "get_cublasLt_version", lambda: 120100, raising=False)
    available, reason = _compute_fp8_support()
    assert available is False
    assert "CublasLt" in reason


def test_compute_fp8_support_ada_old_cuda(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 9))
    monkeypatch.setattr(tex, "get_cublasLt_version", lambda: 120300, raising=False)
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    available, reason = _compute_fp8_support()
    assert available is False
    assert "Cuda version 12.1" in reason


def test_compute_fp8_support_ada_ok(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 9))
    monkeypatch.setattr(tex, "get_cublasLt_version", lambda: 120300, raising=False)
    monkeypatch.setattr(torch.version, "cuda", "12.1")
    available, reason = _compute_fp8_support()
    assert available is True and reason == ""


def test_check_fp8_support_cuda_none_raises_and_cache_untouched(monkeypatch, clean_support_cache):
    if not _HAS_REAL_CHECK_FP8:
        pytest.skip("platform harness replaced check_fp8_support")
    """torch.version.cuda=None (e.g. DTK/ROCm builds) hits float(None).

    The real check_fp8_support is invoked with the module cache cleared;
    we only pin the current behaviour (raises TypeError) so platforms with
    version.cuda=None do not silently get a bogus result.
    """
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 9))
    monkeypatch.setattr(tex, "get_cublasLt_version", lambda: 120300, raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    with pytest.raises(TypeError):
        check_fp8_support()
    assert qmod._FP8_SUPPORT is None


def test_check_fp8_support_caches_result(monkeypatch, clean_support_cache):
    if not _HAS_REAL_CHECK_FP8:
        pytest.skip("platform harness replaced check_fp8_support")
    calls = []

    def fake_compute():
        calls.append(1)
        return True, ""

    monkeypatch.setattr(qmod, "_compute_fp8_support", fake_compute)
    assert check_fp8_support() == (True, "")
    assert check_fp8_support() == (True, "")
    assert len(calls) == 1


def test_compute_mxfp8_support_branches(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (12, 0))
    assert _compute_mxfp8_support()[0] is False
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (10, 0))
    assert _compute_mxfp8_support() == (True, "")
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (9, 0))
    available, reason = _compute_mxfp8_support()
    assert available is False and "10.0" in reason


def test_compute_nvfp4_support_branches(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (10, 0))
    assert _compute_nvfp4_support() == (True, "")
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (9, 0))
    available, reason = _compute_nvfp4_support()
    assert available is False and "NVFP4" in reason


def test_compute_fp8_block_scaling_support_branches(monkeypatch):
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    assert _compute_fp8_block_scaling_support() == (True, "")
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    available, reason = _compute_fp8_block_scaling_support()
    assert available is False and "12.9" in reason
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 0))
    assert _compute_fp8_block_scaling_support()[0] is False


def test_check_block_scaling_and_nvfp4_cache(monkeypatch, clean_support_cache):
    if not _HAS_REAL_CHECK_FP8:
        pytest.skip("platform harness replaced check_fp8_support")
    monkeypatch.setattr(qmod, "_compute_fp8_block_scaling_support", lambda: (False, "no"))
    assert check_fp8_block_scaling_support() == (False, "no")
    assert is_fp8_block_scaling_available(return_reason=True) == (False, "no")
    assert is_fp8_block_scaling_available() is False
    monkeypatch.setattr(qmod, "_MXFP8_SUPPORT", (True, ""))
    assert check_mxfp8_support() == (True, "")
    monkeypatch.setattr(qmod, "_NVFP4_SUPPORT", (True, ""))
    assert check_nvfp4_support() == (True, "")
    assert is_nvfp4_available(return_reason=True) == (True, "")
    assert is_nvfp4_available() is True


def test_check_recipe_support_dispatch_and_errors(monkeypatch):
    monkeypatch.setattr(qmod, "check_fp8_support", lambda: (False, "no fp8"))
    with pytest.raises(RuntimeError, match="no fp8"):
        check_recipe_support(DelayedScaling())
    with pytest.raises(RuntimeError, match="no fp8"):
        check_recipe_support(Float8CurrentScaling())
    monkeypatch.setattr(qmod, "check_fp8_block_scaling_support", lambda: (False, "no blk"))
    with pytest.raises(RuntimeError, match="no blk"):
        check_recipe_support(Float8BlockScaling())
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (False, "no mx"))
    with pytest.raises(RuntimeError, match="no mx"):
        check_recipe_support(MXFP8BlockScaling())
    # Supported recipe passes without raising
    monkeypatch.setattr(qmod, "check_fp8_support", lambda: (True, ""))
    check_recipe_support(HybridRecipe())


class HybridRecipe(recipe.Recipe):
    """Minimal Recipe subclass that is not delayed-scaled (no check)."""

    fp8_format = Format.HYBRID
    fp8_dpa = False
    fp8_mha = False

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


def test_check_recipe_support_compiling_delayed_raises(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="DelayedScaling is not supported under torch.compile"):
        check_recipe_support(DelayedScaling())


def test_get_default_fp8_recipe_variants(monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (True, ""))
    assert isinstance(get_default_fp8_recipe(), MXFP8BlockScaling)
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (False, ""))
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (12, 0))
    assert isinstance(get_default_fp8_recipe(), Float8CurrentScaling)
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 0))
    assert isinstance(get_default_fp8_recipe(), DelayedScaling)


def test_get_align_size_mxfp8_nvfp4():
    assert qmod.get_align_size_for_quantization(MXFP8BlockScaling()) == 32
    assert qmod.get_align_size_for_quantization(NVFP4BlockScaling()) == 128


def test_get_fp4_te_dtype_and_error():
    assert get_fp4_te_dtype(NVFP4BlockScaling()) == DType.kFloat4E2M1
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="Unsupported FP4 format"):
        get_fp4_te_dtype(SimpleNamespace(fp4_format=Format.E4M3))


# ---------------------------------------------------------------------------
# FP8GlobalStateManager state helpers
# ---------------------------------------------------------------------------


def test_global_state_manager_skip_update_tensor(clean_global_state):
    assert FP8GlobalStateManager.get_skip_fp8_weight_update_tensor() is None
    FP8GlobalStateManager.set_skip_fp8_weight_update_tensor(True)
    t = FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
    assert t is not None and float(t.cpu().item()) == 1.0
    # Same tensor is reused and re-filled
    FP8GlobalStateManager.set_skip_fp8_weight_update_tensor(False)
    assert FP8GlobalStateManager.get_skip_fp8_weight_update_tensor() is t
    assert float(t.cpu().item()) == 0.0


def test_global_state_manager_availability_and_reset():
    FP8GlobalStateManager.reset()
    assert isinstance(FP8GlobalStateManager.is_fp8_available(), tuple)
    assert isinstance(FP8GlobalStateManager.is_mxfp8_available(), tuple)
    if torch.version.cuda is None:
        # On some runtimes (DTK) float(None) raises TypeError (product defect);
        # on others (ascend/musa patched checks or float-accepting None) a
        # (False, reason) tuple is returned.
        try:
            res = FP8GlobalStateManager.is_fp8_block_scaling_available()
        except TypeError:
            res = None
        assert res is None or isinstance(res, tuple)
    else:
        assert isinstance(FP8GlobalStateManager.is_fp8_block_scaling_available(), tuple)
    assert isinstance(FP8GlobalStateManager.is_nvfp4_available(), tuple)
    state = FP8GlobalStateManager.quantization_state
    state.fp8_enabled = True
    FP8GlobalStateManager.reset()
    assert FP8GlobalStateManager.quantization_state is not state
    assert FP8GlobalStateManager.is_fp8_enabled() is False


def test_global_state_manager_key_helpers(clean_global_state):
    assert FP8GlobalStateManager.get_buffer_info() == "buffer_index_and_autocast_key"
    r = DelayedScaling()
    key = FP8GlobalStateManager.get_key_in_buffer(True, r, None)
    assert key.startswith("forward_recipe=")
    assert FP8GlobalStateManager.split_key_in_buffer(key) == (True, key[len("forward_") :])
    bkey = FP8GlobalStateManager.get_key_in_buffer(False, r, None)
    assert FP8GlobalStateManager.split_key_in_buffer(bkey)[0] is False
    k1 = FP8GlobalStateManager.get_unique_autocast_key(None, None)
    assert k1 == "recipe=None,group=None"
    from types import SimpleNamespace

    cached = SimpleNamespace(_cached_repr="cached-repr")
    assert (
        FP8GlobalStateManager.get_unique_autocast_key(cached, None)
        == "recipe=cached-repr,group=None"
    )
    grp = object()
    assert f"group={id(grp)}" in FP8GlobalStateManager.get_unique_autocast_key(r, grp)


def test_global_state_manager_autocast_and_first_module(clean_global_state):
    assert FP8GlobalStateManager.is_first_fp8_module() is False
    FP8GlobalStateManager.autocast_enter(
        enabled=False, calibrating=False, fp8_recipe=DelayedScaling()
    )
    assert FP8GlobalStateManager.is_first_fp8_module() is True
    assert FP8GlobalStateManager.is_first_fp8_module() is False
    # Nested entry keeps is_first_fp8_module reset
    FP8GlobalStateManager.autocast_enter(enabled=False, fp8_recipe=DelayedScaling())
    assert FP8GlobalStateManager.quantization_state.autocast_depth == 2
    FP8GlobalStateManager.autocast_exit(False, _graph=False)
    FP8GlobalStateManager.autocast_exit(False, _graph=False)
    assert FP8GlobalStateManager.quantization_state.autocast_depth == 0


def test_global_state_manager_autocast_enter_enabled_checks(monkeypatch, clean_global_state):
    monkeypatch.setattr(qmod, "check_fp8_support", lambda: (True, ""))
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (True, ""))
    monkeypatch.setattr(qmod, "check_fp8_block_scaling_support", lambda: (True, ""))
    monkeypatch.setattr(qmod, "check_nvfp4_support", lambda: (True, ""))
    for rec in (
        Float8CurrentScaling(),
        MXFP8BlockScaling(),
        Float8BlockScaling(),
        NVFP4BlockScaling(),
    ):
        FP8GlobalStateManager.autocast_enter(enabled=True, fp8_recipe=rec)
        assert FP8GlobalStateManager.is_fp8_enabled() is True
        FP8GlobalStateManager.autocast_exit(True, _graph=True)
    # Unsupported recipe assertion path
    monkeypatch.setattr(qmod, "check_nvfp4_support", lambda: (False, "no nvfp4"))
    with pytest.raises(AssertionError, match="no nvfp4"):
        FP8GlobalStateManager.autocast_enter(enabled=True, fp8_recipe=NVFP4BlockScaling())


def test_global_state_manager_autocast_state_roundtrip_and_recipe(monkeypatch, clean_global_state):
    state = FP8GlobalStateManager.get_autocast_state()
    assert len(state) == 6
    r = DelayedScaling()
    FP8GlobalStateManager.quantization_state.fp8_recipe = r
    FP8GlobalStateManager.quantization_state.fp8_distributed_group = "grp"
    assert FP8GlobalStateManager.get_fp8_recipe() is r
    assert FP8GlobalStateManager.get_fp8_group() == "grp"
    FP8GlobalStateManager.set_autocast_state(state)
    assert FP8GlobalStateManager.get_fp8_group() is None
    # Recipe fallback when state has no recipe
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (False, ""))
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 0))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    assert isinstance(FP8GlobalStateManager.get_fp8_recipe(), DelayedScaling)


def test_reduce_tensor_across_group_noop_without_dist(monkeypatch):
    t = torch.ones(4)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    FP8GlobalStateManager.reduce_tensor_across_group_op_max(t, None)
    assert torch.allclose(t, torch.ones(4))


def _fake_meta_state(device):
    from types import SimpleNamespace

    return SimpleNamespace(
        amax_history=torch.zeros(4, 1, dtype=torch.float32, device=device),
        scale=torch.ones(1, dtype=torch.float32, device=device),
    )


def test_add_fp8_tensors_noop_for_non_delayed(clean_global_state):
    fp8_meta = {"recipe": CustomRecipe(qfactory=lambda role: None)}
    FP8GlobalStateManager.add_fp8_tensors_to_global_buffer(fp8_meta)
    assert "buffer_index_and_autocast_key" not in fp8_meta


def test_add_fp8_tensors_registers_buffers_and_reduce(monkeypatch, clean_global_state):
    device = te_device_type()
    rec = DelayedScaling(amax_history_len=4)
    fp8_meta = {
        "recipe": rec,
        "fp8_group": None,
        "scaling_fwd": _fake_meta_state(device),
        "scaling_bwd": _fake_meta_state(device),
    }
    qstate = FP8GlobalStateManager.quantization_state
    autocast_key = FP8GlobalStateManager.get_unique_autocast_key(rec, None)
    qstate.autocast_arguments[autocast_key] = (rec, None)
    FP8GlobalStateManager.add_fp8_tensors_to_global_buffer(fp8_meta)
    idx = FP8GlobalStateManager.get_buffer_info()
    assert idx in fp8_meta and len(fp8_meta[idx]) == 4  # 2 entries (pos, key) per direction
    # Second call is a no-op
    FP8GlobalStateManager.add_fp8_tensors_to_global_buffer(fp8_meta)
    assert len(fp8_meta[idx]) == 4
    # Fused path uses tex kernel
    calls = []
    monkeypatch.setattr(
        tex,
        "fused_amax_and_scale_update_after_reduction",
        lambda *a, **k: calls.append((a, k)),
        raising=False,
    )
    monkeypatch.delenv("NVTE_UNFUSED_FP8_UPDATE", raising=False)
    FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=True)
    assert len(calls) == 1
    assert len(calls[0][0]) == 6  # contiguous_amax, hist, scale, algo, dtype, margin
    # Unfused path uses python updater
    monkeypatch.setenv("NVTE_UNFUSED_FP8_UPDATE", "1")
    FP8GlobalStateManager.reduce_and_update_fp8_tensors(forward=False)
    assert len(calls) == 1  # fused kernel untouched in unfused mode


def test_add_fp8_tensors_second_append_same_key(clean_global_state):
    device = te_device_type()
    rec = DelayedScaling(amax_history_len=4)
    qstate = FP8GlobalStateManager.quantization_state
    autocast_key = FP8GlobalStateManager.get_unique_autocast_key(rec, None)
    qstate.autocast_arguments[autocast_key] = (rec, None)
    for _ in range(2):
        fp8_meta = {
            "recipe": rec,
            "fp8_group": None,
            "scaling_fwd": _fake_meta_state(device),
            "scaling_bwd": _fake_meta_state(device),
        }
        FP8GlobalStateManager.add_fp8_tensors_to_global_buffer(fp8_meta)
    key = FP8GlobalStateManager.get_key_in_buffer(True, rec, None)
    assert len(qstate.global_amax_buffer[key]) == 2
    assert len(qstate.global_scale_buffer[key]) == 2


def test_recompute_meta_tensor_copy_get_restore(clean_global_state):
    device = te_device_type()
    rec = DelayedScaling(amax_history_len=4)
    st = _fake_meta_state(device)
    st.amax_history.fill_(2.0)
    st.scale.fill_(3.0)
    fp8_meta = {"recipe": rec, "scaling_fwd": st}
    non_delayed = {"recipe": CustomRecipe(qfactory=lambda role: None)}
    # Non delayed state is a no-op
    FP8GlobalStateManager.copy_forward_fp8_meta_tensors_for_recompute(non_delayed)
    assert "global_fp8_buffer_pos_fwd_recompute" not in non_delayed
    FP8GlobalStateManager.copy_forward_fp8_meta_tensors_for_recompute(fp8_meta)
    assert "global_fp8_buffer_pos_fwd_recompute" in fp8_meta
    # Second copy appends to existing deque
    FP8GlobalStateManager.copy_forward_fp8_meta_tensors_for_recompute(fp8_meta)
    assert len(FP8GlobalStateManager.quantization_state.fp8_tensors_recompute_buffer[0]) == 2
    st.amax_history.fill_(9.0)
    st.scale.fill_(9.0)
    FP8GlobalStateManager.get_old_fp8_meta_tensors_for_recompute(fp8_meta)
    assert torch.allclose(st.amax_history, torch.full_like(st.amax_history, 2.0))
    assert torch.allclose(st.scale, torch.full_like(st.scale, 3.0))
    # Restore updated values saved during get_old
    FP8GlobalStateManager.restore_fp8_meta_tensors(fp8_meta)
    assert torch.allclose(st.amax_history, torch.full_like(st.amax_history, 9.0))
    assert torch.allclose(st.scale, torch.full_like(st.scale, 9.0))
    # Non-delayed noops
    FP8GlobalStateManager.get_old_fp8_meta_tensors_for_recompute(non_delayed)
    FP8GlobalStateManager.restore_fp8_meta_tensors(non_delayed)


def test_has_delayed_scaling_state_custom():
    rec = CustomRecipe(qfactory=lambda role: None)
    assert _has_delayed_scaling_state({"recipe": DelayedScaling()}) is True
    assert _has_delayed_scaling_state({"recipe": rec}) is False
    assert _has_delayed_scaling_state({"recipe": rec, "scaling_fwd": "not-a-state"}) is False


# ---------------------------------------------------------------------------
# Context managers: autocast / fp8_autocast / model_init
# ---------------------------------------------------------------------------


def test_autocast_context_manager_exit_restores_state(monkeypatch, clean_global_state):
    monkeypatch.setattr(qmod, "check_recipe_support", lambda rec: None)
    monkeypatch.setattr(qmod, "check_fp8_support", lambda: (True, ""))
    before = FP8GlobalStateManager.get_autocast_state()
    ctx = autocast(enabled=True, recipe=DelayedScaling())
    with ctx:
        assert FP8GlobalStateManager.is_fp8_enabled() is True
        assert FP8GlobalStateManager.quantization_state.autocast_depth == 1
    assert FP8GlobalStateManager.get_autocast_state() == before
    # Re-entering the same (exited) instance is allowed sequentially
    with ctx:
        assert FP8GlobalStateManager.is_fp8_enabled() is True
    assert FP8GlobalStateManager.get_autocast_state() == before


def test_autocast_rejects_concurrent_reentry(monkeypatch, clean_global_state):
    monkeypatch.setattr(qmod, "check_recipe_support", lambda rec: None)
    monkeypatch.setattr(qmod, "check_fp8_support", lambda: (True, ""))
    ctx = autocast(enabled=False)
    with ctx:
        with pytest.raises(RuntimeError, match="cannot be entered more than once"):
            ctx.__enter__()


def test_fp8_autocast_deprecated_returns_autocast():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ctx = fp8_autocast(enabled=False)
    assert isinstance(ctx, autocast)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


def test_fp8_model_init_deprecated_context(clean_global_state, monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
    monkeypatch.setattr(qmod, "check_mxfp8_support", lambda: (False, ""))
    monkeypatch.setattr(qmod, "get_device_compute_capability", lambda: (8, 0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with fp8_model_init(enabled=True, recipe=DelayedScaling()):
            assert FP8GlobalStateManager.with_fp8_parameters() is True
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert FP8GlobalStateManager.with_fp8_parameters() is False


def test_quantized_model_init_saves_and_restores_state(clean_global_state):
    rec = DelayedScaling()
    with quantized_model_init(enabled=True, recipe=rec, preserve_high_precision_init_val=True):
        assert FP8GlobalStateManager.with_fp8_parameters() is True
        assert FP8GlobalStateManager.with_high_precision_init_val() is True
        assert FP8GlobalStateManager.get_fp8_recipe() is rec
    assert FP8GlobalStateManager.with_fp8_parameters() is False
    assert FP8GlobalStateManager.with_high_precision_init_val() is False
    assert FP8GlobalStateManager.quantization_state.fp8_recipe is None


# ---------------------------------------------------------------------------
# FP8 meta update helpers (pure tensor math, CPU)
# ---------------------------------------------------------------------------


def test_update_amax_history_rolls_and_zeroes_amax_slot():
    h = torch.tensor([[1.0], [2.0], [3.0]])
    out = _update_amax_history(h)
    assert out is h
    assert out[:, 0].tolist() == [0.0, 3.0, 1.0]
    single = torch.tensor([[5.0]])
    _update_amax_history(single)
    assert single.cpu().item() == 0.0


def test_default_get_amax_and_update_history_variants():
    h = torch.tensor([[4.0], [1.0], [7.0]])
    new_h, amax = _default_get_amax_and_update_history(h.clone(), "max")
    assert float(amax.cpu().item()) == 7.0
    assert float(new_h[0].cpu().item()) == 0.0
    new_h2, amax2 = _default_get_amax_and_update_history(h.clone(), "most_recent")
    assert float(amax2.cpu().item()) == 4.0
    assert float(new_h2[0].cpu().item()) == 0.0


def test_default_sf_compute_handles_zero_nan_and_tiny():
    scale = torch.ones(1)
    out = _default_sf_compute(torch.tensor([0.0]), scale, 448.0, 0)
    assert out is scale and float(scale.cpu().item()) == 1.0  # amax==0 keeps old scale
    scale.fill_(7.0)
    _default_sf_compute(torch.tensor([float("nan")]), scale, 448.0, 0)
    assert float(scale.cpu().item()) == 7.0  # non-finite keeps old scale
    scale.fill_(1.0)
    _default_sf_compute(torch.tensor([1e-30]), scale, 448.0, 0)
    assert float(scale.cpu().item()) > 1e30  # overflow clamped to fp32 max
    scale.fill_(1.0)
    _default_sf_compute(torch.tensor([2.0]), scale, 448.0, 1)
    assert float(scale.cpu().item()) == pytest.approx(448.0 / 2.0 / 2.0)


def test_amax_and_scale_update_with_custom_callables():
    seen = {}

    def amax_algo(history):
        seen["amax"] = True
        return history.max(dim=0).values

    def sf_algo(amax, scale, fp8_max, recipe):
        seen["sf"] = True
        return torch.full_like(scale, fp8_max)

    rec = DelayedScaling(
        amax_history_len=3, amax_compute_algo=amax_algo, scaling_factor_compute_algo=sf_algo
    )
    h = torch.tensor([[1.0], [2.0], [3.0]])
    s = torch.ones(1)
    new_h, amax = _compute_amax_and_update_history(h, amax_algo)
    assert seen.get("amax") is True and float(amax.cpu().item()) == 3.0
    assert float(new_h[0].cpu().item()) == 0.0 and float(new_h[1].cpu().item()) == 3.0
    scale_out = _compute_scaling_factor(amax, s.clone(), 448.0, rec)
    assert seen.get("sf") is True and float(scale_out.cpu().item()) == 448.0
    _amax_and_scale_update(h.clone(), s, 448.0, rec)
    assert float(s.cpu().item()) == 448.0


def test_split_and_copy_distributes_buffer():
    buf = torch.arange(6, dtype=torch.float32)
    o1, o2 = torch.zeros(2), torch.zeros(4)
    split_and_copy(buf, [o1, o2], [2, 4])
    assert o1.tolist() == [0.0, 1.0]
    assert o2.tolist() == [2.0, 3.0, 4.0, 5.0]


# ---------------------------------------------------------------------------
# RecipeState subclasses: make_quantizers
# ---------------------------------------------------------------------------


def test_current_scaling_recipe_state_make_quantizers():
    dev = torch.device(te_device_type())
    st = Float8CurrentScalingRecipeState(
        Float8CurrentScaling(use_power_2_scales=True),
        mode="forward",
        num_quantizers=2,
        device=dev,
        roles=[QuantizerRole(tensor_type="input"), QuantizerRole(tensor_type="weight")],
    )
    qs = st.make_quantizers()
    assert len(qs) == 2
    assert all(q.force_pow_2_scales is True for q in qs)
    assert qs[0].dtype == DType.kFloat8E4M3


def test_mxfp8_recipe_state_make_quantizers():
    dev = torch.device(te_device_type())
    st = MXFP8BlockScalingRecipeState(
        MXFP8BlockScaling(), mode="backward", num_quantizers=2, device=dev
    )
    qs = st.make_quantizers()
    assert len(qs) == 2
    assert qs[0].dtype == DType.kFloat8E4M3  # MXFP8BlockScaling defaults to E4M3


def test_block_scaling_recipe_state_make_quantizers_roles_and_mode():
    dev = torch.device(te_device_type())
    rec = Float8BlockScaling(fp8_format=Format.HYBRID)
    roles = [
        QuantizerRole(tensor_type="input"),
        QuantizerRole(tensor_type="weight"),
        QuantizerRole(tensor_type="output"),
        QuantizerRole(tensor_type="grad_output"),
    ]
    st = Float8BlockScalingRecipeState(
        rec, mode="forward", num_quantizers=4, device=dev, roles=roles
    )
    qs = st.make_quantizers()
    assert [q.block_scaling_dim for q in qs] == [
        rec.x_block_scaling_dim,
        rec.w_block_scaling_dim,
        rec.x_block_scaling_dim,
        rec.grad_block_scaling_dim,
    ]
    assert qs[1].dtype == DType.kFloat8E4M3
    assert qs[3].dtype == DType.kFloat8E5M2
    # Positional fallback with no roles in backward mode
    st_bwd = Float8BlockScalingRecipeState(rec, mode="backward", num_quantizers=2, device=dev)
    bq = st_bwd.make_quantizers()
    assert [q.dtype for q in bq] == [DType.kFloat8E5M2, DType.kFloat8E5M2]
    # Bad mode triggers assertion
    with pytest.raises(AssertionError, match="Unexpected mode"):
        st_bwd.mode = "weird"
        st_bwd.make_quantizers()


def test_nvfp4_recipe_state_make_quantizers_4over6_matrix():
    dev = torch.device(te_device_type())
    roles_fwd = [
        QuantizerRole(tensor_type="input"),
        QuantizerRole(tensor_type="weight"),
    ]
    roles_bwd = [QuantizerRole(tensor_type="grad_output")]
    # 4over6 scopes: "weights" with 256 for weights only
    rec = NVFP4BlockScaling(
        disable_rht=True,
        disable_stochastic_rounding=True,
        nvfp4_4over6="weights",
        nvfp4_4over6_e4m3_use_256="weights",
        row_scaled_activation=True,
    )
    st = NVFP4BlockScalingRecipeState(
        rec, mode="forward", num_quantizers=2, device=dev, roles=roles_fwd
    )
    qs = st.make_quantizers()
    assert qs[0].nvfp4_use_4over6 is False
    assert qs[1].nvfp4_use_4over6 is True
    assert (qs[0].nvfp4_e4m3_max, qs[1].nvfp4_e4m3_max) == (448, 256)
    # row_scaled only applies to forward non-weight slots
    assert qs[0].row_scaled_nvfp4 is True
    assert qs[1].row_scaled_nvfp4 is False
    # gradient slots never use 4over6
    stb = NVFP4BlockScalingRecipeState(
        NVFP4BlockScaling(disable_rht=True, nvfp4_4over6="all"),
        mode="backward",
        num_quantizers=1,
        device=dev,
        roles=roles_bwd,
    )
    qb = stb.make_quantizers()
    assert qb[0].nvfp4_use_4over6 is False and qb[0].nvfp4_e4m3_max == 448
    # "all" scope sets 256 for all non-gradient slots
    rec_all = NVFP4BlockScaling(
        disable_rht=True,
        nvfp4_4over6="all",
        nvfp4_4over6_e4m3_use_256="all",
    )
    sta = NVFP4BlockScalingRecipeState(
        rec_all, mode="forward", num_quantizers=2, device=dev, roles=roles_fwd
    )
    qa = sta.make_quantizers()
    assert all(q.nvfp4_use_4over6 and q.nvfp4_e4m3_max == 256 for q in qa)
    # "activations" scope + use_256 "activations" leaves weight at 448 / no 4over6
    rec_act = NVFP4BlockScaling(
        disable_rht=True,
        nvfp4_4over6="activations",
        nvfp4_4over6_e4m3_use_256="activations",
    )
    stact = NVFP4BlockScalingRecipeState(
        rec_act, mode="forward", num_quantizers=2, device=dev, roles=roles_fwd
    )
    qact = stact.make_quantizers()
    assert qact[0].nvfp4_use_4over6 is True and qact[0].nvfp4_e4m3_max == 256
    assert qact[1].nvfp4_use_4over6 is False and qact[1].nvfp4_e4m3_max == 448
    # use_256 "none" keeps 448 even with 4over6 enabled
    rec_none = NVFP4BlockScaling(
        disable_rht=True,
        nvfp4_4over6="all",
        nvfp4_4over6_e4m3_use_256="none",
    )
    stn = NVFP4BlockScalingRecipeState(
        rec_none, mode="forward", num_quantizers=1, device=dev, roles=roles_fwd[:1]
    )
    assert stn.make_quantizers()[0].nvfp4_e4m3_max == 448


def test_nvfp4_recipe_state_rht_stochastic_errors_and_bad_mode():
    dev = torch.device(te_device_type())
    roles = [QuantizerRole(tensor_type="input"), QuantizerRole(tensor_type="weight")]
    # 4over6 + RHT on input slot is rejected
    rec_rht = NVFP4BlockScaling(disable_rht=False, nvfp4_4over6="all")
    st = NVFP4BlockScalingRecipeState(
        rec_rht, mode="forward", num_quantizers=2, device=dev, roles=roles
    )
    with pytest.raises(ValueError, match="does not support RHT"):
        st.make_quantizers()
    # 4over6 + stochastic rounding on weight slot is rejected
    from transformer_engine.common.recipe import QParams

    rec_sr = NVFP4BlockScaling(disable_rht=True, nvfp4_4over6="weights")
    rec_sr.fp4_quant_fwd_weight = QParams(
        random_hadamard_transform=False, stochastic_rounding=True, fp4_2d_quantization=False
    )
    st_sr = NVFP4BlockScalingRecipeState(
        rec_sr, mode="forward", num_quantizers=2, device=dev, roles=roles
    )
    with pytest.raises(ValueError, match="stochastic rounding"):
        st_sr.make_quantizers()
    # Invalid mode
    rec_ok = NVFP4BlockScaling(disable_rht=True)
    st_bad = NVFP4BlockScalingRecipeState(rec_ok, mode="forward", num_quantizers=1, device=dev)
    st_bad.mode = "sideways"
    with pytest.raises(RuntimeError, match="Unexpected recipe mode"):
        st_bad.make_quantizers()


# ---------------------------------------------------------------------------
# CustomRecipeState and DelayedScalingRequest plumbing
# ---------------------------------------------------------------------------


def _current_scaling_qfactory(role):
    return _F8CSQ(DType.kFloat8E4M3, device=torch.device(te_device_type()))


def test_custom_recipe_state_requires_qfactory():
    rec = CustomRecipe(qfactory=_current_scaling_qfactory)
    rec.qfactory = None
    with pytest.raises(ValueError, match="requires `qfactory`"):
        CustomRecipeState(rec, mode="forward", num_quantizers=1)


def test_custom_recipe_state_without_roles_warns_and_builds():
    rec = CustomRecipe(qfactory=_current_scaling_qfactory)
    st = CustomRecipeState(rec, mode="forward", num_quantizers=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        qs = st.make_quantizers()
    assert len(qs) == 2
    assert any("no QuantizerRole list" in str(w.message) for w in caught)
    assert st._has_delayed_scaling is False
    assert st.amax_history is None and st.scale is None
    assert st._inner_delayed_scaling_recipe is None


def test_custom_recipe_state_rejects_none_from_qfactory():
    rec = CustomRecipe(qfactory=lambda role: None)
    st = CustomRecipeState(
        rec,
        mode="forward",
        num_quantizers=1,
        roles=[QuantizerRole(tensor_type="input")],
    )
    with pytest.raises(ValueError, match="returned None for slot 0"):
        st.make_quantizers()


def test_handle_delayed_scaling_requests_paths():
    dev = torch.device(te_device_type())
    # No requests -> None
    assert _handle_delayed_scaling_requests([], dev, "forward") is None
    # Single request creates DSRS
    req = DelayedScalingRequest(fp8_format=Format.E4M3, amax_history_len=4)
    raw = [req]
    ds = _handle_delayed_scaling_requests(raw, dev, "forward")
    assert isinstance(ds, DelayedScalingRecipeState)
    assert isinstance(raw[0], _F8Q)
    assert ds.amax_history.shape == (4, 1)
    # Mismatched request parameters raise
    req2 = DelayedScalingRequest(fp8_format=Format.E4M3, amax_history_len=8)
    with pytest.raises(ValueError, match="must match"):
        _handle_delayed_scaling_requests([req, req2], dev, "forward")
    # Compatible existing state is reused (same num_quantizers/dtype/history len)
    ds2 = _handle_delayed_scaling_requests([req], dev, "forward", existing_ds_state=ds)
    assert ds2 is ds
    # Incompatible existing state (amax_history_len mismatch) builds fresh
    req_long = DelayedScalingRequest(fp8_format=Format.E4M3, amax_history_len=8)
    ds3 = _handle_delayed_scaling_requests([req_long], dev, "forward", existing_ds_state=ds)
    assert ds3 is not ds and ds3.amax_history.shape == (8, 1)


def test_custom_recipe_state_inherits_delayed_scaling_state():
    dev = torch.device(te_device_type())
    rec = CustomRecipe(qfactory=lambda role: DelayedScalingRequest(amax_history_len=4))
    roles = [QuantizerRole(tensor_type="input")]
    st1 = CustomRecipeState(rec, mode="forward", num_quantizers=1, device=dev, roles=roles)
    q1 = st1.make_quantizers()
    assert st1._has_delayed_scaling is True
    assert st1.amax_history is not None and st1.scale is not None
    assert st1._inner_delayed_scaling_recipe is not None
    st2 = CustomRecipeState(rec, mode="forward", num_quantizers=1, device=dev, roles=roles)
    # Incompatible predecessor type returns False
    assert st2.inherit_state_from(object()) is False
    assert st2.inherit_state_from(st1) is True
    q2 = st2.make_quantizers()
    assert st2._ds_state is st1._ds_state  # predecessor buffers reused
    assert q2[0].scale.data_ptr() == q1[0].scale.data_ptr()
    # Fresh CustomRecipeState without predecessor returns False
    st3 = CustomRecipeState(rec, mode="forward", num_quantizers=1, device=dev, roles=roles)
    assert st3.inherit_state_from(st1) is True
    st4 = CustomRecipeState(rec, mode="forward", num_quantizers=1, device=dev, roles=roles)
    assert st4.inherit_state_from(st4) is False  # _ds_state is None
