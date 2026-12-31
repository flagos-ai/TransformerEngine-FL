# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/graph.py。

目标模块：
    transformer_engine/pytorch/graph.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 跨平台执行所有**捕获前**的纯 Python 逻辑：捕获状态开关、RNG/GC 上下文包装、
      `_make_graphed_callables` 的参数/模式/钩子/流水线调度校验分支、
      `save_fp8_tensors` / `restore_fp8_tensors`、`make_graphed_callables` 的
      弃用参数校验与 `wrap_autocast` 包装逻辑。
    * 真实 CUDA Graph 捕获需要 NVIDIA 设备，本文件不做真实捕获；
      为隔离外部设备状态，仅 monkeypatch `torch.cuda.get_rng_state` /
      `torch.cuda.set_rng_state`（个别平台在未初始化设备时不可调用）。
    * 设备无关；所有用例在 CUDA 与 vendor 平台都可运行。
"""

import contextlib
import gc
import warnings
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.common.recipe import DelayedScaling, Float8CurrentScaling
from transformer_engine.pytorch import graph as G
from transformer_engine.pytorch.graph import (
    _graph_context_wrapper,
    _make_graphed_callables,
    _none_grad_context_wrapper,
    is_graph_capturing,
    make_graphed_callables,
    restore_fp8_tensors,
    save_fp8_tensors,
    set_capture_end,
    set_capture_start,
)

DEV = te_device_type()


@pytest.fixture(autouse=True)
def _reset_capture_state():
    set_capture_end()
    yield
    set_capture_end()


class _FakeGen:
    """Minimal generator-like stub for graph_safe_rng_available() paths."""

    def __init__(self):
        self.state = torch.zeros(16, dtype=torch.uint8)
        self.set_calls = []

    def get_state(self):
        return self.state

    def set_state(self, state):
        self.set_calls.append(state)

    def graphsafe_get_state(self):
        return self.state

    def graphsafe_set_state(self, state):
        self.set_calls.append(state)

    def clone_state(self):
        return self


@pytest.fixture
def _patch_device_rng(monkeypatch):
    """Isolate torch.cuda RNG state queries (unavailable on some platforms)."""
    try:
        state = torch.cuda.get_rng_state()
    except Exception:
        state = torch.zeros(16, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: state.clone())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda s: None)
    # torch.cuda.default_generators may be empty before device init and its
    # elements may not expose get_state() on vendor builds: stub a generator.
    fake_gen = _FakeGen()
    monkeypatch.setattr(torch.cuda, "default_generators", {0: fake_gen}, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return state


# ---------------------------------------------------------------------------
# capture state helpers
# ---------------------------------------------------------------------------


def test_capture_state_flags():
    assert is_graph_capturing() is False
    set_capture_start()
    assert is_graph_capturing() is True
    set_capture_end()
    assert is_graph_capturing() is False


def test_graph_pool_handle():
    try:
        handle = G.graph_pool_handle()
    except RuntimeError as exc:
        pytest.skip(f"graph pool handle unavailable on this platform: {exc}")
    assert isinstance(handle, tuple) and len(handle) == 2


# ---------------------------------------------------------------------------
# context wrappers
# ---------------------------------------------------------------------------


def test_none_grad_context_wrapper_saves_and_restores():
    a = torch.ones(4, requires_grad=True)
    a.grad = torch.full((4,), 3.0)
    b = torch.ones(4, requires_grad=True)
    b.grad = None
    with _none_grad_context_wrapper((a, b)):
        assert a.grad is None and b.grad is None
    assert torch.equal(a.grad, torch.full((4,), 3.0))
    assert b.grad is None


def test_graph_context_wrapper_disables_and_restores_gc(monkeypatch):
    entered = []

    @contextlib.contextmanager
    def fake_graph(*args, **kwargs):
        entered.append((args, kwargs))
        yield

    monkeypatch.setattr(torch.cuda, "graph", fake_graph)
    assert gc.isenabled() is True
    with _graph_context_wrapper("fake_graph"):
        assert gc.isenabled() is False
    assert gc.isenabled() is True
    assert entered == [(("fake_graph",), {})]


def test_graph_context_wrapper_keeps_disabled_gc(monkeypatch):
    @contextlib.contextmanager
    def fake_graph(*args, **kwargs):
        yield

    monkeypatch.setattr(torch.cuda, "graph", fake_graph)
    gc.disable()
    try:
        with _graph_context_wrapper():
            assert gc.isenabled() is False
        assert gc.isenabled() is False
    finally:
        gc.enable()


# ---------------------------------------------------------------------------
# _make_graphed_callables: pre-capture validations
# ---------------------------------------------------------------------------


def test_make_graphed_callables_autocast_cache_rejected(monkeypatch):
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda *a, **k: True)
    monkeypatch.setattr(torch, "is_autocast_cache_enabled", lambda: True)
    m = torch.nn.Linear(2, 2)
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="autocast caching"):
        _make_graphed_callables(m, (x,))


def test_make_graphed_callables_sample_kwargs_default_tuple():
    m1 = SimpleNamespace(training=True)
    m2 = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # sample_kwargs=None + tuple callables -> defaults to tuple of {} per arg
    # sample_args length mismatch (1 vs 2) is raised before capture
    with pytest.raises(ValueError, match="Expected sample_args to have the same length"):
        _make_graphed_callables((m1, m2), ((x,),))


def test_make_graphed_callables_sample_kwargs_length_mismatch():
    m1 = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="Expected sample_kwargs to have the same length"):
        _make_graphed_callables((m1, m1), ((x,), (x,)), sample_kwargs=({},))


def test_make_graphed_callables_mixed_train_eval_rejected():
    train_m = SimpleNamespace(training=True)
    eval_m = SimpleNamespace(training=False)
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="all in training or all in inference mode"):
        _make_graphed_callables((train_m, eval_m), ((x,), (x,)))


def test_make_graphed_callables_all_eval_is_inference():
    # All-eval callables are valid (is_training False); reject via hooks check
    class Hooked(torch.nn.Module):
        pass

    m = Hooked()
    m.register_forward_hook(lambda mod, inp, out: None)
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="must not have hooks registered"):
        _make_graphed_callables(m, (x,))


def test_make_graphed_callables_single_callable_sample_kwargs_default():
    m = SimpleNamespace(training=True)
    x = torch.randn(4)
    # single callable: sample_kwargs defaults to {}, then non-tensor sample arg fails
    with pytest.raises(TypeError, match="sample_args .* must contain only Tensors"):
        _make_graphed_callables(m, (1,))


# --- _order / pipeline parallel validations ---


def test_make_graphed_callables_order_float_requires_num_layers_per_chunk():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # float entries set delay_wgrad_compute; integer entries [1, -1] pass the
    # order-dimension formula, then _num_layers_per_chunk=None is rejected
    with pytest.raises(ValueError, match="_num_layers_per_chunk"):
        _make_graphed_callables(m, (x,), _order=[1.5, 1, -1])


def test_make_graphed_callables_delay_wgrad_chunk_must_be_single_layer():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="Each model chunk must have only one layer"):
        _make_graphed_callables(m, (x,), _order=[1.5, 1, -1], _num_layers_per_chunk=[2])


def test_make_graphed_callables_delay_wgrad_with_multi_chunk_error():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # non-integer forward padded into _order: __num_layers_per_chunk must match
    with pytest.raises(ValueError):
        _make_graphed_callables(m, (x,), _order=[1, 2, -1, -2], _num_layers_per_chunk=[1, 1, 1])


def test_make_graphed_callables_order_dimension_mismatch():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # len(_order_without_wgrad) = 6; max chunk = 2 -> 2 * 1 * 2 = 4 != 6
    with pytest.raises(ValueError, match="Pipeline-parallel order dimension mismatch"):
        _make_graphed_callables(m, ((x,),), _order=[1, 1, 2, 2, -1, -2])


def test_make_graphed_callables_num_layers_per_chunk_length_mismatch():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="must be an integer or a list of 1 integers"):
        _make_graphed_callables(
            m, (x,), _order=[1, 1, -1, -1], _num_layers_per_chunk=[1, 1], sample_kwargs=({},)
        )


def test_make_graphed_callables_callables_count_mismatch_with_order():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="Callables should have"):
        _make_graphed_callables((m, m), (x,), _order=[1, -1], _num_layers_per_chunk=[1])


def test_make_graphed_callables_sample_args_count_mismatch_with_order():
    m1 = SimpleNamespace(training=True)
    m2 = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # total layers=2, microbatches=2 -> expected 4 sample_args
    with pytest.raises(ValueError, match="Expected 4"):
        _make_graphed_callables(
            (m1, m2), ((x,), (x,)), _order=[1, 1, -1, -1], _num_layers_per_chunk=2
        )


def test_make_graphed_callables_sample_kwargs_count_with_order():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="sample_kwargs and sample_args to have the same length"):
        _make_graphed_callables(
            (m,), ((x,), (x,)), _order=[1, 1, -1, -1], _num_layers_per_chunk=1, sample_kwargs=({},)
        )


def test_make_graphed_callables_order_default_num_layers_validation():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # len(sample_args)*2 = 2 >= len(order)=2 but 2 % 2 == 0 -> passes formula check;
    # num_layers = 1 // 1 // 1 = 1, then callables count check passes; hooks etc.
    with pytest.raises(TypeError, match="sample_args .* must contain only Tensors"):
        _make_graphed_callables((m,), ((x, 1),), _order=[1, -1])


def test_make_graphed_callables_order_formula_fails():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # order_without_wgrad=[1, 2, -1]: max chunk 2, microbatches = 3//2//2 = 0,
    # 2*0*2 = 0 != 3 -> order dimension mismatch
    with pytest.raises(ValueError, match="Pipeline-parallel order dimension mismatch"):
        _make_graphed_callables(m, (x,), _order=[1.5, 1, 2, -1])


def test_make_graphed_callables_order_modulo_fails():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    # order without wgrad len 6, sample_args len 2 -> 4 < 6 -> error
    with pytest.raises(ValueError):
        _make_graphed_callables(
            m, ((x,), (x,)), _order=[1, 1, 1, 2, 2, 2], _num_layers_per_chunk=[1, 1, 1]
        )


def test_make_graphed_callables_reuse_buffers_requires_order():
    m = SimpleNamespace(training=True)
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="`_order` must be provided"):
        _make_graphed_callables(m, (x,), _reuse_graph_input_output_buffers=True)


def test_make_graphed_callables_reuse_buffers_requires_training():
    class EvalModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)
            self.eval()

    m = EvalModule()
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="only available in training mode"):
        _make_graphed_callables(m, (x,), _order=[1, -1], _reuse_graph_input_output_buffers=True)


def test_make_graphed_callables_reuse_buffer_reorganization_stops_at_hook_check():
    """Drive the reuse-buffer queue bookkeeping, then stop at the hooks guard."""

    class HookedModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(2, 2))

        def forward(self, x):  # pragma: no cover - never invoked
            return x @ self.w

    m = HookedModule()
    m.register_forward_hook(lambda mod, inp, out: None)
    x = torch.randn(2, 2)
    # _order=[1, 1, -1, -1]: two forwards then two backwards of same chunk
    with pytest.raises(RuntimeError, match="must not have hooks registered"):
        _make_graphed_callables(
            (m,),
            ((x,), (x,)),
            _order=[1, 1, -1, -1],
            _reuse_graph_input_output_buffers=True,
        )


def test_make_graphed_callables_reuse_buffer_pop_consumed_branch():
    """Fwd->bwd->fwd hits the consumed_sample_q pop/reuse branch."""

    class HookedModule(torch.nn.Module):
        pass

    m = HookedModule()
    m.register_forward_hook(lambda mod, inp, out: None)
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="must not have hooks registered"):
        _make_graphed_callables(
            (m,),
            ((x,), (x,)),
            _order=[1, -1, 1, -1],
            _reuse_graph_input_output_buffers=True,
        )


def test_make_graphed_callables_reuse_buffer_skips_non_integer_backward():
    """Negative non-integer order entry hits the ceil(c_id) != c_id continue branch."""

    class HookedModule(torch.nn.Module):
        pass

    m = HookedModule()
    m.register_forward_hook(lambda mod, inp, out: None)
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="must not have hooks registered"):
        _make_graphed_callables(
            m,
            (x,),
            _order=[1, -1, -0.5],
            _num_layers_per_chunk=[1],
            _reuse_graph_input_output_buffers=True,
        )


def test_make_graphed_callables_cache_quantized_params_sets_skip_flag():
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    class HookedModule(torch.nn.Module):
        pass

    m = HookedModule()
    m.register_forward_hook(lambda mod, inp, out: None)
    x = torch.randn(2, 2)
    FP8GlobalStateManager.quantization_state.skip_fp8_weight_update_tensor = None
    with pytest.raises(RuntimeError, match="must not have hooks registered"):
        _make_graphed_callables(m, (x,), cache_quantized_params=True)
    skip_tensor = FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
    assert skip_tensor is not None
    assert float(skip_tensor.item()) == 0.0


def test_make_graphed_callables_rejects_trainable_buffer():
    class BufferModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.ones(2, requires_grad=True))

    m = BufferModule()
    x = torch.randn(2, 2)
    with pytest.raises(RuntimeError, match="only parameters may be trainable"):
        _make_graphed_callables(m, (x,))


def test_make_graphed_callables_non_tensor_sample_arg_raises():
    class PlainModule(torch.nn.Module):
        def forward(self, x):  # pragma: no cover - never invoked
            return x

    m = PlainModule()
    x = torch.randn(4)
    # kwargs flatten path + non-tensor positional arg -> TypeError
    with pytest.raises(TypeError, match="must contain only Tensors"):
        _make_graphed_callables(m, (1,), sample_kwargs={"k": x})


def test_make_graphed_callables_plain_callable_skips_module_checks():
    # non-Module callable skip hooks/buffer checks, then non-tensor raises
    fn = lambda x: x  # noqa: E731
    fn.training = True
    with pytest.raises(TypeError, match="must contain only Tensors"):
        _make_graphed_callables(fn, ("not-a-tensor",))


def test_make_graphed_callables_just_one_callable_canonicalization():
    # _make_graphed_callables single callable canonicalization: sample_kwargs None
    # becomes {} then wrapped; validation error on sample_args length
    class Mod(SimpleNamespace):
        pass

    m = Mod(training=True)
    with pytest.raises(TypeError, match="must contain only Tensors"):
        _make_graphed_callables(m, (1, 2))


# ---------------------------------------------------------------------------
# make_graphed_callables: deprecated-arg validation + module type check
# ---------------------------------------------------------------------------


def _local_module():
    class LocalMod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.ones(2, 2))

        def forward(self, x):  # pragma: no cover - never invoked
            return x @ self.p

    return LocalMod()


def test_make_graphed_callables_fp8_enabled_conflict():
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="both kwargs are set"):
        make_graphed_callables(m, (x,), fp8_enabled=True, enabled=False)
    assert is_graph_capturing() is False


def test_make_graphed_callables_fp8_calibrating_conflict():
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="fp8_calibrating"):
        make_graphed_callables(m, (x,), fp8_calibrating=True, calibrating=False)


def test_make_graphed_callables_fp8_recipe_conflict():
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="fp8_recipe"):
        make_graphed_callables(m, (x,), fp8_recipe=DelayedScaling(), recipe=Float8CurrentScaling())


def test_make_graphed_callables_fp8_group_conflict():
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="fp8_group"):
        make_graphed_callables(m, (x,), fp8_group=object(), amax_reduction_group=object())


def test_make_graphed_callables_fp8_weight_caching_conflict():
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="fp8_weight_caching"):
        make_graphed_callables(m, (x,), fp8_weight_caching=True, cache_quantized_params=False)


def test_make_graphed_callables_enabled_type_validation():
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(TypeError, match="enabled must be a bool or a tuple of bools"):
        make_graphed_callables(m, (x,), enabled="yes")
    set_capture_end()


def test_make_graphed_callables_enabled_tuple_length_validation():
    m1 = _local_module()
    m2 = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="enabled length"):
        make_graphed_callables((m1, m2), ((x,), (x,)), enabled=(True,))
    set_capture_end()


def test_make_graphed_callables_non_module_rejected(monkeypatch):
    x = torch.randn(2, 2)
    with pytest.raises(TypeError, match="Graphing for .* is not supported"):
        make_graphed_callables([1], (x,))
    set_capture_end()


def test_make_graphed_callables_deprecated_warnings_then_stop(monkeypatch, _patch_device_rng):
    """Deprecated single kwargs warn and continue; validation stops before capture."""
    # two callables + one sample_kwargs -> ValueError inside _make_graphed_callables
    m1 = _local_module()
    m2 = _local_module()
    x = torch.randn(2, 2)
    args = ((m1, m2), ((x,), (x,)))
    kwargs = dict(sample_kwargs=({},))

    with pytest.warns(DeprecationWarning, match="fp8_enabled"):
        with pytest.raises(ValueError, match="Expected sample_kwargs"):
            make_graphed_callables(*args, fp8_enabled=True, **kwargs)
    set_capture_end()

    with pytest.warns(DeprecationWarning, match="fp8_calibrating"):
        with pytest.raises(ValueError, match="Expected sample_kwargs"):
            make_graphed_callables(*args, fp8_calibrating=True, **kwargs)
    set_capture_end()

    with pytest.warns(DeprecationWarning, match="fp8_recipe"):
        with pytest.raises(ValueError, match="Expected sample_kwargs"):
            make_graphed_callables(*args, fp8_recipe=DelayedScaling(), **kwargs)
    set_capture_end()

    with pytest.warns(DeprecationWarning, match="fp8_group"):
        with pytest.raises(ValueError, match="Expected sample_kwargs"):
            make_graphed_callables(*args, fp8_group=object(), **kwargs)
    set_capture_end()

    with pytest.warns(DeprecationWarning, match="fp8_weight_caching"):
        with pytest.raises(ValueError, match="Expected sample_kwargs"):
            make_graphed_callables(*args, fp8_weight_caching=True, **kwargs)
    set_capture_end()


def test_make_graphed_callables_wrap_autocast_same_class_twice(monkeypatch, _patch_device_rng):
    """Two instances of the same module class only wrap __call__ once."""
    m1 = _local_module()
    m2 = type(m1)()
    x = torch.randn(2, 2)
    with pytest.raises(ValueError, match="Expected sample_kwargs"):
        make_graphed_callables((m1, m2), ((x,), (x,)), sample_kwargs=({},))
    set_capture_end()


def test_make_graphed_callables_recipe_default_and_none(monkeypatch, _patch_device_rng):
    """`enabled=True` picks the default recipe; `enabled=False` sets recipe None."""
    m1 = _local_module()
    m2 = _local_module()
    x = torch.randn(2, 2)
    # enabled=True -> recipe defaults to get_default_fp8_recipe(); stop at sample_kwargs
    with pytest.raises(ValueError, match="Expected sample_kwargs"):
        make_graphed_callables((m1, m2), ((x,), (x,)), enabled=True, sample_kwargs=({},))
    set_capture_end()
    # enabled False tuple -> recipe None path; same stop
    with pytest.raises(ValueError, match="Expected sample_kwargs"):
        make_graphed_callables((m1, m2), ((x,), (x,)), enabled=(False, False), sample_kwargs=({},))
    set_capture_end()


def test_make_graphed_callables_single_module_returns_via_validation_error(
    monkeypatch, _patch_device_rng
):
    """Single (non-tuple) module goes through just_one_callable and wrap_autocast."""
    m = _local_module()
    x = torch.randn(2, 2)
    with pytest.raises(TypeError, match="must contain only Tensors"):
        make_graphed_callables(m, (1,))
    set_capture_end()


# ---------------------------------------------------------------------------
# save_fp8_tensors / restore_fp8_tensors
# ---------------------------------------------------------------------------


def test_save_fp8_tensors_non_delayed_recipe_returns_none():
    m = torch.nn.Linear(2, 2)
    assert save_fp8_tensors([m], None) is None
    assert save_fp8_tensors([m], Float8CurrentScaling()) is None


def test_restore_fp8_tensors_none_is_noop():
    m = torch.nn.Linear(2, 2)
    restore_fp8_tensors([m], None)


def test_save_fp8_tensors_plain_module_and_restore():
    m = torch.nn.Linear(2, 2)
    saved = save_fp8_tensors([m], DelayedScaling())
    assert isinstance(saved, list) and len(saved) == 1 and saved[0] is None
    restore_fp8_tensors([m], [None])


def test_save_fp8_tensors_te_module_paths():
    from transformer_engine.pytorch.module import Linear as TELinear

    m = TELinear(4, 4, params_dtype=torch.float32, device=DEV)
    saved = save_fp8_tensors([m], DelayedScaling())
    assert isinstance(saved, list) and len(saved) == 1
    # hit primary_weights_in_fp8=True branch: adjust_amax_history_length is a no-op
    # when scaling_fwd/bwd keys are absent
    m.primary_weights_in_fp8 = True
    saved2 = save_fp8_tensors([m], DelayedScaling())
    assert isinstance(saved2, list)
    restore_fp8_tensors([m], saved2)


def test_save_restore_fp8_tensors_basic_operation():
    from transformer_engine.pytorch.ops import BasicLinear

    lin = BasicLinear(8, 8)
    saved = save_fp8_tensors([lin], DelayedScaling())
    assert isinstance(saved, list) and len(saved) == 1
    assert isinstance(saved[0], dict)
    assert "forward" in saved[0]
    restore_fp8_tensors([lin], saved)


def test_restore_fp8_tensors_rejects_extra_entries():
    m = torch.nn.Linear(2, 2)
    with pytest.raises(RuntimeError, match="more modules than expected"):
        restore_fp8_tensors([m], [None, None])
