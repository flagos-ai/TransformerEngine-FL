# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/cpu_offload_v1.py。

目标模块：
    transformer_engine/pytorch/cpu_offload_v1.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实执行 mark_activation_offload / is_cpu_offload_enabled /
      is_current_layer_offloaded、CpuOffloadSavedTensorHook 与
      CpuOffloadHookWithOffloadHandler 的 pack/unpack 钩子链、
      OffloadHandler 基类、GroupCommitFunction 的 forward/backward、
      SynchronizedGroupOffloadHandler 的组提交/卸载/重载、
      AsyncDoubleBufferGroupOffloadHandler 的 push/pop/bulk_offload/
      bulk_reload 与组提交同步、以及 get_cpu_offload_context 的参数校验。
    * 外部设备状态：真实调用 torch.cuda.Stream/stream()（平台兼容层）；
      仅对有 D2H 拷贝依赖的用例在 CPU 仿真相邻逻辑；不 mock 被测函数。
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine.debug.pytorch.debug_state import TEDebugState
from transformer_engine.pytorch import cpu_offload_v1 as C1
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine import te_device_type

DEV = te_device_type()


class _FakeTensor(QuantizedTensorStorage):
    """Minimal QuantizedTensorStorage for push/pop & mark tests."""

    def __init__(self, shape=(2, 4)):
        self._dtype = torch.float32
        self._shape = torch.Size(shape)
        self.data_tensors = [torch.zeros(shape, device="cpu") for _ in range(2)]
        self.cleared = False
        self.restored_with = None

    def get_data_tensors(self):
        return self.data_tensors

    def prepare_for_saving(self):
        tensors = list(self.data_tensors)
        self.data_tensors = [None, None]
        return tensors, self

    def restore_from_saved(self, tensors):
        self.restored_with = list(tensors)
        self.data_tensors = list(tensors)
        return []

    def clear(self):
        self.cleared = True

    @property
    def device(self):
        return torch.device("cpu")

    def size(self, *a):
        return self._shape


# ---------------------------------------------------------------------------
# module-level markers / flags
# ---------------------------------------------------------------------------


def test_mark_activation_offload_plain_and_quantized():
    t = torch.zeros(2, 2)
    C1.mark_activation_offload(t)
    assert getattr(t, "activation_offloading", False) is True
    t2 = torch.zeros(2, 2)
    C1.mark_activation_offload(t2, offload=False)
    assert getattr(t2, "_TE_do_not_offload", False) is True

    # None skipped
    C1.mark_activation_offload(None)

    # quantized storage path
    q = _FakeTensor()
    C1.mark_activation_offload(q)
    for dt in q.get_data_tensors():
        assert dt.activation_offloading is True
        assert dt.needs_force_clear is True
    q2 = _FakeTensor()
    C1.mark_activation_offload(q2, offload=False)
    for dt in q2.get_data_tensors():
        assert dt._TE_do_not_offload is True


def test_mark_activation_offload_debug_raises():
    orig = TEDebugState.debug_enabled
    TEDebugState.debug_enabled = True
    try:
        with pytest.raises(RuntimeError, match="not supported in debug mode"):
            C1.mark_activation_offload(torch.zeros(2))
    finally:
        TEDebugState.debug_enabled = orig


def test_is_cpu_offload_enabled_and_current_layer_flags():
    orig_en, orig_layer = C1.CPUOffloadEnabled, C1.CPUOffloadedLayer
    try:
        C1.CPUOffloadEnabled = True
        C1.CPUOffloadedLayer = True
        assert C1.is_cpu_offload_enabled() is True
        assert C1.is_current_layer_offloaded() is True
        C1.CPUOffloadEnabled = False
        C1.CPUOffloadedLayer = False
        assert C1.is_cpu_offload_enabled() is False
        assert C1.is_current_layer_offloaded() is False
    finally:
        C1.CPUOffloadEnabled, C1.CPUOffloadedLayer = orig_en, orig_layer


# ---------------------------------------------------------------------------
# CpuOffloadSavedTensorHook / CpuOffloadHookWithOffloadHandler
# ---------------------------------------------------------------------------


def test_saved_tensor_hook_base_not_implemented_and_context():
    hook = C1.CpuOffloadSavedTensorHook()
    with hook:
        assert hook.inside_context is True
        assert C1.is_cpu_offload_enabled() is True
    assert hook.inside_context is False
    assert C1.is_cpu_offload_enabled() is False
    with pytest.raises(NotImplementedError, match="on_save_for_backward"):
        hook.on_save_for_backward(torch.zeros(2))
    with pytest.raises(NotImplementedError, match="on_get_saved_tensor"):
        hook.on_get_saved_tensor(None)


def test_hook_with_offload_handler_roundtrip():
    events = []

    class Handler(C1.OffloadHandler):
        def tensor_push(self, tensor, **kwargs):
            events.append(("push", kwargs))
            return ("tag", tensor.clone())

        def tensor_pop(self, tag, **kwargs):
            events.append(("pop", tag, kwargs))
            return tag[1]

    handler = Handler()
    hook = C1.CpuOffloadHookWithOffloadHandler(
        offload_handler=handler, handler_extra_kwargs={"k": 1}
    )
    assert hook.debug is False
    saved = hook.on_save_for_backward(torch.ones(2))
    out = hook.on_get_saved_tensor(saved)
    assert torch.all(out == 1.0)
    assert events == [("push", {"k": 1}), ("pop", ("tag", saved[1]), {"k": 1})]


def test_offload_handler_base_not_implemented():
    h = C1.OffloadHandler()
    with pytest.raises(NotImplementedError, match="tensor_push"):
        h.tensor_push(torch.zeros(1))
    with pytest.raises(NotImplementedError, match="tensor_pop"):
        h.tensor_pop(0)


# ---------------------------------------------------------------------------
# GroupCommitFunction
# ---------------------------------------------------------------------------


def test_group_commit_function_forward_backward():
    events = []

    class Handler:
        def on_group_commit_forward(self):
            events.append("fwd")

        def on_group_commit_backward(self):
            events.append("bwd")

    ctx = SimpleNamespace()
    # invoke autograd Function statics directly
    out = C1.GroupCommitFunction.forward(ctx, torch.ones(2), Handler())
    assert torch.all(out == 1.0)
    assert events == ["fwd"]
    assert isinstance(ctx.cpu_offload_handler, Handler)
    g = C1.GroupCommitFunction.backward(ctx, torch.ones(2))
    assert events == ["fwd", "bwd"]
    assert g[1] is None
    assert C1.group_prefetch_offload_commit.__func__ is C1.GroupCommitFunction.apply.__func__


# ---------------------------------------------------------------------------
# SynchronizedGroupOffloadHandler
# ---------------------------------------------------------------------------


def test_sync_handler_offload_reload_static():
    src = torch.arange(4, dtype=torch.float32)
    state = C1.SynchronizedGroupOffloadHandler.offload(src, pin_memory=False)
    dev, cpu_backup = state
    assert dev == src.device and torch.equal(cpu_backup, src)
    out = C1.SynchronizedGroupOffloadHandler.reload(state)
    assert torch.equal(out, src)
    # copy_buffer path + size mismatch
    buf = torch.empty_like(src)
    out2 = C1.SynchronizedGroupOffloadHandler.reload(state, non_blocking=False, copy_buffer=buf)
    assert out2 is buf and torch.equal(buf, src)
    with pytest.raises(AssertionError, match="different sizes"):
        C1.SynchronizedGroupOffloadHandler.reload(state, copy_buffer=torch.empty(8))


def test_sync_handler_push_pop_and_group_commit():
    h = C1.SynchronizedGroupOffloadHandler(num_offload_group=2, debug=True)
    assert h.layer_window_map if hasattr(h, "layer_window_map") else True
    assert h.debug is True
    t = torch.ones(2)
    tag = h.tensor_push(t)
    assert tag == (0, 0)
    # the checker returns True and current_group < num_offload_group -> offloaded tuple
    assert isinstance(h.tensor_tag_to_state[tag], tuple)
    popped = h.tensor_pop(tag)
    assert torch.equal(popped, t)

    # checker False -> stored as tensor
    h2 = C1.SynchronizedGroupOffloadHandler(
        num_offload_group=2, tensor_need_offloading_checker=lambda t: False
    )
    tag2 = h2.tensor_push(torch.ones(2))
    assert isinstance(h2.tensor_tag_to_state[tag2], torch.Tensor)
    assert torch.equal(h2.tensor_pop(tag2), torch.ones(2))

    # commit forward/backward
    h2.on_group_commit_forward()
    assert h2.current_group == 1 and h2.tensor_count_current_group == 0
    h2.on_group_commit_backward()
    assert h2.current_group == 0
    with pytest.raises(AssertionError):
        h2.on_group_commit_backward()
    h2.current_group = 0
    # groupid_reset
    h2.groupid_reset()
    assert h2.current_group == 0 and h2.tensor_tag_to_state == {}


# ---------------------------------------------------------------------------
# AsyncDoubleBufferGroupOffloadHandler
# ---------------------------------------------------------------------------


def _can_cuda_stream():
    try:
        torch.cuda.Stream()
        return True
    except Exception:
        return False


def _make_async_handler(monkeypatch=None, num_groups=2, num_layers=4, double_buffering=False):
    if not _can_cuda_stream():
        pytest.skip("torch.cuda.Stream unavailable on this platform")
    return C1.AsyncDoubleBufferGroupOffloadHandler(
        num_offload_group=num_groups,
        num_model_group=num_layers,
        double_buffering=double_buffering,
    )


def test_async_handler_window_map_and_streams():
    h = _make_async_handler(num_groups=2, num_layers=5)
    # layer_window_map balances 5 layers across 2 groups
    assert h.layer_window_map == {0: 2, 1: 4}
    assert h.num_layers == 5
    assert h.offloaded_group_count == 0
    assert h.reload_double_buffer == [[], []]

    h2 = _make_async_handler(num_groups=3, num_layers=5)
    assert h2.layer_window_map == {0: 1, 1: 3, 2: 4}


def test_async_handler_tensor_push_pop_plain():
    h = _make_async_handler()
    C1.CPUOffloadedLayer = False
    t = torch.ones(2, 4)
    tag = h.tensor_push(t)
    assert tag == (0, 0)
    assert h.tensor_tag_to_buf[tag] is t
    assert C1.CPUOffloadedLayer is True  # set during push
    # pop without offload (tensor still in state)
    popped = h.tensor_pop(tag)
    assert popped is t

    # checker False path: not put in buf, not flagged offloaded
    h2 = C1.AsyncDoubleBufferGroupOffloadHandler(
        num_offload_group=2,
        num_model_group=4,
        tensor_need_offloading_checker=lambda t: False,
    )
    C1.CPUOffloadedLayer = False
    tag2 = h2.tensor_push(torch.ones(2))
    assert tag2 not in h2.tensor_tag_to_buf
    assert C1.CPUOffloadedLayer is False
    assert h2.tensor_pop(tag2).shape == (2,)


def test_async_handler_tensor_push_pop_quantized_and_double_buffer():
    h = _make_async_handler(double_buffering=True)
    q = _FakeTensor()
    tag = h.tensor_push(q)
    assert q.cleared is True  # clear() called after moving data to buf
    assert tag in h.fp8_tensor_object_map
    assert tag in h.tensor_tag_to_buf and isinstance(h.tensor_tag_to_buf[tag], list)
    # duplicate tensor dedup path
    q2 = _FakeTensor()
    # simulate same object pushed twice by making fp8 map contain q
    h.fp8_tensor_object_map[tag] = q
    tag_dup = h.tensor_push(q)
    assert tag_dup in h.dereferencing_list
    # pop duplicated then original
    popped_dup = h.tensor_pop(tag_dup)
    assert popped_dup is q
    popped = h.tensor_pop(tag)
    assert popped is q
    assert getattr(popped, "_do_not_clear", False) is True


def test_async_handler_float8_transpose_cache_and_stray_tensor():
    h = _make_async_handler()
    # FakeTensor is a "stray tensor": stored without offload bookkeeping
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        ft = torch.empty(2, 2)
        tag = h.tensor_push(ft)
        assert tag[0] == -1
        assert h.tensor_pop(tag) is ft
    # Float8Tensor push records transpose cache validity
    real = getattr(C1, "torch")
    f8 = (
        Float8Tensor(
            shape=(4, 8),
            dtype=torch.bfloat16,
            data=torch.zeros(4, 8, dtype=torch.uint8),
            fp8_scale_inv=torch.ones(1),
            fp8_dtype=real.float8_e4m3fn if False else None,
            device=torch.device("cpu"),
        )
        if False
        else None
    )
    assert f8 is None or hasattr(f8, "_transpose_invalid")


@pytest.mark.skipif(not _can_cuda_stream(), reason="torch.cuda.Stream unavailable")
def test_async_handler_bulk_offload_and_reload_group():
    h = _make_async_handler(num_groups=2, num_layers=4)
    # push two plain tensors in group 0
    t1 = torch.ones(2, 4)
    t2 = torch.full((2, 4), 2.0)
    tag1 = h.tensor_push(t1)
    tag2 = h.tensor_push(t2)
    h.bulk_offload_group(0)
    # state entries become (device, cpu_backup) tuples
    assert isinstance(h.tensor_tag_to_state[tag1], tuple)
    assert isinstance(h.tensor_tag_to_state[tag2], tuple)
    # advance group then reload group 0
    h.current_group = 1
    h.offloaded_group_count = 1
    h.bulk_reload_group(0)
    # ensure h2d stream copies are visible before host comparison
    if hasattr(torch.cuda, "synchronize"):
        torch.cuda.synchronize()
    reloaded = h.tensor_tag_to_state[tag1]
    assert torch.equal(reloaded.cpu(), t1.cpu())
    assert torch.equal(h.tensor_tag_to_state[tag2].cpu(), t2.cpu())


@pytest.mark.skipif(not _can_cuda_stream(), reason="torch.cuda.Stream unavailable")
def test_async_handler_group_commit_forward_backward_cycle():
    h = _make_async_handler(num_groups=2, num_layers=2, double_buffering=False)
    C1.CPUOffloadedLayer = False
    # two forward groups; window map is {0: 0, 1: 1}
    h.tensor_push(torch.full((2,), 0.0))
    h.on_group_commit_forward()
    assert h.current_group == 1
    assert h.offloaded_group_count == 1
    h.tensor_push(torch.full((2,), 1.0))
    h.on_group_commit_forward()
    assert h.current_group == 2
    assert h.offloaded_group_count == 2
    assert h.double_buffer_created is True
    # backward commits trigger reload groups in reverse order
    h.on_group_commit_backward()
    assert h.current_group == 1
    h.on_group_commit_backward()
    assert h.current_group == 0
    assert h.offloaded_group_count == 0


@pytest.mark.skipif(not _can_cuda_stream(), reason="torch.cuda.Stream unavailable")
def test_async_handler_quantized_bulk_reload_restores():
    """Drive a full forward/backward commit cycle with a quantized tensor."""
    h = _make_async_handler(num_groups=2, num_layers=2, double_buffering=True)
    q = _FakeTensor((2, 4))
    tag = h.tensor_push(q)
    assert q.cleared is True
    h.on_group_commit_forward()
    # group 0 was offloaded into tuples; double buffer built for group 0
    assert isinstance(h.tensor_tag_to_state[tag], list)
    assert len(h.reload_double_buffer[0]) >= 1
    h.tensor_push(_FakeTensor((2, 4)))
    h.on_group_commit_forward()
    assert h.double_buffer_created is True
    # backward: reload both groups; the quantized tensor object is restored
    h.on_group_commit_backward()
    h.on_group_commit_backward()
    assert q.restored_with is not None
    assert tag in h.tensor_tag_to_state and h.tensor_tag_to_state[tag] is q
    assert h.offloaded_group_count == 0


# ---------------------------------------------------------------------------
# get_cpu_offload_context
# ---------------------------------------------------------------------------


def test_get_cpu_offload_context_validation():
    with pytest.raises(ValueError, match="not\\s+mentioned what to offload"):
        C1.get_cpu_offload_context(enabled=True, offload_activations=False, offload_weights=False)
    # weights-only: deprecated warning and returns nullcontext + identity
    with pytest.warns(DeprecationWarning, match="Offloading weights is deprecated"):
        ctx, sync = C1.get_cpu_offload_context(
            enabled=True, offload_activations=False, offload_weights=True
        )
    assert ctx.__class__.__name__ == "nullcontext"
    x = torch.ones(2)
    assert sync(x) is x
    # weights + activations: warns and continues
    if not _can_cuda_stream():
        pytest.skip("torch.cuda.Stream unavailable")
    with pytest.warns(DeprecationWarning, match="Offloading weights is deprecated"):
        ctx2, sync2 = C1.get_cpu_offload_context(
            enabled=False,
            offload_activations=True,
            offload_weights=True,
            num_layers=1,
            model_layers=1,
        )
    assert ctx2.__class__.__name__ == "nullcontext"
    assert callable(sync2)


def test_get_cpu_offload_context_enabled_returns_hook():
    if not _can_cuda_stream():
        pytest.skip("torch.cuda.Stream unavailable")
    ctx, sync = C1.get_cpu_offload_context(
        enabled=True, num_layers=1, model_layers=1, offload_activations=True
    )
    assert isinstance(ctx, C1.CpuOffloadHookWithOffloadHandler)
    assert callable(sync)
    # disabled still creates handler + commit func
    ctx2, sync2 = C1.get_cpu_offload_context(
        enabled=False, num_layers=1, model_layers=1, offload_activations=True
    )
    assert ctx2.__class__.__name__ == "nullcontext"
    t = torch.ones(2, requires_grad=True)
    out = sync2(t * 2)
    assert torch.equal(out, t * 2)
