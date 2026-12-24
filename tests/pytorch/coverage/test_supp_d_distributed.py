# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/distributed.py。

目标模块：
    transformer_engine/pytorch/distributed.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * Monkey Patch 外部依赖（`torch.distributed` 的通信接口、`transformer_engine_torch`
      的 C++ 算子、triton kernel、`torch.distributed.fsdp` 的包装类），在单进程内
      真实执行 distributed.py 的 RNG 状态管理、checkpoint、collective 包装、
      各类量化张量 all-gather 分支、FSDP 辅助与异常/守卫路径。
    * 不 mock 被测函数本身；真实调用 gather_along_first_dim / reduce_scatter /
      allreduce / symmetric_* / prepare_te_modules_for_fsdp 等。
    * 设备统一用 `te_device_type()`；需要 CPU 张量的负向用例放 CPU 上。
    * 平台差异：musa 上设备端 `Float8Tensor.dequantize` 与 `tex.swap_first_dims`
      不可用，这些路径用假 tex 实现隔离；不影响真实的 Python 分支执行。
"""

import os
import types
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from transformer_engine import te_device_type, te_platform

import transformer_engine_torch as tex
from transformer_engine.pytorch import distributed as D
from transformer_engine.pytorch.tensor.float8_tensor import (
    Float8CurrentScalingQuantizer,
    Float8Quantizer,
    Float8Tensor,
)
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor, MXFP8Quantizer
from transformer_engine.pytorch.tensor import nvfp4_tensor as nv_mod
from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer, NVFP4Tensor
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import (
    Float8BlockQuantizer,
    Float8BlockwiseQTensor,
)
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage
from transformer_engine.pytorch.tensor.storage.mxfp8_tensor_storage import MXFP8TensorStorage
from transformer_engine.pytorch.tensor.storage.nvfp4_tensor_storage import NVFP4TensorStorage
from transformer_engine.pytorch.tensor.storage.float8_blockwise_tensor_storage import (
    Float8BlockwiseQTensorStorage,
)
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage

DEV = te_device_type()

# On metax the generic_gemm backward dgrad kernel (mm_kernel_nn) traps with
# `xnack(0x8): kernel causes atu address translation error` / illegal memory
# access, aborting the pytest process (same defect as the guarded
# test_supp_b_ops_basic/fused cases). Guard the checkpoint tests that run a
# real TE Linear forward+backward on device; other platforms keep running them.
_METAX = os.environ.get("PLATFORM", "").lower() in ("metax", "c550")
_needs_device_gemm = pytest.mark.skipif(
    _METAX,
    reason=(
        "metax generic_gemm backward kernel traps with an illegal memory access "
        "(mm_kernel_nn xnack/ATU fault); device GEMM forward+backward aborts the process"
    ),
)


@pytest.fixture(autouse=True)
def _align_is_cuda_with_platform(monkeypatch):
    """Align `Tensor.is_cuda` with the platform device type on vendor builds.

    `_CheckpointFunction.forward` queries `FP8GlobalStateManager.is_fp8_enabled()`,
    and device-tensor creation helpers rely on standard cuda semantics.
    """
    if DEV != "cuda":
        real = torch.Tensor.is_cuda
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: self.device.type == DEV))
        yield
        monkeypatch.setattr(torch.Tensor, "is_cuda", real)
    else:
        yield


@pytest.fixture(autouse=True)
def _clear_dist_caches():
    D.get_distributed_world_size.cache_clear()
    D.get_distributed_rank.cache_clear()
    orig_states = D.get_all_rng_states()
    D.set_all_rng_states({})
    yield
    D.set_all_rng_states({})
    D.get_distributed_world_size.cache_clear()
    D.get_distributed_rank.cache_clear()
    del orig_states


@pytest.fixture(autouse=True)
def _sync_device_default_generators(monkeypatch):
    """Populate torch.cuda.default_generators when the platform module owns them.

    distributed.py's _get_cuda_rng_state/_set_cuda_rng_state index
    torch.cuda.default_generators. Ascend's npu_patch points TE_PLATFORM at
    torch_npu.npu without mirroring its default generators into torch.cuda, so
    the tuple stays empty and indexing raises IndexError. Mirror the platform's
    generators when torch.cuda has none (same approach as the MUSA patches).
    """
    current = getattr(torch.cuda, "default_generators", None)
    if current:
        yield
        return
    platform = te_platform()
    generators = getattr(platform, "default_generators", None)
    if not generators:
        yield
        return
    monkeypatch.setattr(torch.cuda, "default_generators", generators, raising=False)
    yield


def _rht_sign_mask_supported():
    """Device bool LShift is unsupported on some vendor runtimes (ascend/kunlun)."""
    try:
        v = torch.tensor([1.0, -1.0], device=DEV)
        return bool(((v == -1) << 0).cpu().any().cpu().item())
    except Exception:
        return False


def _cpu_sign_from_vector(vector):
    mask = 0
    for i, v in enumerate(vector.cpu().tolist()):
        if v == -1:
            mask |= 1 << i
    return mask


@pytest.fixture(autouse=True)
def _isolate_nvfp4_rht_sign_mask(monkeypatch):
    """Evaluate get_sign_from_vector on CPU when device bool-shift is missing.

    NVFP4Quantizer() computes the RHT sign mask in its constructor. Some
    vendor runtimes (ascend) reject device bool << int; running the same
    bitmask loop on CPU values keeps the real constructor logic executing.
    """
    if not _rht_sign_mask_supported():
        monkeypatch.setattr(nv_mod, "get_sign_from_vector", _cpu_sign_from_vector)
    yield


# ---------------------------------------------------------------------------
# helpers: fake external dependencies
# ---------------------------------------------------------------------------


def _fake_dist(monkeypatch, world_size=2, rank=0, initialized=True):
    """Patch torch.distributed external interfaces for collective tests."""
    rec = []

    def fake_all_gather_into_tensor(out, inp, group=None, async_op=False):
        rec.append(("all_gather_into_tensor", tuple(out.shape), tuple(inp.shape), async_op))
        n = min(out.numel(), inp.numel())
        out.view(-1)[:n].copy_(inp.reshape(-1)[:n])
        return _FakeWork("AG") if async_op else None

    def fake_all_gather(out_list, inp, group=None, async_op=False):
        rec.append(("all_gather", len(out_list), tuple(inp.shape), async_op))
        for o in out_list:
            o.copy_(inp)
        return _FakeWork("AG_LIST") if async_op else None

    def fake_reduce_scatter_tensor(out, inp, group=None, async_op=False):
        rec.append(("reduce_scatter_tensor", tuple(out.shape), tuple(inp.shape), async_op))
        return _FakeWork("RS") if async_op else None

    def fake_all_reduce(inp, group=None, async_op=False):
        rec.append(("all_reduce", tuple(inp.shape), async_op))
        return _FakeWork("AR") if async_op else None

    class FakeCoalesce:
        def __init__(self, group=None, device=None, async_ops=False):
            self.async_ops = async_ops
            rec.append(("coalesce_enter", async_ops))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            rec.append(("coalesce_exit",))
            return False

        def wait(self):
            rec.append(("coalesce_wait",))

    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    monkeypatch.setattr(dist, "all_gather", fake_all_gather)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", fake_reduce_scatter_tensor)
    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(dist, "_coalescing_manager", FakeCoalesce)
    D.get_distributed_world_size.cache_clear()
    D.get_distributed_rank.cache_clear()
    return rec


class _FakeTex:
    """Fake external `transformer_engine_torch` ops (quantize/create_empty/transpose).

    Only external C++/vendor extension calls are replaced; Python logic in
    distributed.py and the tensor storage classes runs unchanged.
    Output layouts mirror the C++ create_tensor implementations.
    """

    def __init__(self):
        self.calls = []

    @staticmethod
    def _round_up(v, m):
        return ((v + m - 1) // m) * m

    def _mx_shape(self, shape):
        m = 1
        for d in shape[:-1]:
            m *= d
        k = shape[-1]
        row_scale = (self._round_up(m, 128), self._round_up(k // 32, 4))
        col_scale = (self._round_up(m // 32, 4), self._round_up(k, 128))
        return row_scale, col_scale

    def _build(self, quantizer, shape, dtype, device, pin_memory=False):
        shape = list(shape)
        dev = torch.device(device)
        if isinstance(quantizer, (Float8Quantizer, Float8CurrentScalingQuantizer)):
            scale = getattr(quantizer, "scale", None)
            if scale is None:
                scale = torch.ones(1, device=dev)
            transpose = None
            if getattr(quantizer, "columnwise_usage", False):
                transpose = torch.zeros(
                    (shape[-1],) + tuple(shape[:-1]), dtype=torch.uint8, device=dev
                )
            return Float8Tensor(
                shape=shape,
                dtype=dtype,
                data=torch.zeros(shape, dtype=torch.uint8, device=dev),
                fp8_scale_inv=scale,
                fp8_dtype=quantizer.dtype,
                data_transpose=transpose,
                device=dev,
            )
        if isinstance(quantizer, MXFP8Quantizer):
            rs, cs = self._mx_shape(shape)
            col = getattr(quantizer, "columnwise_usage", True)
            return MXFP8Tensor(
                shape=shape,
                dtype=dtype,
                rowwise_data=torch.zeros(shape, dtype=torch.uint8, device=dev),
                rowwise_scale_inv=torch.zeros(rs, dtype=torch.uint8, device=dev),
                columnwise_data=(
                    torch.zeros(shape, dtype=torch.uint8, device=dev) if col else None
                ),
                columnwise_scale_inv=(
                    torch.zeros(cs, dtype=torch.uint8, device=dev) if col else None
                ),
                fp8_dtype=quantizer.dtype,
                quantizer=quantizer,
                with_gemm_swizzled_scales=False,
                device=dev,
            )
        if isinstance(quantizer, Float8BlockQuantizer):
            row = getattr(quantizer, "rowwise_usage", True)
            col = getattr(quantizer, "columnwise_usage", True)
            return Float8BlockwiseQTensor(
                shape=shape,
                dtype=dtype,
                rowwise_data=(torch.zeros(shape, dtype=torch.uint8, device=dev) if row else None),
                rowwise_scale_inv=(
                    torch.zeros(quantizer.get_scale_shape(shape, False), device=dev)
                    if row
                    else None
                ),
                columnwise_data=(
                    torch.zeros((shape[-1],) + tuple(shape[:-1]), dtype=torch.uint8, device=dev)
                    if col
                    else None
                ),
                columnwise_scale_inv=(
                    torch.zeros(quantizer.get_scale_shape(shape, True), device=dev) if col else None
                ),
                fp8_dtype=quantizer.dtype,
                quantizer=quantizer,
                is_2D_scaled=quantizer.block_scaling_dim == 2,
                device=dev,
            )
        if isinstance(quantizer, NVFP4Quantizer):
            row = getattr(quantizer, "rowwise_usage", True)
            col = getattr(quantizer, "columnwise_usage", True)
            packed = list(shape[:-1]) + [shape[-1] // 2]
            col_shape = NVFP4Quantizer.get_columnwise_shape(shape)
            col_packed = list(col_shape[:-1]) + [col_shape[-1] // 2]
            return NVFP4Tensor(
                shape=shape,
                dtype=dtype,
                rowwise_data=(torch.zeros(packed, dtype=torch.uint8, device=dev) if row else None),
                rowwise_scale_inv=(
                    torch.zeros(
                        quantizer.get_scale_shape(shape, False), dtype=torch.uint8, device=dev
                    )
                    if row
                    else None
                ),
                columnwise_data=(
                    torch.zeros(col_packed, dtype=torch.uint8, device=dev) if col else None
                ),
                columnwise_scale_inv=(
                    torch.zeros(
                        quantizer.get_scale_shape(shape, True), dtype=torch.uint8, device=dev
                    )
                    if col
                    else None
                ),
                amax_rowwise=torch.zeros(1, device=dev) if row else None,
                amax_columnwise=torch.ones(1, device=dev) if col else None,
                fp4_dtype=quantizer.dtype,
                quantizer=quantizer,
                with_gemm_swizzled_scales=False,
                device=dev,
            )
        raise TypeError(f"unsupported quantizer {type(quantizer).__name__}")

    def quantize(self, tensor, quantizer, *args, **kwargs):
        self.calls.append(("quantize", type(quantizer).__name__))
        return self._build(quantizer, list(tensor.shape), tensor.dtype, tensor.device)

    def create_empty_quantized_tensor(self, quantizer, shape, dtype, device, pin_memory):
        self.calls.append(("create_empty", type(quantizer).__name__, list(shape)))
        return self._build(quantizer, shape, dtype, device, pin_memory)

    def create_empty(self, quantizer, shape, dtype, device, pin_memory):
        return self._build(quantizer, shape, dtype, device, pin_memory)

    def dequantize(self, tensor, otype):
        self.calls.append(("dequantize", type(tensor).__name__))
        shape = tuple(tensor.size()) if hasattr(tensor, "size") else (1,)
        return torch.ones(shape, dtype=torch.float32, device=DEV)

    def fp8_transpose(self, data, fp8_dtype, out=None):
        self.calls.append(("fp8_transpose", tuple(data.shape)))
        res = torch.zeros(
            (data.shape[-1],) + tuple(data.shape[:-1]), dtype=torch.uint8, device=data.device
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    def swap_first_dims(self, tensor, out=None):
        self.calls.append(("swap_first_dims", tuple(tensor.shape)))
        res = tensor.transpose(0, 1).contiguous()
        if out is not None:
            out.copy_(res)
            return out
        return res


class _FakeWork:
    """Minimal async Work handle for patched torch.distributed collectives."""

    def __init__(self, tag):
        self.tag = tag
        self.waited = 0

    def wait(self):
        self.waited += 1
        return True


class _FakeGroup:
    """Hashable fake process group (distributed lru_cache needs hashable args)."""

    def __init__(self, name="g"):
        self.group_name = name


def _patch_tex(monkeypatch):
    """Patch external tex ops on the shared transformer_engine_torch object.

    All TE modules (`distributed`, `quantized_tensor`, tensor storages) hold
    the same imported tex object, so patching its op attributes isolates the
    external C++/vendor calls for the whole Python call chain.
    """
    fake = _FakeTex()
    real = getattr(D, "tex", None)
    for name in (
        "quantize",
        "create_empty_quantized_tensor",
        "fp8_transpose",
        "swap_first_dims",
        "dequantize",
    ):
        # raising=False: vendor builds may lack some ops (musa has no
        # create_empty_quantized_tensor); the fake still needs to provide them.
        monkeypatch.setattr(real, name, getattr(fake, name), raising=False)
    return fake


def _make_f8_quantizer(device, **kw):
    dev = torch.device(device)
    return Float8Quantizer(
        scale=torch.ones(1, device=dev),
        amax=torch.ones(1, device=dev),
        fp8_dtype=tex.DType.kFloat8E4M3,
        **kw,
    )


def _make_f8_storage(shape=(4, 8), device="cpu", transpose=None):
    dev = torch.device(device)
    return Float8TensorStorage(
        data=torch.zeros(shape, dtype=torch.uint8, device=dev),
        fp8_scale_inv=torch.ones(1, device=dev),
        fp8_dtype=tex.DType.kFloat8E4M3,
        fake_dtype=torch.bfloat16,
        data_transpose=transpose,
    )


# ---------------------------------------------------------------------------
# RNG state helpers / trackers
# ---------------------------------------------------------------------------


def test_all_rng_states_get_set():
    D.set_all_rng_states([])
    assert D.get_all_rng_states() == []
    marker = [object()]
    D.set_all_rng_states(marker)
    assert D.get_all_rng_states() is marker
    D.set_all_rng_states({})


def test_graph_safe_rng_available_returns_bool():
    assert isinstance(D.graph_safe_rng_available(), bool)


def test_is_graph_safe_rng_state():
    # Tensor state is never graph-safe.
    assert D.is_graph_safe_rng_state(torch.zeros(4)) is False


def test_lazy_init_and_get_cuda_rng_state():
    D._lazy_init()
    state = D._get_cuda_rng_state(graph_safe=False)
    assert isinstance(state, torch.Tensor)
    # device specified as str / int / torch.device all accepted
    s_str = D._get_cuda_rng_state(device=DEV, graph_safe=False)
    s_int = D._get_cuda_rng_state(device=0, graph_safe=False)
    s_dev = D._get_cuda_rng_state(device=torch.device(DEV, 0), graph_safe=False)
    assert s_str.shape == state.shape
    assert s_int.shape == state.shape
    assert s_dev.shape == state.shape


def test_set_cuda_rng_state_roundtrip():
    D._lazy_init()
    orig = D._get_cuda_rng_state(graph_safe=False)
    D._set_cuda_rng_state(orig.clone(), graph_safe=False)
    D._set_cuda_rng_state(orig.clone(), device=DEV, graph_safe=False)
    D._set_cuda_rng_state(orig.clone(), device=0, graph_safe=False)
    after = D._get_cuda_rng_state(graph_safe=False)
    assert after.shape == orig.shape


def test_set_cuda_rng_state_graph_safe_path():
    if not D.graph_safe_rng_available():
        pytest.skip("device generators don't support graph-safe state")
    D._lazy_init()
    try:
        state = D._get_cuda_rng_state(graph_safe=True)
    except NotImplementedError:
        pytest.skip("graphsafe_get_state not supported by this torch build")
    D._set_cuda_rng_state(state, graph_safe=True)


def test_get_cuda_rng_state_clone_graph_safe():
    if not D.graph_safe_rng_available():
        pytest.skip("device generators don't support graph-safe state")
    D._lazy_init()
    try:
        state = D._get_cuda_rng_state(clone=True, graph_safe=True)
    except NotImplementedError:
        pytest.skip("clone_state not supported by this torch build")
    # Ascend proxies torch.Generator to _GeneratorProxy while the cloned
    # generator is a raw torch._C.Generator, so accept both.
    assert isinstance(state, (torch.Generator, torch._C.Generator))


def test_set_tensor_model_parallel_attributes():
    t = torch.zeros(4)
    D.set_tensor_model_parallel_attributes(t, is_parallel=True, dim=0, stride=2)
    assert t.tensor_model_parallel is True
    assert t.partition_dim == 0
    assert t.partition_stride == 2
    # second call raises because attributes already exist
    with pytest.raises(RuntimeError, match="already has attribute"):
        D.set_tensor_model_parallel_attributes(t, False, 0, 1)


def test_initialize_affine_weight_gpu_paths():
    w = torch.zeros(8)
    D.initialize_affine_weight_gpu(w, lambda x: x.fill_(1.0), None)
    assert torch.all(w == 1.0)
    assert getattr(w, "tensor_model_parallel", False) is True

    w2 = torch.zeros(8)

    # set_tp_attributes=False + tracker fork context
    class Tracker:
        def __init__(self):
            self.entered = False

        def fork(self):
            tracker = self

            class _Ctx:
                def __enter__(self):
                    tracker.entered = True

                def __exit__(self, *a):
                    return False

            return _Ctx()

    tr = Tracker()
    D.initialize_affine_weight_gpu(w2, lambda x: x.fill_(2.0), lambda: tr, set_tp_attributes=False)
    assert torch.all(w2 == 2.0)
    assert tr.entered
    assert not hasattr(w2, "tensor_model_parallel")


def test_get_distributed_world_size_uninitialized(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert D.get_distributed_world_size(None) == 1


def test_get_distributed_rank_uninitialized_raises(monkeypatch):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="not initialized"):
        D.get_distributed_rank(None)


def test_get_distributed_world_size_and_rank_initialized(monkeypatch):
    _fake_dist(monkeypatch, world_size=4, rank=3)
    assert D.get_distributed_world_size(None) == 4
    assert D.get_distributed_rank(None) == 3


def test_activation_recompute_forward_context():
    D.activation_recompute_forward._is_first_fp8_module.clear()
    ctx = SimpleNamespace(is_first_fp8_module=True, fp8_enabled=False)
    orig_qstate = D.FP8GlobalStateManager.quantization_state
    D.FP8GlobalStateManager.quantization_state = ctx
    try:
        with D.activation_recompute_forward(activation_recompute=True, recompute_phase=False):
            assert D.is_fp8_activation_recompute_enabled() is False  # fp8 disabled
            assert D.in_fp8_activation_recompute_phase() is False
        assert D.is_fp8_activation_recompute_enabled() is False
        assert D.in_fp8_activation_recompute_phase() is False
        # recompute phase pops the stashed is_first_fp8_module
        D.activation_recompute_forward._is_first_fp8_module[:] = [True]
        with D.activation_recompute_forward(activation_recompute=True, recompute_phase=True):
            assert ctx.is_first_fp8_module is True
        assert not D.activation_recompute_forward._is_first_fp8_module
    finally:
        D.FP8GlobalStateManager.quantization_state = orig_qstate


def test_get_activation_recompute_contexts():
    fwd, rec = D.get_activation_recompute_contexts()
    assert isinstance(fwd, D.activation_recompute_forward)
    assert fwd.recompute_phase is False
    assert rec.recompute_phase is True


def test_get_active_autocast_contexts_current_torch():
    gpu_ctx, cpu_ctx = D._get_active_autocast_contexts()
    assert gpu_ctx is not None and cpu_ctx is not None


def test_get_active_autocast_contexts_legacy_branch(monkeypatch):
    monkeypatch.setattr(D, "torch_version", lambda: (2, 3, 0))
    gpu_ctx, cpu_ctx = D._get_active_autocast_contexts()
    assert gpu_ctx is not None and cpu_ctx is not None


def test_has_te_modules_and_te_classes():
    classes = D.get_te_classes()
    assert len(classes) == 7
    assert D.has_te_modules(torch.nn.Linear(2, 2)) is False
    assert D.has_te_modules(lambda x: x) is True
    assert D._is_te_module(torch.nn.Linear(2, 2)) is False


# ---------------------------------------------------------------------------
# CudaRNGStatesTracker
# ---------------------------------------------------------------------------


def test_rng_tracker_add_get_set_reset():
    tracker = D.CudaRNGStatesTracker()
    tracker.add("a", 123)
    assert "a" in tracker.get_states()
    with pytest.raises(RuntimeError, match="seed 123 already exists"):
        tracker.add("b", 123)
    with pytest.raises(RuntimeError, match="cuda rng state a already exists"):
        tracker.add("a", 456)
    with pytest.raises(KeyError, match="is not added"):
        with tracker.fork("missing"):
            pass
    states = tracker.get_states()
    tracker.set_states(states)
    assert D.get_all_rng_states() == states
    tracker.reset()
    assert tracker.get_states() == {}


def test_rng_tracker_fork_restores_state():
    tracker = D.CudaRNGStatesTracker()
    tracker.add("a", 123)
    before = D._get_cuda_rng_state(graph_safe=False)
    with tracker.fork("a"):
        torch.cuda.synchronize()
    after = D._get_cuda_rng_state(graph_safe=False)
    assert torch.equal(before, after)


def test_rng_tracker_add_non_graph_safe_branch(monkeypatch):
    monkeypatch.setattr(D, "graph_safe_rng_available", lambda: False)
    tracker = D.CudaRNGStatesTracker()
    tracker.add("legacy", 7)
    assert "legacy" in tracker.states_
    with tracker.fork("legacy"):
        torch.cuda.synchronize()
    assert "legacy" in tracker.states_


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------


def test_checkpoint_non_te_function_both_modes():
    x = torch.randn(4, 8, device=DEV, requires_grad=True)

    def fn(t):
        return (t * 2.0).sum()

    y = D.checkpoint(fn, x, use_reentrant=True)
    y.backward()
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))

    x2 = torch.randn(4, 8, device=DEV, requires_grad=True)
    y2 = D.checkpoint(fn, x2, use_reentrant=False)
    y2.backward()
    assert torch.allclose(x2.grad, torch.full_like(x2, 2.0))


def test_checkpoint_deprecated_positional_args(monkeypatch):
    x = torch.randn(4, 8, device=DEV, requires_grad=True)

    def fn(t):
        return (t * 3.0).sum()

    tracker = D.CudaRNGStatesTracker()
    with pytest.warns(DeprecationWarning, match="deprecated"):
        y = D.checkpoint(fn, False, lambda: tracker, None, x, use_reentrant=True)
    y.backward()
    assert torch.allclose(x.grad, torch.full_like(x, 3.0))


@_needs_device_gemm
def test_checkpoint_te_module_reentrant():
    from transformer_engine.pytorch.module import Linear

    m = Linear(8, 8, params_dtype=torch.float32, device=DEV)
    x = torch.randn(2, 8, device=DEV, requires_grad=True)
    y = D.checkpoint(m, x, use_reentrant=True)
    y.sum().backward()
    assert y.shape == (2, 8)
    assert x.grad is not None and m.weight.grad is not None


@_needs_device_gemm
def test_checkpoint_te_module_non_reentrant():
    from transformer_engine.pytorch.module import Linear

    m = Linear(8, 8, params_dtype=torch.float32, device=DEV)
    x = torch.randn(2, 8, device=DEV, requires_grad=True)
    y = D.checkpoint(m, x, use_reentrant=False)
    y.sum().backward()
    assert y.shape == (2, 8)
    assert x.grad is not None and m.weight.grad is not None


def test_checkpoint_distribute_saved_activations_requires_pg(monkeypatch):
    from transformer_engine.pytorch.module import Linear

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    m = Linear(8, 8, params_dtype=torch.float32, device=DEV)
    x = torch.randn(2, 8, device=DEV, requires_grad=True)
    with pytest.raises(RuntimeError, match="distribute_saved_activations=True"):
        D.checkpoint(m, x, use_reentrant=True, distribute_saved_activations=True)


@_needs_device_gemm
def test_checkpoint_non_reentrant_distribute_warns():
    from transformer_engine.pytorch.module import Linear

    m = Linear(8, 8, params_dtype=torch.float32, device=DEV)
    x = torch.randn(2, 8, device=DEV, requires_grad=True)
    with pytest.warns(UserWarning, match="no effect when `use_reentrant=False`"):
        y = D.checkpoint(m, x, use_reentrant=False, distribute_saved_activations=True)
    y.sum().backward()
    assert y.shape == (2, 8)


@_needs_device_gemm
def test_checkpoint_custom_context_fn_and_kwargs():
    from transformer_engine.pytorch.module import Linear
    import contextlib

    entered = []

    @contextlib.contextmanager
    def ctx_fn():
        entered.append("enter")
        yield

    m = Linear(8, 8, params_dtype=torch.float32, device=DEV)
    x = torch.randn(2, 8, device=DEV, requires_grad=True)
    y = D.checkpoint(
        m,
        x,
        use_reentrant=True,
        context_fn=lambda: (ctx_fn(), ctx_fn()),
    )
    y.sum().backward()
    assert y.shape == (2, 8)
    assert entered


@_needs_device_gemm
def test_checkpoint_grad_disallowed():
    from transformer_engine.pytorch.module import Linear

    m = Linear(8, 8, params_dtype=torch.float32, device=DEV)
    x = torch.randn(2, 8, device=DEV, requires_grad=True)
    y = D.checkpoint(m, x, use_reentrant=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(y.sum(), x)


def test_checkpoint_frame_rng_cache_and_restore():
    calls = []

    class Tracker:
        def __init__(self):
            self.state = {"a": torch.zeros(1)}

        def get_states(self):
            return self.state

        def set_states(self, s):
            calls.append(("set_states", sorted(s.keys())))
            self.state = s

    frame = D._CheckpointFrame(lambda *a, **k: None, lambda: Tracker())
    frame.cache_rng_states(forward=True)
    frame.cache_rng_states(forward=False)
    frame.restore_rng_states(forward=True)
    frame.restore_rng_states(forward=False)
    assert calls

    frame2 = D._CheckpointFrame(lambda *a, **k: None, None)
    frame2.cache_rng_states(forward=True)
    frame2.restore_rng_states(forward=True)
    assert frame2.graph_safe_rng_state is False


class _FakeGraphSafeGenerator(torch.Generator):
    """Generator subclass exposing the graph-safe API on every platform.

    Some device builds (enflame GCU) ship a torch.Generator whose
    graphsafe_get_state() raises NotImplementedError even though the
    torch.Generator class has the attribute, so graph_safe_rng_available()
    reports True. Overriding the methods here lets the checkpoint frame's
    graph-safe detection branch run as real Python logic.
    """

    def __init__(self):
        super().__init__()
        self._graph_safe_state = object()

    def graphsafe_get_state(self):
        return self._graph_safe_state

    def graphsafe_set_state(self, state):
        self._graph_safe_state = state

    def clone_state(self):
        return self


def test_checkpoint_frame_graph_safe_detection(monkeypatch):
    gen = _FakeGraphSafeGenerator()
    tracker = SimpleNamespace(get_states=lambda: {"a": gen}, set_states=lambda s: None)
    monkeypatch.setattr(D, "graph_safe_rng_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "default_generators", [gen], raising=False)
    frame = D._CheckpointFrame(lambda *a, **k: None, lambda: tracker)
    frame.cache_rng_states(forward=True)
    assert frame.graph_safe_rng_state is True
    assert len(frame.fwd_rng_states) == 3


def test_checkpoint_hooks_pack_unpack():
    frame = D._CheckpointFrame(lambda *a, **k: None, None)
    frame.recomputed = []
    hook = D._recomputation_hook(frame)
    t = torch.ones(2, requires_grad=True)
    with hook:
        y = t * t
    assert len(frame.recomputed) >= 1
    assert all(not r.requires_grad for r in frame.recomputed)
    assert frame.recomputed[0].shape == (2,)

    frame2 = D._CheckpointFrame(lambda *a, **k: None, None)
    action = []

    def recompute_fn(*a, **k):
        action.append("recompute")
        with torch.enable_grad():
            q = torch.ones(2, requires_grad=True)
            (q * q).sum()  # saved tensors are packed into frame2.recomputed

    frame2.recompute_fn = recompute_fn
    frame2.recomputed = []
    frame2.cache_rng_states(forward=True)
    h2 = D._checkpoint_hook(frame2, (), {})
    # Drive the unpack hook indirectly through saved_tensors_hooks
    t2 = torch.ones(2, requires_grad=True)
    with h2:
        z = t2 * t2  # mul by non-scalar saves both operands for pack_hook
    (z * 1).sum().backward()
    assert action
    assert frame2.count >= 1


def test_use_reentrant_flag_reflects_checkpoint(monkeypatch):
    x = torch.randn(2, 4, device=DEV)
    D.checkpoint(lambda t: t + 1, x, use_reentrant=False)
    assert D.use_reentrant_activation_recompute() is False
    D.checkpoint(lambda t: t + 1, x, use_reentrant=True)
    assert D.use_reentrant_activation_recompute() is True


# ---------------------------------------------------------------------------
# Collective wrappers
# ---------------------------------------------------------------------------


def test_reduce_scatter_along_first_dim_world_size_one(monkeypatch):
    _fake_dist(monkeypatch, world_size=1, rank=0)
    inp = torch.randn(4, 8, device=DEV)
    out, handle = D.reduce_scatter_along_first_dim(inp, None)
    assert out is inp and handle is None


def test_reduce_scatter_along_first_dim_divisible_error(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    bad = torch.zeros(5, 8, device=DEV)
    with pytest.raises(ValueError, match="divisible by tensor parallel size"):
        D.reduce_scatter_along_first_dim(bad, None)


def test_reduce_scatter_along_first_dim_success(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=1)
    inp = torch.randn(4, 8, device=DEV)
    out, handle = D.reduce_scatter_along_first_dim(inp, None, async_op=False)
    assert tuple(out.shape) == (2, 8)
    assert handle is None
    assert rec and rec[0][0] == "reduce_scatter_tensor"

    out2, handle2 = D.reduce_scatter_along_first_dim(inp, None, async_op=True)
    assert isinstance(handle2, _FakeWork)
    assert tuple(out2.shape) == (2, 8)


def test_split_tensor_into_1d_equal_chunks(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=1)
    base = torch.arange(8, dtype=torch.float32, device=DEV)
    # view branch (new_buffer=False)
    view = D.split_tensor_into_1d_equal_chunks(base, None, new_buffer=False)
    assert torch.equal(view, base.view(-1)[4:8])
    # new buffer branch
    buf = D.split_tensor_into_1d_equal_chunks(base, None, new_buffer=True)
    assert torch.equal(buf, base.view(-1)[4:8])
    assert buf.data_ptr() != base.data_ptr()


def test_gather_split_1d_tensor(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    local = torch.arange(4, dtype=torch.float32, device=DEV)
    gathered = D.gather_split_1d_tensor(local, None)
    assert tuple(gathered.shape) == (8,)
    assert rec and rec[0][0] == "all_gather_into_tensor"


def test_allreduce_world_size_one(monkeypatch):
    _fake_dist(monkeypatch, world_size=1, rank=0)
    inp = torch.randn(4, device=DEV)
    out, handle = D.allreduce(inp, None)
    assert out is inp and handle is None


def test_allreduce_world_size_two(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    inp = torch.randn(4, device=DEV)
    out, handle = D.allreduce(inp, None, async_op=True)
    assert out is inp and isinstance(handle, _FakeWork)
    assert rec[0][0] == "all_reduce"


def test_gather_along_first_dim_world_size_one(monkeypatch):
    _fake_dist(monkeypatch, world_size=1, rank=0)
    inp = torch.randn(4, 8, device=DEV)
    out, handle = D.gather_along_first_dim(inp, None)
    assert out is inp and handle is None

    # world_size==1 with quantizer quantizes the input
    fake_tex = _patch_tex(monkeypatch)
    q = _make_f8_quantizer(DEV)
    out2, handle2 = D.gather_along_first_dim(inp, None, quantizer=q)
    assert isinstance(out2, Float8Tensor)
    assert handle2 is None
    assert any(c[0] == "quantize" for c in fake_tex.calls)


def test_gather_along_first_dim_plain_tensor(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    inp = torch.randn(4, 8, device=DEV)
    out, handle = D.gather_along_first_dim(inp, None, async_op=True)
    assert tuple(out.shape) == (8, 8)
    assert isinstance(handle, _FakeWork)
    assert rec[-1][0] == "all_gather_into_tensor"


def test_gather_along_first_dim_fp8_tensor_storage_with_quantizer(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    stor = _make_f8_storage(shape=(4, 8), device=DEV)
    q = _make_f8_quantizer(DEV, rowwise=True, columnwise=True)
    out, handle = D.gather_along_first_dim(stor, None, quantizer=q)
    assert isinstance(out, Float8TensorStorage)
    assert tuple(out._data.shape) == (8, 8)
    assert handle is None
    assert rec and any(r[0] == "all_gather_into_tensor" for r in rec)


def test_gather_along_first_dim_fp8_async_transpose(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    fake_tex = _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "is_non_tn_fp8_gemm_supported", lambda: False)
    stor = _make_f8_storage(shape=(4, 8), device=DEV)
    q = _make_f8_quantizer(DEV, rowwise=True, columnwise=True)
    out, handle = D.gather_along_first_dim(stor, None, async_op=True, quantizer=q)
    # transpose needed -> waits sync and clears handle
    assert handle is None
    assert any(c[0] == "fp8_transpose" for c in fake_tex.calls)
    assert any(r[0] == "all_gather_into_tensor" for r in rec)


def test_gather_along_first_dim_fp8_validation_errors(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    inp = torch.randn(4, 8, device=DEV)
    # non-FP8 quantizer -> _all_gather_fp8 only called for Float8 quantizer/storage
    # wrong quantizer type passed to _all_gather_fp8 directly
    with pytest.raises(ValueError, match="Got non-FP8 quantizer"):
        D._all_gather_fp8(inp, None, quantizer=MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3))
    with pytest.raises(TypeError, match="Expected quantizer to be Float8Quantizer"):
        D._all_gather_fp8(inp, None, quantizer=None)
    # Float8 storage without quantizer -> explicitly unsupported
    stor = _make_f8_storage(shape=(4, 8), device=DEV)
    with pytest.raises(RuntimeError, match="Float8TensorStorage is not supported yet"):
        D._all_gather_fp8(stor, None, quantizer=None)


def test_gather_along_first_dim_fp8_tensor_with_quantizer(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    fake_tex = _patch_tex(monkeypatch)
    # Float8Tensor (not storage) path: sets _data/_transpose/_transpose_invalid
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    t8 = Float8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        data=torch.zeros(4, 8, dtype=torch.uint8, device=DEV),
        fp8_scale_inv=torch.ones(1, device=DEV),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    q = _make_f8_quantizer(DEV, rowwise=True, columnwise=False)
    out, handle = D.gather_along_first_dim(t8, None, quantizer=q)
    assert isinstance(out, Float8TensorStorage)
    assert tuple(out._data.shape) == (8, 8)
    assert out._transpose is None and out._transpose_invalid is True
    assert rec


def test_gather_along_first_dim_blockwise_paths(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "pad_columnwise_scale_inv", lambda t: t)  # triton pad kernel isolated
    # 1) plain tensor + blockwise quantizer with unsupported dim -> fallback
    inp = torch.randn(4, 8, device=DEV)
    bq = Float8BlockQuantizer(
        fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False, block_scaling_dim=2
    )
    with pytest.warns(UserWarning, match="Performing all-gather in high precision"):
        out, handle = D.gather_along_first_dim(inp, None, quantizer=bq)
    assert isinstance(out, Float8BlockwiseQTensor)
    assert handle is None
    assert rec and rec[-1][0] == "all_gather_into_tensor"

    # 2) valid blockwise quantizer, plain tensor -> quantize then gather
    bq1 = Float8BlockQuantizer(
        fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True, block_scaling_dim=1
    )
    inp_bw = torch.randn(128, 128, device=DEV)
    out2, handle2 = D.gather_along_first_dim(inp_bw, None, quantizer=bq1)
    assert isinstance(out2, Float8BlockwiseQTensor)
    assert handle2 is None

    # 3) async path returns _AsyncHandle wrapping coalescing manager
    out3, handle3 = D.gather_along_first_dim(inp_bw, None, async_op=True, quantizer=bq1)
    assert isinstance(handle3, D._AsyncHandle)
    assert isinstance(out3, Float8BlockwiseQTensor)
    handle3.wait()
    handle3.wait()  # second wait is a no-op
    assert any(r[0] == "coalesce_wait" for r in rec)

    # 4) error validations
    with pytest.raises(ValueError, match="Quantizer is missing"):
        D._start_all_gather_fp8_blockwise(inp, None, quantizer=None)
    with pytest.raises(ValueError, match="Got non-FP8 blockwise quantizer"):
        D._start_all_gather_fp8_blockwise(
            inp, None, quantizer=MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3)
        )
    with pytest.raises(ValueError, match="Invalid type for input tensor"):
        D._start_all_gather_fp8_blockwise("bad", None, quantizer=bq1)
    # storage with no data
    empty_stor = Float8BlockwiseQTensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        fake_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="without any data"):
        D._start_all_gather_fp8_blockwise(empty_stor, None, quantizer=bq1)


def test_gather_along_first_dim_blockwise_storage_usage_mismatch(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "pad_columnwise_scale_inv", lambda t: t)
    stor = Float8BlockwiseQTensorStorage(
        rowwise_data=torch.zeros(128, 128, dtype=torch.uint8, device=DEV),
        rowwise_scale_inv=torch.ones(1, 128, device=DEV),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        fake_dtype=torch.bfloat16,
    )
    bq = Float8BlockQuantizer(
        fp8_dtype=tex.DType.kFloat8E4M3, rowwise=False, columnwise=True, block_scaling_dim=1
    )
    # quantizer requires columnwise data but storage only has rowwise -> dequantize/requantize
    monkeypatch.setattr(stor, "dequantize", lambda dtype=None: torch.zeros(128, 128, device=DEV))
    with pytest.warns(UserWarning, match="do not have matching usages"):
        out, handle = D.gather_along_first_dim(stor, None, quantizer=bq)
    assert isinstance(out, Float8BlockwiseQTensor)


def test_gather_along_first_dim_mxfp8_paths(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=64 // 2)  # rank value unused here
    _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "is_non_tn_fp8_gemm_supported", lambda: True)
    mq = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    # input storage with padded rowwise scales to trigger slice branches
    stor = MXFP8TensorStorage(
        rowwise_data=torch.zeros(64, 128, dtype=torch.uint8, device=DEV),
        rowwise_scale_inv=torch.zeros(128, 4, dtype=torch.uint8, device=DEV),
        columnwise_data=torch.zeros(64, 128, dtype=torch.uint8, device=DEV),
        columnwise_scale_inv=torch.zeros(4, 128, dtype=torch.uint8, device=DEV),
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=mq,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.bfloat16,
    )
    out, handle = D.gather_along_first_dim(stor, None, quantizer=mq)
    assert isinstance(out, MXFP8TensorStorage)
    assert handle is None
    assert any(r[0] == "coalesce_enter" for r in rec)

    # async
    out2, handle2 = D.gather_along_first_dim(stor, None, async_op=True, quantizer=mq)
    assert handle2 is not None

    # mismatch usage warning
    monkeypatch.setattr(stor, "dequantize", lambda dtype=None: torch.zeros(64, 128, device=DEV))
    mq_rowonly = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    stor_colonly = MXFP8TensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=torch.zeros(64, 128, dtype=torch.uint8, device=DEV),
        columnwise_scale_inv=torch.zeros(4, 128, dtype=torch.uint8, device=DEV),
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=mq,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.bfloat16,
    )
    monkeypatch.setattr(
        stor_colonly, "dequantize", lambda dtype=None: torch.zeros(64, 128, device=DEV)
    )
    with pytest.warns(UserWarning, match="do not have matching usages"):
        out3, _ = D.gather_along_first_dim(stor_colonly, None, quantizer=mq_rowonly)
    assert isinstance(out3, MXFP8TensorStorage)

    # errors
    with pytest.raises(ValueError, match="Got MXFP8 input tensor without any data"):
        D._all_gather_mxfp8(
            MXFP8TensorStorage(
                rowwise_data=None,
                rowwise_scale_inv=None,
                columnwise_data=None,
                columnwise_scale_inv=None,
                fp8_dtype=tex.DType.kFloat8E4M3,
                quantizer=mq,
                with_gemm_swizzled_scales=False,
                fake_dtype=torch.bfloat16,
            ),
            None,
            quantizer=mq,
        )
    with pytest.raises(ValueError, match="Invalid type for input tensor"):
        D._all_gather_mxfp8("bad", None, quantizer=mq)
    with pytest.raises(TypeError, match="Expected MXFP8Quantizer"):
        D.gather_along_first_dim(
            MXFP8TensorStorage(
                rowwise_data=torch.zeros(2, 32, dtype=torch.uint8, device=DEV),
                rowwise_scale_inv=torch.zeros(2, 4, dtype=torch.uint8, device=DEV),
                columnwise_data=None,
                columnwise_scale_inv=None,
                fp8_dtype=tex.DType.kFloat8E4M3,
                quantizer=mq,
                with_gemm_swizzled_scales=False,
                fake_dtype=torch.bfloat16,
            ),
            None,
            quantizer=None,
        )


def test_gather_along_first_dim_mxfp8_plain_tensor_fallback(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    mq = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3)
    # 1D tensor not quantizable -> high precision all-gather
    inp = torch.randn(8, device=DEV)
    with pytest.warns(UserWarning, match="Performing all-gather in high precision"):
        out, handle = D.gather_along_first_dim(inp, None, quantizer=mq)
    assert isinstance(out, MXFP8Tensor)
    assert handle is None

    # quantizable plain tensor -> quantize via fake tex
    inp2 = torch.randn(64, 128, device=DEV)
    out2, handle2 = D.gather_along_first_dim(inp2, None, quantizer=mq)
    assert isinstance(out2, MXFP8Tensor)


def test_gather_along_first_dim_nvfp4_paths(monkeypatch):
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "pad_columnwise_scale_inv", lambda t: t)
    nq = NVFP4Quantizer(fp4_dtype=tex.DType.kFloat4E2M1, rowwise=True, columnwise=True)
    inp = torch.randn(32, 64, device=DEV)
    out, handle = D.gather_along_first_dim(inp, None, quantizer=nq)
    assert isinstance(out, NVFP4Tensor)
    assert handle is None
    assert any(r[0] == "coalesce_enter" for r in rec)

    # async returns _NVFP4AllGatherAsyncHandle
    out2, handle2 = D.gather_along_first_dim(inp, None, async_op=True, quantizer=nq)
    assert isinstance(handle2, D._NVFP4AllGatherAsyncHandle)
    handle2.wait()
    handle2.wait()

    # errors
    with pytest.raises(ValueError, match="Invalid type for input tensor"):
        D._all_gather_nvfp4("bad", None, quantizer=nq)
    empty = NVFP4TensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=None,
        columnwise_scale_inv=None,
        amax_rowwise=None,
        amax_columnwise=None,
        fp4_dtype=tex.DType.kFloat4E2M1,
        quantizer=nq,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.bfloat16,
    )
    with pytest.raises(ValueError, match="No data found"):
        D._all_gather_nvfp4(empty, None, quantizer=nq)
    with_data = NVFP4TensorStorage(
        rowwise_data=torch.zeros(16, 16, dtype=torch.uint8, device=DEV),
        rowwise_scale_inv=torch.zeros(128, 4, dtype=torch.uint8, device=DEV),
        columnwise_data=None,
        columnwise_scale_inv=None,
        amax_rowwise=torch.zeros(1, device=DEV),
        amax_columnwise=None,
        fp4_dtype=tex.DType.kFloat4E2M1,
        quantizer=nq,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.bfloat16,
    )
    with pytest.raises(TypeError, match="Expected NVFP4Quantizer"):
        D.gather_along_first_dim(with_data, None, quantizer=None)


def test_gather_along_first_dim_nvfp4_rowonly_none_shape_error(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "pad_columnwise_scale_inv", lambda t: t)
    nq = NVFP4Quantizer(fp4_dtype=tex.DType.kFloat4E2M1, rowwise=True, columnwise=False)
    # columnwise-only storage but quantizer requires rowwise data ->
    # triggers rowwise shape None error inside the coalesced block
    stor = NVFP4TensorStorage(
        rowwise_data=None,
        rowwise_scale_inv=None,
        columnwise_data=torch.zeros(32, 32, dtype=torch.uint8, device=DEV),
        columnwise_scale_inv=torch.zeros(128, 4, device=DEV),
        amax_rowwise=None,
        amax_columnwise=torch.ones(1, device=DEV),
        fp4_dtype=tex.DType.kFloat4E2M1,
        quantizer=nq,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.bfloat16,
    )
    monkeypatch.setattr(stor, "dequantize", lambda dtype=None: torch.zeros(32, 64, device=DEV))
    with pytest.warns(UserWarning, match="do not have matching usages"):
        with pytest.raises(RuntimeError, match="in_shape is None but rowwise_usage is True"):
            D.gather_along_first_dim(stor, None, quantizer=nq)


def test_gather_along_first_dim_nvfp4_plain_fallback(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    nq = NVFP4Quantizer(fp4_dtype=tex.DType.kFloat4E2M1)
    inp = torch.randn(8, device=DEV)  # 1D not quantizable
    with pytest.warns(UserWarning, match="Performing all-gather in high precision"):
        out, handle = D.gather_along_first_dim(inp, None, quantizer=nq)
    assert isinstance(out, NVFP4Tensor)
    assert handle is None


def test_gather_along_first_dim_unsupported_quantized_fallbacks(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    _patch_tex(monkeypatch)
    inp = torch.randn(4, 8, device=DEV)

    # custom/unknown quantizer -> high precision with warning
    class WeirdQuantizer:
        called = False

        def __call__(self, t):
            WeirdQuantizer.called = True
            return t

    with pytest.warns(UserWarning, match="unsupported quantized tensor"):
        out, handle = D.gather_along_first_dim(inp, None, quantizer=WeirdQuantizer())
    assert tuple(out.shape) == (8, 8)
    assert WeirdQuantizer.called is True
    assert handle is None

    # QuantizedTensorStorage input with unsupported quantizer -> dequantize then gather
    class _DummyQStorage(QuantizedTensorStorage):
        _dtype = torch.float32

        def __init__(self, shape=(4, 8)):
            self._shape = torch.Size(shape)
            self._device = torch.device(DEV)
            self.dequant_calls = 0

        def size(self, *a):
            return self._shape

        @property
        def device(self):
            return self._device

        def dequantize(self, *, dtype=None):
            self.dequant_calls += 1
            return torch.zeros(self._shape, dtype=dtype or torch.float32, device=DEV)

    stor = _DummyQStorage((4, 8))
    with pytest.warns(UserWarning, match="unsupported quantized tensor"):
        out2, handle2 = D.gather_along_first_dim(stor, None, quantizer=WeirdQuantizer())
    assert tuple(out2.shape) == (8, 8)
    assert stor.dequant_calls == 1

    # QuantizedTensorStorage without quantizer -> dequantize + plain gather
    stor2 = _DummyQStorage((4, 8))
    with pytest.warns(UserWarning, match="unsupported quantized tensor"):
        out3, handle3 = D.gather_along_first_dim(stor2, None, quantizer=None)
    assert tuple(out3.shape) == (8, 8)
    assert stor2.dequant_calls == 1


def test_gather_along_first_dim_debug_tensor(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    from transformer_engine.debug.pytorch.debug_quantization import DebugQuantizedTensor

    def make_dqt(row, col, same=False):
        t = torch.zeros(4, 8, dtype=torch.float32, device=DEV)
        return DebugQuantizedTensor(
            rowwise_gemm_tensor=row,
            columnwise_gemm_tensor=row if same else col,
            quantizer=SimpleNamespace(parent_quantizer=None),
            layer_name="l",
            tensor_name="t",
        )

    # both rowwise and columnwise present and distinct
    dqt = make_dqt(torch.zeros(4, 8, device=DEV), torch.zeros(4, 8, device=DEV))
    out, handle = D.gather_along_first_dim(dqt, None)
    assert isinstance(out, DebugQuantizedTensor)
    assert handle is None
    assert tuple(out.rowwise_gemm_tensor.shape) == (8, 8)
    assert tuple(out.columnwise_gemm_tensor.shape) == (8, 8)

    # same object for both -> avoids double all-gather
    shared = torch.zeros(4, 8, device=DEV)
    dqt2 = make_dqt(shared, shared, same=True)
    out2, handle2 = D.gather_along_first_dim(dqt2, None)
    assert out2.columnwise_gemm_tensor is out2.rowwise_gemm_tensor

    # rowwise None, columnwise present
    dqt3 = make_dqt(None, torch.zeros(4, 8, device=DEV))
    out3, _ = D.gather_along_first_dim(dqt3, None, quantizer=SimpleNamespace(parent_quantizer=None))
    assert out3.rowwise_gemm_tensor is None
    assert tuple(out3.columnwise_gemm_tensor.shape) == (8, 8)


def test_swap_first_dims_helpers():
    monkeypatch = pytest.MonkeyPatch()
    try:
        _patch_tex(monkeypatch)
        t = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        out = D._swap_first_dims(t, world_size=2)
        assert tuple(out.shape) == (1, 24)
        with pytest.raises(ValueError, match="Wrong number of dimensions"):
            D._swap_first_dims(torch.zeros(4), 2)
        with pytest.raises(ValueError, match="not divisible"):
            D._swap_first_dims(torch.zeros(3, 4), 2)
    finally:
        monkeypatch.undo()


def test_finish_all_gather_fp8_blockwise(monkeypatch):
    fake_tex = _patch_tex(monkeypatch)
    out = Float8BlockwiseQTensorStorage(
        rowwise_data=torch.zeros(8, 8, dtype=torch.uint8, device=DEV),
        rowwise_scale_inv=torch.zeros(4, 2, device=DEV),
        columnwise_data=torch.zeros(8, 8, dtype=torch.uint8, device=DEV),
        columnwise_scale_inv=torch.zeros(4, 2, device=DEV),
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        fake_dtype=torch.bfloat16,
    )
    inter_row = torch.zeros(4, 2, device=DEV)
    inter_col = torch.zeros(8, 8, dtype=torch.uint8, device=DEV)
    res = D._finish_all_gather_fp8_blockwise(out, 2, inter_row, inter_col)
    assert res is out
    assert sum(1 for c in fake_tex.calls if c[0] == "swap_first_dims") == 2
    # both None -> no swap calls
    fake_tex.calls.clear()
    D._finish_all_gather_fp8_blockwise(out, 2, None, None)
    assert not fake_tex.calls


def test_async_handle_wait_with_post_process():
    called = []

    class Handle:
        def __init__(self):
            self.waited = 0

        def wait(self):
            self.waited += 1

    h = Handle()
    ah = D._AsyncHandle(
        h,
        post_process_function=lambda a, b=None, *, c=None: called.append((a, b, c)),
        post_process_function_args=(1, 2),
        post_process_function_kwargs={"c": 3},
    )
    ah.wait()
    ah.wait()
    assert h.waited == 1
    assert called == [(1, 2, 3)]
    assert ah._synchronized is True

    # default args/kwargs None branches
    h2 = Handle()
    ah2 = D._AsyncHandle(h2, post_process_function=lambda *a, **k: called.append("noparams"))
    ah2.wait()
    assert called[-1] == "noparams"
    h3 = Handle()
    ah3 = D._AsyncHandle(h3)
    ah3.wait()
    assert h3.waited == 1


def test_post_process_nvfp4_gather(monkeypatch):
    fake_tex = _patch_tex(monkeypatch)
    monkeypatch.setattr(D, "pad_columnwise_scale_inv", lambda t: t)
    out = NVFP4TensorStorage(
        rowwise_data=torch.zeros(4, 32, dtype=torch.uint8, device=DEV),
        rowwise_scale_inv=torch.zeros(4, 4, device=DEV),
        columnwise_data=torch.zeros(4, 32, dtype=torch.uint8, device=DEV),
        columnwise_scale_inv=torch.zeros(4, 4, device=DEV),
        amax_rowwise=torch.zeros(1, device=DEV),
        amax_columnwise=torch.ones(1, device=DEV),
        fp4_dtype=tex.DType.kFloat4E2M1,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        fake_dtype=torch.bfloat16,
    )

    class Handle:
        def wait(self):
            pass

    D._post_process_nvfp4_gather(
        out,
        torch.zeros(4, 32, dtype=torch.uint8, device=DEV),
        torch.zeros(4, 4, device=DEV),
        2,
        handle=Handle(),
    )
    assert sum(1 for c in fake_tex.calls if c[0] == "swap_first_dims") == 2
    # handle=None path
    D._post_process_nvfp4_gather(
        out,
        torch.zeros(4, 32, dtype=torch.uint8, device=DEV),
        torch.zeros(4, 4, device=DEV),
        2,
        handle=None,
    )


# ---------------------------------------------------------------------------
# Symmetric memory / FSDP helpers
# ---------------------------------------------------------------------------


def test_get_symmetric_memory_tensor_cache(monkeypatch):
    calls = []

    class FakeSymm:
        def empty(self, numel, dtype=None, device=None):
            calls.append(("empty", numel))
            return torch.zeros(numel, dtype=dtype, device=device)

        def rendezvous(self, msg, group=None):
            calls.append(("rendezvous",))

    monkeypatch.setattr(D, "symm_mem", FakeSymm())
    group = SimpleNamespace(group_name="pg_test")
    dev = torch.device(DEV)
    D.symmetric_mem_cache.clear()
    t1 = D.get_symmetric_memory_tensor(16, torch.float32, dev, group, tag="x")
    t2 = D.get_symmetric_memory_tensor(16, torch.float32, dev, group, tag="x")
    assert t1 is t2
    assert sum(1 for c in calls if c[0] == "empty") == 1
    assert sum(1 for c in calls if c[0] == "rendezvous") == 1
    D.symmetric_mem_cache.clear()


def test_symm_mem_alloc(monkeypatch):
    calls = []

    class FakeSymm:
        backend = "NCCL"

        def get_backend(self, device):
            calls.append(("get_backend",))
            return "OTHER"

        def set_backend(self, b):
            calls.append(("set_backend", b))

        def empty(self, *shape, dtype=None, device=None):
            calls.append(("empty", shape))
            return torch.zeros(shape, dtype=dtype, device=device)

        def rendezvous(self, t, group=None):
            calls.append(("rendezvous",))

    monkeypatch.setattr(D, "HAS_TORCH_SYMMETRIC", True)
    monkeypatch.setattr(D, "symm_mem", FakeSymm())
    group = SimpleNamespace(group_name="g")
    t = D.symm_mem_alloc((4, 8), torch.float32, group, device=torch.device(DEV))
    assert tuple(t.shape) == (4, 8)
    assert ("set_backend", "NCCL") in calls

    # HAS_TORCH_SYMMETRIC False -> RuntimeError
    monkeypatch.setattr(D, "HAS_TORCH_SYMMETRIC", False)
    with pytest.raises(RuntimeError, match="symm_mem_alloc requires PyTorch"):
        D.symm_mem_alloc((4, 8), torch.float32, group, device=torch.device(DEV))


def test_symmetric_all_reduce_errors_and_nccl(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    inp = torch.randn(8, device=DEV)
    with pytest.raises(RuntimeError, match="Async symmetric ops are not supported"):
        D.symmetric_all_reduce(inp, async_op=True)
    monkeypatch.setattr(D, "HAS_TORCH_SYMMETRIC", False)
    with pytest.raises(RuntimeError, match="Could not import symmetric memory"):
        D.symmetric_all_reduce(inp)
    monkeypatch.setattr(D, "HAS_TORCH_SYMMETRIC", True)

    # world_size == 1 bypass
    D.get_distributed_world_size.cache_clear()
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
    out, handle = D.symmetric_all_reduce(inp, tp_group=None)
    assert out is inp and handle is None

    # world_size == 2, nccl type
    D.get_distributed_world_size.cache_clear()
    rec = _fake_dist(monkeypatch, world_size=2, rank=0)
    grp = _FakeGroup("g")
    out2, handle2 = D.symmetric_all_reduce(inp, tp_group=grp, all_reduce_type="nccl")
    assert out2 is inp and handle2 is None
    assert rec and rec[-1][0] == "all_reduce"

    # unsupported type
    with pytest.raises(TypeError, match="All reduce type bogus is not supported"):
        D.symmetric_all_reduce(inp, tp_group=grp, all_reduce_type="bogus")


def test_symmetric_all_reduce_symm_mem_impls(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    monkeypatch.setattr(D, "HAS_TORCH_SYMMETRIC", True)
    group = _FakeGroup("g")
    D.symmetric_mem_cache.clear()
    calls = []

    class FakeSymm:
        def empty(self, numel, dtype=None, device=None):
            return torch.zeros(numel, dtype=dtype, device=device)

        def rendezvous(self, msg, group=None):
            calls.append(("rendezvous",))

    monkeypatch.setattr(D, "symm_mem", FakeSymm())
    impl_calls = []

    class FakeOps:
        pass

    def make_impl(name):
        def impl(t, op, group_name):
            impl_calls.append((name, op, group_name, tuple(t.shape)))
            t.mul_(2.0)

        return impl

    fake_ns = FakeOps()
    for name in ("multimem_all_reduce_", "two_shot_all_reduce_", "one_shot_all_reduce"):
        setattr(fake_ns, name, make_impl(name))
    monkeypatch.setattr(torch.ops, "symm_mem", fake_ns)

    for reduce_type, impl_name in (
        ("multimem_all_reduce", "multimem_all_reduce_"),
        ("two_shot", "two_shot_all_reduce_"),
        ("one_shot", "one_shot_all_reduce"),
    ):
        inp = torch.ones(8, device=DEV)
        out, handle = D.symmetric_all_reduce(inp, tp_group=group, all_reduce_type=reduce_type)
        assert out is inp and handle is None
        assert torch.allclose(inp, torch.full_like(inp, 2.0))
        assert impl_calls[-1][0] == impl_name
        # cached input: second call hits the is_cached branch
        out2, _ = D.symmetric_all_reduce(out, tp_group=group, all_reduce_type=reduce_type)
        assert torch.allclose(out2, torch.full_like(inp, 4.0))
    D.symmetric_mem_cache.clear()


def test_fsdp_scatter_and_gather_tensors(monkeypatch):
    # fsdp_group None -> no-op returning []
    assert D._fsdp_scatter_tensors(None, torch.zeros(2, 2)) == []
    D._fsdp_gather_tensors(None, [torch.Size([2, 2])], torch.zeros(2, 2)) is None

    _fake_dist(monkeypatch, world_size=2, rank=0)
    t = torch.arange(4, dtype=torch.float32, device=DEV).reshape(2, 2).clone()
    shapes = D._fsdp_scatter_tensors(None, t, None)
    assert shapes == []
    fgrp = _FakeGroup("g")
    shapes2 = D._fsdp_scatter_tensors(fgrp, t, None)
    assert len(shapes2) == 2
    assert shapes2[0] == torch.Size([2, 2])
    assert shapes2[1] is None
    # tensor data was split into 1D equal chunks
    assert tuple(t.shape) == (2,)

    # gather with mismatch shapes/tensors
    with pytest.raises(ValueError, match="Number of tensors and tensor shapes must be equal"):
        D._fsdp_gather_tensors(fgrp, [torch.Size([2, 2])], t, t)

    # gather with shape None for a real tensor -> RuntimeError
    with pytest.raises(RuntimeError, match="shape is None for a non-None tensor"):
        D._fsdp_gather_tensors(fgrp, [None], t)

    # valid gather restores full tensor
    t2 = torch.zeros(2, device=DEV)
    D._fsdp_gather_tensors(fgrp, [torch.Size([2, 2])], t2)
    assert tuple(t2.shape) == (2, 2)


def test_fsdp_scatter_with_quantized_tensor(monkeypatch):
    _fake_dist(monkeypatch, world_size=2, rank=0)
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor

    t8 = Float8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        data=torch.zeros(4, 8, dtype=torch.uint8, device=DEV),
        data_transpose=torch.zeros(8, 4, dtype=torch.uint8, device=DEV),
        fp8_scale_inv=torch.ones(1, device=DEV),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    shapes = D._fsdp_scatter_tensors(_FakeGroup("g"), t8)
    # Float8Tensor has get_data_tensors -> returns (data, transpose)
    assert len(shapes) == 2


def test_get_module_fsdp_state_branches(monkeypatch):
    class State:
        process_group = SimpleNamespace(group_name="pg")

    class ModuleDirect(torch.nn.Module):
        def _get_fsdp_state(self):
            return State()

    m = ModuleDirect()
    assert isinstance(D._get_module_fsdp_state(m), State)

    # cached parent state
    class Cached(torch.nn.Module):
        pass

    c = Cached()
    c._te_cached_parent_fsdp_state = State()
    assert isinstance(D._get_module_fsdp_state(c), State)

    # lookup in _module_state_mapping
    import torch.distributed._composable_state as cs

    parent = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU())

    class ParentFSDP(torch.nn.Module):
        def __init__(self, sub):
            super().__init__()
            self.child = sub

        def _get_fsdp_state(self):
            return State()

    pfsdp = ParentFSDP(parent[1])
    orig_mapping = cs._module_state_mapping
    try:
        cs._module_state_mapping = {pfsdp: State()}
        found = D._get_module_fsdp_state(pfsdp.child)
        assert isinstance(found, State)
        assert hasattr(pfsdp.child, "_te_cached_parent_fsdp_state")

        # module not in any fsdp parent -> RuntimeError
        orphan = torch.nn.Linear(2, 2)
        other = ParentFSDP(torch.nn.Linear(2, 2))
        cs._module_state_mapping = {other: State()}
        with pytest.raises(RuntimeError, match="not FSDP-wrapped"):
            D._get_module_fsdp_state(orphan)
    finally:
        cs._module_state_mapping = orig_mapping


def test_prepare_te_modules_for_fsdp_type_error():
    with pytest.raises(TypeError, match="Root module must be FSDP-wrapped"):
        D.prepare_te_modules_for_fsdp(torch.nn.Linear(2, 2))


def test_prepare_te_modules_for_fsdp_te_module_paths(monkeypatch):
    from transformer_engine.pytorch.module import Linear as TELinear

    class FakeFSDP(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def _get_fsdp_state(self):
            return State()

    class State:
        process_group = SimpleNamespace(group_name="pg")

    monkeypatch.setattr(D, "FSDP", FakeFSDP)
    monkeypatch.setattr(D, "_get_fsdp_states_with_modules", lambda root: ([], []))
    monkeypatch.setattr(D, "_get_module_fsdp_state", lambda root: State())

    te_mod = TELinear(4, 4, params_dtype=torch.float32, device=DEV)
    root = FakeFSDP(te_mod)
    D.prepare_te_modules_for_fsdp(root)
    assert te_mod.fsdp_group is State.process_group or te_mod.fsdp_group is not None

    # non-TE root is untouched
    plain = FakeFSDP(torch.nn.Linear(4, 4))
    D.prepare_te_modules_for_fsdp(plain)
    assert not hasattr(plain.module, "fsdp_group")

    # TE module with primary_weights_in_fp8 -> RuntimeError
    # (the guard inspects the FSDP wrapper's primary_weights_in_fp8 attribute)
    te_mod2 = TELinear(4, 4, params_dtype=torch.float32, device=DEV)
    root_pw = FakeFSDP(te_mod2)
    root_pw.primary_weights_in_fp8 = True
    with pytest.raises(RuntimeError, match="primary weights in FP8 cannot be FSDP-wrapped"):
        D.prepare_te_modules_for_fsdp(root_pw)

    # root without valid state -> RuntimeError
    monkeypatch.setattr(D, "_get_module_fsdp_state", lambda root: None)
    te_mod3 = TELinear(4, 4, params_dtype=torch.float32, device=DEV)
    with pytest.raises(RuntimeError, match="does not have a valid _FSDPState"):
        D.prepare_te_modules_for_fsdp(FakeFSDP(te_mod3))


def test_prepare_te_modules_for_fsdp_submodules(monkeypatch):
    from transformer_engine.pytorch.module import Linear as TELinear

    class FakeFSDP(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

    class State:
        process_group = SimpleNamespace(group_name="pg")

    monkeypatch.setattr(D, "FSDP", FakeFSDP)
    sub_te = TELinear(4, 4, params_dtype=torch.float32, device=DEV)
    sub_fsdp = FakeFSDP(sub_te)
    root_module = torch.nn.Sequential(torch.nn.Linear(4, 4))
    root = FakeFSDP(root_module)
    state = State()
    monkeypatch.setattr(D, "_get_module_fsdp_state", lambda r: state)

    # first call: submodule loop sets fsdp_group on TE submodule
    monkeypatch.setattr(D, "_get_fsdp_states_with_modules", lambda r: ([state], [sub_fsdp]))
    D.prepare_te_modules_for_fsdp(root)
    assert sub_te.fsdp_group is state.process_group

    # TE submodule with primary FP8 weights -> RuntimeError
    sub_te2 = TELinear(4, 4, params_dtype=torch.float32, device=DEV)
    sub_te2.primary_weights_in_fp8 = True
    sub_fsdp2 = FakeFSDP(sub_te2)
    monkeypatch.setattr(D, "_get_fsdp_states_with_modules", lambda r: ([state], [sub_fsdp2]))
    with pytest.raises(RuntimeError, match="primary weights in FP8 cannot be FSDP-wrapped"):
        D.prepare_te_modules_for_fsdp(root)


def test_fully_sharded_data_parallel_wrapper_class():
    # The wrapper subclasses torch FSDP; verify class relationship without init.
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    assert issubclass(D.FullyShardedDataParallel, FSDP)
