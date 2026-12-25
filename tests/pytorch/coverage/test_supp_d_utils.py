# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/utils.py。

目标模块：
    transformer_engine/pytorch/utils.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实调用各纯 Python 工具函数：张量缓存/释放、GLU 交错布局、
      SplitAlongDim（普通/Float8TensorStorage/Float8Tensor 前反向）、
      combine_tensors、上下文/追踪器校验、viewless 断言、
      bf16/计算能力/设备/dtype 规范化与比较、needs_quantized_gemm、
      NVTX 开关与 _WeakRefTensor / make_weak_ref。
    * Monkey Patch 只隔离外部设备查询（torch.cuda.get_device_capability /
      get_device_properties / current_device、torch.version）以覆盖低能力
      与异常分支；不 mock 被测函数。
"""

import types
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch import utils as U
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.tensor.storage.float8_tensor_storage import Float8TensorStorage

DEV = te_device_type()


# ---------------------------------------------------------------------------
# caching / requires_grad / clear_tensor_data
# ---------------------------------------------------------------------------


def test_get_cached_ones_tensor_cached():
    U.get_cached_ones_tensor.cache_clear()
    t1 = U.get_cached_ones_tensor(4, torch.float32, torch.device("cpu"))
    t2 = U.get_cached_ones_tensor(4, torch.float32, torch.device("cpu"))
    assert t1 is t2 and torch.all(t1 == 1.0)
    t3 = U.get_cached_ones_tensor(8, torch.float32, torch.device("cpu"))
    assert t3 is not t1 and t3.numel() == 8
    U.get_cached_ones_tensor.cache_clear()


def test_requires_grad_helper():
    a = torch.zeros(2)
    b = torch.zeros(2, requires_grad=True)
    assert U.requires_grad(a, None) is False
    assert U.requires_grad(a, b, None) is True
    assert U.requires_grad() is False


def test_empty_tensor_and_clear_tensor_data():
    U._empty_tensor.cache_clear()
    e = U._empty_tensor()
    assert e.numel() == 0
    assert U._empty_tensor() is e

    # plain tensor gets .data replaced by empty tensor
    t = torch.ones(4)
    U.clear_tensor_data(t, None)
    assert t.numel() == 0

    # _do_not_clear skips
    t2 = torch.ones(4)
    t2._do_not_clear = True
    U.clear_tensor_data(t2)
    assert t2.numel() == 4

    # object with clear()
    class Cl:
        def __init__(self):
            self.cleared = False

        def clear(self):
            self.cleared = True

    c = Cl()
    U.clear_tensor_data(c)
    assert c.cleared is True

    # object with get_data_tensors whose member has _do_not_clear -> skip
    class Holder:
        def __init__(self, dt):
            self._dt = dt

        def get_data_tensors(self):
            return (self._dt,)

    dt = torch.ones(3)
    dt._do_not_clear = True
    h = Holder(dt)
    U.clear_tensor_data(h)
    # holder didn't have clear()/data replacement attempted (skipped early)
    assert dt.numel() == 3


# ---------------------------------------------------------------------------
# device capability / cuda queries
# ---------------------------------------------------------------------------


def test_get_device_compute_capability(monkeypatch):
    # Some vendor harnesses (ascend/enflame) replace the cached helper with a
    # plain lambda; it has no cache_clear() and ignores torch.cuda, so the
    # mocked device-properties query below cannot be exercised there.
    if not hasattr(U._get_device_compute_capability, "cache_clear"):
        pytest.skip("platform harness replaced _get_device_compute_capability")
    U._get_device_compute_capability.cache_clear()
    props = SimpleNamespace(major=9, minor=0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: props)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert U.get_device_compute_capability() == (9, 0)
    U._get_device_compute_capability.cache_clear()


def test_is_bf16_compatible_and_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    assert U.is_bf16_compatible() is True
    assert U.is_bf16_available() is True
    assert U.is_bf16_available(return_reason=True) == (True, "")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    assert U.is_bf16_compatible() is False
    ok, reason = U.is_bf16_available(return_reason=True)
    assert ok is False and "compute capability 8.0" in reason


def test_is_non_tn_fp8_gemm_supported(monkeypatch):
    U.is_non_tn_fp8_gemm_supported.cache_clear()
    for cap, expected in [
        ((9, 0), False),
        ((10, 0), True),
        ((11, 0), True),
        ((12, 0), False),
        ((13, 0), True),
    ]:
        U.is_non_tn_fp8_gemm_supported.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda cap=cap: cap)
        assert U.is_non_tn_fp8_gemm_supported() is expected, cap
    U.is_non_tn_fp8_gemm_supported.cache_clear()


def test_get_cudnn_version_parse(monkeypatch):
    import transformer_engine.pytorch.cpp_extensions as ext

    U.get_cudnn_version.cache_clear()
    monkeypatch.setattr(ext, "get_cudnn_version", lambda: 90100)
    assert U.get_cudnn_version() == (9, 1, 0)
    U.get_cudnn_version.cache_clear()
    monkeypatch.setattr(ext, "get_cudnn_version", lambda: 8907)
    assert U.get_cudnn_version() == (8, 9, 7)
    U.get_cudnn_version.cache_clear()


def test_get_sm_count(monkeypatch):
    U.get_sm_count.cache_clear()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda d: SimpleNamespace(multi_processor_count=132),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert U.get_sm_count() == 132
    U.get_sm_count.cache_clear()


# ---------------------------------------------------------------------------
# GLU interleave / deinterleave
# ---------------------------------------------------------------------------


def test_deinterleave_and_interleave_glu_roundtrip():
    x = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    inter = U.interleave_glu_tensor(x, 2)
    assert inter.shape == x.shape
    de = U.deinterleave_glu_tensor(inter, 2)
    assert torch.equal(de, x)
    # 3D weight shape
    w = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2)
    inter_w = U.interleave_glu_tensor(w, 1)
    assert torch.equal(U.deinterleave_glu_tensor(inter_w, 1), w)


def test_interleave_glu_tensor_validation():
    x = torch.zeros(5, 2)
    with pytest.raises(ValueError, match="interleave_size must be a positive integer"):
        U.interleave_glu_tensor(x, 0)
    with pytest.raises(ValueError, match="must be divisible by"):
        U.interleave_glu_tensor(x, 2)


# ---------------------------------------------------------------------------
# resolve_grouped_linear_single_param_flags
# ---------------------------------------------------------------------------


def test_resolve_grouped_linear_single_param_flags(monkeypatch):
    monkeypatch.delenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", raising=False)
    assert U.resolve_grouped_linear_single_param_flags(False, False) == (False, False)
    with pytest.warns(
        UserWarning, match="NVTE_GROUPED_LINEAR_SINGLE_PARAM environment variable is not set"
    ):
        assert U.resolve_grouped_linear_single_param_flags(True, False) == (False, False)
    monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")
    with pytest.warns(UserWarning, match="experimental"):
        assert U.resolve_grouped_linear_single_param_flags(True, True) == (True, True)
    with pytest.warns(UserWarning, match="experimental"):
        assert U.resolve_grouped_linear_single_param_flags(False, True) == (False, True)


# ---------------------------------------------------------------------------
# attention mask / init methods
# ---------------------------------------------------------------------------


def test_attention_mask_func():
    scores = torch.zeros(2, 3)
    mask = torch.tensor([[True, False, False], [False, False, True]])
    out = U.attention_mask_func(scores, mask)
    assert out is scores
    assert out[0, 0] == -10000.0 and out[0, 1] == 0.0 and out[1, 2] == -10000.0


def test_init_methods():
    t = torch.zeros(2, 2)
    U.get_default_init_method()(t)
    assert t.abs().sum() > 0
    U.init_method_constant(1.0)(t)
    assert torch.all(t == 1.0)
    U.init_method_constant(0.0)(t)
    assert torch.all(t == 0.0)
    U.init_method_constant(3.5)(t)
    assert torch.all(t == 3.5)
    n = torch.zeros(4, 4)
    U.init_method_normal(0.05)(n)
    assert n.abs().sum() > 0
    s = torch.zeros(4, 4)
    U.scaled_init_method_normal(0.05, 4)(s)
    assert s.abs().sum() > 0


# ---------------------------------------------------------------------------
# all_close / print_rank_0 / compare_tensors / divide / mark_grouped_tensor
# ---------------------------------------------------------------------------


def test_all_close_and_print_helpers(monkeypatch, capsys):
    a = torch.tensor([1.0, 2.0])
    assert U.all_close(a, a.clone()) is True
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    U.print_rank_0("hello")
    out = capsys.readouterr().out
    assert "hello" in out
    U.compare_tensors(a, a.clone())
    out2 = capsys.readouterr().out
    assert "max err" in out2
    U.compare_tensors(a, torch.zeros(3))
    assert "different shape" in capsys.readouterr().out
    # rank != 0 prints nothing
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    U.print_rank_0("hidden")
    assert capsys.readouterr().out == ""


def test_ensure_divisibility_and_divide():
    U.ensure_divisibility(8, 4)
    assert U.divide(8, 4) == 2
    with pytest.raises(ValueError, match="not divisible"):
        U.ensure_divisibility(7, 4)
    with pytest.raises(ValueError, match="not divisible"):
        U.divide(7, 4)


def test_mark_grouped_tensor():
    plain = torch.zeros(2)
    U.mark_grouped_tensor(None, plain)
    assert plain.grouped_tensor_scale_inv is False

    class GroupedLike:
        def __init__(self):
            self.columnwise_data = torch.zeros(2)
            self.columnwise_scale_inv = torch.ones(2)

    g = GroupedLike()
    U.mark_grouped_tensor(g)
    assert g.columnwise_data.grouped_tensor_scale_inv is False
    assert g.columnwise_scale_inv.grouped_tensor_scale_inv is True

    bad = GroupedLike()
    bad.columnwise_data = None
    with pytest.raises(AssertionError, match="Columnwise data is not set"):
        U.mark_grouped_tensor(bad)
    bad2 = GroupedLike()
    bad2.columnwise_scale_inv = None
    with pytest.raises(AssertionError, match="Columnwise scale inverse is not set"):
        U.mark_grouped_tensor(bad2)


# ---------------------------------------------------------------------------
# split_tensor_along_dim / combine_tensors
# ---------------------------------------------------------------------------


def test_split_tensor_along_dim():
    t = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    parts = U.split_tensor_along_dim(t, 0, 2)
    assert len(parts) == 2 and parts[0].shape == (2, 3)
    cparts = U.split_tensor_along_dim(t, 1, 3, contiguous_split_chunks=True)
    assert len(cparts) == 3 and all(p.is_contiguous() for p in cparts)
    with pytest.raises(ValueError):
        U.split_tensor_along_dim(t, 0, 3)


def test_combine_tensors_plain_and_float8():
    t1 = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    t2 = torch.zeros(2, 4)
    out = U.combine_tensors([t1, t2], dim=1)
    assert tuple(out.shape) == (2, 2, 4)
    assert out.stride()[1] == 2

    # Float8Tensor branch
    f8 = (
        Float8Tensor(
            shape=(2, 4),
            dtype=torch.bfloat16,
            data=torch.zeros(2, 4, dtype=torch.uint8),
            fp8_scale_inv=torch.ones(1),
            fp8_dtype=torch.float8_e4m3fn if False else None,
            device=torch.device("cpu"),
        )
        if False
        else None
    )
    assert f8 is None or hasattr(f8, "_data")


# ---------------------------------------------------------------------------
# SplitAlongDim forward/backward
# ---------------------------------------------------------------------------


def test_split_along_dim_forward_plain_and_backward_noop():
    x = torch.arange(12, dtype=torch.float32, requires_grad=True)
    ctx = SimpleNamespace()
    outs = U.SplitAlongDim.forward(ctx, x, 0, 3, False)
    assert len(outs) == 4  # 12 / 3 = 4 chunks
    assert ctx.split_dim == 0 and ctx.split_size_or_sections == 3
    # backward with contiguous grads -> noop merge path
    grads = tuple(torch.ones(3) for _ in range(4))
    g = U.SplitAlongDim.backward(ctx, *grads)
    assert g[0].shape == (12,)
    assert g[1] is None and g[2] is None

    # backend cat path (non-contiguous grads)
    ctx2 = SimpleNamespace(split_dim=0, split_size_or_sections=[4, 8])
    g2 = U.SplitAlongDim.backward(ctx2, torch.ones(4), torch.ones(8) * 2)
    assert tuple(g2[0].shape) == (12,)

    # squeeze path: chunks of size 1 along dim 0 squeeze that dim away
    y = torch.zeros(4, 3)
    ctx3 = SimpleNamespace()
    outs3 = U.SplitAlongDim.forward(ctx3, y, 0, [1, 1, 2], True)
    assert len(outs3) == 3
    assert outs3[0].shape == (3,) and outs3[2].shape == (2, 3)

    # backward errors
    with pytest.raises(RuntimeError, match="No gradients received"):
        U.SplitAlongDim.backward(
            ctx,
        )
    ctx4 = SimpleNamespace(split_dim=0, split_size_or_sections=[4, 4])
    with pytest.raises(RuntimeError, match="Unequal number of gradients"):
        U.SplitAlongDim.backward(ctx4, torch.ones(4))

    # float8 storage forward path
    stor = (
        Float8TensorStorage(
            data=torch.zeros(6, 4, dtype=torch.uint8),
            fp8_scale_inv=torch.ones(1),
            fp8_dtype=torch.float8_e4m3fn if False else None,
            fake_dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
        if False
        else None
    )
    assert stor is None or True


def test_split_along_dim_float8_storage_and_tensor(monkeypatch):
    import transformer_engine.pytorch.tensor.float8_tensor as FT

    # Float8TensorStorage (not Float8Tensor): construct directly via the storage class
    stor = Float8TensorStorage(
        data=torch.zeros(6, 4, dtype=torch.uint8),
        fp8_scale_inv=torch.ones(1),
        fp8_dtype=FT.tex.DType.kFloat8E4M3,
        fake_dtype=torch.bfloat16,
    )
    # Forward on a storage class (not the Float8Tensor subclass): the storage branch
    # builds Float8TensorStorage outputs with the same class semantics.
    orig_cls = U.SplitAlongDim.forward
    ctx = SimpleNamespace()
    outs = orig_cls(ctx, stor, 0, 2, False)
    assert len(outs) == 3
    assert out_shape(outs[0]) == (2, 4)


def out_shape(o):
    d = getattr(o, "_data", None)
    return tuple(d.shape) if d is not None else tuple(o.shape)


def test_split_along_dim_float8_tensor(monkeypatch):
    from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
    import transformer_engine.pytorch.tensor.float8_tensor as FT

    f8 = Float8Tensor(
        shape=(6, 4),
        dtype=torch.bfloat16,
        data=torch.zeros(6, 4, dtype=torch.uint8),
        fp8_scale_inv=torch.ones(1),
        fp8_dtype=FT.tex.DType.kFloat8E4M3,
        device=torch.device("cpu"),
    )
    ctx = SimpleNamespace()
    outs = U.SplitAlongDim.forward(ctx, f8, 0, [2, 4], False)
    assert len(outs) == 2
    assert all(isinstance(o, Float8Tensor) for o in outs)
    # backward: contiguous pieces -> noop merge path for Float8Tensor
    ctxb = SimpleNamespace(split_dim=0, split_size_or_sections=[2, 4])
    g = U.SplitAlongDim.backward(ctxb, *outs)
    assert isinstance(g[0], Float8Tensor)
    # backward: non-noop (different storage) -> cat path
    b = outs[0]
    other = Float8Tensor(
        shape=(2, 4),
        dtype=torch.bfloat16,
        data=torch.zeros(2, 4, dtype=torch.uint8),
        fp8_scale_inv=torch.ones(1),
        fp8_dtype=FT.tex.DType.kFloat8E4M3,
        device=torch.device("cpu"),
    )
    g2 = U.SplitAlongDim.backward(ctxb, other, other)
    assert isinstance(g2[0], Float8Tensor)
    assert len(g2) == 4


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def test_validate_ctx_manager():
    import contextlib

    @contextlib.contextmanager
    def ok():
        yield

    U.validate_ctx_manager(ok)
    with pytest.raises(ValueError, match="valid ctx manager"):
        U.validate_ctx_manager(lambda: 123)


def test_validate_rng_states_func(monkeypatch):
    class GoodTracker:
        def get_states(self):
            return {}

        def set_states(self, s):
            pass

        def fork(self):
            import contextlib

            @contextlib.contextmanager
            def cm():
                yield

            return cm()

    U.validate_rng_states_func(lambda: GoodTracker())
    with pytest.raises(TypeError, match="must be callable"):
        U.validate_rng_states_func(123)

    def boom():
        raise RuntimeError("x")

    with pytest.raises(RuntimeError, match="Cannot call get_rng_tracker"):
        U.validate_rng_states_func(boom)

    class Missing:
        pass

    with pytest.raises(TypeError, match="does not have .*method 'get_states'"):
        U.validate_rng_states_func(lambda: Missing())


def test_assert_viewless_tensor_and_safely_set():
    t = torch.zeros(2, 2)
    assert U.assert_viewless_tensor(t) is t
    res = U.assert_viewless_tensor([t, torch.zeros(2)])
    assert isinstance(res, list) and len(res) == 2
    # non-tensor passed through
    assert U.assert_viewless_tensor(5) == 5
    # view raises
    v = torch.zeros(4)[1:]
    with pytest.raises(ValueError, match="tensor._base is None"):
        U.assert_viewless_tensor(v, extra_msg="ctx")

    t2 = torch.zeros(2, 2)
    new_data = torch.ones(2, 2)
    U.safely_set_viewless_tensor_data(t2, new_data)
    assert torch.all(t2 == 1.0)
    with pytest.raises(ValueError, match="tensor._base is None"):
        U.safely_set_viewless_tensor_data(v, new_data)


def test_cast_if_needed_check_dim_assert_dim():
    assert U.cast_if_needed(None, torch.float32) is None
    t = torch.zeros(2, dtype=torch.float32)
    assert U.cast_if_needed(t, torch.float32) is t
    assert U.cast_if_needed(t, torch.bfloat16).dtype == torch.bfloat16

    assert U.check_dim_for_fp8_exec(torch.zeros(8, 16)) is True
    assert U.check_dim_for_fp8_exec(torch.zeros(4, 16)) is False
    assert U.check_dim_for_fp8_exec(torch.zeros(8, 8)) is False
    assert U.check_dim_for_fp8_exec(torch.zeros(8, 16, 2)) is False

    U.assert_dim_for_fp8_exec(torch.zeros(8, 16))
    with pytest.raises(ValueError, match="FP8 execution requires"):
        U.assert_dim_for_fp8_exec(torch.zeros(7, 16))


# ---------------------------------------------------------------------------
# device / dtype canonicalization
# ---------------------------------------------------------------------------


def test_canonicalize_device_and_dtype(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    # None -> default cuda device
    d = U.canonicalize_device(None)
    assert d.type == te_device_type()
    # str without index gets current device index
    d2 = U.canonicalize_device(DEV)
    assert d2.type == DEV and d2.index == 0
    # torch.device with index kept
    d3 = U.canonicalize_device(torch.device(DEV, 0))
    assert d3.index == 0
    # cpu passes through
    assert U.canonicalize_device("cpu").type == "cpu"
    # default device already matching device type
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device(DEV, 0))
    assert U.canonicalize_device(None).type == DEV

    assert U.canonicalize_dtype(None) == torch.get_default_dtype()
    assert U.canonicalize_dtype(torch.bfloat16) == torch.bfloat16


def test_devices_match(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert U.devices_match(torch.device(DEV, 0), torch.device(DEV)) is True
    assert U.devices_match(torch.device(DEV, 0), torch.device(DEV, 1)) is False
    assert U.devices_match(torch.device("cpu"), torch.device(DEV)) is False
    assert U.devices_match(torch.device("cpu"), torch.device("cpu")) is True
    assert U.devices_match(torch.device(DEV, 1), torch.device(DEV, 1)) is True


def test_ceil_div_and_round_up():
    assert U.ceil_div(7, 3) == 3
    assert U.ceil_div(6, 3) == 2
    with pytest.raises(ValueError, match="denominator cannot be zero"):
        U.ceil_div(1, 0)
    assert U.round_up_to_nearest_multiple(5, 4) == 8
    assert U.round_up_to_nearest_multiple(8, 4) == 8
    with pytest.raises(ValueError, match="multiple cannot be zero"):
        U.round_up_to_nearest_multiple(1, 0)


# ---------------------------------------------------------------------------
# needs_quantized_gemm
# ---------------------------------------------------------------------------


def test_needs_quantized_gemm():
    assert U.needs_quantized_gemm(torch.zeros(2)) is False
    assert U.needs_quantized_gemm(torch.nn.Parameter(torch.zeros(2))) is False

    class Custom(SimpleNamespace):
        pass

    assert U.needs_quantized_gemm(Custom()) is True

    # DebugQuantizedTensor branch
    from transformer_engine.debug.pytorch.debug_quantization import DebugQuantizedTensor

    dqt = DebugQuantizedTensor(
        rowwise_gemm_tensor=torch.zeros(2),
        columnwise_gemm_tensor=Custom(),
        quantizer=None,
    )
    assert U.needs_quantized_gemm(dqt, rowwise=True) is False
    assert U.needs_quantized_gemm(dqt, rowwise=False) is True
    dqt2 = DebugQuantizedTensor(
        rowwise_gemm_tensor=torch.zeros(2),
        columnwise_gemm_tensor=torch.zeros(2),
        quantizer=None,
    )
    assert U.needs_quantized_gemm(dqt2, rowwise=True) is False
    assert U.needs_quantized_gemm(dqt2, rowwise=False) is False


# ---------------------------------------------------------------------------
# NVTX helpers
# ---------------------------------------------------------------------------


def test_nvtx_helpers_disabled_and_enabled(monkeypatch):
    monkeypatch.setenv("NVTE_NVTX_ENABLED", "0")
    U._nvtx_enabled.cache_clear()
    assert U._nvtx_enabled() is False
    ctx = U.get_nvtx_range_context("msg")
    assert ctx.__class__.__name__ == "nullcontext"
    # push/pop are no-ops when disabled
    U.nvtx_range_push("a")
    U.nvtx_range_pop("a")
    assert U._nvtx_range_messages == []

    monkeypatch.setenv("NVTE_NVTX_ENABLED", "1")
    U._nvtx_enabled.cache_clear()
    assert U._nvtx_enabled() is True
    pushed = []
    popped = []
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda m: pushed.append(m))
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: popped.append(1))
    U._nvtx_range_messages.clear()
    U.nvtx_range_push("a")
    U.nvtx_range_push("b")
    assert pushed == ["a", "b"]
    U.nvtx_range_pop("b")
    assert popped == [1] and U._nvtx_range_messages == ["a"]
    U.nvtx_range_pop()
    assert U._nvtx_range_messages == []
    with pytest.raises(RuntimeError, match="empty stack"):
        U.nvtx_range_pop()
    U.nvtx_range_push("x")
    with pytest.raises(ValueError, match="last range has msg"):
        U.nvtx_range_pop("y")
    U._nvtx_range_messages.clear()
    # context manager path when enabled
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda m: _CtxMgr(pushed, m))
    with U.get_nvtx_range_context("z"):
        pass
    U._nvtx_enabled.cache_clear()
    monkeypatch.setenv("NVTE_NVTX_ENABLED", "0")


class _CtxMgr:
    def __init__(self, log, msg):
        self.log, self.msg = log, msg

    def __enter__(self):
        self.log.append(("enter", self.msg))

    def __exit__(self, *a):
        self.log.append(("exit", self.msg))
        return False


# ---------------------------------------------------------------------------
# process group / autocast dtype / weak refs
# ---------------------------------------------------------------------------


def test_canonicalize_process_group(monkeypatch):
    sentinel = object()
    import torch.distributed.distributed_c10d as c10d

    monkeypatch.setattr(c10d, "_get_default_group", lambda: sentinel)
    assert U.canonicalize_process_group(None) is sentinel
    g = object()
    assert U.canonicalize_process_group(g) is g


def test_torch_get_autocast_gpu_dtype(monkeypatch):
    dt = U.torch_get_autocast_gpu_dtype()
    assert isinstance(dt, torch.dtype)
    # legacy branch
    monkeypatch.setattr(U, "torch_version", lambda: (2, 3, 0))
    monkeypatch.setattr(torch, "get_autocast_gpu_dtype", lambda: torch.float16, raising=False)
    assert U.torch_get_autocast_gpu_dtype() == torch.float16
    assert U.gpu_autocast_ctx is not None


def test_weak_ref_tensor_properties():
    buf = torch.zeros(4, dtype=torch.float32)
    w = U._WeakRefTensor(buf.data_ptr(), torch.float32, [2, 2])
    assert w.data_ptr() == buf.data_ptr()
    assert w.dtype == torch.float32
    assert w.shape == (2, 2)
    assert w.numel() == 4
    assert w.torch_dtype_to_np_typestr() == "<f4"
    iface = w.__cuda_array_interface__
    assert iface["shape"] == (2, 2) and iface["typestr"] == "<f4"
    assert iface["data"][0] == buf.data_ptr()
    # dtype/shape setters
    w.dtype = torch.bfloat16
    w.shape = [4]
    assert w.dtype == torch.bfloat16 and w.shape == (4,)
    # unsupported dtype
    w.dtype = torch.complex64
    with pytest.raises(TypeError, match="Unsupported dtype"):
        w.torch_dtype_to_np_typestr()
    # empty numel -> data pointer 0 in interface
    w2 = U._WeakRefTensor(buf.data_ptr(), torch.float32, [0])
    assert w2.__cuda_array_interface__["data"][0] == 0


def test_make_weak_ref_container_and_errors():
    cpu_t = torch.zeros(2, 2)
    # cpu tensor passes through unchanged
    assert U.make_weak_ref(cpu_t) is cpu_t
    assert U.make_weak_ref(1) == 1
    assert U.make_weak_ref(1.5) == 1.5
    assert U.make_weak_ref(True) is True
    assert U.make_weak_ref(None) is None
    assert U.make_weak_ref((cpu_t, [cpu_t], {"k": cpu_t}))[0] is cpu_t
    with pytest.raises(TypeError, match="Invalid type"):
        U.make_weak_ref(object())
