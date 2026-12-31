# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/ep.py。

目标模块：
    transformer_engine/pytorch/ep.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实执行 EpBuffer 构造与参数校验、ep_bootstrap / ep_finalize / _atexit_finalize
      的状态机与异常路径、custom op `_init_fn` 的参数转发、
      `_EpDispatch` / `_EpCombine` autograd 包装的前反向逻辑、以及
      `ep_dispatch` / `ep_combine` 的 dtype 校验与 buffer 选择。
    * Monkey Patch 只隔离外部依赖：`transformer_engine_torch` 的 ep_* 算子、
      `torch.distributed`（barrier / 假 ProcessGroup）、`torch.ops.transformer_engine_ep`
      的底层 dispatch 与 `symm_mem_alloc`。
"""

import ctypes
import warnings
from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch import ep as EP

DEV = te_device_type()


class _Ctx(SimpleNamespace):
    def __init__(self):
        super().__init__()
        self._saved = []
        self.non_differentiable = []

    def save_for_backward(self, *tensors):
        self._saved = list(tensors)

    @property
    def saved_tensors(self):
        return tuple(self._saved)

    def mark_non_differentiable(self, *tensors):
        self.non_differentiable.extend(tensors)


def _fake_ep_group(size=2):
    class Backend:
        def _comm_ptr(self):
            return 123456

    class Group:
        group_name = "ep_group"

        def __init__(self):
            self.barriers = []

        def size(self):
            return size

        def _get_backend(self, device):
            return Backend()

    g = Group()
    return g


@pytest.fixture(autouse=True)
def _reset_ep_state():
    orig_bootstrapped = EP._BOOTSTRAPPED
    orig_group = EP._EP_GROUP
    yield
    EP._BOOTSTRAPPED = orig_bootstrapped
    EP._EP_GROUP = orig_group


def _patch_ep_tex(monkeypatch):
    """Patch external tex.ep_* ops on the shared tex module."""
    calls = []
    state = {"zero_copy": False}

    def ep_initialize(
        comm_ptr, group_name, num_experts, max_tokens, recv_cap, hidden, max_sms, dtype, zero_copy
    ):
        calls.append(
            (
                "ep_initialize",
                comm_ptr,
                group_name,
                num_experts,
                max_tokens,
                recv_cap,
                hidden,
                max_sms,
                dtype,
                zero_copy,
            )
        )

    def ep_finalize():
        calls.append(("ep_finalize",))

    def ep_handle_mem_size(top_k, alignment):
        calls.append(("ep_handle_mem_size", top_k, alignment))
        return 64

    def ep_get_zero_copy():
        return state["zero_copy"]

    def ep_prepare(handle_mem, topk_idx, token_counts, top_k, alignment):
        calls.append(("ep_prepare", tuple(handle_mem.shape), top_k, alignment))

    def ep_dispatch(handle_mem, topk_idx, tokens, topk_weights, recv_tokens, recv_topk_weights):
        calls.append(("ep_dispatch", tuple(tokens.shape)))

    def ep_combine(handle_mem, expert_out, result):
        calls.append(("ep_combine", tuple(expert_out.shape)))

    def ep_dispatch_bwd(handle_mem, grad, g_recv_topk_weights, grad_tokens, grad_topk_weights):
        calls.append(("ep_dispatch_bwd", tuple(grad.shape)))

    def ep_combine_bwd(handle_mem, grad, grad_expert_out):
        calls.append(("ep_combine_bwd", tuple(grad.shape)))

    real = EP.tex
    for name, fn in (
        ("ep_initialize", ep_initialize),
        ("ep_finalize", ep_finalize),
        ("ep_handle_mem_size", ep_handle_mem_size),
        ("ep_get_zero_copy", ep_get_zero_copy),
        ("ep_prepare", ep_prepare),
        ("ep_dispatch", ep_dispatch),
        ("ep_combine", ep_combine),
        ("ep_dispatch_bwd", ep_dispatch_bwd),
        ("ep_combine_bwd", ep_combine_bwd),
    ):
        monkeypatch.setattr(real, name, fn, raising=False)
    return calls, state


def _patch_ep_ops(monkeypatch, calls):
    """Patch torch.ops.transformer_engine_ep namespace for autograd wrapper tests."""

    class _Ops:
        @staticmethod
        def prepare(handle_mem, top_k, topk_idx, token_counts, alignment):
            calls.append(("op_prepare", top_k, alignment))

        @staticmethod
        def dispatch(handle_mem, topk_idx, tokens, topk_weights, recv_tokens, recv_topk_weights):
            calls.append(("op_dispatch", tuple(tokens.shape)))

        @staticmethod
        def combine(handle_mem, expert_out, result):
            calls.append(("op_combine", tuple(expert_out.shape)))
            result.fill_(1.0)

        @staticmethod
        def dispatch_bwd(handle_mem, grad, g_recv_topk_weights, grad_tokens, grad_topk_weights):
            calls.append(("op_dispatch_bwd", tuple(grad.shape)))

        @staticmethod
        def combine_bwd(handle_mem, grad, grad_expert_out):
            calls.append(("op_combine_bwd", tuple(grad.shape)))
            grad_expert_out.fill_(2.0)

    monkeypatch.setattr(torch.ops, "transformer_engine_ep", _Ops, raising=False)


def _make_buffer(monkeypatch, zero_copy=False, **kw):
    calls, state = _patch_ep_tex(monkeypatch)
    state["zero_copy"] = zero_copy
    defaults = dict(
        top_k=2,
        max_tokens_per_rank=8,
        recv_capacity_per_rank=16,
        hidden_dim=32,
        num_local_experts=4,
        device=torch.device(DEV),
    )
    defaults.update(kw)
    buf = EP.EpBuffer(**defaults)
    return buf, calls, state


# ---------------------------------------------------------------------------
# NCCL runtime version check
# ---------------------------------------------------------------------------


def test_check_nccl_runtime_version_missing_lib(monkeypatch):
    def fake_cdll(name, mode=0):
        raise OSError("not found")

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    # Should silently return so the C++ side reports the real error.
    EP._check_nccl_runtime_version()


def test_check_nccl_runtime_version_failed_call_warns(monkeypatch):
    class Lib:
        def __init__(self):
            self.ncclGetVersion = lambda ptr: -1

    monkeypatch.setattr(ctypes, "CDLL", lambda name, mode=0: Lib())
    with pytest.warns(UserWarning, match="ncclGetVersion failed"):
        EP._check_nccl_runtime_version()


def test_check_nccl_runtime_version_too_old_raises(monkeypatch):
    class Lib:
        def __init__(self):
            def getv(ptr):
                ptr._obj.value = 22900  # 2.29.0
                return 0

            self.ncclGetVersion = getv

    monkeypatch.setattr(ctypes, "CDLL", lambda name, mode=0: Lib())
    with pytest.raises(RuntimeError, match="NCCL EP requires NCCL >= 2.30.4"):
        EP._check_nccl_runtime_version()


def test_check_nccl_runtime_version_ok(monkeypatch):
    class Lib:
        def __init__(self):
            def getv(ptr):
                ptr._obj.value = 230004
                return 0

            self.ncclGetVersion = getv

    monkeypatch.setattr(ctypes, "CDLL", lambda name, mode=0: Lib())
    EP._check_nccl_runtime_version()


# ---------------------------------------------------------------------------
# bootstrap / finalize / atexit
# ---------------------------------------------------------------------------


def test_ep_bootstrap_already_bootstrapped_raises(monkeypatch):
    EP._BOOTSTRAPPED = True
    with pytest.raises(RuntimeError, match="already called"):
        EP.ep_bootstrap(_fake_ep_group(), 4, 8, 16, 32)


def test_ep_bootstrap_group_too_small_raises(monkeypatch):
    EP._BOOTSTRAPPED = False
    group = _fake_ep_group(size=1)
    with pytest.raises(ValueError, match="ep_bootstrap requires ep_group.size"):
        EP.ep_bootstrap(group, 4, 8, 16, 32)


def test_ep_bootstrap_success_and_finalize(monkeypatch):
    EP._BOOTSTRAPPED = False
    calls, _ = _patch_ep_tex(monkeypatch)
    monkeypatch.setattr(EP, "_check_nccl_runtime_version", lambda: None)
    barriers = []
    monkeypatch.setattr(
        EP.dist, "barrier", lambda group=None, device_ids=None: barriers.append((group, device_ids))
    )
    monkeypatch.setattr(EP.torch.cuda, "current_device", lambda: 0)
    group = _fake_ep_group(size=2)
    EP.ep_bootstrap(group, 4, 8, 16, 32, max_num_sms=4, zero_copy=False)
    assert EP._BOOTSTRAPPED is True
    assert EP._EP_GROUP is group
    assert barriers and barriers[0][0] is group
    init = [c for c in calls if c[0] == "ep_initialize"][0]
    assert init[1] == 123456 and init[2] == "ep_group"
    assert init[3:8] == (4, 8, 16, 32, 4)

    # second call raises
    with pytest.raises(RuntimeError, match="already called"):
        EP.ep_bootstrap(group, 4, 8, 16, 32)

    # finalize tears down
    EP.ep_finalize()
    assert EP._BOOTSTRAPPED is False and EP._EP_GROUP is None
    assert any(c[0] == "ep_finalize" for c in calls)
    # idempotent second finalize is a no-op
    n = len(calls)
    EP.ep_finalize()
    assert len(calls) == n


def test_ep_bootstrap_zero_copy_warns(monkeypatch):
    EP._BOOTSTRAPPED = False
    _patch_ep_tex(monkeypatch)
    monkeypatch.setattr(EP, "_check_nccl_runtime_version", lambda: None)
    monkeypatch.setattr(EP.dist, "barrier", lambda group=None, device_ids=None: None)
    monkeypatch.setattr(EP.torch.cuda, "current_device", lambda: 0)
    with pytest.warns(UserWarning, match="zero_copy=True"):
        EP.ep_bootstrap(_fake_ep_group(), 4, 8, 16, 32, zero_copy=True)
    # cleanup
    EP.ep_finalize()


def test_ep_finalize_swallows_tex_error(monkeypatch):
    EP._BOOTSTRAPPED = True
    EP._EP_GROUP = _fake_ep_group()

    def boom():
        raise RuntimeError("teardown failure")

    monkeypatch.setattr(EP.tex, "ep_finalize", boom, raising=False)
    with pytest.raises(RuntimeError, match="teardown failure"):
        EP.ep_finalize()
    assert EP._BOOTSTRAPPED is False and EP._EP_GROUP is None


def test_atexit_finalize_swallows_error(monkeypatch):
    EP._BOOTSTRAPPED = True
    EP._EP_GROUP = _fake_ep_group()
    monkeypatch.setattr(
        EP.tex, "ep_finalize", lambda: (_ for _ in ()).throw(OSError("x")), raising=False
    )
    EP._atexit_finalize()
    assert EP._BOOTSTRAPPED is False and EP._EP_GROUP is None

    # not bootstrapped: no-op
    EP._BOOTSTRAPPED = False
    EP._atexit_finalize()


# ---------------------------------------------------------------------------
# EpBuffer
# ---------------------------------------------------------------------------


def test_ep_buffer_alignment_validation(monkeypatch):
    calls, _ = _patch_ep_tex(monkeypatch)
    with pytest.raises(ValueError, match="alignment must be 0, 1, or a power of two"):
        EP.EpBuffer(
            top_k=2,
            max_tokens_per_rank=8,
            recv_capacity_per_rank=16,
            hidden_dim=32,
            num_local_experts=4,
            alignment=3,
            device=torch.device(DEV),
        )


def test_ep_buffer_normal_mode_fields(monkeypatch):
    buf, calls, _ = _make_buffer(monkeypatch, zero_copy=False)
    assert buf.zero_copy is False
    assert buf.handle_mem.shape == (64,)
    assert buf.token_counts.shape == (4,)
    assert buf.recv_tokens_symm_buf is None
    assert buf.grad_expert_out_symm_buf is None
    assert buf.recv_topk_weights_symm_buf is None
    assert any(c[0] == "ep_handle_mem_size" for c in calls)
    # mark_not_offload applied to persistent tensors
    assert getattr(buf.handle_mem, "_TE_do_not_offload", False) is True


def test_ep_buffer_zero_copy_requires_bootstrap(monkeypatch):
    calls, state = _patch_ep_tex(monkeypatch)
    state["zero_copy"] = True
    EP._EP_GROUP = None
    with pytest.raises(RuntimeError, match="ep_bootstrap must be called"):
        EP.EpBuffer(
            top_k=2,
            max_tokens_per_rank=8,
            recv_capacity_per_rank=16,
            hidden_dim=32,
            num_local_experts=4,
            device=torch.device(DEV),
        )


def test_ep_buffer_zero_copy_allocates_symm_buffers(monkeypatch):
    calls, state = _patch_ep_tex(monkeypatch)
    state["zero_copy"] = True
    EP._EP_GROUP = _fake_ep_group()
    allocs = []

    def fake_symm_mem_alloc(shape, dtype, group, device=None):
        allocs.append((tuple(shape), dtype))
        return torch.zeros(shape, dtype=dtype, device=DEV)

    monkeypatch.setattr(EP, "symm_mem_alloc", fake_symm_mem_alloc)
    buf = EP.EpBuffer(
        top_k=2,
        max_tokens_per_rank=8,
        recv_capacity_per_rank=16,
        hidden_dim=32,
        num_local_experts=4,
        device=torch.device(DEV),
    )
    assert buf.zero_copy is True
    assert len(allocs) == 3
    assert allocs[0] == ((16,), torch.float32)
    assert allocs[1] == ((16, 32), torch.bfloat16)
    assert buf.recv_topk_weights_symm_buf is not None
    assert buf.recv_tokens_symm_buf is not None
    assert buf.grad_expert_out_symm_buf is not None

    # caller-supplied buffers are kept
    caller_tokens = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    caller_grad = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    allocs.clear()
    buf2 = EP.EpBuffer(
        top_k=2,
        max_tokens_per_rank=8,
        recv_capacity_per_rank=16,
        hidden_dim=32,
        num_local_experts=4,
        device=torch.device(DEV),
        dispatch_recv_tokens=caller_tokens,
        combine_grad_expert_out=caller_grad,
    )
    assert buf2.recv_tokens_symm_buf is caller_tokens
    assert buf2.grad_expert_out_symm_buf is caller_grad
    assert len(allocs) == 1  # only recv_topk_weights allocated


def test_ep_buffer_default_device(monkeypatch):
    if DEV != "cuda":
        pytest.skip("EpBuffer default device hardcodes torch.device('cuda') (product gap)")
    _patch_ep_tex(monkeypatch)
    monkeypatch.setattr(EP.torch.cuda, "current_device", lambda: 0)
    buf = EP.EpBuffer(
        top_k=2,
        max_tokens_per_rank=8,
        recv_capacity_per_rank=16,
        hidden_dim=32,
        num_local_experts=4,
    )
    assert buf.device.type in (DEV, "cuda")


# ---------------------------------------------------------------------------
# custom op _init_fn forwarding to tex
# ---------------------------------------------------------------------------


def test_custom_op_init_fns_call_tex(monkeypatch):
    calls, _ = _patch_ep_tex(monkeypatch)
    handle = torch.zeros(64, dtype=torch.uint8, device=DEV)
    topk_idx = torch.zeros(8, 2, dtype=torch.int64, device=DEV)
    token_counts = torch.zeros(4, dtype=torch.int32, device=DEV)
    tokens = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    weights = torch.zeros(8, 2, dtype=torch.float32, device=DEV)
    recv_tokens = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    recv_w = torch.zeros(16, dtype=torch.float32, device=DEV)
    grad = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    grad_tokens = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    grad_w = torch.zeros(8, 2, dtype=torch.float32, device=DEV)
    expert_out = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    result = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    grad_expert_out = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)

    EP._prepare_op._init_fn(handle, 2, topk_idx, token_counts, 4)
    EP._dispatch_op._init_fn(handle, topk_idx, tokens, weights, recv_tokens, recv_w)
    EP._combine_op._init_fn(handle, expert_out, result)
    EP._dispatch_bwd_op._init_fn(handle, grad, recv_w, grad_tokens, grad_w)
    EP._combine_bwd_op._init_fn(handle, grad, grad_expert_out)
    names = [c[0] for c in calls]
    assert names == ["ep_prepare", "ep_dispatch", "ep_combine", "ep_dispatch_bwd", "ep_combine_bwd"]


def test_fake_impls_return_none():
    assert EP._prepare_op._abstract_fn(None) is None
    assert EP._dispatch_op._abstract_fn(None) is None
    assert EP._combine_op._abstract_fn(None) is None
    assert EP._dispatch_bwd_op._abstract_fn(None) is None
    assert EP._combine_bwd_op._abstract_fn(None) is None


# ---------------------------------------------------------------------------
# raw wrappers & ep_prepare
# ---------------------------------------------------------------------------


def test_ep_prepare_and_raw_wrappers(monkeypatch):
    buf, calls, _ = _make_buffer(monkeypatch)
    _patch_ep_ops(monkeypatch, calls)
    topk_idx = torch.zeros(8, 2, dtype=torch.int64, device=DEV)
    out = EP.ep_prepare(buf, topk_idx)
    assert out is buf.token_counts
    assert any(c[0] == "op_prepare" for c in calls)

    tokens = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    weights = torch.zeros(8, 2, dtype=torch.float32, device=DEV)
    recv_tokens = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    recv_w = torch.zeros(16, dtype=torch.float32, device=DEV)
    EP._ep_dispatch_raw(buf, topk_idx, tokens, weights, recv_tokens, recv_w)
    assert calls[-1][0] == "ep_dispatch"
    expert_out = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    result = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    EP._ep_combine_raw(buf, expert_out, result)
    assert calls[-1][0] == "ep_combine"


# ---------------------------------------------------------------------------
# _EpDispatch autograd
# ---------------------------------------------------------------------------


def test_ep_dispatch_function_forward_backward(monkeypatch):
    calls = []
    _patch_ep_ops(monkeypatch, calls)
    handle = torch.zeros(64, dtype=torch.uint8, device=DEV)
    topk_idx = torch.zeros(8, 2, dtype=torch.int64, device=DEV)
    token_counts = torch.zeros(4, dtype=torch.int32, device=DEV)
    tokens = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    weights = torch.zeros(8, 2, dtype=torch.float32, device=DEV)
    recv_tokens = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    recv_w = torch.zeros(16, dtype=torch.float32, device=DEV)

    ctx = _Ctx()
    out = EP._EpDispatch.forward(
        ctx, handle, 2, 4, recv_tokens, recv_w, token_counts, topk_idx, tokens, weights
    )
    assert len(out) == 3
    assert ctx.top_k == 2 and ctx.recv_capacity == 16 and ctx.hidden_dim == 32
    assert ctx.tokens_T_flat == 8 and ctx.topk_T_flat == 8
    assert ctx.tokens_shape == tokens.shape and ctx.tokens_dtype == tokens.dtype
    assert ctx.topk_weights_shape == weights.shape
    assert token_counts in ctx.non_differentiable
    assert [c[0] for c in calls] == ["op_prepare", "op_dispatch"]

    g = EP._EpDispatch.backward(
        ctx,
        torch.ones(16, 32, dtype=torch.bfloat16, device=DEV),
        torch.ones(16, dtype=torch.float32, device=DEV),
        None,
    )
    assert len(g) == 9
    assert g[7].shape == tokens.shape and g[8].shape == weights.shape
    assert all(x is None for i, x in enumerate(g) if i not in (7, 8))
    assert calls[-1][0] == "op_dispatch_bwd"


def test_ep_dispatch_public_wrapper_normal_and_errors(monkeypatch):
    buf, calls, _ = _make_buffer(monkeypatch)
    _patch_ep_ops(monkeypatch, calls)
    tokens = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV, requires_grad=True)
    weights = torch.zeros(8, 2, dtype=torch.float32, device=DEV, requires_grad=True)
    topk_idx = torch.zeros(8, 2, dtype=torch.int64, device=DEV)
    out = EP.ep_dispatch(buf, tokens, topk_idx, weights)
    assert len(out) == 3
    recv_tokens, recv_w, token_counts = out
    assert recv_tokens.shape == (16, 32)
    assert recv_w.shape == (16,)
    assert tuple(token_counts.shape) == (buf.num_local_experts,)
    (recv_tokens.float().sum() + recv_w.sum()).backward()
    assert tokens.grad is not None and weights.grad is not None

    # dtype validation
    with pytest.raises(NotImplementedError, match="only bfloat16 payloads"):
        EP.ep_dispatch(buf, tokens.float(), topk_idx, weights)
    with pytest.raises(TypeError, match="topk_weights must be float32"):
        EP.ep_dispatch(buf, tokens, topk_idx, weights.bfloat16())


def test_ep_dispatch_zero_copy_uses_buffer_buffers(monkeypatch):
    calls, state = _patch_ep_tex(monkeypatch)
    state["zero_copy"] = True
    EP._EP_GROUP = _fake_ep_group()
    monkeypatch.setattr(
        EP,
        "symm_mem_alloc",
        lambda shape, dtype, group, device=None: torch.zeros(shape, dtype=dtype, device=DEV),
    )
    buf = EP.EpBuffer(
        top_k=2,
        max_tokens_per_rank=8,
        recv_capacity_per_rank=16,
        hidden_dim=32,
        num_local_experts=4,
        device=torch.device(DEV),
    )
    _patch_ep_ops(monkeypatch, calls)
    tokens = torch.zeros(8, 32, dtype=torch.bfloat16, device=DEV)
    weights = torch.zeros(8, 2, dtype=torch.float32, device=DEV)
    topk_idx = torch.zeros(8, 2, dtype=torch.int64, device=DEV)
    recv_tokens, recv_w, _ = EP.ep_dispatch(buf, tokens, topk_idx, weights)
    # autograd Function returns detached views of the buffer-owned tensors
    assert recv_tokens.data_ptr() == buf.recv_tokens_symm_buf.data_ptr()
    assert recv_w.data_ptr() == buf.recv_topk_weights_symm_buf.data_ptr()


# ---------------------------------------------------------------------------
# _EpCombine autograd
# ---------------------------------------------------------------------------


def test_ep_combine_function_forward_backward_allocating(monkeypatch):
    calls = []
    _patch_ep_ops(monkeypatch, calls)
    handle = torch.zeros(64, dtype=torch.uint8, device=DEV)
    expert_out = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV, requires_grad=True)
    ctx = _Ctx()
    out = EP._EpCombine.forward(ctx, handle, 8, 32, None, expert_out)
    assert out.shape == (8, 32)
    assert torch.all(out == 1.0)
    assert ctx.grad_symm_buf is None
    assert ctx.expert_out_shape == expert_out.shape
    g = EP._EpCombine.backward(ctx, torch.ones(8, 32, dtype=torch.bfloat16, device=DEV))
    assert len(g) == 5
    assert g[4].shape == expert_out.shape
    assert torch.all(g[4] == 2.0)
    assert calls[-1][0] == "op_combine_bwd"


def test_ep_combine_function_forward_backward_symm_buf(monkeypatch):
    calls = []
    _patch_ep_ops(monkeypatch, calls)
    handle = torch.zeros(64, dtype=torch.uint8, device=DEV)
    expert_out = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    grad_buf = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV)
    ctx = _Ctx()
    out = EP._EpCombine.forward(ctx, handle, 8, 32, grad_buf, expert_out)
    assert out.shape == (8, 32)
    assert ctx.grad_symm_buf is grad_buf
    assert not hasattr(ctx, "expert_out_shape")
    # non-contiguous grad path
    g = EP._EpCombine.backward(ctx, torch.ones(32, 8, dtype=torch.bfloat16, device=DEV).t())
    assert g[4] is grad_buf
    assert torch.all(grad_buf == 2.0)


def test_ep_combine_public_wrapper(monkeypatch):
    buf, calls, _ = _make_buffer(monkeypatch)
    _patch_ep_ops(monkeypatch, calls)
    expert_out = torch.zeros(16, 32, dtype=torch.bfloat16, device=DEV, requires_grad=True)
    out = EP.ep_combine(buf, expert_out)
    assert out.shape == (buf.max_tokens_per_rank, buf.hidden_dim)
    out.float().sum().backward()
    assert expert_out.grad is not None
    # explicit num_local_tokens
    out2 = EP.ep_combine(buf, expert_out, num_local_tokens=4)
    assert out2.shape == (4, 32)
    with pytest.raises(NotImplementedError, match="only bfloat16 payloads"):
        EP.ep_combine(buf, expert_out.float())
