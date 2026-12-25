# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/permutation.py
及 transformer_engine/pytorch/triton/permutation.py。

目标模块：
    transformer_engine/pytorch/permutation.py
    transformer_engine/pytorch/triton/permutation.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实调用 `moe_permute` / `moe_unpermute` / `moe_sort_chunks_by_index*`
      等公开接口与 `te_moe::*` custom op 的 Python 实现及 autograd 包装。
    * Monkey Patch 只隔离外部依赖：`transformer_engine_torch` 的 MoE 算子
      (tex.moe_permute_fwd/bwd 等) 与 triton kernel 启动器，这些是外部 C++/
      硬件 kernel，在非 MoE 硬件或非 NVIDIA 平台不可执行。
    * 布局/形状/校验/异常/空输入/FP8 包装/autograd 上下文与反向包装均为真实执行。
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.plugin.core.policy import SelectionPolicy, get_policy, policy_context

import transformer_engine_torch as tex
from transformer_engine.pytorch import permutation as P
from transformer_engine.pytorch import triton as _triton_pkg  # noqa: F401
from transformer_engine.pytorch.triton import permutation as TP
from transformer_engine.pytorch.tensor.float8_tensor import Float8Tensor
from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockwiseQTensor
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor
from transformer_engine.pytorch.quantized_tensor import QuantizedTensorStorage as _QTS

DEV = te_device_type()


@pytest.fixture
def _non_strict_dispatch_policy():
    """Ensure the Triton dispatch can select the registered te.native impl.

    A sibling coverage suite can leave a strict global policy behind; under
    strict mode the selection order is truncated to its first token (flagos),
    which never matches te.native (a REFERENCE impl). Relax only the strict
    flag so these wrapper tests actually execute the native Python logic.
    """
    current = get_policy()
    if not current.strict:
        yield
        return
    relaxed = SelectionPolicy.from_dict(
        prefer=current.prefer,
        strict=False,
        per_op_order={name: list(order) for name, order in current.per_op_order},
        deny_vendors=set(current.deny_vendors),
        allow_vendors=set(current.allow_vendors) if current.allow_vendors is not None else None,
    )
    with policy_context(relaxed):
        yield


class _Ctx(SimpleNamespace):
    """Minimal autograd FunctionCtx stand-in for setup_context/wrapper tests."""

    def __init__(self):
        super().__init__()
        self._saved = []

    def save_for_backward(self, *tensors):
        self._saved = list(tensors)

    @property
    def saved_tensors(self):
        return tuple(self._saved)


# ---------------------------------------------------------------------------
# Fake external dependencies (tex MoE ops + triton kernels)
# ---------------------------------------------------------------------------


class _FakeMoEOps:
    """Fake external tex MoE ops; records calls and returns device tensors."""

    def __init__(self):
        self.calls = []

    def moe_permute_fwd(self, inp, dtype, index, num_out_tokens, workspace, max_expanded):
        self.calls.append(("moe_permute_fwd", tuple(inp.shape), int(num_out_tokens)))
        num_tokens, hidden = inp.shape
        topk = index.shape[1]
        out_rows = int(num_out_tokens) if int(num_out_tokens) > 0 else num_tokens * topk
        permuted = torch.zeros(out_rows, hidden, dtype=inp.dtype, device=inp.device)
        row_id_map = torch.zeros(num_tokens * topk, dtype=torch.int32, device=inp.device)
        return permuted, row_id_map, workspace

    def moe_permute_bwd(self, grad, dtype, row_id_map, empty, num_tokens, topk):
        self.calls.append(("moe_permute_bwd", tuple(grad.shape), int(num_tokens), int(topk)))
        return torch.zeros(num_tokens, grad.shape[1], dtype=grad.dtype, device=grad.device)

    def moe_unpermute_fwd(self, inp, dtype, row_id_map, probs, num_tokens, topk):
        self.calls.append(("moe_unpermute_fwd", tuple(inp.shape), int(num_tokens)))
        return torch.zeros(num_tokens, inp.shape[1], dtype=inp.dtype, device=inp.device)

    def moe_unpermute_bwd(self, unpermuted_grad, fwd_input, dtype, row_id_map, probs):
        self.calls.append(("moe_unpermute_bwd", tuple(unpermuted_grad.shape)))
        act_grad = torch.zeros(
            fwd_input.shape[0],
            unpermuted_grad.shape[1],
            dtype=unpermuted_grad.dtype,
            device=unpermuted_grad.device,
        )
        prob_grad = torch.zeros(probs.shape, dtype=torch.float32, device=unpermuted_grad.device)
        return act_grad, prob_grad


class _FakeTritonPerm:
    """Fake triton permutation launchers (external kernels)."""

    def __init__(self, device):
        self.device = device
        self.calls = []

    def make_row_id_map(self, routing_map, num_tokens, num_experts):
        self.calls.append(("make_row_id_map", num_tokens, num_experts))
        return torch.zeros(
            num_tokens, num_experts * 2 + 1, dtype=torch.int32, device=routing_map.device
        )

    def permute_with_mask_map(
        self,
        inp,
        row_id_map,
        probs,
        scale,
        pad_offsets,
        num_tokens,
        num_experts,
        num_out_tokens,
        hidden_size,
        scale_hidden_dim,
    ):
        self.calls.append(("permute_with_mask_map", num_tokens, num_out_tokens, hidden_size))
        output = torch.zeros(num_out_tokens, hidden_size, dtype=inp.dtype, device=inp.device)
        permuted_probs = (
            torch.zeros(num_out_tokens, dtype=probs.dtype, device=probs.device)
            if probs is not None
            else None
        )
        permuted_scale = (
            torch.zeros(num_out_tokens, scale_hidden_dim, dtype=scale.dtype, device=scale.device)
            if scale is not None
            else None
        )
        return output, permuted_scale, permuted_probs

    def unpermute_with_mask_map(
        self,
        inp,
        row_id_map,
        merging_probs,
        permuted_probs,
        pad_offsets,
        num_tokens,
        num_experts,
        hidden_size,
    ):
        self.calls.append(("unpermute_with_mask_map", num_tokens, hidden_size))
        output = torch.zeros(num_tokens, hidden_size, dtype=inp.dtype, device=inp.device)
        unpermuted_probs = (
            torch.zeros(num_tokens, num_experts, dtype=permuted_probs.dtype, device=inp.device)
            if permuted_probs is not None
            else None
        )
        return output, unpermuted_probs

    def unpermute_with_mask_map_bwd_with_merging_probs(
        self,
        unpermuted_grad,
        row_id_map,
        fwd_input,
        merging_probs,
        pad_offsets,
        num_tokens,
        num_experts,
        num_permuted_tokens,
        hidden_size,
    ):
        self.calls.append(("unpermute_bwd_with_probs", num_permuted_tokens, hidden_size))
        act_grad = torch.zeros(
            num_permuted_tokens,
            hidden_size,
            dtype=unpermuted_grad.dtype,
            device=unpermuted_grad.device,
        )
        probs_grad = torch.zeros(
            num_tokens,
            num_experts,
            dtype=merging_probs.dtype,
            device=unpermuted_grad.device,
        )
        return act_grad, probs_grad

    def make_chunk_sort_map(self, split_sizes, sorted_idxs, num_tokens, num_splits):
        self.calls.append(("make_chunk_sort_map", num_tokens, num_splits))
        return torch.zeros(num_tokens, dtype=torch.int32, device=split_sizes.device)

    def sort_chunks_by_map(self, inp, row_id_map, probs, num_tokens, hidden_size, is_forward=True):
        self.calls.append(("sort_chunks_by_map", num_tokens, hidden_size, is_forward))
        output = torch.zeros(num_tokens, hidden_size, dtype=inp.dtype, device=inp.device)
        if probs is None:
            return output, None
        return output, torch.zeros(num_tokens, dtype=probs.dtype, device=probs.device)


def _patch_tex_moe(monkeypatch):
    fake = _FakeMoEOps()
    real = P.tex
    for name in (
        "moe_permute_fwd",
        "moe_permute_bwd",
        "moe_unpermute_fwd",
        "moe_unpermute_bwd",
    ):
        monkeypatch.setattr(real, name, getattr(fake, name), raising=False)
    return fake


def _patch_triton(monkeypatch, device=DEV):
    fake = _FakeTritonPerm(device)
    for name in (
        "make_row_id_map",
        "permute_with_mask_map",
        "unpermute_with_mask_map",
        "unpermute_with_mask_map_bwd_with_merging_probs",
        "make_chunk_sort_map",
        "sort_chunks_by_map",
    ):
        monkeypatch.setattr(P.triton_permutation, name, getattr(fake, name))
    return fake


def _dev_tensor(*shape, dtype=torch.bfloat16):
    return torch.zeros(*shape, dtype=dtype, device=DEV)


def _call_raw(op, *args, **kwargs):
    """Invoke the Python implementation registered for a te_moe custom op.

    Some torch builds reject wrapper-subclass (FP8) outputs in the custom
    op alias check; calling the registered Python implementation directly
    exercises the same logic without the dispatcher wrapper.
    """
    return op._init_fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# index-map custom ops: forward / fake / setup_context / backward / autograd
# ---------------------------------------------------------------------------


def test_permute_index_map_forward_fake_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp = torch.empty(4, 8, dtype=torch.bfloat16)
        index = torch.empty(4, 2, dtype=torch.int32)
        out, row_map = torch.ops.te_moe.permute_index_map(inp, index, 10, 4)
        assert tuple(out.shape) == (10, 8)
        assert tuple(row_map.shape) == (8,)
        out2, row_map2 = torch.ops.te_moe.permute_index_map(inp, index, 0, 4)
        assert tuple(out2.shape) == (8, 8)
        assert tuple(row_map2.shape) == (8,)


def test_permute_index_map_backward_fake_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        grad = torch.empty(10, 8, dtype=torch.bfloat16)
        row_map = torch.empty(8, dtype=torch.int32)
        out = torch.ops.te_moe.permute_index_map_bwd(grad, row_map, 4, 2)
        assert tuple(out.shape) == (4, 8)


def test_permute_index_map_forward_empty_input():
    inp = torch.zeros(0, 8, dtype=torch.bfloat16, device=DEV)
    index = torch.zeros(0, 2, dtype=torch.int32, device=DEV)
    out, row_map = torch.ops.te_moe.permute_index_map(inp, index, 0, -1)
    assert tuple(out.shape) == (0, 8)
    assert row_map.numel() == 0


def test_permute_index_map_forward_device_validation():
    cpu_inp = torch.zeros(4, 8, dtype=torch.bfloat16)
    cpu_idx = torch.zeros(4, 2, dtype=torch.int32)
    if DEV != "cpu":
        with pytest.raises(ValueError, match="inp must be a"):
            torch.ops.te_moe.permute_index_map(cpu_inp, cpu_idx, 4, -1)


def test_permute_index_map_forward_index_device_validation():
    if DEV == "cpu":
        pytest.skip("device validation requires a non-CPU device type")
    inp = torch.zeros(4, 8, dtype=torch.bfloat16, device=DEV)
    idx = torch.zeros(4, 2, dtype=torch.int32, device="cpu")
    with pytest.raises(ValueError, match="index must be a"):
        torch.ops.te_moe.permute_index_map(inp, idx, 4, -1)


def test_permute_index_map_forward_size_mismatch():
    inp = torch.zeros(4, 8, dtype=torch.bfloat16, device=DEV)
    idx = torch.zeros(3, 2, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError, match="must match"):
        torch.ops.te_moe.permute_index_map(inp, idx, 4, -1)


def test_permute_index_map_forward_negative_out_tokens():
    inp = torch.zeros(4, 8, dtype=torch.bfloat16, device=DEV)
    idx = torch.zeros(4, 2, dtype=torch.int32, device=DEV)
    with pytest.raises(AssertionError, match="num_out_tokens >= 0"):
        torch.ops.te_moe.permute_index_map(inp, idx, -1, -1)


def test_permute_index_map_forward_non_int32_index_warns(monkeypatch):
    fake = _patch_tex_moe(monkeypatch)
    inp = _dev_tensor(4, 8)
    idx = _dev_tensor(4, 2, dtype=torch.int64)
    with pytest.warns(UserWarning, match="recommended type is torch.int32"):
        out, row_map = torch.ops.te_moe.permute_index_map(inp, idx, 8, 4)
    assert tuple(out.shape) == (8, 8)
    assert row_map.numel() == 8
    assert fake.calls and fake.calls[0][0] == "moe_permute_fwd"


def test_permute_index_map_forward_via_public_api(monkeypatch):
    _patch_tex_moe(monkeypatch)
    inp = _dev_tensor(4, 8, dtype=torch.float32)
    idx = _dev_tensor(4, 2, dtype=torch.int32)
    out, row_map = P.moe_permute(inp, idx, 8, map_type="index")
    assert isinstance(out, torch.Tensor)
    assert row_map.numel() == 8
    # num_out_tokens=0 infers num_tokens * topk
    out2, _ = P.moe_permute(inp, idx, 0, map_type="index")
    assert out2.shape[0] == 8


def test_permute_index_map_autograd_backward(monkeypatch):
    fake = _patch_tex_moe(monkeypatch)
    inp = _dev_tensor(4, 8, dtype=torch.float32)
    idx = _dev_tensor(4, 2, dtype=torch.int32)
    out, row_map = P.moe_permute(inp, idx, 8, map_type="index")
    # Build autograd graph manually via setup_context + saved tensors
    from transformer_engine.pytorch.permutation import (
        _moe_permute_index_map_backward_wrapper,
        _moe_permute_index_map_setup_context,
    )

    ctx = _Ctx()
    inp_req = inp.detach().requires_grad_(True)
    out_req, row_map_req = torch.ops.te_moe.permute_index_map(inp_req, idx, 8, 4)
    out_req.sum().backward()
    assert inp_req.grad is not None
    # _moe_permute_index_map_setup_context / backward wrapper branches
    ctx2 = _Ctx()
    _moe_permute_index_map_setup_context(ctx2, (inp_req, idx, 8, 4), (out_req, row_map_req))
    assert ctx2.empty_input is False
    assert ctx2.num_tokens == 4 and ctx2.topK == 2
    g = _moe_permute_index_map_backward_wrapper(ctx2, torch.ones_like(out_req), None)
    assert g[0].shape == (4, 8) and g[1] is None

    ctx3 = _Ctx()
    empty_inp = torch.zeros(0, 8, dtype=torch.float32, device=DEV)
    _moe_permute_index_map_setup_context(ctx3, (empty_inp, idx, 0, 4), (empty_inp, row_map_req))
    assert ctx3.empty_input is True
    g2 = _moe_permute_index_map_backward_wrapper(ctx3, empty_inp, None)
    assert g2[0] is empty_inp


# ---------------------------------------------------------------------------
# unpermute index-map custom ops
# ---------------------------------------------------------------------------


def test_unpermute_index_map_forward_fake_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp = torch.empty(8, 16, dtype=torch.bfloat16)
        row_map = torch.empty(8, dtype=torch.int32)
        probs = torch.empty(4, 2, dtype=torch.float32)
        out = torch.ops.te_moe.unpermute_index_map_fwd(inp, row_map, probs, 4, 2)
        assert tuple(out.shape) == (4, 16)


def test_unpermute_index_map_backward_fake_shape():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        grad = torch.empty(4, 16, dtype=torch.bfloat16)
        fwd_in = torch.empty(8, 16, dtype=torch.bfloat16)
        row_map = torch.empty(8, dtype=torch.int32)
        probs = torch.empty(4, 2, dtype=torch.float32)
        act_grad, prob_grad = torch.ops.te_moe.unpermute_index_map_bwd(grad, fwd_in, row_map, probs)
        assert tuple(act_grad.shape) == (8, 16)
        assert tuple(prob_grad.shape) == (4, 2)
        # empty probs path
        empty_probs = torch.empty(0, dtype=torch.float32)
        act2, prob2 = torch.ops.te_moe.unpermute_index_map_bwd(
            grad, fwd_in, torch.empty(16, dtype=torch.int32), empty_probs
        )
        assert tuple(act2.shape) == (8, 16)
        assert tuple(prob2.shape) == (16, 1)


def test_unpermute_index_map_forward_empty_and_real(monkeypatch):
    fake = _patch_tex_moe(monkeypatch)
    empty = torch.zeros(0, 8, dtype=torch.bfloat16, device=DEV)
    row_map = _dev_tensor(8, dtype=torch.int32)
    probs = _dev_tensor(4, 2, dtype=torch.float32)
    out = torch.ops.te_moe.unpermute_index_map_fwd(empty, row_map, probs, 4, 2)
    assert out.shape[0] == 0
    inp = _dev_tensor(8, 16)
    out2 = torch.ops.te_moe.unpermute_index_map_fwd(inp, row_map, probs, 4, 2)
    assert tuple(out2.shape) == (4, 16)
    assert fake.calls and fake.calls[-1][0] == "moe_unpermute_fwd"


def test_unpermute_index_map_public_api_index(monkeypatch):
    _patch_tex_moe(monkeypatch)
    inp = _dev_tensor(8, 16)
    row_map = _dev_tensor(8, dtype=torch.int32)
    probs = _dev_tensor(4, 2, dtype=torch.float32)
    out = P.moe_unpermute(inp, row_map, merging_probs=probs, map_type="index")
    assert tuple(out.shape) == (4, 16)
    # probs non-float32 warns and casts; non-contiguous grad handled in wrapper
    probs_bf16 = _dev_tensor(4, 2, dtype=torch.bfloat16)
    with pytest.warns(UserWarning, match="recommended type is torch.float32"):
        P.moe_unpermute(inp, row_map, merging_probs=probs_bf16, map_type="index")
    # probs None branch (topK=1)
    row_map1d = _dev_tensor(4, dtype=torch.int32)
    out3 = P.moe_unpermute(inp, row_map1d, map_type="index")
    assert tuple(out3.shape) == (4, 16)


def test_unpermute_index_map_autograd_and_wrappers(monkeypatch):
    _patch_tex_moe(monkeypatch)
    from transformer_engine.pytorch.permutation import (
        _moe_unpermute_index_map_backward_wrapper,
        _moe_unpermute_index_map_setup_context,
    )

    inp = _dev_tensor(8, 16, dtype=torch.float32)
    row_map = _dev_tensor(8, dtype=torch.int32)
    probs = _dev_tensor(4, 2, dtype=torch.float32).requires_grad_(True)
    inp_req = inp.detach().requires_grad_(True)
    out = torch.ops.te_moe.unpermute_index_map_fwd(inp_req, row_map, probs, 4, 2)
    out.sum().backward()
    assert inp_req.grad is not None
    assert probs.grad is not None

    ctx = _Ctx()
    _moe_unpermute_index_map_setup_context(ctx, (inp_req, row_map, probs, 4, 2), out)
    assert ctx.empty_input is False
    assert ctx.needs_probs_grad is True
    g = _moe_unpermute_index_map_backward_wrapper(ctx, torch.ones_like(out))
    assert g[0].shape == (8, 16) and g[2] is not None

    # needs_probs_grad False -> prob_grad None
    ctx2 = _Ctx()
    _moe_unpermute_index_map_setup_context(ctx2, (inp_req, row_map, probs.detach(), 4, 2), out)
    assert ctx2.needs_probs_grad is False
    g2 = _moe_unpermute_index_map_backward_wrapper(ctx2, torch.ones_like(out))
    assert g2[2] is None

    # empty input with and without probs grad
    empty = torch.zeros(0, 16, dtype=torch.float32, device=DEV)
    ctx3 = _Ctx()
    _moe_unpermute_index_map_setup_context(ctx3, (empty, row_map, probs, 4, 2), empty)
    g3 = _moe_unpermute_index_map_backward_wrapper(ctx3, empty)
    assert g3[2] is not None
    ctx4 = _Ctx()
    _moe_unpermute_index_map_setup_context(ctx4, (empty, row_map, probs.detach(), 4, 2), empty)
    g4 = _moe_unpermute_index_map_backward_wrapper(ctx4, empty)
    assert g4[2] is None


# ---------------------------------------------------------------------------
# mask-map custom ops
# ---------------------------------------------------------------------------


def test_permute_mask_map_forward_fake_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp = torch.empty(4, 8, dtype=torch.bfloat16)
        rmap = torch.empty(4, 3, dtype=torch.int32)
        probs = torch.empty(4, 3, dtype=torch.float32)
        out, row_map, p = torch.ops.te_moe.permute_mask_map_fwd(inp, rmap, 6, probs, None)
        assert tuple(out.shape) == (6, 8)
        assert tuple(row_map.shape) == (4, 7)
        assert tuple(p.shape) == (6,)
        # no probs
        out2, row_map2, p2 = torch.ops.te_moe.permute_mask_map_fwd(inp, rmap, 6, None, None)
        assert tuple(p2.shape) == (0,)
        # empty input ignores num_out_tokens
        empty = torch.empty(0, 8, dtype=torch.bfloat16)
        out3, row_map3, p3 = torch.ops.te_moe.permute_mask_map_fwd(
            empty, torch.empty(0, 3, dtype=torch.int32), 0, None, None
        )
        assert tuple(out3.shape) == (0, 8)


def test_permute_mask_map_forward_empty_and_validation():
    inp = torch.zeros(0, 8, dtype=torch.bfloat16, device=DEV)
    rmap = torch.zeros(0, 3, dtype=torch.int32, device=DEV)
    out, row_map, p = torch.ops.te_moe.permute_mask_map_fwd(inp, rmap, 1, None, None)
    assert out.shape[0] == 0 and row_map.numel() == 0

    if DEV != "cpu":
        cpu_inp = torch.zeros(4, 8, dtype=torch.bfloat16)
        cpu_rmap = torch.zeros(4, 3, dtype=torch.int32)
        with pytest.raises(ValueError, match="inp must be a"):
            torch.ops.te_moe.permute_mask_map_fwd(cpu_inp, cpu_rmap, 4, None, None)
        dev_inp = torch.zeros(4, 8, dtype=torch.bfloat16, device=DEV)
        with pytest.raises(ValueError, match="routing_map must be a"):
            torch.ops.te_moe.permute_mask_map_fwd(dev_inp, cpu_rmap, 4, None, None)

    inp_d = torch.zeros(4, 8, dtype=torch.bfloat16, device=DEV)
    rmap_d = torch.zeros(4, 3, dtype=torch.int32, device=DEV)
    with pytest.raises(ValueError, match="must match"):
        torch.ops.te_moe.permute_mask_map_fwd(
            inp_d, torch.zeros(3, 3, dtype=torch.int32, device=DEV), 4, None, None
        )
    with pytest.raises(AssertionError, match="num_out_tokens > 0"):
        torch.ops.te_moe.permute_mask_map_fwd(inp_d, rmap_d, 0, None, None)
    if DEV != "cpu":
        dev_probs = torch.zeros(4, 3, dtype=torch.float32, device=DEV)
        cpu_probs = torch.zeros(4, 3, dtype=torch.float32)
        with pytest.raises(ValueError, match="probs must be a"):
            torch.ops.te_moe.permute_mask_map_fwd(inp_d, rmap_d, 4, cpu_probs, None)
        dev_pad = torch.zeros(3, dtype=torch.int64, device=DEV)
        cpu_pad = torch.zeros(3, dtype=torch.int64)
        with pytest.raises(ValueError, match="pad_offsets must be a"):
            torch.ops.te_moe.permute_mask_map_fwd(inp_d, rmap_d, 4, dev_probs, cpu_pad)


def test_permute_mask_map_forward_plain_and_probs(monkeypatch):
    _patch_tex_moe(monkeypatch)
    tp = _patch_triton(monkeypatch)
    inp = _dev_tensor(4, 8)
    rmap = _dev_tensor(4, 3, dtype=torch.int32)
    probs = _dev_tensor(4, 3, dtype=torch.float32)
    out, row_map, p = torch.ops.te_moe.permute_mask_map_fwd(inp, rmap, 6, probs, None)
    assert tuple(out.shape) == (6, 8)
    assert tuple(p.shape) == (6,)
    assert tp.calls[0][0] == "make_row_id_map"
    # no probs -> empty tensor
    out2, row_map2, p2 = torch.ops.te_moe.permute_mask_map_fwd(inp, rmap, 6, None, None)
    assert tuple(p2.shape) == (0,)
    # public API
    out3, row_map3 = P.moe_permute(inp, rmap, 6, map_type="mask")
    assert tuple(out3.shape) == (6, 8)
    out4, p4, row_map4 = P.moe_permute_with_probs(inp, probs, rmap, 6)
    assert tuple(p4.shape) == (6,)


def test_permute_mask_map_fp8_paths(monkeypatch):
    _patch_tex_moe(monkeypatch)
    tp = _patch_triton(monkeypatch)
    inp = _dev_tensor(4, 8)
    rmap = _dev_tensor(4, 3, dtype=torch.int32)

    # per-tensor Float8Tensor
    f8 = Float8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        data=_dev_tensor(4, 8, dtype=torch.uint8),
        fp8_scale_inv=_dev_tensor(1, dtype=torch.float32),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    out, _, _ = _call_raw(P.moe_permute_mask_map_forward, f8, rmap, 6, None, None)
    assert isinstance(out, Float8Tensor)
    assert tuple(out.shape) == (6, 8)

    # blockwise tensor: scale transposed layout (num_tokens, scale_hidden)
    bw_scale = _dev_tensor(4, 8, dtype=torch.float32)
    bw = Float8BlockwiseQTensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=bw_scale.T.contiguous(),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        device=torch.device(DEV),
    )
    out2, _, _ = _call_raw(P.moe_permute_mask_map_forward, bw, rmap, 6, None, None)
    assert isinstance(out2, Float8BlockwiseQTensor)
    assert tuple(out2.shape) == (6, 8)

    # blockwise scale shape mismatch
    bw_bad = Float8BlockwiseQTensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=_dev_tensor(3, 8, dtype=torch.float32),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        device=torch.device(DEV),
    )
    with pytest.raises(ValueError, match="Scale and input shape mismatch"):
        _call_raw(P.moe_permute_mask_map_forward, bw_bad, rmap, 6, None, None)

    # mxfp8 tensor
    mscale = _dev_tensor(4, 2, dtype=torch.uint8)
    mx = MXFP8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=mscale,
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        device=torch.device(DEV),
    )
    out3, _, _ = _call_raw(P.moe_permute_mask_map_forward, mx, rmap, 6, None, None)
    assert isinstance(out3, MXFP8Tensor)
    mx_bad = MXFP8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=_dev_tensor(3, 2, dtype=torch.uint8),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        device=torch.device(DEV),
    )
    with pytest.raises(ValueError, match="Scale and input shape mismatch"):
        _call_raw(P.moe_permute_mask_map_forward, mx_bad, rmap, 6, None, None)

    # unsupported quantized subclass
    class _OtherQuant(P.QuantizedTensor):
        pass

    assert tp.calls  # kernels were invoked


def test_permute_mask_map_forward_unsupported_fp8(monkeypatch):
    _patch_tex_moe(monkeypatch)
    _patch_triton(monkeypatch)

    class _QTS2(_QTS):
        pass

    # isinstance(obj, QuantizedTensor) is False for Storage-only; build real QuantizedTensor subclass
    class _QT(P.QuantizedTensor):
        def __new__(cls, shape, dtype, device=None):
            obj = super().__new__(cls, shape, dtype, device=device)
            obj._fp8_dtype = tex.DType.kFloat8E4M3
            return obj

    qt = _QT((4, 8), torch.bfloat16, device=torch.device(DEV))
    rmap = _dev_tensor(4, 3, dtype=torch.int32)
    with pytest.raises(ValueError, match="Unsupported FP8 recipe"):
        _call_raw(P.moe_permute_mask_map_forward, qt, rmap, 6, None, None)


def test_permute_mask_map_backward_fake_eager(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        grad = torch.empty(6, 8, dtype=torch.bfloat16)
        row_map = torch.empty(4, 7, dtype=torch.int32)
        pgrad = torch.empty(6, dtype=torch.float32)
        ag, pg = torch.ops.te_moe.permute_mask_map_bwd(grad, pgrad, row_map, None, 4, 3, 8)
        assert tuple(ag.shape) == (4, 8)
        assert tuple(pg.shape) == (4, 3)
        ag2, pg2 = torch.ops.te_moe.permute_mask_map_bwd(grad, None, row_map, None, 4, 3, 8)
        assert tuple(pg2.shape) == (0,)

    _patch_triton(monkeypatch)
    grad = torch.ones(6, 8, dtype=torch.bfloat16, device=DEV)
    row_map = torch.zeros(4, 7, dtype=torch.int32, device=DEV)
    pgrad = torch.ones(6, dtype=torch.float32, device=DEV)
    ag, pg = torch.ops.te_moe.permute_mask_map_bwd(grad, pgrad, row_map, None, 4, 3, 8)
    assert tuple(ag.shape) == (4, 8)
    assert tuple(pg.shape) == (4, 3)
    ag2, pg2 = torch.ops.te_moe.permute_mask_map_bwd(grad, None, row_map, None, 4, 3, 8)
    assert tuple(pg2.shape) == (0,)


def test_permute_mask_map_autograd_and_context(monkeypatch):
    _patch_tex_moe(monkeypatch)
    _patch_triton(monkeypatch)
    from transformer_engine.pytorch.permutation import (
        _moe_permute_mask_map_backward_wrapper,
        _moe_permute_mask_map_setup_context,
    )

    inp = _dev_tensor(4, 8, dtype=torch.float32)
    rmap = _dev_tensor(4, 3, dtype=torch.int32)
    probs = _dev_tensor(4, 3, dtype=torch.float32)
    inp_req = inp.detach().requires_grad_(True)
    probs_req = probs.detach().requires_grad_(True)
    out, row_map, p = torch.ops.te_moe.permute_mask_map_fwd(inp_req, rmap, 6, probs_req, None)
    out.sum().backward()
    assert inp_req.grad is not None and probs_req.grad is not None

    ctx = _Ctx()
    _moe_permute_mask_map_setup_context(ctx, (inp_req, rmap, 6, probs_req, None), (out, row_map, p))
    assert ctx.empty_input is False
    assert ctx.needs_probs_grad is True
    g = _moe_permute_mask_map_backward_wrapper(ctx, torch.ones_like(out), None, torch.ones_like(p))
    assert g[0].shape == (4, 8) and g[3] is not None

    # needs_probs_grad False
    ctx2 = _Ctx()
    _moe_permute_mask_map_setup_context(ctx2, (inp, rmap, 6, probs, None), (out, row_map, p))
    assert ctx2.needs_probs_grad is False
    g2 = _moe_permute_mask_map_backward_wrapper(
        ctx2, torch.ones_like(out), None, torch.ones_like(p)
    )
    assert g2[0].shape == (4, 8)

    # empty input branches with and without probs grad
    empty = torch.zeros(0, 8, dtype=torch.float32, device=DEV)
    ctx3 = _Ctx()
    _moe_permute_mask_map_setup_context(
        ctx3, (empty, rmap, 1, probs_req, None), (empty, row_map, torch.empty(0, device=DEV))
    )
    assert ctx3.empty_input is True
    g3 = _moe_permute_mask_map_backward_wrapper(
        ctx3, empty, None, torch.zeros(0, dtype=torch.float32, device=DEV)
    )
    assert g3[3] is not None
    ctx4 = _Ctx()
    _moe_permute_mask_map_setup_context(
        ctx4, (empty, rmap, 1, probs, None), (empty, row_map, torch.empty(0, device=DEV))
    )
    g4 = _moe_permute_mask_map_backward_wrapper(
        ctx4, empty, None, torch.zeros(0, dtype=torch.float32, device=DEV)
    )
    assert g4[3] is None


# ---------------------------------------------------------------------------
# unpermute mask-map custom ops
# ---------------------------------------------------------------------------


def test_unpermute_mask_map_fake_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp = torch.empty(6, 8, dtype=torch.bfloat16)
        row_map = torch.empty(4, 7, dtype=torch.int32)
        mp = torch.empty(4, 3, dtype=torch.float32)
        out = torch.ops.te_moe.unpermute_mask_map_fwd(inp, row_map, mp, 4, 3, 8, None)
        assert tuple(out.shape) == (4, 8)
        grad = torch.empty(4, 8, dtype=torch.bfloat16)
        fwd_in = torch.empty(6, 8, dtype=torch.bfloat16)
        ag, pg = torch.ops.te_moe.unpermute_mask_map_bwd_with_probs(
            grad, row_map, fwd_in, mp, None, 4, 3, 6, 8
        )
        assert tuple(ag.shape) == (6, 8)
        assert tuple(pg.shape) == (4, 3)
        ag2 = torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(grad, row_map, None, 4, 3, 6, 8)
        assert tuple(ag2.shape) == (6, 8)


def test_unpermute_mask_map_forward_empty_and_quantized_rejected(monkeypatch):
    _patch_triton(monkeypatch)
    empty = torch.zeros(0, 8, dtype=torch.bfloat16, device=DEV)
    row_map = _dev_tensor(4, 7, dtype=torch.int32)
    out = torch.ops.te_moe.unpermute_mask_map_fwd(empty, row_map, None, 4, 3, 8, None)
    assert out.shape[0] == 0
    inp = _dev_tensor(6, 8)
    out2 = torch.ops.te_moe.unpermute_mask_map_fwd(inp, row_map, None, 4, 3, 8, None)
    assert tuple(out2.shape) == (4, 8)
    f8 = Float8Tensor(
        shape=(6, 8),
        dtype=torch.bfloat16,
        data=_dev_tensor(6, 8, dtype=torch.uint8),
        fp8_scale_inv=_dev_tensor(1, dtype=torch.float32),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    with pytest.raises(AssertionError, match="does not support FP8"):
        torch.ops.te_moe.unpermute_mask_map_fwd(f8, row_map, None, 4, 3, 8, None)


def test_unpermute_mask_map_no_probs_fp8_paths(monkeypatch):
    _patch_triton(monkeypatch)
    grad = torch.ones(4, 8, dtype=torch.bfloat16, device=DEV)
    row_map = _dev_tensor(4, 7, dtype=torch.int32)

    f8 = Float8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        data=_dev_tensor(4, 8, dtype=torch.uint8),
        fp8_scale_inv=_dev_tensor(1, dtype=torch.float32),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    out = torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(f8, row_map, None, 4, 3, 6, 8)
    assert isinstance(out, Float8Tensor)
    assert tuple(out.shape) == (6, 8)

    bw = Float8BlockwiseQTensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=_dev_tensor(4, 8, dtype=torch.float32).T.contiguous(),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        device=torch.device(DEV),
    )
    out2 = torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(bw, row_map, None, 4, 3, 6, 8)
    assert isinstance(out2, Float8BlockwiseQTensor)

    mx = MXFP8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=_dev_tensor(4, 2, dtype=torch.uint8),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        device=torch.device(DEV),
    )
    out3 = torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(mx, row_map, None, 4, 3, 6, 8)
    assert isinstance(out3, MXFP8Tensor)

    # blockwise scale mismatch
    bw_bad = Float8BlockwiseQTensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=_dev_tensor(3, 8, dtype=torch.float32),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        is_2D_scaled=False,
        device=torch.device(DEV),
    )
    with pytest.raises(ValueError, match="Scale and input shape mismatch"):
        torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(bw_bad, row_map, None, 4, 3, 6, 8)
    mx_bad = MXFP8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        rowwise_data=_dev_tensor(4, 8, dtype=torch.uint8),
        rowwise_scale_inv=_dev_tensor(3, 2, dtype=torch.uint8),
        columnwise_data=None,
        columnwise_scale_inv=None,
        fp8_dtype=tex.DType.kFloat8E4M3,
        quantizer=None,
        with_gemm_swizzled_scales=False,
        device=torch.device(DEV),
    )
    with pytest.raises(ValueError, match="Scale and input shape mismatch"):
        torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(mx_bad, row_map, None, 4, 3, 6, 8)

    class _QT(P.QuantizedTensor):
        def __new__(cls, shape, dtype, device=None):
            obj = super().__new__(cls, shape, dtype, device=device)
            obj._fp8_dtype = tex.DType.kFloat8E4M3
            return obj

    qt = _QT((4, 8), torch.bfloat16, device=torch.device(DEV))
    with pytest.raises(ValueError, match="Unsupported FP8 recipe"):
        torch.ops.te_moe.unpermute_mask_map_bwd_no_probs(qt, row_map, None, 4, 3, 6, 8)


def test_unpermute_mask_map_public_api_and_autograd(monkeypatch):
    _patch_triton(monkeypatch)
    from transformer_engine.pytorch.permutation import (
        _moe_unpermute_mask_map_backward_wrapper,
        _moe_unpermute_mask_map_setup_context,
    )

    inp = _dev_tensor(6, 8, dtype=torch.float32)
    row_map = _dev_tensor(4, 7, dtype=torch.int32)
    mp = _dev_tensor(4, 3, dtype=torch.float32)
    inp_req = inp.detach().requires_grad_(True)
    mp_req = mp.detach().requires_grad_(True)
    out = torch.ops.te_moe.unpermute_mask_map_fwd(inp_req, row_map, mp_req, 4, 3, 8, None)
    out.sum().backward()
    assert inp_req.grad is not None and mp_req.grad is not None

    # public API with and without merging probs
    out_pub = P.moe_unpermute(inp, row_map, merging_probs=mp, restore_shape=(4, 8))
    assert tuple(out_pub.shape) == (4, 8)
    out_pub2 = P.moe_unpermute(inp, row_map, restore_shape=(4, 8))
    assert tuple(out_pub2.shape) == (4, 8)
    # deprecated probs kwarg
    with pytest.warns(UserWarning, match="deprecated"):
        P.moe_unpermute(inp, row_map, probs=mp, restore_shape=(4, 8))
    with pytest.raises(ValueError, match="Both merging_probs and probs"):
        P.moe_unpermute(inp, row_map, merging_probs=mp, probs=mp)
    with pytest.raises(ValueError, match="map_type should be one of"):
        P.moe_unpermute(inp, row_map, map_type="bogus")
    with pytest.raises(ValueError, match="map_type should be one of"):
        P.moe_permute(inp, row_map, 4, map_type="bogus")

    # with_probs context + backward wrapper
    ctx = _Ctx()
    _moe_unpermute_mask_map_setup_context(ctx, (inp_req, row_map, mp_req, 4, 3, 8, None), out)
    assert ctx.with_probs is True and ctx.needs_probs_grad is True
    g = _moe_unpermute_mask_map_backward_wrapper(ctx, torch.ones_like(out))
    assert g[0].shape == (6, 8) and g[2] is not None

    ctx2 = _Ctx()
    _moe_unpermute_mask_map_setup_context(
        ctx2, (inp_req, row_map, mp.detach().clone(), 4, 3, 8, None), out
    )
    assert ctx2.needs_probs_grad is False
    g2 = _moe_unpermute_mask_map_backward_wrapper(ctx2, torch.ones_like(out))
    assert g2[2] is None

    # without probs branch
    ctx3 = _Ctx()
    _moe_unpermute_mask_map_setup_context(ctx3, (inp_req, row_map, None, 4, 3, 8, None), out)
    assert ctx3.with_probs is False
    g3 = _moe_unpermute_mask_map_backward_wrapper(ctx3, torch.ones_like(out))
    assert g3[0].shape == (6, 8) and g3[2] is None

    # empty input branches
    empty = torch.zeros(0, 8, dtype=torch.float32, device=DEV)
    ctx4 = _Ctx()
    _moe_unpermute_mask_map_setup_context(ctx4, (empty, row_map, mp_req, 4, 3, 8, None), empty)
    g4 = _moe_unpermute_mask_map_backward_wrapper(ctx4, empty)
    assert g4[2] is not None
    ctx5 = _Ctx()
    _moe_unpermute_mask_map_setup_context(ctx5, (empty, row_map, mp.detach(), 4, 3, 8, None), empty)
    g5 = _moe_unpermute_mask_map_backward_wrapper(ctx5, empty)
    assert g5[2] is None
    ctx6 = _Ctx()
    _moe_unpermute_mask_map_setup_context(ctx6, (empty, row_map, None, 4, 3, 8, None), empty)
    g6 = _moe_unpermute_mask_map_backward_wrapper(ctx6, empty)
    assert g6[2] is None


# ---------------------------------------------------------------------------
# chunk-sort custom ops
# ---------------------------------------------------------------------------


def test_chunk_sort_fake_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        inp = torch.empty(4, 8, dtype=torch.bfloat16)
        split = torch.empty(2, dtype=torch.int64)
        idx = torch.empty(2, dtype=torch.int64)
        probs = torch.empty(4, dtype=torch.float32)
        out, p, row_map = torch.ops.te_moe.chunk_sort_fwd(inp, split, idx, probs)
        assert tuple(out.shape) == (4, 8)
        assert tuple(p.shape) == (4,)
        assert tuple(row_map.shape) == (4,)
        out2, p2, row_map2 = torch.ops.te_moe.chunk_sort_fwd(inp, split, idx, None)
        assert tuple(p2.shape) == (0,)

        grad = torch.empty(4, 8, dtype=torch.bfloat16)
        ag, pg = torch.ops.te_moe.chunk_sort_bwd(grad, probs, row_map, 4, 8)
        assert tuple(ag.shape) == (4, 8)
        assert tuple(pg.shape) == (4,)
        ag2, pg2 = torch.ops.te_moe.chunk_sort_bwd(grad, None, row_map, 4, 8)
        assert tuple(pg2.shape) == (0,)


def test_chunk_sort_forward_empty_and_eager(monkeypatch):
    _patch_triton(monkeypatch)
    empty = torch.zeros(0, 8, dtype=torch.bfloat16, device=DEV)
    split = _dev_tensor(2, dtype=torch.int64)
    idx = _dev_tensor(2, dtype=torch.int64)
    probs = torch.zeros(0, dtype=torch.float32, device=DEV)
    out, p, row_map = torch.ops.te_moe.chunk_sort_fwd(empty, split, idx, probs)
    assert out.shape[0] == 0 and p.shape[0] == 0
    out2, p2, row_map2 = torch.ops.te_moe.chunk_sort_fwd(empty, split, idx, None)
    assert p2.shape[0] == 0

    inp = _dev_tensor(4, 8)
    p_dev = _dev_tensor(4, dtype=torch.float32)
    out3, p3, row_map3 = torch.ops.te_moe.chunk_sort_fwd(inp, split, idx, p_dev)
    assert tuple(out3.shape) == (4, 8)
    assert tuple(p3.shape) == (4,)
    out4, p4, _ = torch.ops.te_moe.chunk_sort_fwd(inp, split, idx, None)
    assert tuple(p4.shape) == (0,)

    # Float8 input path
    f8 = Float8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        data=_dev_tensor(4, 8, dtype=torch.uint8),
        fp8_scale_inv=_dev_tensor(1, dtype=torch.float32),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    out5, _, _ = _call_raw(P.moe_chunk_sort_forward, f8, split, idx, None)
    assert isinstance(out5, Float8Tensor)
    assert tuple(out5.shape) == (4, 8)


def test_chunk_sort_backward_eager_fp8(monkeypatch):
    _patch_triton(monkeypatch)
    grad = torch.ones(4, 8, dtype=torch.bfloat16, device=DEV)
    pgrad = torch.ones(4, dtype=torch.float32, device=DEV)
    row_map = _dev_tensor(4, dtype=torch.int32)
    ag, pg = torch.ops.te_moe.chunk_sort_bwd(grad, pgrad, row_map, 4, 8)
    assert tuple(ag.shape) == (4, 8) and tuple(pg.shape) == (4,)
    ag2, pg2 = torch.ops.te_moe.chunk_sort_bwd(grad, None, row_map, 4, 8)
    assert tuple(pg2.shape) == (0,)

    f8 = Float8Tensor(
        shape=(4, 8),
        dtype=torch.bfloat16,
        data=_dev_tensor(4, 8, dtype=torch.uint8),
        fp8_scale_inv=_dev_tensor(1, dtype=torch.float32),
        fp8_dtype=tex.DType.kFloat8E4M3,
        device=torch.device(DEV),
    )
    ag3, _ = _call_raw(P.moe_chunk_sort_backward, f8, pgrad, row_map, 4, 8)
    assert isinstance(ag3, Float8Tensor)


def test_chunk_sort_public_api_and_wrappers(monkeypatch):
    _patch_triton(monkeypatch)
    from transformer_engine.pytorch.permutation import (
        _moe_chunk_sort_backward_wrapper,
        _moe_chunk_sort_setup_context,
    )

    split = _dev_tensor(2, dtype=torch.int64)
    idx = _dev_tensor(2, dtype=torch.int64)
    inp = _dev_tensor(4, 8)
    out = P.moe_sort_chunks_by_index(inp, split, idx)
    assert tuple(out.shape) == (4, 8)
    probs = _dev_tensor(4, dtype=torch.float32)
    out2, p2 = P.moe_sort_chunks_by_index_with_probs(inp, probs, split, idx)
    assert tuple(out2.shape) == (4, 8)
    assert tuple(p2.shape) == (4,)

    # autograd through custom op
    inp_req = inp.detach().requires_grad_(True)
    probs_req = probs.detach().requires_grad_(True)
    out3, p3, row_map = torch.ops.te_moe.chunk_sort_fwd(inp_req, split, idx, probs_req)
    (out3.float().sum() + p3.sum()).backward()
    assert inp_req.grad is not None and probs_req.grad is not None

    ctx = _Ctx()
    _moe_chunk_sort_setup_context(ctx, (inp_req, split, idx, probs_req), (out3, p3, row_map))
    assert ctx.empty_input is False and ctx.needs_probs_grad is True
    g = _moe_chunk_sort_backward_wrapper(ctx, torch.ones_like(out3), torch.ones_like(p3), None)
    assert g[0].shape == (4, 8) and g[3] is not None

    ctx2 = _Ctx()
    _moe_chunk_sort_setup_context(ctx2, (inp, split, idx, probs.detach()), (out3, p3, row_map))
    assert ctx2.needs_probs_grad is False
    g2 = _moe_chunk_sort_backward_wrapper(ctx2, torch.ones_like(out3), torch.ones_like(p3), None)
    assert g2[3] is None
    # empty grad_permuted_probs branch
    g3 = _moe_chunk_sort_backward_wrapper(
        ctx2, torch.ones_like(out3), torch.zeros(0, dtype=torch.float32, device=DEV), None
    )
    assert g3[3] is None

    # empty input branches
    empty = torch.zeros(0, 8, dtype=torch.float32, device=DEV)
    ctx3 = _Ctx()
    _moe_chunk_sort_setup_context(
        ctx3, (empty, split, idx, probs_req), (empty, torch.empty(0, device=DEV), row_map)
    )
    g4 = _moe_chunk_sort_backward_wrapper(
        ctx3, empty, torch.zeros(0, dtype=torch.float32, device=DEV), None
    )
    assert g4[3] is not None
    ctx4 = _Ctx()
    _moe_chunk_sort_setup_context(
        ctx4, (empty, split, idx, probs), (empty, torch.empty(0, device=DEV), row_map)
    )
    g5 = _moe_chunk_sort_backward_wrapper(
        ctx4, empty, torch.zeros(0, dtype=torch.float32, device=DEV), None
    )
    assert g5[3] is None


# ---------------------------------------------------------------------------
# moe_permute_and_pad_with_probs
# ---------------------------------------------------------------------------


def test_permute_and_pad_with_probs_validation(monkeypatch):
    _patch_tex_moe(monkeypatch)
    _patch_triton(monkeypatch)
    inp = _dev_tensor(4, 8)
    probs = _dev_tensor(4, 3, dtype=torch.float32)
    rmap = _dev_tensor(4, 3, dtype=torch.int32)
    with pytest.raises(ValueError, match="tokens_per_expert must be provided"):
        P.moe_permute_and_pad_with_probs(inp, probs, rmap, None, 4)
    with pytest.raises(ValueError, match="align_size must be positive"):
        P.moe_permute_and_pad_with_probs(inp, probs, rmap, _dev_tensor(3, dtype=torch.int64), 0)


def test_permute_and_pad_with_probs_no_padding_and_padding(monkeypatch):
    fake = _patch_tex_moe(monkeypatch)
    tp = _patch_triton(monkeypatch)
    inp = _dev_tensor(4, 8)
    probs = _dev_tensor(4, 3, dtype=torch.float32)
    rmap = _dev_tensor(4, 3, dtype=torch.int32)
    # already aligned -> pad_offsets None
    tpe_aligned = _dev_tensor(3, dtype=torch.int64) + 4
    out, p, row_map, pad_offsets, target = P.moe_permute_and_pad_with_probs(
        inp, probs, rmap, tpe_aligned, 4
    )
    assert pad_offsets is None
    assert torch.equal(target, tpe_aligned)
    # padding required -> pad_offsets computed
    tpe = _dev_tensor(3, dtype=torch.int64) + 1
    out2, p2, row_map2, pad_offsets2, target2 = P.moe_permute_and_pad_with_probs(
        inp, probs, rmap, tpe, 4
    )
    assert pad_offsets2 is not None
    assert pad_offsets2.tolist() == [0, 3, 6]
    assert target2.tolist() == [4, 4, 4]
    assert tp.calls and tp.calls[0][0] == "make_row_id_map"


# ---------------------------------------------------------------------------
# triton wrapper functions (fake kernel launchers)
# ---------------------------------------------------------------------------


class _FakeKernel:
    """Callable triton kernel stand-in: supports kernel[grid](*args, **kw)."""

    def __init__(self, log, name):
        self.log = log
        self.name = name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.log.append(
                (self.name, grid if not callable(grid) else grid({"BLOCK_SIZE": 64}), kwargs)
            )

        return launch


def _patch_launchers(monkeypatch):
    log = []
    names = [
        "_row_id_map_pass_1_kernel",
        "_row_id_map_pass_2_kernel",
        "_row_id_map_pass_3_kernel",
        "_permute_kernel",
        "_unpermute_kernel",
        "_unpermute_bwd_with_merging_probs_kernel",
        "_make_chunk_sort_map_kernel",
        "_sort_chunks_by_map_kernel",
    ]
    for n in names:
        monkeypatch.setattr(TP, n, _FakeKernel(log, n), raising=False)
    return log


def test_triton_make_row_id_map_wrapper(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_launchers(monkeypatch)
    routing = _dev_tensor(4, 3, dtype=torch.int32)
    row_map = TP.make_row_id_map(routing, 4, 3)
    assert tuple(row_map.shape) == (4, 7)
    assert row_map.dtype == torch.int32
    assert [e[0] for e in log] == [
        "_row_id_map_pass_1_kernel",
        "_row_id_map_pass_2_kernel",
        "_row_id_map_pass_3_kernel",
    ]


def test_triton_permute_with_mask_map_wrapper(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_launchers(monkeypatch)
    inp = _dev_tensor(4, 8)
    row_map = _dev_tensor(4, 7, dtype=torch.int32)
    probs = _dev_tensor(4, 3, dtype=torch.float32)
    scale = _dev_tensor(4, 2, dtype=torch.float32)
    pad = _dev_tensor(3, dtype=torch.int64)
    out, pscale, pprobs = TP.permute_with_mask_map(inp, row_map, probs, scale, pad, 4, 3, 6, 8, 2)
    assert tuple(out.shape) == (6, 8)
    assert tuple(pprobs.shape) == (6,)
    assert tuple(pscale.shape) == (6, 2)
    assert log and log[-1][0] == "_permute_kernel"
    # no probs / no scale / no pad branches
    out2, pscale2, pprobs2 = TP.permute_with_mask_map(
        inp, row_map, None, None, None, 4, 3, 6, 8, None
    )
    assert pprobs2 is None and pscale2 is None
    assert tuple(out2.shape) == (6, 8)


def test_triton_unpermute_wrappers(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_launchers(monkeypatch)
    inp = _dev_tensor(6, 8)
    row_map = _dev_tensor(4, 7, dtype=torch.int32)
    mp = _dev_tensor(4, 3, dtype=torch.float32)
    pp = _dev_tensor(6, dtype=torch.float32)
    out, up = TP.unpermute_with_mask_map(inp, row_map, mp, pp, None, 4, 3, 8)
    assert tuple(out.shape) == (4, 8)
    assert tuple(up.shape) == (4, 3)
    assert log and log[-1][0] == "_unpermute_kernel"
    out2, up2 = TP.unpermute_with_mask_map(inp, row_map, None, None, None, 4, 3, 8)
    assert up2 is None
    ag, pg = TP.unpermute_with_mask_map_bwd_with_merging_probs(
        torch.ones(4, 8, dtype=torch.bfloat16, device=DEV),
        row_map,
        torch.ones(6, 8, dtype=torch.bfloat16, device=DEV),
        mp,
        None,
        4,
        3,
        6,
        8,
    )
    assert tuple(ag.shape) == (6, 8)
    assert tuple(pg.shape) == (4, 3)
    assert log[-1][0] == "_unpermute_bwd_with_merging_probs_kernel"


def test_triton_chunk_sort_wrappers(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_launchers(monkeypatch)
    split = _dev_tensor(2, dtype=torch.int64)
    idx = _dev_tensor(2, dtype=torch.int64)
    row_map = TP.make_chunk_sort_map(split, idx, 4, 2)
    assert tuple(row_map.shape) == (4,)
    assert log and log[-1][0] == "_make_chunk_sort_map_kernel"
    inp = _dev_tensor(4, 8)
    probs = _dev_tensor(4, dtype=torch.float32)
    out, p = TP.sort_chunks_by_map(inp, row_map, probs, 4, 8, is_forward=True)
    assert tuple(out.shape) == (4, 8) and p is not None
    out2, p2 = TP.sort_chunks_by_map(inp, row_map, None, 4, 8, is_forward=False)
    assert p2 is None and tuple(out2.shape) == (4, 8)
    assert log[-1][0] == "_sort_chunks_by_map_kernel"
