# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/router.py。

目标模块：
    transformer_engine/pytorch/router.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实执行 routing_map_format 的枚举/int/str 校验分支、三个 autograd
      Function 的 Python 前向/反向包装（grad 连续性处理、dtype/device 推导、
      保存中间量）及公开 API 的 float64 拒绝守卫。
    * Monkey Patch 只隔离外部依赖：`transformer_engine_torch` 的 5 个
      router/moe fused 算子（外部 C++/硬件 kernel）。
"""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine import te_device_type
from transformer_engine.pytorch import router as R

DEV = te_device_type()


class _Ctx(SimpleNamespace):
    def __init__(self):
        super().__init__()
        self._saved = []

    def save_for_backward(self, *tensors):
        self._saved = list(tensors)

    @property
    def saved_tensors(self):
        return tuple(self._saved)


def _device_type():
    return torch.device(DEV)


def _patch_tex(monkeypatch):
    """Patch external fused router ops on the shared tex module."""
    calls = []

    def fused_topk_fwd(
        logits,
        topk,
        use_pre_softmax,
        num_groups,
        group_topk,
        scaling_factor,
        score_function,
        expert_bias,
        routing_map_format,
    ):
        calls.append(("fused_topk_fwd", topk, use_pre_softmax, score_function, routing_map_format))
        probs = torch.zeros_like(logits)
        routing_map = torch.zeros(
            logits.shape[0], logits.shape[-1], dtype=torch.bool, device=logits.device
        )
        intermediate = torch.zeros(logits.shape[0], logits.shape[-1], device=logits.device)
        return probs, routing_map, intermediate

    def fused_topk_bwd(
        routing_map,
        intermediate,
        grad_probs,
        grad_logits,
        topk,
        use_pre_softmax,
        scaling_factor,
        score_function,
        routing_map_format,
    ):
        calls.append(("fused_topk_bwd", topk, score_function, routing_map_format))
        grad_logits.copy_(grad_probs)

    def score_fwd(logits, topk, score_function, routing_map_format):
        calls.append(("score_fwd", topk, score_function, routing_map_format))
        scores = torch.zeros(logits.shape, dtype=torch.float32, device=logits.device)
        routing_map = torch.zeros(
            logits.shape[0], logits.shape[-1], dtype=torch.bool, device=logits.device
        )
        intermediate = torch.zeros(logits.shape[0], logits.shape[-1], device=logits.device)
        return scores, routing_map, intermediate

    def score_bwd(intermediate_output, grad_scores, grad_logits, topk, score_function):
        calls.append(("score_bwd", topk, score_function))
        grad_logits.copy_(grad_scores.to(grad_logits.dtype))

    def aux_loss_fwd(
        probs, tokens_per_expert, total_num_tokens, num_experts, num_rows, num_cols, topk, coeff
    ):
        calls.append(("aux_loss_fwd", num_rows, num_cols, topk, coeff))
        const_buf = torch.zeros(num_rows, num_cols, device=probs.device)
        return torch.tensor(0.5, dtype=probs.dtype, device=probs.device), const_buf

    def aux_loss_bwd(Const_buf, tokens_per_expert, num_rows, num_cols, grad_aux_loss):
        calls.append(("aux_loss_bwd", num_rows, num_cols))
        return torch.ones(num_rows, num_cols, device=Const_buf.device) * grad_aux_loss

    real = R.tex
    for name, fn in (
        ("fused_topk_with_score_function_fwd", fused_topk_fwd),
        ("fused_topk_with_score_function_bwd", fused_topk_bwd),
        ("fused_score_for_moe_aux_loss_fwd", score_fwd),
        ("fused_score_for_moe_aux_loss_bwd", score_bwd),
        ("fused_moe_aux_loss_fwd", aux_loss_fwd),
        ("fused_moe_aux_loss_bwd", aux_loss_bwd),
    ):
        monkeypatch.setattr(real, name, fn, raising=False)
    return calls


# ---------------------------------------------------------------------------
# _validate_routing_map_format: all branches
# ---------------------------------------------------------------------------


def test_validate_routing_map_format_enum_and_int():
    # enum passthrough
    assert R._validate_routing_map_format(R.RoutingMapFormat.BYTEMAP) == int(
        R.RoutingMapFormat.BYTEMAP
    )
    assert R._validate_routing_map_format(R.RoutingMapFormat.BITMAP_U8) == int(
        R.RoutingMapFormat.BITMAP_U8
    )
    # valid int
    assert R._validate_routing_map_format(0) == int(R.RoutingMapFormat.BYTEMAP)
    assert R._validate_routing_map_format(1) == int(R.RoutingMapFormat.BITMAP_U8)
    # invalid int
    with pytest.raises(ValueError, match="routing_map_format int must be one of"):
        R._validate_routing_map_format(2)


def test_validate_routing_map_format_strings_and_type_error():
    assert R._validate_routing_map_format("bytemap") == int(R.RoutingMapFormat.BYTEMAP)
    assert R._validate_routing_map_format("bitmap_u8") == int(R.RoutingMapFormat.BITMAP_U8)
    with pytest.raises(ValueError, match="must be 'bytemap' or 'bitmap_u8'"):
        R._validate_routing_map_format("BYTEMAP")
    with pytest.raises(TypeError, match="routing_map_format must be an int"):
        R._validate_routing_map_format(1.5)


# ---------------------------------------------------------------------------
# fused_topk_with_score_function
# ---------------------------------------------------------------------------


def test_fused_topk_float64_rejected():
    logits = torch.zeros(2, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="float64"):
        R.fused_topk_with_score_function(logits, 2, False, None, None, None, "softmax", None)


def test_fused_topk_forward_and_backward(monkeypatch):
    calls = _patch_tex(monkeypatch)
    dev = _device_type()
    logits = torch.randn(2, 4, dtype=torch.float32, device=dev, requires_grad=True)
    probs, routing_map = R.fused_topk_with_score_function(
        logits, 2, True, None, None, 1.0, "softmax", None, routing_map_format="bytemap"
    )
    assert probs.shape == logits.shape
    assert routing_map.shape == (2, 4)
    probs.sum().backward()
    assert logits.grad is not None
    assert [c[0] for c in calls] == ["fused_topk_fwd", "fused_topk_bwd"]
    assert calls[0][4] == int(R.RoutingMapFormat.BYTEMAP)

    # bitmap format + non-contiguous grad path
    logits2 = torch.randn(2, 4, dtype=torch.bfloat16, device=dev, requires_grad=True)
    probs2, routing_map2 = R.fused_topk_with_score_function(
        logits2,
        2,
        False,
        None,
        None,
        None,
        "sigmoid",
        torch.zeros(4, device=dev),
        routing_map_format="bitmap_u8",
    )
    probs2.t().contiguous().t().sum().backward()
    assert logits2.grad is not None
    assert calls[-1][0] == "fused_topk_bwd"
    assert calls[-1][3] == int(R.RoutingMapFormat.BITMAP_U8)


def test_fused_topk_function_direct_forward_backward(monkeypatch):
    calls = _patch_tex(monkeypatch)
    dev = _device_type()
    logits = torch.randn(2, 4, dtype=torch.float32, device=dev)
    ctx = _Ctx()
    probs, rmap = R.FusedTopkScoreFunction.forward(
        ctx, logits, 2, True, None, None, None, "softmax", None, 0
    )
    assert ctx.topk == 2 and ctx.use_pre_softmax is True
    assert ctx.routing_map_format == 0
    grad_probs = torch.ones_like(probs)
    grads = R.FusedTopkScoreFunction.backward(ctx, grad_probs, None)
    assert grads[0].shape == logits.shape
    assert len(grads) == 9
    assert grads[1:] == (None,) * 8


# ---------------------------------------------------------------------------
# fused_compute_score_for_moe_aux_loss
# ---------------------------------------------------------------------------


def test_fused_compute_score_for_moe_aux_loss(monkeypatch):
    calls = _patch_tex(monkeypatch)
    dev = _device_type()
    logits = torch.randn(2, 4, dtype=torch.bfloat16, device=dev, requires_grad=True)
    routing_map, scores = R.fused_compute_score_for_moe_aux_loss(
        logits, 2, "softmax", routing_map_format="bytemap"
    )
    assert scores.dtype == torch.float32
    assert routing_map.shape == (2, 4)
    scores.sum().backward()
    assert logits.grad is not None
    assert logits.grad.dtype == torch.bfloat16
    assert [c[0] for c in calls] == ["score_fwd", "score_bwd"]

    # non-contiguous grad passes through .contiguous()
    ctx = _Ctx()
    rmap2, scores2 = R.FusedComputeScoresForMoEAuxLoss.forward(ctx, logits, 2, "sigmoid", 1)
    grads = R.FusedComputeScoresForMoEAuxLoss.backward(ctx, None, torch.ones(4, 2, device=dev).t())
    assert grads[0].shape == logits.shape
    assert grads[1:] == (None, None, None)


def test_fused_compute_score_invalid_format():
    logits = torch.zeros(2, 4, dtype=torch.float32)
    with pytest.raises(ValueError):
        R.fused_compute_score_for_moe_aux_loss(logits, 2, "softmax", routing_map_format="bad")


# ---------------------------------------------------------------------------
# fused_moe_aux_loss
# ---------------------------------------------------------------------------


def test_fused_moe_aux_loss_forward_backward(monkeypatch):
    calls = _patch_tex(monkeypatch)
    dev = _device_type()
    probs = torch.randn(4, 3, dtype=torch.float32, device=dev, requires_grad=True)
    tpe = torch.tensor([1, 2, 1], dtype=torch.int32, device=dev)
    loss = R.fused_moe_aux_loss(probs, tpe, 4, 3, 2, 0.5)
    assert loss.ndim == 0
    loss.backward()
    assert probs.grad is not None
    assert probs.grad.shape == probs.shape
    assert [c[0] for c in calls] == ["aux_loss_fwd", "aux_loss_bwd"]
    assert calls[0][1:4] == (4, 3, 2)


def test_fused_moe_aux_loss_direct_function_wrapper(monkeypatch):
    _patch_tex(monkeypatch)
    dev = _device_type()
    probs = torch.randn(2, 3, dtype=torch.float32, device=dev)
    tpe = torch.tensor([1, 1, 0], dtype=torch.int32, device=dev)
    ctx = _Ctx()
    out = R.FusedAuxLoss.forward(ctx, probs, tpe, 2, 3, 2, 0.25)
    assert ctx.num_rows == 2 and ctx.num_cols == 3
    grads = R.FusedAuxLoss.backward(ctx, torch.tensor(1.0, device=dev))
    assert grads[0].shape == probs.shape
    assert len(grads) == 6
    assert grads[1:] == (None,) * 5
