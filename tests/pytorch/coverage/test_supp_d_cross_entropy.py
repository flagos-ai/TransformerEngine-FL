# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】transformer_engine/pytorch/cross_entropy.py
及 transformer_engine/pytorch/triton/cross_entropy.py。

目标模块：
    transformer_engine/pytorch/cross_entropy.py
    transformer_engine/pytorch/triton/cross_entropy.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实调用 `parallel_cross_entropy` 的全部输入校验、弃用参数告警、
      overwrite_input 分派、autograd 前向/反向包装与重复 backward 守卫。
    * Monkey Patch 只隔离外部依赖：triton cross entropy kernel 启动器与
      `torch.distributed` 的 rank/world_size/all_gather_into_tensor，这些是
      外部硬件 kernel / 通信接口；Python 逻辑全部真实执行。
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from transformer_engine import te_device_type
from transformer_engine.plugin.core.policy import SelectionPolicy, get_policy, policy_context
from transformer_engine.pytorch import cross_entropy as CE
from transformer_engine.pytorch.triton import cross_entropy as TCE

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


@pytest.fixture(autouse=True)
def _align_is_cuda_with_platform(monkeypatch):
    """_validate_inputs checks `inp.is_cuda`; align it with the platform device type.

    On vendor platforms (musa/ascend/...) tensors live on the vendor device, so
    torch's `is_cuda` is False even though they are device tensors. The product
    code's CUDA-flavored guard is exercised unchanged once the attribute reflects
    the platform device.
    """
    if DEV != "cuda":
        real = torch.Tensor.is_cuda
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: self.device.type == DEV))
        yield
        monkeypatch.setattr(torch.Tensor, "is_cuda", real)
    else:
        yield


class _FakeKernel:
    """Callable triton kernel stand-in supporting kernel[grid](*args, **kw)."""

    def __init__(self, log, name):
        self.log = log
        self.name = name
        self.launches = 0

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches += 1
            self.log.append((self.name, grid, kwargs))

        return launch


def _patch_kernels(monkeypatch):
    log = []
    names = [
        "cross_entropy_forward_kernel",
        "cross_entropy_tp_pre_kernel",
        "cross_entropy_tp_post_kernel",
        "cross_entropy_backward_kernel",
    ]
    for n in names:
        monkeypatch.setattr(TCE, n, _FakeKernel(log, n), raising=False)
    return log


def _inp_target(B=2, SQ=3, V=8, device=DEV):
    inp = torch.randn(B, SQ, V, dtype=torch.bfloat16, device=device)
    target = torch.zeros(B * SQ, dtype=torch.int64, device=device)
    return inp, target


# ---------------------------------------------------------------------------
# _validate_inputs: every validation branch
# ---------------------------------------------------------------------------


def test_validate_inputs_ndim_and_empty():
    tgt = torch.zeros(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="3D tensor"):
        CE._validate_inputs(torch.zeros(4, 8), tgt, 0.0, False)
    with pytest.raises(ValueError, match="non-zero"):
        CE._validate_inputs(torch.zeros(0, 2, 8), tgt, 0.0, False)


def test_validate_inputs_dtype_and_device():
    inp, tgt = _inp_target()
    with pytest.raises(TypeError, match="BF16 or FP32"):
        CE._validate_inputs(inp.float().half(), tgt, 0.0, False)
    cpu_inp = torch.zeros(2, 3, 8, dtype=torch.bfloat16)
    # CPU input is rejected unless the platform device IS cpu
    if DEV != "cpu":
        with pytest.raises(ValueError, match="CUDA tensor"):
            CE._validate_inputs(cpu_inp, tgt.cpu(), 0.0, False)


def test_validate_inputs_target_checks():
    inp, tgt = _inp_target()
    if DEV != "cpu":
        with pytest.raises(ValueError, match="same CUDA device"):
            CE._validate_inputs(inp, tgt.cpu(), 0.0, False)
        with pytest.raises(TypeError, match="int64 dtype"):
            CE._validate_inputs(inp, tgt.cpu().to(torch.int32).to(DEV), 0.0, False)
    with pytest.raises(ValueError, match="Each input row needs one target"):
        CE._validate_inputs(inp, torch.zeros(3, dtype=torch.int64, device=DEV), 0.0, False)


def test_validate_inputs_label_smoothing_and_overwrite():
    inp, tgt = _inp_target()
    with pytest.raises(ValueError, match="label_smoothing must be in"):
        CE._validate_inputs(inp, tgt, 1.5, False)
    with pytest.raises(ValueError, match="label_smoothing must be in"):
        CE._validate_inputs(inp, tgt, -0.1, False)
    if DEV != "cpu":
        noncontig = inp.transpose(0, 1)
        with pytest.raises(ValueError, match="overwrite_input=True requires a contiguous input"):
            CE._validate_inputs(noncontig, tgt, 0.0, True)


# ---------------------------------------------------------------------------
# CrossEntropyFunction: forward / backward through patched triton wrappers
# ---------------------------------------------------------------------------


def _patch_triton_fwd_bwd(monkeypatch, rank=0, world_size=1, reduce_loss=False):
    rec = []

    def fake_forward(
        inp,
        target,
        label_smoothing,
        reduce_loss_,
        dist_process_group,
        ignore_idx,
        overwrite_input,
    ):
        rec.append(
            (
                "forward",
                tuple(inp.shape),
                label_smoothing,
                reduce_loss_,
                ignore_idx,
                overwrite_input,
            )
        )
        saved = inp if overwrite_input else inp.clone()
        stats = torch.zeros(inp.shape[0] * inp.shape[1], 2, dtype=torch.float32, device=inp.device)
        n_non_ignore = torch.ones(1, dtype=torch.int64, device=inp.device) if reduce_loss_ else None
        loss = torch.ones(inp.shape[0], inp.shape[1], dtype=torch.float32, device=inp.device)
        return loss, saved, stats, target, n_non_ignore, rank, world_size

    def fake_backward(
        saved_input,
        stats,
        target,
        n_non_ignore,
        grad_output,
        label_smoothing,
        reduce_loss_,
        rank_,
        world_size_,
        ignore_idx,
        is_cg_capturable,
    ):
        rec.append(
            (
                "backward",
                label_smoothing,
                reduce_loss_,
                rank_,
                world_size_,
                ignore_idx,
                is_cg_capturable,
            )
        )
        return torch.zeros_like(saved_input)

    monkeypatch.setattr(TCE, "cross_entropy_forward", fake_forward)
    monkeypatch.setattr(TCE, "cross_entropy_backward", fake_backward)
    return rec


def test_parallel_cross_entropy_forward_backward(monkeypatch):
    rec = _patch_triton_fwd_bwd(monkeypatch)
    inp, tgt = _inp_target()
    inp_req = inp.detach().requires_grad_(True)
    loss = CE.parallel_cross_entropy(inp_req, tgt, label_smoothing=0.1, ignore_idx=-1)
    assert loss.shape == (2, 3)
    loss.sum().backward()
    assert inp_req.grad is not None
    assert [r[0] for r in rec] == ["forward", "backward"]
    assert rec[0][2] == 0.1 and rec[0][4] == -1


def test_parallel_cross_entropy_reduce_loss_saves_n_non_ignore(monkeypatch):
    rec = _patch_triton_fwd_bwd(monkeypatch, reduce_loss=True)
    inp, tgt = _inp_target()
    inp_req = inp.detach().requires_grad_(True)
    loss = CE.parallel_cross_entropy(inp_req, tgt, reduce_loss=True)
    loss.sum().backward()
    assert inp_req.grad is not None
    assert rec[1][0] == "backward" and rec[1][2] is True


def test_parallel_cross_entropy_repeated_backward_raises(monkeypatch):
    _patch_triton_fwd_bwd(monkeypatch)
    inp, tgt = _inp_target()
    inp_req = inp.detach().requires_grad_(True)
    loss = CE.parallel_cross_entropy(inp_req, tgt)
    loss.sum().backward()
    with pytest.raises(RuntimeError, match="repeated backward"):
        loss.sum().backward()


def test_parallel_cross_entropy_overwrite_input_path(monkeypatch):
    rec = _patch_triton_fwd_bwd(monkeypatch)
    inp, tgt = _inp_target()
    inp_req = inp.detach().requires_grad_(True)
    loss = CE.parallel_cross_entropy(inp_req, tgt, overwrite_input=True)
    loss.sum().backward()
    assert inp_req.grad is not None
    # forward got overwrite_input=True
    assert rec[0][5] is True
    # overwrite path bumps version counter on saved input
    assert rec[1][0] == "backward"


def test_parallel_cross_entropy_deprecated_input_kwarg(monkeypatch):
    _patch_triton_fwd_bwd(monkeypatch)
    inp, tgt = _inp_target()
    with pytest.warns(FutureWarning, match="_input"):
        loss = CE.parallel_cross_entropy(None, tgt, _input=inp)
    assert loss.shape == (2, 3)


def test_parallel_cross_entropy_is_cg_capturable_forwarded(monkeypatch):
    rec = _patch_triton_fwd_bwd(monkeypatch)
    inp, tgt = _inp_target()
    inp_req = inp.detach().requires_grad_(True)
    loss = CE.parallel_cross_entropy(inp_req, tgt, is_cg_capturable=True)
    loss.sum().backward()
    assert rec[1][6] is True


# ---------------------------------------------------------------------------
# triton/cross_entropy.py wrappers with fake kernels
# ---------------------------------------------------------------------------


def test_triton_cross_entropy_forward_single_rank(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_kernels(monkeypatch)
    inp, tgt = _inp_target()
    out = TCE.cross_entropy_forward(inp, tgt, 0.0, False, None, -100, False)
    loss, saved_in, stats, target, n_non_ignore, rank, world_size = out
    assert rank == 0 and world_size == 1
    assert n_non_ignore is None
    assert loss.shape == (2, 3)
    assert saved_in is not inp  # copied unless overwrite
    assert log and log[-1][0] == "cross_entropy_forward_kernel"

    # overwrite_input=True + reduce_loss=True
    out2 = TCE.cross_entropy_forward(inp, tgt, 0.1, True, None, -100, True)
    loss2, saved_in2, _, _, n_non_ignore2, _, _ = out2
    assert saved_in2 is inp
    assert n_non_ignore2 is not None
    # reduce_loss=True returns the summed/scaled value as a 1-element tensor
    assert loss2.numel() == 1
    assert n_non_ignore2.item() >= 1


def test_triton_cross_entropy_backward_single_rank(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_kernels(monkeypatch)
    inp, tgt = _inp_target()
    stats = torch.zeros(6, 2, dtype=torch.float32, device=DEV)
    grad = torch.ones(2, 3, dtype=torch.float32, device=DEV)
    out = TCE.cross_entropy_backward(inp, stats, tgt, None, grad, 0.0, False, 0, 1, -100, False)
    assert out is inp
    assert log and log[-1][0] == "cross_entropy_backward_kernel"


def test_triton_cross_entropy_forward_tp_branch(monkeypatch, _non_strict_dispatch_policy):
    log = _patch_kernels(monkeypatch)
    gathered_rec = []

    def fake_all_gather_into_tensor(out, inp, group=None, async_op=False):
        gathered_rec.append((tuple(out.shape), tuple(inp.shape)))
        out.copy_(inp.repeat(2, 1)[: out.shape[0]])

    monkeypatch.setattr(dist, "get_rank", lambda g=None: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
    monkeypatch.setattr(dist, "all_gather_into_tensor", fake_all_gather_into_tensor)
    inp, tgt = _inp_target()
    out = TCE.cross_entropy_forward(inp, tgt, 0.1, False, object(), -100, False)
    _, _, _, _, _, rank, world_size = out
    assert rank == 1 and world_size == 2
    assert gathered_rec and gathered_rec[0][0] == (12, 4)
    names = [e[0] for e in log]
    assert "cross_entropy_tp_pre_kernel" in names
    assert "cross_entropy_tp_post_kernel" in names
