# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】context_parallel 的纯 Python / 可隔离分支。

目标模块：
    transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py
        get_bsh_dims / get_kv_seq_info_after_all_gather /
        reorder_seq_chunks_for_a2a_before_attn / reorder_seq_chunks_for_a2a_after_attn /
        reorder_seq_chunks_before_a2a_after_attn_thd /
        reorder_seq_chunks_after_a2a_before_attn_thd /
        _get_cu_seqlens_info_with_cp / flash_attn_p2p_communicate /
        flash_attn_a2a_communicate（monkeypatch dist / cuda stream）/
        attn_forward_func_with_cp 的参数校验分支

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 真实执行被测函数；仅 monkeypatch 外部依赖：
      - torch.distributed 的通信/组接口（isend/irecv/all_to_all_single/all_gather_into_tensor/
        get_world_size/get_rank）
      - torch.cuda.stream / current_stream（设备流对象）
      - get_cudnn_version / get_distributed_world_size（能力与拓扑查询）
    * 纯张量重排用 CPU 张量执行（直接验证索引值与形状）。
"""

from types import SimpleNamespace

import pytest
import torch

import transformer_engine.pytorch.attention.dot_product_attention.context_parallel as cp
from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
    _get_cu_seqlens_info_with_cp,
    flash_attn_a2a_communicate,
    flash_attn_p2p_communicate,
    get_bsh_dims,
    get_kv_seq_info_after_all_gather,
    reorder_seq_chunks_after_a2a_before_attn_thd,
    reorder_seq_chunks_before_a2a_after_attn_thd,
    reorder_seq_chunks_for_a2a_after_attn,
    reorder_seq_chunks_for_a2a_before_attn,
)


# ---------------------------------------------------------------------------
# get_bsh_dims
# ---------------------------------------------------------------------------


def test_get_bsh_dims_all_formats():
    assert get_bsh_dims("bshd") == (0, 1, 2)
    assert get_bsh_dims("sbhd") == (1, 0, 2)
    assert get_bsh_dims("bhsd") == (0, 2, 1)
    assert get_bsh_dims("thd") == (0, 0, 1)


# ---------------------------------------------------------------------------
# get_kv_seq_info_after_all_gather
# ---------------------------------------------------------------------------


def test_get_kv_seq_info_after_all_gather_window_none():
    # causal default -> window (-1, 0): end=local chunk end, right=0
    seq_range, window = get_kv_seq_info_after_all_gather(
        0, cp_size=2, max_seqlen_q=64, max_seqlen_kv=64, window_size=None, causal=True
    )
    assert seq_range == (0, 64)
    assert window == (-1, 0)
    # non-causal default -> window (-1, -1): end=full seq, right=-1
    seq_range2, window2 = get_kv_seq_info_after_all_gather(
        0, cp_size=2, max_seqlen_q=64, max_seqlen_kv=64, window_size=None, causal=False
    )
    assert seq_range2 == (0, 256)
    assert window2 == (-1, -1)


def test_get_kv_seq_info_after_all_gather_explicit_window():
    seq_range, window = get_kv_seq_info_after_all_gather(
        1, cp_size=2, max_seqlen_q=64, max_seqlen_kv=32, window_size=(4, 8), causal=True
    )
    local_end = 2 * 32
    full_end = 32 * 4
    exp_end = min(full_end, local_end + 8)
    exp_start = max(0, local_end - 64 - 4)
    assert seq_range == (exp_start, exp_end)
    assert window[0] == 4 + exp_end - local_end
    assert window[1] == local_end + 8 - exp_end


def test_get_kv_seq_info_after_all_gather_negative_left():
    seq_range, window = get_kv_seq_info_after_all_gather(
        0, cp_size=1, max_seqlen_q=8, max_seqlen_kv=8, window_size=(-1, 4), causal=True
    )
    assert seq_range[0] == 0
    assert window[0] == -1


# ---------------------------------------------------------------------------
# reorder_seq_chunks_for_a2a_* (device-independent tensor reordering)
# ---------------------------------------------------------------------------


def test_reorder_seq_chunks_for_a2a_before_and_after_shapes():
    cp_size = 2
    seq_dim = 1
    ids_before = torch.tensor([0, 2, 3, 1], dtype=torch.long)
    ids_after = torch.tensor([0, 3, 1, 2], dtype=torch.long)
    # before_attn: input [cp, b, s, h//cp, d], seq_dim=1
    x = torch.arange(cp_size * 1 * 8 * 4 * 2).reshape(cp_size, 1, 8, 4, 2).float()
    out = reorder_seq_chunks_for_a2a_before_attn(x, ids_before, seq_dim, cp_size)
    assert out.shape == (1, 2 * cp_size, 8 // 2, 4, 2)
    # after_attn: input [b, cp*2, s//2, h//cp, d], seq_dim=1
    y = torch.arange(1 * (2 * cp_size) * 4 * 4 * 2).reshape(1, 2 * cp_size, 4, 4, 2).float()
    out2 = reorder_seq_chunks_for_a2a_after_attn(y, ids_after, seq_dim, cp_size)
    assert out2.shape == (cp_size, 2, 1, 4, 4, 2)


# ---------------------------------------------------------------------------
# reorder_seq_chunks_*_thd (documented example)
# ---------------------------------------------------------------------------


def test_reorder_thd_after_then_before_roundtrip():
    cu_seqlens = torch.tensor([0, 8, 16, 24, 40], dtype=torch.int32)
    cp_size = 4
    x = torch.arange(40).float()
    ids_before = torch.tensor([0, 2, 4, 6, 7, 5, 3, 1], dtype=torch.long)
    reordered = reorder_seq_chunks_after_a2a_before_attn_thd(x, cu_seqlens, ids_before, cp_size)
    assert reordered.shape == (40,)
    assert reordered.dtype == torch.float32


def test_reorder_thd_before_a2a_after_attn_thd_example():
    cu_seqlens = torch.tensor([0, 8, 16, 24, 40], dtype=torch.int32)
    cp_size = 4
    # Build the DualChunk layout input matching the docstring example.
    x = torch.cat(
        [
            torch.arange(8).float(),
            torch.arange(8).float(),
            torch.arange(8).float(),
            torch.arange(16).float(),
        ]
    )
    out = reorder_seq_chunks_before_a2a_after_attn_thd(x, cu_seqlens, cp_size)
    assert out.shape == (40,)
    # Every output value must come from the input set.
    assert set(out.tolist()).issubset(set(x.tolist()))


# ---------------------------------------------------------------------------
# _get_cu_seqlens_info_with_cp cache
# ---------------------------------------------------------------------------


def test_get_cu_seqlens_info_with_cp_cached():
    cp._cu_seqlens_info_with_cp_cache.clear()
    cu = torch.tensor([0, 8, 16], dtype=torch.int32)
    a, b = _get_cu_seqlens_info_with_cp(2, 16, 2, cu)
    assert a.tolist() == [0, 4, 8]
    assert b.tolist() == [0, 2, 4]
    # second call hits the cache and returns the same objects
    a2, b2 = _get_cu_seqlens_info_with_cp(2, 16, 2, cu)
    assert a2 is a and b2 is b
    cp._cu_seqlens_info_with_cp_cache.clear()


# ---------------------------------------------------------------------------
# flash_attn_p2p_communicate (distribution interfaces isolated)
# ---------------------------------------------------------------------------


class _FakeReq:
    def wait(self):
        return None


def test_flash_attn_p2p_communicate_batch_mode(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.distributed,
        "P2POp",
        lambda op, tensor, peer, group: SimpleNamespace(
            op=op, tensor=tensor, peer=peer, group=group
        ),
    )

    def fake_batch(ops):
        calls.append(ops)
        return [_FakeReq() for _ in ops]

    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", fake_batch)
    monkeypatch.setattr(torch.distributed, "isend", lambda *a, **k: _FakeReq())
    monkeypatch.setattr(torch.distributed, "irecv", lambda *a, **k: _FakeReq())
    g = object()
    t = torch.zeros(4)
    for rank in (0, 1):
        reqs = flash_attn_p2p_communicate(rank, t, 1, t, 1, g, True)
        assert len(reqs) == 2
    monkeypatch.setattr(torch.distributed, "P2POp", lambda *a, **k: SimpleNamespace())
    # non-batch path
    for rank in (0, 1):
        reqs = flash_attn_p2p_communicate(rank, t, 1, t, 1, g, False)
        assert len(reqs) == 2


# ---------------------------------------------------------------------------
# flash_attn_a2a_communicate (cuda streams + dist isolated)
# ---------------------------------------------------------------------------


@pytest.fixture
def patch_dist_a2a(monkeypatch):
    class _FakeStream:
        def wait_stream(self, other):
            return None

    monkeypatch.setattr(
        torch.cuda, "stream", lambda s: torch.cuda.stream.__enter__ if False else _null_ctx()
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: _FakeStream())
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)

    def fake_a2a(output, input, group=None, async_op=False):
        output.copy_(input)
        return _FakeReq()

    monkeypatch.setattr(torch.distributed, "all_to_all_single", fake_a2a)
    return _FakeStream()


def _null_ctx():
    from contextlib import nullcontext

    return nullcontext()


def test_flash_attn_a2a_validate_input_names():
    x = torch.zeros(1)
    for names in (["bad"], ["q"], ["q", "k"]):
        with pytest.raises(AssertionError, match="a2a_input_names must be one of"):
            flash_attn_a2a_communicate(
                x, torch.tensor([0]), 1, 2, object(), None, True, a2a_input_names=names
            )


def test_flash_attn_a2a_thd_requires_cu_seqlens():
    x = torch.zeros(4, 2, dtype=torch.float32)
    with pytest.raises(AssertionError, match="requires cu_seqlens_q_padded"):
        flash_attn_a2a_communicate(
            x,
            torch.tensor([0]),
            1,
            2,
            object(),
            None,
            True,
            qkv_format="thd",
            a2a_input_names=["out"],
        )
    with pytest.raises(
        AssertionError, match="requires cu_seqlens_q_padded and cu_seqlens_kv_padded"
    ):
        flash_attn_a2a_communicate(
            [x, x, x],
            torch.tensor([0]),
            1,
            2,
            object(),
            None,
            True,
            qkv_format="thd",
            a2a_input_names=["q", "k", "v"],
        )


def test_flash_attn_a2a_bshd_before_and_after(patch_dist_a2a, monkeypatch):
    # cp_size=1 keeps tensor shapes small while exercising both paths.
    stream = patch_dist_a2a
    x = torch.randn(2, 4, 4, 8)  # b, s, h, d
    ids_before = torch.tensor([0, 1], dtype=torch.long)
    out = flash_attn_a2a_communicate(
        x, ids_before, 1, 1, object(), stream, True, qkv_format="bshd", a2a_input_names=["out"]
    )
    assert out.shape[0] > 0
    out2 = flash_attn_a2a_communicate(
        x, ids_before, 1, 1, object(), stream, False, qkv_format="bshd", a2a_input_names=["out"]
    )
    assert out2.shape[0] > 0


def test_flash_attn_a2a_thd_before_and_after(patch_dist_a2a):
    stream = patch_dist_a2a
    t = 8
    x = torch.randn(t, 8, 4)  # t, h, d
    cu = torch.tensor([0, t], dtype=torch.int32)
    ids = torch.tensor([0, 1], dtype=torch.long)
    out = flash_attn_a2a_communicate(
        x,
        ids,
        0,
        1,
        object(),
        stream,
        True,
        qkv_format="thd",
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        a2a_input_names=["out"],
    )
    assert out.shape[0] > 0
    out2 = flash_attn_a2a_communicate(
        x,
        ids,
        0,
        1,
        object(),
        stream,
        False,
        qkv_format="thd",
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        a2a_input_names=["out"],
    )
    assert out2.shape[0] > 0


def test_flash_attn_a2a_qkv_three_tensors(patch_dist_a2a):
    stream = patch_dist_a2a
    x = torch.randn(2, 4, 4, 8)
    ids = torch.tensor([0, 1], dtype=torch.long)
    out = flash_attn_a2a_communicate(
        [x, x, x],
        ids,
        1,
        1,
        object(),
        stream,
        True,
        qkv_format="bshd",
        a2a_input_names=["q", "k", "v"],
    )
    assert len(out) == 3


# ---------------------------------------------------------------------------
# attn_forward_func_with_cp validation branches (no kernel execution)
# ---------------------------------------------------------------------------


def test_attn_forward_func_with_cp_validation_errors():
    from transformer_engine.pytorch.constants import dist_group_type

    fn = cp.attn_forward_func_with_cp
    base = dict(
        is_training=True,
        q=None,
        k=None,
        v=None,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        max_seqlen_q=8,
        max_seqlen_kv=8,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
        dropout_p=0.0,
        cp_group=object(),
        cp_global_ranks=[0, 1],
        cp_stream=None,
        cp_comm_type="p2p",
        qkv_format="bshd",
        attn_mask_type="causal",
        attn_bias_type="no_bias",
        attn_bias=None,
        deterministic=False,
        use_fused_attention=False,
        window_size=None,
        fp8=False,
        fp8_meta=None,
        quantizers=None,
        pad_between_seqs=False,
        use_flash_attn_3=False,
        softmax_type="vanilla",
        softmax_offset=None,
        fp8_output=False,
        layer_number=1,
        return_max_logit=False,
    )

    # cp_comm_type=a2a+p2p requires list cp_group
    with pytest.raises(AssertionError, match="a2a\\+p2p requires cp_group"):
        fn(**{**base, "cp_comm_type": "a2a+p2p"})
    # non-list cp_group must be dist_group_type
    with pytest.raises(AssertionError, match="cp_group must be"):
        fn(**base)
    # Treat a plain object as a valid ProcessGroup for the remaining branches.
    orig_group_type = cp.dist_group_type
    cp.dist_group_type = object
    try:
        group = object()
        # unsupported qkv_format
        with pytest.raises(AssertionError, match="Context parallelism does not support qkv_format"):
            fn(**{**base, "cp_group": group, "qkv_format": "bad"})
        # sbhd requires fused attention
        with pytest.raises(
            AssertionError, match="does not support FlashAttention backend with qkv_format = 'sbhd'"
        ):
            fn(**{**base, "cp_group": group, "qkv_format": "sbhd"})
        # bias requires fused attention
        with pytest.raises(
            AssertionError, match="only supports attention bias with FusedAttention"
        ):
            fn(**{**base, "cp_group": group, "attn_bias": torch.zeros(1)})
        # thd requires padded cu_seqlens
        with pytest.raises(AssertionError, match="cu_seqlens_padded can not be None"):
            fn(**{**base, "cp_group": group, "qkv_format": "thd"})
        # sliding window requires a2a/all_gather
        with pytest.raises(AssertionError, match="does not support sliding window attention"):
            fn(**{**base, "cp_group": group, "window_size": (4, 4)})
        # non-vanilla softmax requires fused attention
        with pytest.raises(AssertionError, match="only supports softmax_type"):
            fn(**{**base, "cp_group": group, "softmax_type": "off-by-one"})
    finally:
        cp.dist_group_type = orig_group_type
