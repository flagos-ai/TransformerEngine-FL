# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for the pure-tensor helpers in
transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py.

These helpers compute per-CP-rank sequence metadata (cu_seqlens, chunk
id tables, chunk reordering) as plain tensor operations with cp_size /
cp_rank passed explicitly — no communication needed. The multi-rank
slicing function (get_batch_on_this_cp_rank) is exercised in a real
2-rank process group via the mp-spawn harness from
test_distributed_collectives.py.
"""

import sys

import pytest
import torch

from transformer_engine import te_device_type


# True-CUDA guard for the multi-rank test at the bottom of this file:
# vendor platforms expose devices through CUDA-compat layers where
# device_count() > 0 but NCCL would still fail.
def _true_cuda_count():
    try:
        if not torch.cuda.is_available():
            return 0
        return sum(
            1
            for i in range(torch.cuda.device_count())
            if "nvidia" in torch.cuda.get_device_name(i).lower()
        )
    except Exception:
        return 0


sys.path = [str(__import__("pathlib").Path(__file__).resolve().parent.parent)] + sys.path

from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
    get_batch_on_this_cp_rank,
    get_cu_seqlens_on_cp_rank,
    get_seq_chunk_ids_for_reordering_after_attn,
    get_seq_chunk_ids_for_reordering_before_attn,
    reorder_seq_chunks_for_a2a_after_attn,
    reorder_seq_chunks_for_a2a_before_attn,
)


# ---------------------------------------------------------------------------
# get_cu_seqlens_on_cp_rank
# ---------------------------------------------------------------------------


def _cp_setup(cp_size=2, seqlens=(8, 12), pad=8):
    """cu_seqlens for `seqlens` with each padded to a multiple of `pad`
    (2*cp_size chunks per sequence)."""
    import math

    chunk = 2 * cp_size
    padded = [math.ceil(s / chunk) * chunk for s in seqlens]
    cu = [0]
    for s, p in zip(seqlens, padded):
        cu.append(cu[-1] + p)
    cu_padded = torch.tensor(cu, dtype=torch.int32, device=te_device_type())
    cu_raw = torch.tensor([0, *seqlens], dtype=torch.int32, device=te_device_type())
    return cu_raw, cu_padded


def test_get_cu_seqlens_on_cp_rank_first_half_rank0():
    cu_raw, cu_padded = _cp_setup(seqlens=(8, 12))
    out = get_cu_seqlens_on_cp_rank(
        cu_raw, cu_padded, cp_size=2, cp_rank=0, first_half=True, second_half=False
    )
    # rank 0 first half: full first chunk of each padded sequence
    assert out.tolist() == [0, 4, 8]


def test_get_cu_seqlens_on_cp_rank_both_halves_rank0():
    """Single 8-token sequence, cp=2 (4 chunks of 2): rank 0 takes
    chunk 0 (head, 2 tokens) + chunk 3 (tail, 2 tokens) = 4 tokens."""
    cu_raw = torch.tensor([0, 8], dtype=torch.int32, device=te_device_type())
    cu_padded = torch.tensor([0, 8], dtype=torch.int32, device=te_device_type())
    out = get_cu_seqlens_on_cp_rank(
        cu_raw, cu_padded, cp_size=2, cp_rank=0, first_half=True, second_half=True
    )
    assert out.tolist() == [0, 4]

    # rank 1 takes chunks 1+2 (the middle 4 tokens)
    out1 = get_cu_seqlens_on_cp_rank(
        cu_raw, cu_padded, cp_size=2, cp_rank=1, first_half=True, second_half=True
    )
    assert out1.tolist() == [0, 4]


def test_get_cu_seqlens_on_cp_rank_last_rank_partial():
    """Sequences shorter than the full 2*cp_size chunks clamp."""
    cu_raw, cu_padded = _cp_setup(seqlens=(3, 5))
    # padded to 4 and 8; rank 1 (of 2) first half of seq 1 is clamped to 0
    out = get_cu_seqlens_on_cp_rank(
        cu_raw, cu_padded, cp_size=2, cp_rank=1, first_half=True, second_half=True
    )
    assert out[0].item() == 0
    assert out[-1].item() > 0


# ---------------------------------------------------------------------------
# chunk id tables (cached, pure)
# ---------------------------------------------------------------------------


def test_seq_chunk_ids_before_attn():
    ids = get_seq_chunk_ids_for_reordering_before_attn(2, te_device_type())
    assert ids.tolist() == [0, 2, 3, 1]


def test_seq_chunk_ids_after_attn():
    ids = get_seq_chunk_ids_for_reordering_after_attn(2, te_device_type())
    assert ids.tolist() == [0, 3, 1, 2]


def test_seq_chunk_ids_roundtrip():
    """before and after are inverse permutations: applying before[i] to a
    chunk laid out by after (or vice versa) restores identity."""
    for cp_size in (2, 4):
        n = 2 * cp_size
        before = get_seq_chunk_ids_for_reordering_before_attn(cp_size, te_device_type())
        after = get_seq_chunk_ids_for_reordering_after_attn(cp_size, te_device_type())
        # compose: restored[i] = after[before[i]] should be the identity
        restored = after[before.long()]
        assert restored.tolist() == list(range(n))


def test_seq_chunk_ids_cached():
    a = get_seq_chunk_ids_for_reordering_before_attn(2, te_device_type())
    b = get_seq_chunk_ids_for_reordering_before_attn(2, te_device_type())
    assert a is b  # same cached object


# ---------------------------------------------------------------------------
# reorder_seq_chunks_for_a2a (pure tensor ops)
# ---------------------------------------------------------------------------


def test_reorder_before_then_after_semantics():
    """before: [cp, b, s, ...] -> [b, cp*2, s/2, ...] with chunks reordered;
    after: [b, cp*2, s/2, ...] -> [cp*2, b, s/2, ...] grouped as [cp, 2, ...]."""
    cp_size = 2
    b, s, h, d = 2, 8, 4, 16
    x = torch.randn(cp_size, b, s, h, d, device=te_device_type())
    before = get_seq_chunk_ids_for_reordering_before_attn(cp_size, te_device_type())
    after = get_seq_chunk_ids_for_reordering_after_attn(cp_size, te_device_type())

    y = reorder_seq_chunks_for_a2a_before_attn(x, before, seq_dim=1, cp_size=cp_size)
    # [b, cp*2, s/2, h, d] — chunks split along the sequence dim
    assert y.shape == (b, cp_size * 2, s // 2, h, d)

    z = reorder_seq_chunks_for_a2a_after_attn(y, after, seq_dim=1, cp_size=cp_size)
    # [cp*2, b, s/2, h, d] regrouped to [cp, 2, b, s/2, h, d]
    assert z.shape == (cp_size, 2, b, s // 2, h, d)


# ---------------------------------------------------------------------------
# get_batch_on_this_cp_rank (needs a real PG — spawned workers)
# ---------------------------------------------------------------------------


def _cp_rank_worker(r, init_file, out):
    """Module-level NCCL worker: slices one 8-token sequence at cp rank r."""
    import torch.distributed as dist

    torch.cuda.set_device(r)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=r,
        world_size=2,
    )
    try:
        cu = torch.tensor([0, 8], dtype=torch.int32, device=te_device_type())
        input_ids = torch.arange(8, device=te_device_type()).unsqueeze(0)
        labels = -100 * torch.ones(1, 8, device=te_device_type())
        pos = torch.arange(8, device=te_device_type())

        ii, ll, pp = get_batch_on_this_cp_rank(
            cu, input_ids, labels, pos, cp_group=None, qvk_format="thd"
        )
        out.put((r, ii.tolist(), pp.tolist()))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(_true_cuda_count() < 2, reason="requires >=2 genuine NVIDIA CUDA devices")
def test_get_batch_on_this_cp_rank_multi_rank():
    """Two NCCL ranks slice one 8-token sequence; rank r keeps chunks
    r (head) and 2*cp_size-r-1 (tail)."""
    import torch.multiprocessing as mp
    import tempfile

    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        init_file = f"{tmp}/pg"
        out = ctx.SimpleQueue()
        procs = [ctx.Process(target=_cp_rank_worker, args=(r, init_file, out)) for r in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(180)
        results = [None, None]
        while not out.empty():
            r, ii, pp = out.get()
            results[r] = (ii, pp)
        r0, r1 = results
        # 4 chunks of 2: rank 0 holds chunks 0+3, rank 1 holds 1+2
        assert r0[0] == [[0, 1, 6, 7]]
        assert r1[0] == [[2, 3, 4, 5]]
        # position ids follow the same slicing
        assert r0[1] == [0, 1, 6, 7]
        assert r1[1] == [2, 3, 4, 5]


def test_get_batch_unsupported_format():
    cu = torch.zeros(2, dtype=torch.int32, device=te_device_type())
    t = torch.zeros(1, 4, device=te_device_type())
    with pytest.raises(ValueError, match="Unsupported qvk_format"):
        get_batch_on_this_cp_rank(cu, t, t, t, qvk_format="bsad")


# ---------------------------------------------------------------------------
# Batch 28: thd reorder round-trip (docstring-specified examples)
# ---------------------------------------------------------------------------


def test_reorder_thd_before_after_roundtrip_doc_example():
    """Round-trip through the thd reorder pair restores the original
    token arrangement (DualChunking concatenation and back).

    NOTE: the docstrings of both functions carry an internally
    inconsistent example (cu_seqlens [0,8,16,24,40] with a 16-token
    fifth sequence but only 8 tokens in x, and the documented expected
    output does not match the implementation's loop order). We verify
    behaviorally instead of trusting the docstring values.
    """
    import torch

    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        reorder_seq_chunks_after_a2a_before_attn_thd,
        reorder_seq_chunks_before_a2a_after_attn_thd,
    )

    x = torch.tensor(
        [
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
            0.0,
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
            6.0,
            7.0,
        ],
        device=te_device_type(),
    )
    cu_seqlens = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device=te_device_type())
    cp_size = 4

    out = reorder_seq_chunks_before_a2a_after_attn_thd(x, cu_seqlens, cp_size)

    # Property 1: same length, no token loss — reordering is a bijection
    assert out.numel() == x.numel()
    assert torch.equal(torch.sort(out).values, torch.sort(x).values)

    # Property 2: documented chunk accounting — every rank contributes
    # the same chunk of every sequence, so each distinct token value
    # appears the same number of times as before
    for v in (0.0, 1.0, 7.0):
        assert (out == v).sum() == (x == v).sum()

    # Property 3: the inverse function restores the original order
    # (chunk id table from the docstring of the inverse)
    seq_chunk_ids = torch.tensor(
        [0, 2, 4, 6, 7, 5, 3, 1], dtype=torch.int32, device=te_device_type()
    )
    restored = reorder_seq_chunks_after_a2a_before_attn_thd(out, cu_seqlens, seq_chunk_ids, cp_size)
    assert torch.equal(restored, x)


def test_reorder_thd_preserves_multidim_seq_dim1():
    """The thd reorder acts along seq_dim for multi-dimensional tensors."""
    import torch

    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        reorder_seq_chunks_before_a2a_after_attn_thd,
    )

    # one sequence of 8 tokens, cp_size=2 (4 chunks of 2): rank 0 takes
    # chunks 0+3 (tokens 0,1,6,7), rank 1 takes chunks 1+2 (2,3,4,5)
    h, d = 2, 4
    x = torch.arange(8, device=te_device_type(), dtype=torch.float32)
    x = x.view(1, 8, 1).expand(1, 8, h).clone()  # [b=1, s=8, h=2]
    x = x.unsqueeze(-1).expand(1, 8, h, d).clone()  # [1, 8, 2, 4]

    cu = torch.tensor([0, 8], dtype=torch.int32, device=te_device_type())
    out = reorder_seq_chunks_before_a2a_after_attn_thd(x, cu, cp_size=2, seq_dim=1)

    assert out.shape == x.shape
    # tokens at positions 0,1,6,7 (rank 0) then 2,3,4,5 (rank 1)
    order = [0.0, 1.0, 6.0, 7.0, 2.0, 3.0, 4.0, 5.0]
    assert out[0, :, 0, 0].tolist() == order


# ---------------------------------------------------------------------------
# Batch 29: LSE correction math + get_fa_args argument assembly
# ---------------------------------------------------------------------------


def _lse_tensors(b=2, h=4, s=8, d=16):
    """Reference-style LSE merge inputs: softmax_lse [b, h, s], out [b, s, h, d]."""
    torch.manual_seed(42)
    lse = torch.randn(b, h, s, dtype=torch.float32, device=te_device_type())
    lse_step = torch.randn(b, h, s, dtype=torch.float32, device=te_device_type())
    out = torch.randn(b, s, h, d, dtype=torch.float32, device=te_device_type())
    out_step = torch.randn(b, s, h, d, dtype=torch.float32, device=te_device_type())
    return lse, lse_step, out, out_step


def _ref_lse_merge(lse, lse_step):
    """log-sum-exp merge reference: log(e^a + e^b)."""
    m = torch.maximum(lse, lse_step)
    return m + torch.log(torch.exp(lse - m) + torch.exp(lse_step - m))


def test_flash_fwd_softmax_lse_correction():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        flash_attn_fwd_softmax_lse_correction,
    )

    lse, lse_step, _, _ = _lse_tensors()
    lse_orig = lse.clone()
    ref = _ref_lse_merge(lse_orig, lse_step)

    flash_attn_fwd_softmax_lse_correction(lse, lse_step)

    assert torch.allclose(lse, ref, rtol=1e-5, atol=1e-5)


def test_flash_fwd_out_correction_init():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        flash_attn_fwd_out_correction_init,
    )

    lse, lse_step, out, out_step = _lse_tensors()
    # init step: out_corrected = out_init * exp(lse_step - lse) moved to seq dims
    result = flash_attn_fwd_out_correction_init(out, lse, lse_step, seq_dim=1)
    weight = torch.exp(lse_step - lse).movedim(2, 1).unsqueeze(-1)
    ref = out * weight
    assert torch.allclose(result, ref.to(result.dtype), rtol=1e-4, atol=1e-4)


def test_flash_fwd_out_correction_inplace_add():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        flash_attn_fwd_out_correction,
    )

    lse, lse_step, out, out_step = _lse_tensors()
    out_before = out.clone()
    weight = torch.exp(lse_step - lse).movedim(2, 1).unsqueeze(-1)

    flash_attn_fwd_out_correction(out, out_step, lse, lse_step, seq_dim=1)

    assert torch.allclose(out, out_before + out_step * weight, rtol=1e-4, atol=1e-4)


def test_flash_fwd_second_half_out_correction():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        flash_attn_fwd_second_half_out_correction,
    )

    b, h, s, d = 2, 4, 16, 8
    torch.manual_seed(42)
    # Verified input geometry (derived from the implementation formulas):
    #   out [B, 2, S/2, H, D] — the size-2 dim along seq_dim=1, second half
    #     (index 1) is updated in place
    #   softmax_lse [B, H, S] — viewed as [..., 2, S/2]; [..., 1, :] merges
    #     with lse_step of shape [B, H, S/2]
    #   weight: exp(lse_step - lse_) with dim2 (H) moved to seq_dim(1),
    #     broadcast over D
    out = torch.randn(b, 2, s // 2, h, d, device=te_device_type())
    lse = torch.randn(b, h, s, device=te_device_type())
    lse_step = torch.randn(b, h, s // 2, device=te_device_type())
    out_step = torch.randn(b, s // 2, h, d, device=te_device_type())

    out_before = out.clone()
    lse_ = lse.view(*lse.shape[:-1], 2, -1)[..., 1, :]  # [b, h, s/2]
    weight = torch.exp(lse_step - lse_).movedim(2, 1).unsqueeze(-1)  # [b, s/2, h, 1]
    ref = out_before.select(1, 1) + out_step * weight

    flash_attn_fwd_second_half_out_correction(out, out_step, lse, lse_step, seq_dim=1)

    assert torch.allclose(out.select(1, 1), ref, rtol=1e-4, atol=1e-4)
    # first half untouched
    assert torch.equal(out.select(1, 0), out_before.select(1, 0))


def test_flash_fwd_second_half_softmax_lse_correction():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        flash_attn_fwd_second_half_softmax_lse_correction,
    )

    torch.manual_seed(42)
    # softmax_lse has shape [..., 2, s]; [..., 1, :] (the second half)
    # is merged with lse_step of the same [..., s] shape
    lse = torch.randn(2, 2, 2, 8, device=te_device_type())  # [b, h, 2, s]
    lse_step = torch.randn(2, 2, 8, device=te_device_type())  # matches [..., 1, :] = [b, h, s]

    lse_before = lse.clone()
    lse_ = lse_before[..., 1, :]
    ref = _ref_lse_merge(lse_, lse_step)

    flash_attn_fwd_second_half_softmax_lse_correction(lse, lse_step)

    assert torch.allclose(lse[..., 1, :], ref, rtol=1e-5, atol=1e-5)
    # first half untouched
    assert torch.equal(lse[..., 0, :], lse_before[..., 0, :])


# ---------------------------------------------------------------------------
# get_fa_args
# ---------------------------------------------------------------------------


def test_get_fa_args_v2_forward_thd():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    cu_q, cu_kv = "cuq", "cukv"
    args = get_fa_args(
        True,
        False,
        "thd",
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        max_seqlen_q=128,
        max_seqlen_kv=256,
    )
    assert args == [cu_q, cu_kv, 128, 256]


def test_get_fa_args_v2_forward_dense():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    assert get_fa_args(True, False, "sbhd") == []


def test_get_fa_args_v2_backward_thd():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    dq, dk, dv = "dq", "dk", "dv"
    args = get_fa_args(
        False,
        False,
        "thd",
        cu_seqlens_q="cuq",
        cu_seqlens_kv="cukv",
        max_seqlen_q=128,
        max_seqlen_kv=256,
        dq=dq,
        dk=dk,
        dv=dv,
    )
    assert args == [dq, dk, dv, "cuq", "cukv", 128, 256]


def test_get_fa_args_v2_backward_dense():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    args = get_fa_args(False, False, "bshd", dq="dq", dk="dk", dv="dv")
    assert args == ["dq", "dk", "dv"]


def test_get_fa_args_v3_forward_thd_length():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    args = get_fa_args(
        True,
        True,
        "thd",
        cu_seqlens_q="q",
        cu_seqlens_kv="k",
        seqused_q="sq",
        seqused_k="sk",
        max_seqlen_q=8,
        max_seqlen_kv=16,
    )
    # 4 None heads + cu pair + None + seq pair + max pair + 9 None tails
    assert len(args) == 4 + 2 + 1 + 2 + 2 + 9
    assert args[4:6] == ["q", "k"]
    assert args[7:9] == ["sq", "sk"]
    assert args[9:11] == [8, 16]


def test_get_fa_args_v3_forward_dense_length():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    args = get_fa_args(True, True, "sbhd", max_seqlen_q=8, max_seqlen_kv=16)
    assert len(args) == 9 + 2 + 9
    assert args[9:11] == [8, 16]


def test_get_fa_args_v3_backward_thd():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    args = get_fa_args(
        False,
        True,
        "thd",
        cu_seqlens_q="q",
        cu_seqlens_kv="k",
        seqused_q="sq",
        seqused_k="sk",
        max_seqlen_q=8,
        max_seqlen_kv=16,
        dq="dq",
        dk="dk",
        dv="dv",
    )
    assert args == ["q", "k", "sq", "sk", 8, 16, "dq", "dk", "dv"]


def test_get_fa_args_v3_backward_dense():
    from transformer_engine.pytorch.attention.dot_product_attention.context_parallel import (
        get_fa_args,
    )

    args = get_fa_args(
        False, True, "sbhd", max_seqlen_q=8, max_seqlen_kv=16, dq="dq", dk="dk", dv="dv"
    )
    assert args == [None, None, None, None, 8, 16, "dq", "dk", "dv"]
