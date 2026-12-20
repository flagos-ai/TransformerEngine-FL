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

sys.path = [
    str(__import__("pathlib").Path(__file__).resolve().parent.parent)
] + sys.path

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
    cu_padded = torch.tensor(cu, dtype=torch.int32, device="cuda")
    cu_raw = torch.tensor([0, *seqlens], dtype=torch.int32, device="cuda")
    return cu_raw, cu_padded


def test_get_cu_seqlens_on_cp_rank_first_half_rank0():
    cu_raw, cu_padded = _cp_setup(seqlens=(8, 12))
    out = get_cu_seqlens_on_cp_rank(cu_raw, cu_padded, cp_size=2, cp_rank=0,
                                     first_half=True, second_half=False)
    # rank 0 first half: full first chunk of each padded sequence
    assert out.tolist() == [0, 4, 8]


def test_get_cu_seqlens_on_cp_rank_both_halves_rank0():
    """Single 8-token sequence, cp=2 (4 chunks of 2): rank 0 takes
    chunk 0 (head, 2 tokens) + chunk 3 (tail, 2 tokens) = 4 tokens."""
    cu_raw = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    cu_padded = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    out = get_cu_seqlens_on_cp_rank(cu_raw, cu_padded, cp_size=2, cp_rank=0,
                                     first_half=True, second_half=True)
    assert out.tolist() == [0, 4]

    # rank 1 takes chunks 1+2 (the middle 4 tokens)
    out1 = get_cu_seqlens_on_cp_rank(cu_raw, cu_padded, cp_size=2, cp_rank=1,
                                     first_half=True, second_half=True)
    assert out1.tolist() == [0, 4]


def test_get_cu_seqlens_on_cp_rank_last_rank_partial():
    """Sequences shorter than the full 2*cp_size chunks clamp."""
    cu_raw, cu_padded = _cp_setup(seqlens=(3, 5))
    # padded to 4 and 8; rank 1 (of 2) first half of seq 1 is clamped to 0
    out = get_cu_seqlens_on_cp_rank(cu_raw, cu_padded, cp_size=2, cp_rank=1,
                                     first_half=True, second_half=True)
    assert out[0].item() == 0
    assert out[-1].item() > 0


# ---------------------------------------------------------------------------
# chunk id tables (cached, pure)
# ---------------------------------------------------------------------------


def test_seq_chunk_ids_before_attn():
    ids = get_seq_chunk_ids_for_reordering_before_attn(2, "cuda")
    assert ids.tolist() == [0, 2, 3, 1]


def test_seq_chunk_ids_after_attn():
    ids = get_seq_chunk_ids_for_reordering_after_attn(2, "cuda")
    assert ids.tolist() == [0, 3, 1, 2]


def test_seq_chunk_ids_roundtrip():
    """before and after are inverse permutations: applying before[i] to a
    chunk laid out by after (or vice versa) restores identity."""
    for cp_size in (2, 4):
        n = 2 * cp_size
        before = get_seq_chunk_ids_for_reordering_before_attn(cp_size, "cuda")
        after = get_seq_chunk_ids_for_reordering_after_attn(cp_size, "cuda")
        # compose: restored[i] = after[before[i]] should be the identity
        restored = after[before.long()]
        assert restored.tolist() == list(range(n))


def test_seq_chunk_ids_cached():
    a = get_seq_chunk_ids_for_reordering_before_attn(2, "cuda")
    b = get_seq_chunk_ids_for_reordering_before_attn(2, "cuda")
    assert a is b  # same cached object


# ---------------------------------------------------------------------------
# reorder_seq_chunks_for_a2a (pure tensor ops)
# ---------------------------------------------------------------------------


def test_reorder_before_then_after_semantics():
    """before: [cp, b, s, ...] -> [b, cp*2, s/2, ...] with chunks reordered;
    after: [b, cp*2, s/2, ...] -> [cp*2, b, s/2, ...] grouped as [cp, 2, ...]."""
    cp_size = 2
    b, s, h, d = 2, 8, 4, 16
    x = torch.randn(cp_size, b, s, h, d, device="cuda")
    before = get_seq_chunk_ids_for_reordering_before_attn(cp_size, "cuda")
    after = get_seq_chunk_ids_for_reordering_after_attn(cp_size, "cuda")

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
        cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
        input_ids = torch.arange(8, device="cuda").unsqueeze(0)
        labels = -100 * torch.ones(1, 8, device="cuda")
        pos = torch.arange(8, device="cuda")

        ii, ll, pp = get_batch_on_this_cp_rank(
            cu, input_ids, labels, pos, cp_group=None, qvk_format="thd"
        )
        out.put((r, ii.tolist(), pp.tolist()))
    finally:
        dist.destroy_process_group()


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
    cu = torch.zeros(2, dtype=torch.int32, device="cuda")
    t = torch.zeros(1, 4, device="cuda")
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
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
        ],
        device="cuda",
    )
    cu_seqlens = torch.tensor([0, 8, 16, 24, 32], dtype=torch.int32, device="cuda")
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
    seq_chunk_ids = torch.tensor([0, 2, 4, 6, 7, 5, 3, 1], dtype=torch.int32, device="cuda")
    restored = reorder_seq_chunks_after_a2a_before_attn_thd(
        out, cu_seqlens, seq_chunk_ids, cp_size
    )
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
    x = torch.arange(8, device="cuda", dtype=torch.float32)
    x = x.view(1, 8, 1).expand(1, 8, h).clone()  # [b=1, s=8, h=2]
    x = x.unsqueeze(-1).expand(1, 8, h, d).clone()  # [1, 8, 2, 4]

    cu = torch.tensor([0, 8], dtype=torch.int32, device="cuda")
    out = reorder_seq_chunks_before_a2a_after_attn_thd(x, cu, cp_size=2, seq_dim=1)

    assert out.shape == x.shape
    # tokens at positions 0,1,6,7 (rank 0) then 2,3,4,5 (rank 1)
    order = [0.0, 1.0, 6.0, 7.0, 2.0, 3.0, 4.0, 5.0]
    assert out[0, :, 0, 0].tolist() == order
