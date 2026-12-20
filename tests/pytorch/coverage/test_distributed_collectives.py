# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused multi-GPU tests for
transformer_engine/pytorch/distributed.py collective wrappers.

Uses the same self-managed process-group pattern as the L1 distributed
suite (torch.multiprocessing.spawn workers with file:// rendezvous, no
external launcher and no CP pool). Each test spawns 2 workers on
GPUs 0-1, calls the TE collective wrapper under test, and checks the
result against an analytic reference on each rank.

Workers are module-level functions (spawn pickling requires it).
Runs on any machine with >=2 CUDA devices; the whole module is skipped
otherwise.
"""

import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="multi-GPU coverage tests require >=2 CUDA devices"
)

WORLD_SIZE = 2


def _init_rank(rank: int, init_file: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD_SIZE,
    )


def _destroy() -> None:
    dist.destroy_process_group()


def _worker_main(rank, fn, args, kwargs, init_file, out):
    """Module-level spawn target: init NCCL PG, run fn, report result."""
    _init_rank(rank, init_file)
    try:
        out.put((rank, fn(rank, *args, **kwargs)))
    finally:
        _destroy()


def _run(fn, *args, **kwargs):
    """Spawn WORLD_SIZE workers; each runs fn(rank, *args).

    Returns a list of worker return values (ordered by rank).
    """
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        init_file = f"{tmp}/pg"
        out = ctx.SimpleQueue()
        procs = [
            ctx.Process(target=_worker_main, args=(r, fn, args, kwargs, init_file, out))
            for r in range(WORLD_SIZE)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(120)
            assert p.exitcode == 0, f"worker exited with {p.exitcode}"
        results = [None] * WORLD_SIZE
        while not out.empty():
            rank, value = out.get()
            results[rank] = value
        return results


# ---------------------------------------------------------------------------
# Workers (module level for spawn pickling)
# ---------------------------------------------------------------------------


def _allreduce_worker(rank):
    from transformer_engine.pytorch.distributed import allreduce

    t = torch.full((8,), float(rank + 1), dtype=torch.float32, device="cuda")
    out, handle = allreduce(t)
    if handle is not None:
        handle.wait()
    return bool((out == 3.0).all())


def _allreduce_async_worker(rank):
    from transformer_engine.pytorch.distributed import allreduce

    t = torch.full((8,), float(rank + 1), dtype=torch.float32, device="cuda")
    out, handle = allreduce(t, async_op=True)
    assert handle is not None
    handle.wait()
    return bool((out == 3.0).all())


def _reduce_scatter_worker(rank):
    from transformer_engine.pytorch.distributed import reduce_scatter_along_first_dim

    full = torch.full((4, 8), float(rank + 1), dtype=torch.float32, device="cuda")
    out, handle = reduce_scatter_along_first_dim(full, None)
    if handle is not None:
        handle.wait()
    ok_shape = tuple(out.shape) == (2, 8)
    ok_value = bool((out == 3.0).all())
    return ok_shape and ok_value


def _reduce_scatter_dim_error_worker(rank):
    from transformer_engine.pytorch.distributed import reduce_scatter_along_first_dim

    bad = torch.zeros((5, 8), dtype=torch.float32, device="cuda")  # 5 % 2 != 0
    try:
        reduce_scatter_along_first_dim(bad, None)
    except ValueError as e:
        return "divisible" in str(e)
    return False


def _gather_worker(rank):
    from transformer_engine.pytorch.distributed import gather_along_first_dim

    local = torch.full((2, 8), float(rank + 1), dtype=torch.float32, device="cuda")
    out, handle = gather_along_first_dim(local, None)
    if handle is not None:
        handle.wait()
    ok_shape = tuple(out.shape) == (4, 8)
    top = bool((out[:2] == 1.0).all())
    bottom = bool((out[2:] == 2.0).all())
    return ok_shape and top and bottom


def _gather_async_worker(rank):
    from transformer_engine.pytorch.distributed import gather_along_first_dim

    local = torch.full((2, 4), float(rank + 1), dtype=torch.float32, device="cuda")
    out, handle = gather_along_first_dim(local, None, async_op=True)
    assert handle is not None
    handle.wait()
    return tuple(out.shape) == (4, 4)


def _gather_world_size_1_worker(rank):
    from transformer_engine.pytorch.distributed import gather_along_first_dim

    single = dist.new_group([rank])
    local = torch.randn(2, 4, dtype=torch.float32, device="cuda")
    out, handle = gather_along_first_dim(local, single)
    return out is local and handle is None


def _split_gather_1d_worker(rank):
    from transformer_engine.pytorch.distributed import (
        gather_split_1d_tensor,
        split_tensor_into_1d_equal_chunks,
    )

    base = torch.arange(8, dtype=torch.float32, device="cuda")

    chunk_view = split_tensor_into_1d_equal_chunks(base, None, new_buffer=False)
    ok_view = torch.equal(chunk_view, base.view(-1)[rank * 4 : (rank + 1) * 4])

    chunk_copy = split_tensor_into_1d_equal_chunks(base, None, new_buffer=True)
    ok_copy = torch.equal(chunk_copy, base.view(-1)[rank * 4 : (rank + 1) * 4])
    ok_copy = ok_copy and chunk_copy.data_ptr() != base.data_ptr()

    gathered = gather_split_1d_tensor(chunk_view, None)
    return ok_view and ok_copy and bool((gathered == base.view(-1)).all())


def _world_size_rank_worker(rank):
    from transformer_engine.pytorch.distributed import (
        get_distributed_rank,
        get_distributed_world_size,
    )

    return get_distributed_world_size(None) == 2 and get_distributed_rank(None) == rank


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_distributed_allreduce():
    assert all(_run(_allreduce_worker))


def test_distributed_allreduce_async():
    assert all(_run(_allreduce_async_worker))


def test_distributed_reduce_scatter():
    assert all(_run(_reduce_scatter_worker))


def test_distributed_reduce_scatter_dim_error():
    assert all(_run(_reduce_scatter_dim_error_worker))


def test_distributed_gather():
    assert all(_run(_gather_worker))


def test_distributed_gather_async():
    assert all(_run(_gather_async_worker))


def test_distributed_gather_world_size_1():
    assert all(_run(_gather_world_size_1_worker))


def test_distributed_split_gather_1d():
    assert all(_run(_split_gather_1d_worker))


def test_distributed_world_size_rank_helpers():
    assert all(_run(_world_size_rank_worker))
