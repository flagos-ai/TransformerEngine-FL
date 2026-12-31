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


# True-CUDA guard: several vendor platforms (ascend/enflame/...) expose
# their devices through CUDA-compatibility layers where device_count() > 0
# but NCCL/init would still fail — verify genuine NVIDIA devices first.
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


pytestmark = pytest.mark.skipif(
    _true_cuda_count() < 2,
    reason="multi-GPU coverage tests require >=2 genuine NVIDIA CUDA devices",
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


# ---------------------------------------------------------------------------
# Batch 26: checkpoint / autocast contexts / TE-module detection
# ---------------------------------------------------------------------------


def _checkpoint_te_module_worker(rank):
    """TE module under te.distributed.checkpoint: recomputed forward
    produces correct gradients (BF16 Linear path)."""
    from transformer_engine.pytorch.distributed import checkpoint
    from transformer_engine.pytorch.module import Linear

    torch.manual_seed(42 + rank)
    m = Linear(32, 16, params_dtype=torch.bfloat16, device="cuda")

    x = torch.randn(4, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    out = checkpoint(m, x, use_reentrant=False)
    out.sum().backward()
    return out.shape == (4, 16) and m.weight.grad is not None and x.grad is not None


def test_distributed_checkpoint_te_module():
    assert all(_run(_checkpoint_te_module_worker))


def _checkpoint_plain_module_worker(rank):
    """Non-TE function routes to torch.utils.checkpoint natively."""
    from transformer_engine.pytorch.distributed import checkpoint

    class Plain(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(32, 16).to(dtype=torch.bfloat16, device="cuda")

        def forward(self, x):
            return self.lin(x)

    m = Plain()
    x = torch.randn(4, 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    out = checkpoint(m, x, use_reentrant=False)
    out.sum().backward()
    return out.shape == (4, 16) and m.lin.weight.grad is not None


def test_distributed_checkpoint_plain_module():
    assert all(_run(_checkpoint_plain_module_worker))


# NOTE: the legacy positional form checkpoint(distribute_saved, fn, tp_group, *args)
# was investigated and dropped: on FL the deprecation branch is skipped
# (traced: len(args)>3 evaluates False through the @torch._disable_dynamo
# wrapper) and the call raises TypeError instead of warning. Not encoding
# unverified edge behavior.


def _checkpoint_distributed_requires_init_worker(rank):
    """distribute_saved_activations=True without dist raises RuntimeError.

    This worker never initializes a process group (unlike the other workers);
    the _run harness is bypassed with a dedicated no-PG spawn below.
    """
    from transformer_engine.pytorch.distributed import checkpoint
    from transformer_engine.pytorch.module import Linear

    # A TE module is required to reach TE's own checkpointing path —
    # non-TE callables route to torch.utils.checkpoint which never checks
    # the distributed state.
    m = Linear(8, 8, params_dtype=torch.bfloat16, device="cuda")
    x = torch.randn(2, 8, dtype=torch.bfloat16, device="cuda")
    try:
        checkpoint(m, x, distribute_saved_activations=True)
        return False
    except RuntimeError as e:
        return "init_process_group" in str(e)


def _no_pg_worker_main(out):
    """Spawn target that runs without ever initializing a process group."""
    out.put(_checkpoint_distributed_requires_init_worker(0))


def test_distributed_checkpoint_requires_dist():
    # spawn a single worker WITHOUT a process group
    ctx = mp.get_context("spawn")
    out = ctx.SimpleQueue()
    p = ctx.Process(target=_no_pg_worker_main, args=(out,))
    p.start()
    p.join(120)
    assert p.exitcode == 0
    assert out.get() is True


def _autocast_contexts_worker(rank):
    """_get_active_autocast_contexts returns usable GPU/CPU autocast ctx."""
    from transformer_engine.pytorch.distributed import _get_active_autocast_contexts

    gpu_ctx, cpu_ctx = _get_active_autocast_contexts()
    x = torch.randn(4, 8, dtype=torch.float32, device="cuda")
    with gpu_ctx:
        # autocast-off state passes through; just verify ctx is enterable
        y = x @ x.T
    with cpu_ctx:
        z = torch.randn(2, 2)
    return y.shape == (4, 4) and z.shape == (2, 2)


def test_distributed_active_autocast_contexts():
    assert all(_run(_autocast_contexts_worker))


def test_distributed_has_te_modules():
    from transformer_engine.pytorch.distributed import has_te_modules
    from transformer_engine.pytorch.module import Linear

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.te = Linear(8, 8)

        def forward(self, x):
            return self.te(x)

    net = Net()
    assert has_te_modules(net) is True
    plain = torch.nn.Linear(8, 8)
    assert has_te_modules(plain) is False
    # Non-module callables conservatively report True
    assert has_te_modules(lambda x: x) is True


def test_distributed_initialize_affine_weight_gpu():
    from transformer_engine.pytorch.distributed import initialize_affine_weight_gpu

    called = {}

    def init(tensor):
        called["shape"] = tuple(tensor.shape)

    w1 = torch.empty(16, 8, dtype=torch.float32, device="cuda")
    initialize_affine_weight_gpu(w1, init, get_rng_state_tracker=None)
    assert called["shape"] == (16, 8)
    assert w1.tensor_model_parallel is True  # tp attribute set
    assert w1.partition_dim == 0 and w1.partition_stride == 1

    # with rng tracker: a fork-able tracker (fresh tensor; attributes are
    # one-shot — a second set on the same tensor raises RuntimeError)
    w2 = torch.empty(16, 8, dtype=torch.float32, device="cuda")

    class _Tracker:
        from contextlib import contextmanager

        def __call__(self):
            return self

        @contextmanager
        def fork(self):
            called["forked"] = True
            yield

    initialize_affine_weight_gpu(w2, init, get_rng_state_tracker=_Tracker())
    assert called.get("forked") is True

    with pytest.raises(RuntimeError, match="already has attribute"):
        initialize_affine_weight_gpu(w1, init, get_rng_state_tracker=None)
