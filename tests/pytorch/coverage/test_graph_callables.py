# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for transformer_engine/pytorch/graph.py.

Covers the CUDA graph capture wrappers used by ``make_graphed_callables``
on real A100 hardware: single and multi-callable graphs with independent
eager-reference numerical checks, kwargs / eval / hook handling, stream
and event replay, quantized-parameter caching validation, pipeline
parallel schedules (including input/output buffer reuse and delayed
weight-gradient graphs), argument validation errors, FP8 metadata
save/restore helpers, and the small capture-state helpers.

CUDA only: graph capture and the TE kernels it exercises require a
genuine NVIDIA CUDA device.
"""

import gc
import warnings

import pytest
import torch

_cuda_ok = False
try:
    _cuda_ok = (
        torch.cuda.is_available()
        and torch.cuda.device_count() > 0
        and "nvidia" in torch.cuda.get_device_name(0).lower()
    )
except Exception:
    _cuda_ok = False

pytestmark = pytest.mark.skipif(
    not _cuda_ok, reason="CUDA graph coverage tests require a genuine NVIDIA CUDA device"
)

import transformer_engine.pytorch as te
from transformer_engine.common import recipe
from transformer_engine.pytorch.distributed import (
    CudaRNGStatesTracker,
    set_all_rng_states,
)
from transformer_engine.pytorch.graph import (
    _graph_context_wrapper,
    _make_graphed_callables,
    _none_grad_context_wrapper,
    graph_pool_handle,
    is_graph_capturing,
    make_graphed_callables,
    restore_fp8_tensors,
    save_fp8_tensors,
    set_capture_end,
    set_capture_start,
)


def _pair(module_cls, in_f=8, out_f=8):
    """Return (reference, graphed-candidate) CUDA modules with identical params."""
    ref = module_cls(in_f, out_f).cuda()
    cand = module_cls(in_f, out_f).cuda()
    with torch.no_grad():
        for p_c, p_r in zip(cand.parameters(), ref.parameters()):
            p_c.copy_(p_r)
    return ref, cand


# ---------------------------------------------------------------------------
# Basic single-callable graph (forward + backward numerics)
# ---------------------------------------------------------------------------


def test_make_graphed_callables_linear_matches_eager_reference():
    torch.manual_seed(0)
    ref_m, m = _pair(torch.nn.Linear)
    x = torch.randn(4, 8, device="cuda")
    x_ref = x.clone().requires_grad_(True)
    out_ref = ref_m(x_ref)
    out_ref.sum().backward()

    x_g = x.clone().requires_grad_(True)
    graphed = make_graphed_callables(m, (x_g,), num_warmup_iters=2)
    out = graphed(x_g)
    out.sum().backward()

    assert isinstance(graphed, torch.nn.Linear)
    assert torch.allclose(out, out_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(x_g.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(m.weight.grad, ref_m.weight.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(m.bias.grad, ref_m.bias.grad, rtol=1e-5, atol=1e-5)
    assert callable(graphed.reset)
    assert callable(graphed.backward_dw)


def test_make_graphed_callables_te_linear_matches_eager_reference():
    torch.manual_seed(1)
    ref_m = te.Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    m = te.Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    with torch.no_grad():
        m.weight.copy_(ref_m.weight)
    x = torch.randn(8, 16, device="cuda")
    x_ref = x.clone().requires_grad_(True)
    out_ref = ref_m(x_ref)
    out_ref.sum().backward()

    x_g = x.clone().requires_grad_(True)
    graphed = make_graphed_callables(m, (x_g,), num_warmup_iters=2)
    out = graphed(x_g)
    out.sum().backward()

    assert torch.allclose(out, out_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(x_g.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(m.weight.grad, ref_m.weight.grad, rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_resets_graphs():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(m, (x,), num_warmup_iters=1)
    # reset() tears down both captured graphs; replaying a reset graph is an error.
    graphed.reset()
    with pytest.raises(RuntimeError, match="preceding successful capture"):
        graphed(x)


def test_make_graphed_callables_tuple_of_two_callables():
    torch.manual_seed(2)
    ref1, m1 = _pair(torch.nn.Linear)
    ref2, m2 = _pair(torch.nn.Linear)
    x = torch.randn(4, 8, device="cuda")
    y = torch.randn(4, 8, device="cuda")
    x_g = x.clone().requires_grad_(True)
    y_g = y.clone().requires_grad_(True)

    graphed = make_graphed_callables((m1, m2), ((x_g,), (y_g,)), num_warmup_iters=1)
    assert isinstance(graphed, tuple) and len(graphed) == 2
    out1, out2 = graphed[0](x_g), graphed[1](y_g)
    assert torch.allclose(out1, ref1(x), rtol=1e-5, atol=1e-5)
    assert torch.allclose(out2, ref2(y), rtol=1e-5, atol=1e-5)


def _make_lin_pair(n, bias=False):
    refs = []
    cands = []
    for _ in range(n):
        ref = torch.nn.Linear(8, 8, bias=bias).cuda()
        cand = torch.nn.Linear(8, 8, bias=bias).cuda()
        with torch.no_grad():
            cand.weight.copy_(ref.weight)
            if bias:
                cand.bias.copy_(ref.bias)
        refs.append(ref)
        cands.append(cand)
    return refs, cands


def test_make_graphed_callables_same_module_class_twice():
    # wrap_autocast caches per class, so graphing two instances of the same
    # nn.Module subclass must restore the original __call__ only once.
    torch.manual_seed(2)
    refs, cands = _make_lin_pair(2, bias=True)
    x = torch.randn(4, 8, device="cuda")
    graphed = make_graphed_callables(
        (cands[0], cands[1]), ((x.clone(),), (x.clone(),)), num_warmup_iters=1
    )
    assert len(graphed) == 2
    assert torch.allclose(graphed[0](x), refs[0](x), rtol=1e-5, atol=1e-5)
    assert torch.allclose(graphed[1](x), refs[1](x), rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_sample_kwargs():
    torch.manual_seed(3)

    class Scaled(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 8)

        def forward(self, x, *, scale=None):
            return self.fc(x) * scale

    ref = Scaled().cuda()
    m = Scaled().cuda()
    with torch.no_grad():
        m.fc.weight.copy_(ref.fc.weight)
        m.fc.bias.copy_(ref.fc.bias)
    x = torch.randn(4, 8, device="cuda")
    scale = torch.tensor(2.0, device="cuda")
    x_g = x.clone().requires_grad_(True)

    graphed = make_graphed_callables(m, (x_g,), sample_kwargs={"scale": scale}, num_warmup_iters=1)
    out = graphed(x_g, scale=scale)
    assert torch.allclose(out, ref(x, scale=scale), rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_missing_required_kwarg_raises():
    class KW(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 8)

        def forward(self, x, *, scale=None):
            return self.fc(x) * scale

    m = KW().cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    scale = torch.tensor(2.0, device="cuda")
    graphed = make_graphed_callables(m, (x,), sample_kwargs={"scale": scale}, num_warmup_iters=1)
    with pytest.raises(TypeError, match="was initialized with kwarg scale"):
        graphed(x)


def test_make_graphed_callables_eval_mode_and_training_fallback():
    torch.manual_seed(4)
    ref, m = _pair(torch.nn.Linear)
    ref.eval()
    m.eval()
    x = torch.randn(4, 8, device="cuda")
    with torch.no_grad():
        graphed = make_graphed_callables(m, (x,), num_warmup_iters=1)
        out = graphed(x)
        assert torch.allclose(out, ref(x), rtol=1e-5, atol=1e-5)
        # Flip training mode after capture: module must fall back to eager forward.
        m.train()
        ref.train()
        out_eager = graphed(x)
        assert torch.allclose(out_eager, ref(x), rtol=1e-5, atol=1e-5)
        m.eval()


def test_make_graphed_callables_warmup_hooks():
    calls = []
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    make_graphed_callables(
        m,
        (x,),
        num_warmup_iters=1,
        pre_warmup_hook=lambda: calls.append("pre"),
        post_warmup_hook=lambda: calls.append("post"),
    )
    assert calls == ["pre", "post"]


def test_make_graphed_callables_stream_and_event_replay():
    torch.manual_seed(5)
    ref, m = _pair(torch.nn.Linear)
    x = torch.randn(4, 8, device="cuda")
    graphed = make_graphed_callables(m, (x.clone(),), num_warmup_iters=1)

    stream = torch.cuda.Stream()
    event = torch.cuda.Event()
    out_event = graphed(x, cuda_graph_stream=stream, cuda_graph_event=event)
    assert torch.allclose(out_event, ref(x), rtol=1e-5, atol=1e-5)

    out_stream = graphed(x, cuda_graph_stream=stream)
    assert torch.allclose(out_stream, ref(x), rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_module_with_frozen_param():
    class Frozen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 8)
            self.offset = torch.nn.Parameter(torch.ones(8), requires_grad=False)

        def forward(self, x):
            return self.fc(x) + self.offset

    torch.manual_seed(6)
    ref = Frozen().cuda()
    m = Frozen().cuda()
    with torch.no_grad():
        m.fc.weight.copy_(ref.fc.weight)
        m.fc.bias.copy_(ref.fc.bias)
        m.offset.copy_(ref.offset)
    x = torch.randn(4, 8, device="cuda")
    x_g = x.clone().requires_grad_(True)
    graphed = make_graphed_callables(m, (x_g,), num_warmup_iters=2)
    out = graphed(x_g)
    assert torch.allclose(out, ref(x), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Quantized-parameter caching and validation
# ---------------------------------------------------------------------------


def test_make_graphed_callables_cache_quantized_params_requires_flag():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    graphed = make_graphed_callables(m, (x,), num_warmup_iters=1, cache_quantized_params=True)
    assert graphed(x, is_first_microbatch=True).shape == (4, 8)
    with pytest.raises(ValueError, match="`is_first_microbatch` boolean kwarg must be provided"):
        graphed(x)
    with pytest.raises(ValueError, match="`is_first_microbatch` boolean kwarg must be provided"):
        graphed(x, is_first_microbatch="yes")
    exc = graphed(x, is_first_microbatch=False)
    assert exc.shape == (4, 8)


def test_make_graphed_callables_deprecated_kwargs_warn():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make_graphed_callables(
            m,
            (x,),
            num_warmup_iters=1,
            fp8_enabled=False,
            fp8_calibrating=False,
            fp8_recipe=recipe.DelayedScaling(),
            fp8_weight_caching=False,
        )
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    messages = " ".join(str(w.message) for w in deprecations)
    assert "fp8_enabled" in messages
    assert "fp8_calibrating" in messages
    assert "fp8_recipe" in messages
    assert "fp8_weight_caching" in messages


def test_make_graphed_callables_deprecated_group_warns():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with pytest.warns(DeprecationWarning, match="fp8_group"):
        make_graphed_callables(m, (x,), num_warmup_iters=1, fp8_group=object())


def test_make_graphed_callables_deprecated_group_reassignment():
    # A non-None deprecated group with no new group must map through the
    # warning path without clashing with a requested reduction group.
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        make_graphed_callables(
            m, (x,), num_warmup_iters=1, fp8_group=object(), fp8_weight_caching=None
        )
    assert any("fp8_group" in str(w.message) for w in caught if w.category is DeprecationWarning)


def test_make_graphed_callables_deprecated_conflicts_raise():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(ValueError, match="both kwargs are set"):
        make_graphed_callables(m, (x,), fp8_enabled=False, enabled=False)
    with pytest.raises(ValueError, match="both kwargs are set"):
        make_graphed_callables(m, (x,), fp8_calibrating=False, calibrating=False)
    with pytest.raises(ValueError, match="both kwargs are set"):
        make_graphed_callables(
            m, (x,), fp8_recipe=recipe.DelayedScaling(), recipe=recipe.DelayedScaling()
        )
    with pytest.raises(ValueError, match="both kwargs are set"):
        make_graphed_callables(m, (x,), fp8_group="a", amax_reduction_group="b")
    with pytest.raises(ValueError, match="both kwargs are set"):
        make_graphed_callables(m, (x,), fp8_weight_caching=False, cache_quantized_params=False)


def test_make_graphed_callables_enabled_argument_validation():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(TypeError, match="enabled must be a bool or a tuple of bools"):
        make_graphed_callables(m, (x,), enabled="yes")
    with pytest.raises(ValueError, match="enabled length"):
        make_graphed_callables(m, (x,), enabled=(False, True))


def test_make_graphed_callables_requires_nn_module():
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(TypeError, match="Graphing for .* is not supported"):
        make_graphed_callables(lambda t: t, (x,))


# ---------------------------------------------------------------------------
# Module / argument validation errors inside _make_graphed_callables
# ---------------------------------------------------------------------------


def test_make_graphed_callables_autocast_cache_rejected():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
        with pytest.raises(RuntimeError, match="does not support the autocast caching"):
            make_graphed_callables(m, (x,))


def test_make_graphed_callables_rejects_module_hooks():
    m = torch.nn.Linear(8, 8).cuda()
    m.register_forward_hook(lambda mod, inp, out: out)
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(RuntimeError, match="Modules must not have hooks registered"):
        make_graphed_callables(m, (x,))


def test_make_graphed_callables_rejects_trainable_buffer():
    m = torch.nn.Linear(8, 8).cuda()
    m.register_buffer("buf", torch.ones(8, requires_grad=True))
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(RuntimeError, match="only parameters may be trainable"):
        make_graphed_callables(m, (x,))


def test_make_graphed_callables_rejects_non_tensor_sample_args():
    m = torch.nn.Linear(8, 8).cuda()
    with pytest.raises(TypeError, match="must contain only Tensors"):
        make_graphed_callables(m, ((torch.randn(4, 8, device="cuda"), 3),))


def test_make_graphed_callables_rejects_mixed_train_eval():
    m1 = torch.nn.Linear(8, 8).cuda()
    m2 = torch.nn.Linear(8, 8).cuda().eval()
    xs = ((torch.randn(4, 8, device="cuda"),), (torch.randn(4, 8, device="cuda"),))
    with pytest.raises(RuntimeError, match="all in training or all in inference mode"):
        make_graphed_callables((m1, m2), xs)


def test_make_graphed_callables_rejects_len_mismatch():
    m1 = torch.nn.Linear(8, 8).cuda()
    m2 = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(ValueError, match="same length as callables"):
        make_graphed_callables((m1, m2), ((x,),))


def test_make_graphed_callables_unused_input_requires_permission():
    class UsesX(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 8)

        def forward(self, x, y):
            return self.fc(x)

    m = UsesX().cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    y = torch.randn(4, 8, device="cuda", requires_grad=True)
    with pytest.raises(RuntimeError, match="grad is None after backward pass"):
        make_graphed_callables(m, (x, y), num_warmup_iters=1)

    m_ok = UsesX().cuda()
    graphed = make_graphed_callables(m_ok, (x, y), num_warmup_iters=1, allow_unused_input=True)
    assert graphed(x, y).shape == (4, 8)


def test_make_graphed_callables_tuple_with_kwargs_mismatch():
    # Two callables require one sample_kwargs dict per callable.
    m1 = torch.nn.Linear(8, 8).cuda()
    m2 = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(ValueError, match="sample_kwargs to have the same length"):
        make_graphed_callables((m1, m2), ((x,), (x,)), sample_kwargs={"a": x}, num_warmup_iters=1)


# ---------------------------------------------------------------------------
# Pipeline-parallel (interleaved order) schedules
# ---------------------------------------------------------------------------


def test_make_graphed_callables_pipeline_order_matches_eager():
    torch.manual_seed(7)
    refs, cands = _make_lin_pair(2)
    x0 = torch.randn(4, 8, device="cuda")
    x1 = torch.randn(4, 8, device="cuda")
    a0 = x0.clone().requires_grad_(True)
    a1 = x1.clone().requires_grad_(True)
    o0 = refs[0](a0)
    o1 = refs[1](a1)
    (o0.sum() + o1.sum()).backward()

    graphed = make_graphed_callables(
        tuple(cands),
        (
            (x0.clone().requires_grad_(True),),
            (x1.clone().requires_grad_(True),),
        ),
        num_warmup_iters=1,
        _order=[1, 2, -1, -2],
    )
    for p in list(cands[0].parameters()) + list(cands[1].parameters()):
        p.grad = None
    g0 = graphed[0](x0)
    g1 = graphed[1](x1)
    (g0.sum() + g1.sum()).backward()
    assert torch.allclose(g0, o0, rtol=1e-5, atol=1e-5)
    assert torch.allclose(g1, o1, rtol=1e-5, atol=1e-5)
    assert torch.allclose(cands[0].weight.grad, refs[0].weight.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(cands[1].weight.grad, refs[1].weight.grad, rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_pipeline_two_chunks_two_microbatches():
    torch.manual_seed(8)
    refs, cands = _make_lin_pair(2)
    xs = [torch.randn(4, 8, device="cuda") for _ in range(4)]
    order = [1, 2, 1, 2, -1, -2, -1, -2]
    # sample_args ordering: chunk1-mb0, chunk1-mb1, chunk2-mb0, chunk2-mb1.
    eager = [
        refs[0](xs[0]),
        refs[0](xs[1]),
        refs[1](xs[2]),
        refs[1](xs[3]),
    ]
    graphed = make_graphed_callables(
        tuple(cands),
        tuple((x.clone().requires_grad_(True),) for x in xs),
        num_warmup_iters=1,
        _order=order,
        _reuse_graph_input_output_buffers=True,
    )
    for idx in range(4):
        out = graphed[idx](xs[idx])
        assert torch.allclose(out, eager[idx], rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_pipeline_reuse_buffers_single_layer():
    torch.manual_seed(9)
    refs, cands = _make_lin_pair(1)
    xs = [torch.randn(4, 8, device="cuda") for _ in range(2)]
    eager0 = refs[0](xs[0])
    eager1 = refs[0](xs[1])
    order = [1, 1, -1, -1]
    graphed = make_graphed_callables(
        tuple(cands),
        tuple((x.clone().requires_grad_(True),) for x in xs),
        num_warmup_iters=1,
        _order=order,
        _reuse_graph_input_output_buffers=True,
    )
    assert torch.allclose(graphed[0](xs[0]), eager0, rtol=1e-5, atol=1e-5)
    assert torch.allclose(graphed[1](xs[1]), eager1, rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_pipeline_int_layers_per_chunk():
    refs, cands = _make_lin_pair(2)
    xs = [torch.randn(4, 8, device="cuda") for _ in range(4)]
    order = [1, 2, 1, 2, -1, -2, -1, -2]
    graphed = make_graphed_callables(
        tuple(cands),
        tuple((x.clone().requires_grad_(True),) for x in xs),
        num_warmup_iters=1,
        _order=order,
        _num_layers_per_chunk=1,
    )
    # One graphed forward per (chunk, microbatch) sample arg: 2 chunks x 2 mbs.
    assert len(graphed) == 4


def test_make_graphed_callables_pipeline_validation_errors():
    refs, cands = _make_lin_pair(2)
    xs = ((torch.randn(4, 8, device="cuda"),), (torch.randn(4, 8, device="cuda"),))
    # order length incompatible with model chunks/microbatches
    with pytest.raises(ValueError, match="Pipeline-parallel order dimension mismatch"):
        make_graphed_callables(
            tuple(cands), xs, num_warmup_iters=1, _order=[1, 2, -1], _num_layers_per_chunk=[1, 1]
        )
    # float entry without per-chunk layer list (dims valid: 2 chunks, 1 mb)
    fwd_wgrad_order = [1, 1.5, 2, 2.5, -1, -1.5, -2, -2.5]
    with pytest.raises(ValueError, match="_num_layers_per_chunk"):
        make_graphed_callables(tuple(cands), xs, num_warmup_iters=1, _order=fwd_wgrad_order)
    # float entry with a chunk that has >1 layers
    with pytest.raises(ValueError, match="Each model chunk must have only one layer"):
        make_graphed_callables(
            tuple(cands),
            xs,
            num_warmup_iters=1,
            _order=fwd_wgrad_order,
            _num_layers_per_chunk=[2, 2],
        )
    # delayed-wgrad order with an already-computed float wgrad is an error
    with pytest.raises(
        (RuntimeError, ValueError),
        match="(doesn't match number of dgrad graphs|order diff)",
    ):
        make_graphed_callables(
            tuple(cands),
            xs,
            num_warmup_iters=1,
            _order=[1, 2, -1, -1.7, -2, -2.5],
            _num_layers_per_chunk=[1, 1],
        )
    # wrong _num_layers_per_chunk type/length
    with pytest.raises(ValueError, match="must be an integer or a list"):
        make_graphed_callables(
            tuple(cands),
            xs,
            num_warmup_iters=1,
            _order=[1, 2, -1, -2],
            _num_layers_per_chunk=[1, 1, 1],
        )
    # callables count mismatch
    with pytest.raises(ValueError, match="Callables should have"):
        make_graphed_callables(
            (cands[0],),
            xs,
            num_warmup_iters=1,
            _order=[1, 2, -1, -2],
            _num_layers_per_chunk=[1, 1],
        )
    # sample_args count mismatch
    with pytest.raises(ValueError, match="args tuple"):
        make_graphed_callables(
            tuple(cands),
            (xs[0],),
            num_warmup_iters=1,
            _order=[1, 2, -1, -2],
            _num_layers_per_chunk=[1, 1],
        )
    # sample_kwargs count mismatch
    with pytest.raises(ValueError, match="sample_kwargs and sample_args"):
        make_graphed_callables(
            tuple(cands),
            xs,
            sample_kwargs=({},),
            num_warmup_iters=1,
            _order=[1, 2, -1, -2],
            _num_layers_per_chunk=[1, 1],
        )


def test_make_graphed_callables_reuse_buffers_requires_order_and_training():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    with pytest.raises(ValueError, match="_order` must be provided"):
        make_graphed_callables(
            (m,), ((x,),), num_warmup_iters=1, _reuse_graph_input_output_buffers=True
        )
    m.eval()
    with pytest.raises(RuntimeError, match="only available in training mode"):
        make_graphed_callables(
            (m,),
            ((x,),),
            num_warmup_iters=1,
            _order=[1, -1],
            _num_layers_per_chunk=[1],
            _reuse_graph_input_output_buffers=True,
        )


# ---------------------------------------------------------------------------
# Delayed weight-gradient graphs
# ---------------------------------------------------------------------------


def _make_delayed_linear():
    lin = te.Linear(
        8,
        8,
        bias=False,
        params_dtype=torch.float32,
        delay_wgrad_compute=True,
    ).cuda()
    return lin


def test_make_graphed_callables_delayed_wgrad_single():
    torch.manual_seed(10)
    ref = _make_delayed_linear()
    m = _make_delayed_linear()
    with torch.no_grad():
        m.weight.copy_(ref.weight)
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out_ref = ref(x_ref)
    out_ref.sum().backward()
    assert ref.need_backward_dw()
    ref.backward_dw()

    # A delayed-wgrad module keeps its weight grad pending until backward_dw();
    # the graph input must carry requires_grad into the autograd surface.
    x_g = x
    graphed = make_graphed_callables(m, (x_g,), num_warmup_iters=1)
    out = graphed(x_g)
    out.sum().backward()
    assert m.need_backward_dw()
    graphed.backward_dw()

    assert torch.allclose(out, out_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(x_g.grad, x_ref.grad, rtol=1e-5, atol=1e-5)
    assert torch.allclose(m.weight.grad, ref.weight.grad, rtol=1e-5, atol=1e-5)


def test_make_graphed_callables_delayed_wgrad_pipeline():
    torch.manual_seed(11)
    refs = [_make_delayed_linear() for _ in range(2)]
    ms = [_make_delayed_linear() for _ in range(2)]
    for r, m in zip(refs, ms):
        with torch.no_grad():
            m.weight.copy_(r.weight)
    xs = [torch.randn(4, 8, device="cuda", requires_grad=True) for _ in range(2)]
    # Two chunks, one microbatch, with explicit wgrad graph slots (float order).
    with torch.no_grad():
        eager0 = refs[0](xs[0])
        eager1 = refs[1](xs[1])
    order = [1, 2, -1, -1.5, -2, -2.5]
    graphed = make_graphed_callables(
        tuple(ms),
        tuple((t,) for t in xs),
        num_warmup_iters=1,
        _order=order,
        _num_layers_per_chunk=[1, 1],
    )
    out0 = graphed[0](xs[0])
    out1 = graphed[1](xs[1])
    (out0.float().sum() + out1.float().sum()).backward()
    graphed[0].backward_dw()
    graphed[1].backward_dw()
    assert torch.allclose(out0.detach(), eager0, rtol=1e-5, atol=1e-5)
    assert torch.allclose(out1.detach(), eager1, rtol=1e-5, atol=1e-5)
    assert ms[0].weight.grad is not None
    assert ms[1].weight.grad is not None


def test_make_graphed_callables_wgrad_graph_count_mismatch_raises():
    ms = [_make_delayed_linear(), _make_delayed_linear()]
    xs = [torch.randn(4, 8, device="cuda") for _ in range(2)]
    # Float entry after chunk 1's dgrad, but chunk 1 has no delayed-wgrad module
    # in the order count -> wgrad/dgrad count validation fails.
    order = [1, 2, -1, -1.7, -2, -2.5]
    with pytest.raises(
        (RuntimeError, ValueError),
        match="(doesn't match number of dgrad graphs|order diff)",
    ):
        make_graphed_callables(
            tuple(ms),
            tuple((t.clone().requires_grad_(True),) for t in xs),
            num_warmup_iters=1,
            _order=order,
            _num_layers_per_chunk=[1, 1],
        )


# ---------------------------------------------------------------------------
# Ops (te.ops.Sequential / BasicOperation) graphs
# ---------------------------------------------------------------------------


def test_make_graphed_callables_ops_sequential():
    from transformer_engine.pytorch import ops

    torch.manual_seed(12)
    seq = ops.Sequential(
        ops.BasicLinear(8, 8, device="cuda", dtype=torch.float32),
        ops.LayerNorm(8, device="cuda", dtype=torch.float32),
    )
    x = torch.randn(4, 8, device="cuda")
    eager = seq(x).detach()
    x_g = x.clone().requires_grad_(True)
    graphed = make_graphed_callables(seq, (x_g,), num_warmup_iters=1)
    out = graphed(x_g)
    out.sum().backward()
    assert torch.allclose(out.detach(), eager, rtol=1e-4, atol=1e-4)
    assert x_g.grad is not None


def test_make_graphed_callables_ops_basic_linear():
    from transformer_engine.pytorch import ops

    torch.manual_seed(13)
    op = ops.BasicLinear(8, 8, device="cuda", dtype=torch.float32)
    x = torch.randn(4, 8, device="cuda")
    eager = op(x).detach()
    x_g = x.clone().requires_grad_(True)
    graphed = make_graphed_callables(op, (x_g,), num_warmup_iters=1)
    out = graphed(x_g)
    out.sum().backward()
    assert torch.allclose(out.detach(), eager, rtol=1e-4, atol=1e-4)
    assert x_g.grad is not None


# ---------------------------------------------------------------------------
# Graph-safe RNG state registration
# ---------------------------------------------------------------------------


def test_make_graphed_callables_with_rng_tracker_states():
    torch.manual_seed(14)
    tracker = CudaRNGStatesTracker()
    tracker.add("model-parallel-rng", 1234)
    try:
        m = torch.nn.Linear(8, 8).cuda()
        x = torch.randn(4, 8, device="cuda", requires_grad=True)
        graphed = make_graphed_callables(m, (x,), num_warmup_iters=1)
        out = graphed(x)
        out.sum().backward()
        assert out.shape == (4, 8)
        assert x.grad is not None
    finally:
        set_all_rng_states({})


# ---------------------------------------------------------------------------
# save_fp8_tensors / restore_fp8_tensors
# ---------------------------------------------------------------------------


def _delayed_linear_with_meta(amax_history_len=4, fill=2.0):
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    lin.fp8_meta["num_gemms"] = 1
    lin.init_fp8_meta_tensors(recipe.DelayedScaling(amax_history_len=amax_history_len))
    lin.fp8_meta["recipe"] = recipe.DelayedScaling(amax_history_len=amax_history_len)
    lin.fp8_meta["fp8_checkpoint"] = True
    with torch.no_grad():
        lin.fp8_meta["scaling_fwd"].scale.fill_(fill)
        lin.fp8_meta["scaling_fwd"].amax_history.fill_(fill + 1.0)
        lin.fp8_meta["scaling_bwd"].scale.fill_(fill + 2.0)
        lin.fp8_meta["scaling_bwd"].amax_history.fill_(fill + 3.0)
    return lin


def test_save_and_restore_fp8_tensors_delayed_scaling():
    lin = _delayed_linear_with_meta()
    recipe_obj = recipe.DelayedScaling(amax_history_len=4)
    saved = save_fp8_tensors([lin], recipe=recipe_obj)
    assert isinstance(saved, list) and len(saved) == 1
    payload = saved[0]
    assert set(payload.keys()) == {"scaling_fwd", "scaling_bwd"}

    # Mutate module state, then restore the snapshot.
    with torch.no_grad():
        lin.fp8_meta["scaling_fwd"].scale.fill_(99.0)
        lin.fp8_meta["scaling_fwd"].amax_history.fill_(98.0)
    restore_fp8_tensors([lin], saved)
    assert torch.equal(lin.fp8_meta["scaling_fwd"].scale, payload["scaling_fwd"][0])
    assert torch.equal(lin.fp8_meta["scaling_fwd"].amax_history, payload["scaling_fwd"][1])
    # Pop-based restore must consume the list completely.
    assert saved == []


def test_save_fp8_tensors_non_delayed_recipe_returns_none():
    lin = te.Linear(16, 16, bias=False, params_dtype=torch.float32).cuda()
    assert save_fp8_tensors([lin], recipe=recipe.Float8CurrentScaling()) is None
    assert save_fp8_tensors([lin], recipe=None) is None


def test_restore_fp8_tensors_none_is_noop():
    lin = _delayed_linear_with_meta()
    before = lin.fp8_meta["scaling_fwd"].scale.clone()
    restore_fp8_tensors([lin], None)
    assert torch.equal(lin.fp8_meta["scaling_fwd"].scale, before)


def test_save_fp8_tensors_adjusts_amax_history_for_primary_fp8():
    lin = _delayed_linear_with_meta(amax_history_len=4)
    lin.primary_weights_in_fp8 = True
    saved = save_fp8_tensors([lin], recipe=recipe.DelayedScaling(amax_history_len=6))
    assert len(saved) == 1
    assert lin.fp8_meta["scaling_fwd"].amax_history.shape[0] == 6
    restore_fp8_tensors([lin], saved)
    assert lin.fp8_meta["scaling_fwd"].amax_history.shape[0] == 6


def test_restore_fp8_tensors_rejects_extra_entries():
    lin = _delayed_linear_with_meta()
    with pytest.raises(RuntimeError, match="more modules than expected"):
        restore_fp8_tensors([lin], [None, None])


def test_save_and_restore_fp8_tensors_ops_sequential():
    from transformer_engine.pytorch import ops

    seq = ops.Sequential(ops.BasicLinear(16, 16, device="cuda", dtype=torch.float32))
    saved = save_fp8_tensors([seq], recipe=recipe.DelayedScaling())
    assert isinstance(saved, list)
    restore_fp8_tensors([seq], saved)
    assert saved == []


# ---------------------------------------------------------------------------
# Small capture-state helpers
# ---------------------------------------------------------------------------


def test_capture_state_flags_toggle():
    assert is_graph_capturing() is False
    set_capture_start()
    try:
        assert is_graph_capturing() is True
    finally:
        set_capture_end()
    assert is_graph_capturing() is False


def test_graph_pool_handle_returns_pair():
    handle = graph_pool_handle()
    assert isinstance(handle, tuple) and len(handle) == 2


def test_none_grad_context_wrapper_restores_grads():
    t = torch.randn(4, device="cuda", requires_grad=True)
    saved = torch.ones(4, device="cuda")
    t.grad = saved
    with _none_grad_context_wrapper([t]):
        assert t.grad is None
    assert t.grad is saved


def test_graph_context_wrapper_restores_gc_state():
    gc.enable()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(stream):
        with _graph_context_wrapper(graph):
            x = torch.randn(4, device="cuda")
            y = x + 1
    assert gc.isenabled()
    assert y.shape == (4,)


def test_make_graphed_callables_general_partial_pipeline_dimension_error():
    m = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda")
    # In the delayed-wgrad path a bare integer for _num_layers_per_chunk is
    # iterated directly, so it raises TypeError before any capture.
    with pytest.raises(TypeError):
        _make_graphed_callables(
            (m,),
            ((x,),),
            num_warmup_iters=1,
            _order=[1, 1.5, -1, -1.5],
            _num_layers_per_chunk=1,
        )
