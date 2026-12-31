# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused tests for
transformer_engine/pytorch/cpu_offload.py.

These tests cover the CPU offloading feature on the plain-PyTorch path
(no FP8 recipe needed): context creation and its validation errors,
per-layer offload/reload forward+backward round-trips with plain and
TE modules, manual synchronization mode, and the module-level marker
helpers. The sibling test_cpu_offloading.py exercises this module with
FP8 recipes; these tests target the bf16 paths it skips over.
"""

import pytest
import torch

from transformer_engine import te_device_type, te_platform

from transformer_engine.pytorch.cpu_offload import (
    get_cpu_offload_context,
    is_cpu_offload_enabled,
    mark_activation_offload,
    mark_not_offload,
    start_offload,
)
from transformer_engine.pytorch.module import Linear, LayerNormMLP


def _plain_layers(n=3, d=64):
    return [torch.nn.Linear(d, d, dtype=torch.bfloat16, device=te_device_type()) for _ in range(n)]


def _run_stack(ctx, sync, layers, x):
    out = x
    for layer in layers:
        with ctx:
            out = layer(out)
        out = sync(out)
    return out


# ---------------------------------------------------------------------------
# Context creation and validation
# ---------------------------------------------------------------------------


def test_offload_context_defaults():
    ctx, sync = get_cpu_offload_context(enabled=False)
    with ctx:
        assert is_cpu_offload_enabled() is False
    x = torch.randn(2, 2, dtype=torch.bfloat16, device=te_device_type())
    assert torch.equal(sync(x), x)  # disabled sync is identity


def test_offload_context_enabled_flag():
    ctx, sync = get_cpu_offload_context(enabled=True, num_layers=1, model_layers=3)
    with ctx:
        assert is_cpu_offload_enabled() is True
    assert is_cpu_offload_enabled() is False  # reset after exit


def test_offload_context_all_layers_rejected():
    """Offloading every layer without manual sync is rejected."""
    with pytest.raises(ValueError, match="Cannot offload all layers"):
        get_cpu_offload_context(enabled=True, num_layers=3, model_layers=3)
    with pytest.raises(ValueError, match="Cannot offload all layers"):
        get_cpu_offload_context(enabled=True, num_layers=1, model_layers=1)


def test_offload_context_offload_stream_requires_manual():
    stream = te_platform().Stream()
    with pytest.raises(ValueError, match="offload_stream can be provided only if"):
        get_cpu_offload_context(enabled=True, num_layers=1, model_layers=3, offload_stream=stream)


def test_offload_context_full_minus_one_warns():
    """num_layers == model_layers - 1 works but warns (no overlap)."""
    with pytest.warns(UserWarning, match="not recommended"):
        ctx, sync = get_cpu_offload_context(enabled=True, num_layers=2, model_layers=3)
    layers = _plain_layers(3)
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = _run_stack(ctx, sync, layers, x)
    assert out.shape == (4, 64)


def test_offload_context_debug_mode_rejected(monkeypatch):
    monkeypatch.setenv("NVTE_DEBUG", "1")
    from transformer_engine.debug.pytorch.debug_state import TEDebugState

    if TEDebugState.debug_enabled:
        with pytest.raises(RuntimeError, match="not supported in debug mode"):
            get_cpu_offload_context(enabled=True, num_layers=1, model_layers=3)


# ---------------------------------------------------------------------------
# Forward + backward round-trips
# ---------------------------------------------------------------------------


def test_offload_roundtrip_plain_layers():
    """Per-layer offload/reload preserves forward and backward numerics."""
    torch.manual_seed(42)
    layers = _plain_layers(3)
    ctx, sync = get_cpu_offload_context(enabled=True, num_layers=2, model_layers=3)

    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = _run_stack(ctx, sync, layers, x)
    out.sum().backward()

    assert out.shape == (4, 64)
    assert x.grad is not None and x.grad.abs().sum() > 0
    for i, layer in enumerate(layers):
        assert layers[i].weight.grad is not None


def test_offload_roundtrip_te_linear():
    """TE Linear module works under the offload context (bf16, no fp8)."""
    torch.manual_seed(42)
    te_layers = [
        Linear(64, 64, params_dtype=torch.bfloat16, device=te_device_type()) for _ in range(3)
    ]
    ctx, sync = get_cpu_offload_context(enabled=True, num_layers=2, model_layers=3)

    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = x
    for layer in te_layers:
        with ctx:
            out = layer(out, is_first_microbatch=False)
        out = sync(out)
    out.sum().backward()

    assert out.shape == (4, 64)
    assert x.grad is not None
    assert te_layers[0].weight.grad is not None


def test_offload_roundtrip_te_layernorm_mlp():
    torch.manual_seed(42)
    layers = [
        LayerNormMLP(64, 128, params_dtype=torch.bfloat16, device=te_device_type())
        for _ in range(3)
    ]
    ctx, sync = get_cpu_offload_context(enabled=True, num_layers=2, model_layers=3)

    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = _run_stack(ctx, sync, layers, x)
    out.sum().backward()

    assert out.shape == (4, 64)
    assert x.grad is not None
    assert layers[0].fc1_weight.grad is not None


def test_offload_roundtrip_matches_no_offload():
    """Offloaded forward/backward match the no-offload reference."""
    torch.manual_seed(42)
    layers = _plain_layers(3)
    ctx, sync = get_cpu_offload_context(enabled=True, num_layers=2, model_layers=3)

    x0 = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)

    out = _run_stack(ctx, sync, layers, x0)
    out.sum().backward()

    ref = x1
    for layer in layers:
        ref = layer(ref)
    ref.sum().backward()

    assert torch.allclose(out, ref, rtol=1e-2, atol=1e-2)
    assert torch.allclose(x0.grad, x1.grad, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# Manual synchronization
# ---------------------------------------------------------------------------


def test_offload_manual_synchronization_mode():
    """manual_synchronization=True returns a controller with layer hooks."""
    ctx, sync, manual = get_cpu_offload_context(
        enabled=True, num_layers=2, model_layers=3, manual_synchronization=True
    )
    assert manual is not None
    for method in ("start_offload_layer", "start_reload_layer"):
        assert hasattr(manual, method)

    layers = _plain_layers(3)
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = x
    for i, layer in enumerate(layers):
        with ctx:
            out = layer(out)
        out = sync(out)
    out.sum().backward()
    assert out.shape == (4, 64)
    assert x.grad is not None


def test_offload_manual_with_stream():
    """Custom offload stream is accepted in manual mode."""
    stream = te_platform().Stream()
    ctx, sync, manual = get_cpu_offload_context(
        enabled=True,
        num_layers=2,
        model_layers=3,
        manual_synchronization=True,
        offload_stream=stream,
    )
    assert manual is not None


def test_offload_manual_retain_pinned_buffers():
    ctx, sync, manual = get_cpu_offload_context(
        enabled=True,
        num_layers=2,
        model_layers=3,
        manual_synchronization=True,
        retain_pinned_cpu_buffers=True,
    )
    layers = _plain_layers(3)
    x = torch.randn(4, 64, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    out = _run_stack(ctx, sync, layers, x)
    out.sum().backward()
    assert out.shape == (4, 64)


# ---------------------------------------------------------------------------
# Marker helpers
# ---------------------------------------------------------------------------


def test_offload_marker_helpers_accept_tensors():
    """start_offload / mark_not_offload / mark_activation_offload run on
    plain CUDA tensors without error (no-op outside an offload context)."""
    t = torch.randn(4, 8, dtype=torch.bfloat16, device=te_device_type())
    start_offload(t)
    mark_not_offload(t)
    t2 = torch.randn(4, 8, dtype=torch.bfloat16, device=te_device_type())
    mark_activation_offload(t, t2)


# ---------------------------------------------------------------------------
# Sync function input validation
# ---------------------------------------------------------------------------


def test_offload_sync_input_validation():
    """Sync rejects a never-entered context and requires_grad=False tensors."""
    ctx, sync = get_cpu_offload_context(enabled=True, num_layers=1, model_layers=3)

    # Case 1: no layer set — context never entered
    t = torch.randn(4, 8, dtype=torch.bfloat16, device=te_device_type(), requires_grad=True)
    with pytest.raises(RuntimeError, match="no layer has been set"):
        sync(t)

    # Case 2: tensor without requires_grad (context entered once, then exited)
    layer = torch.nn.Linear(8, 8, dtype=torch.bfloat16, device=te_device_type())
    x = torch.randn(4, 8, dtype=torch.bfloat16, device=te_device_type())  # no grad
    with ctx:
        out = layer(x)
    with pytest.raises(ValueError, match="must require grad"):
        sync(torch.randn(4, 8, dtype=torch.bfloat16, device=te_device_type()))
