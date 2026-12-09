from __future__ import annotations

import torch


def _noop(*args, **kwargs):
    return None


def apply_patch() -> None:
    try:
        from .enflame import EnflameBackend

        if not EnflameBackend().is_available():
            return
    except Exception:
        return

    try:
        import torch_gcu
        import transformer_engine

        current_device_type = getattr(transformer_engine, "TE_DEVICE_TYPE", "cuda")
        if current_device_type not in ("cuda", "gcu"):
            return
        transformer_engine.TE_DEVICE_TYPE = "gcu"
        transformer_engine.TE_PLATFORM = torch.gcu
    except Exception:
        pass

    if not hasattr(torch, "gcu"):
        return

    gcu = torch.gcu
    patch_calls = [
        (
            torch.cuda,
            "get_device_properties",
            getattr(gcu, "get_device_properties", None),
        ),
        (torch.cuda, "device", getattr(gcu, "device", None)),
        (torch.cuda, "current_device", getattr(gcu, "current_device", None)),
        (torch.cuda, "synchronize", getattr(gcu, "synchronize", None)),
        (
            torch.cuda,
            "is_current_stream_capturing",
            getattr(gcu, "is_current_stream_capturing", None),
        ),
        (torch.cuda.nvtx, "range_push", _noop),
        (torch.cuda.nvtx, "range_pop", _noop),
    ]
    for parent, attr, replacement in patch_calls:
        if replacement is None or not hasattr(parent, attr):
            continue
        try:
            setattr(parent, attr, replacement)
        except Exception:
            continue
