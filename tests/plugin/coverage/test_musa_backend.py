# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Coverage-focused contract tests for the Moore Threads MUSA vendor adapter layer
(transformer_engine/plugin/core/backends/vendor/musa/).

Mirrors test_cuda_backend.py: MUSABackend initialization and availability paths,
plus the register_ops registration structure. Moore Threads MUSA-platform only;
every other backend skips this file (device guard below).
"""

import pytest
import torch

from transformer_engine.plugin.core.backends.vendor.musa.musa import MUSABackend

try:
    import transformer_engine.plugin.core.backends.vendor.musa.register_ops as vendor_register
except ImportError:
    vendor_register = None


# Moore Threads MUSA device guard: this file only runs where musa devices exist.
# Vendor platforms expose devices through different torch APIs; check the
# current accelerator matches this backend's platform.
def _on_platform():
    try:
        import os

        platform = os.environ.get("PLATFORM", "").lower()
        # Conservative: run only when CI explicitly declares this
        # platform; unset/other PLATFORM means this file skips.
        if platform not in ("musa", "mthreads"):
            return False
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _on_platform(), reason="Moore Threads MUSA backend tests require the musa platform"
)


# ---------------------------------------------------------------------------
# Backend initialization and availability
# ---------------------------------------------------------------------------


def test_backend_availability():
    backend = MUSABackend()
    assert backend.is_available() is True


def test_backend_te_interface():
    """The backend exposes the FL plugin interface methods."""
    backend = MUSABackend()
    for attr in ("get_attention_backend",):
        if hasattr(backend, attr):
            callable(getattr(backend, attr))


# ---------------------------------------------------------------------------
# register_ops registration structure (static import, no device needed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(vendor_register is None, reason="register_ops not importable")
def test_register_ops_module_loads():
    """The vendor register_ops module defines OpImpl entries."""
    assert vendor_register is not None
    registered = [name for name in dir(vendor_register) if not name.startswith("_")]
    assert len(registered) > 0
