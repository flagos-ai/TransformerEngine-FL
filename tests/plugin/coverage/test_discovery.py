# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Unit tests for transformer_engine.plugin.core.discovery.

The discovery module finds external plugins through two channels --
entry points (group ``te_fl.plugin``) and the ``TE_FL_PLUGIN_MODULES``
environment variable -- and registers them by calling their
``te_fl_register``/``register`` function. These tests drive the real
discovery code against controlled fake plugins so every branch (guard,
success, missing register function, import error, raising register,
entry-point load failure, API-shape fallbacks, state bookkeeping) is
exercised without any real vendor backend or GPU.
"""

import importlib.metadata
import sys
from types import ModuleType, SimpleNamespace

import pytest

import transformer_engine.plugin.core.discovery as discovery_module
from transformer_engine.plugin.core.discovery import (
    PLUGIN_GROUP,
    PLUGIN_MODULES_ENV,
    clear_discovered_plugin,
    discover_from_entry_points,
    discover_from_env_modules,
    discover_plugin,
    get_discovered_plugin,
)


@pytest.fixture(autouse=True)
def clean_discovery_state():
    """Start and end every test with an empty discovered-plugin list."""
    clear_discovered_plugin()
    yield
    clear_discovered_plugin()


def _install_module(monkeypatch, name, **attrs):
    """Insert a fake plugin module into sys.modules (restored on teardown)."""
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class _FakeEntryPoint:
    """Minimal stand-in for importlib.metadata EntryPoint."""

    def __init__(self, name, obj=None, load_error=None):
        self.name = name
        if load_error is not None:

            def load():
                raise load_error

            self.load = load
        else:
            self.load = lambda: obj


def _patch_entry_points(monkeypatch, value, error=None):
    """Replace importlib.metadata.entry_points with a controlled return.

    A plain list is wrapped in a select-style namespace because the real
    importlib.metadata.entry_points() returns a SelectableGroups object,
    not a bare list.
    """
    if error is not None:

        def fake_entry_points():
            raise error

    elif isinstance(value, list):
        eps = SimpleNamespace(select=lambda group: value)

        def fake_entry_points():
            return eps

    else:

        def fake_entry_points():
            return value

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)


# ---------------------------------------------------------------------------
# discover_plugin guard
# ---------------------------------------------------------------------------


def test_discover_plugin_skips_none_registry():
    assert discover_plugin(None) == 0
    assert get_discovered_plugin() == []


# ---------------------------------------------------------------------------
# discover_from_env_modules
# ---------------------------------------------------------------------------


def test_env_modules_unset_returns_zero(monkeypatch):
    monkeypatch.delenv(PLUGIN_MODULES_ENV, raising=False)
    assert discover_from_env_modules(object()) == 0
    assert get_discovered_plugin() == []


def test_env_module_registers_through_te_fl_register(monkeypatch):
    received = []
    _install_module(monkeypatch, "fake_plugin_te_fl", te_fl_register=received.append)
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "fake_plugin_te_fl")
    registry = object()

    assert discover_from_env_modules(registry) == 1
    assert received == [registry]  # register function receives the registry
    assert get_discovered_plugin() == [("fake_plugin_te_fl", "env_module", True)]


def test_env_module_registers_through_register_alias(monkeypatch):
    received = []
    _install_module(monkeypatch, "fake_plugin_alias", register=received.append)
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "fake_plugin_alias")
    registry = object()

    assert discover_from_env_modules(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("fake_plugin_alias", "env_module", True)]


def test_env_module_without_register_function_records_failure(monkeypatch):
    _install_module(monkeypatch, "fake_plugin_plain")
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "fake_plugin_plain")

    assert discover_from_env_modules(object()) == 0
    assert get_discovered_plugin() == [("fake_plugin_plain", "env_module", False)]


def test_env_module_import_error_recorded(monkeypatch):
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "definitely_missing_module_for_discovery_test")

    assert discover_from_env_modules(object()) == 0
    assert get_discovered_plugin() == [
        ("definitely_missing_module_for_discovery_test", "env_module", False)
    ]


def test_env_module_import_raising_generic_exception_is_contained(monkeypatch):
    def broken_import(name):
        raise RuntimeError("import machinery exploded")

    monkeypatch.setattr(discovery_module.importlib, "import_module", broken_import)
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "any_module_name")

    assert discover_from_env_modules(object()) == 0
    assert get_discovered_plugin() == [("any_module_name", "env_module", False)]


def test_env_module_register_raising_is_contained(monkeypatch):
    def bad_register(registry):
        raise ValueError("plugin exploded")

    _install_module(monkeypatch, "fake_plugin_broken", te_fl_register=bad_register)
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "fake_plugin_broken")

    assert discover_from_env_modules(object()) == 0  # failure is not counted
    assert get_discovered_plugin() == [("fake_plugin_broken", "env_module", False)]


def test_env_modules_multiple_with_whitespace_and_empty_entries(monkeypatch):
    received_a, received_b = [], []
    _install_module(monkeypatch, "fake_plugin_a", te_fl_register=received_a.append)
    _install_module(monkeypatch, "fake_plugin_b", register=received_b.append)
    # extra commas and surrounding whitespace are tolerated
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "  fake_plugin_a ,, fake_plugin_b ,")

    registry = object()
    assert discover_from_env_modules(registry) == 2
    assert get_discovered_plugin() == [
        ("fake_plugin_a", "env_module", True),
        ("fake_plugin_b", "env_module", True),
    ]
    assert received_a == [registry] and received_b == [registry]


# ---------------------------------------------------------------------------
# discover_from_entry_points
# ---------------------------------------------------------------------------


def test_entry_point_direct_callable_registers(monkeypatch):
    received = []

    def plugin(registry):
        received.append(registry)

    _patch_entry_points(monkeypatch, [_FakeEntryPoint("ep_direct", plugin)])
    registry = object()

    assert discover_from_entry_points(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("ep_direct", "entry_point", True)]


def test_entry_point_direct_callable_raising_is_contained(monkeypatch):
    def bad_plugin(registry):
        raise RuntimeError("direct callable exploded")

    _patch_entry_points(monkeypatch, [_FakeEntryPoint("ep_bad_callable", bad_plugin)])

    assert discover_from_entry_points(object()) == 0
    assert get_discovered_plugin() == [("ep_bad_callable", "entry_point", False)]


def test_entry_point_object_with_te_fl_register_attribute(monkeypatch):
    received = []
    plugin_obj = SimpleNamespace(te_fl_register=received.append)
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("ep_attr", plugin_obj)])
    registry = object()

    assert discover_from_entry_points(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("ep_attr", "entry_point", True)]


def test_entry_point_class_uses_register_classmethod(monkeypatch):
    received = []

    class FakePluginClass:
        @classmethod
        def te_fl_register(cls, registry):
            received.append(registry)

    _patch_entry_points(monkeypatch, [_FakeEntryPoint("ep_class", FakePluginClass)])
    registry = object()

    # A class is callable but must not be invoked directly; its register
    # classmethod is used instead.
    assert discover_from_entry_points(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("ep_class", "entry_point", True)]


def test_entry_point_load_failure_recorded(monkeypatch):
    ep = _FakeEntryPoint("ep_load_fail", load_error=ImportError("cannot import"))
    _patch_entry_points(monkeypatch, [ep])

    assert discover_from_entry_points(object()) == 0
    assert get_discovered_plugin() == [("ep_load_fail", "entry_point", False)]


def test_entry_points_api_raising_returns_empty(monkeypatch):
    _patch_entry_points(monkeypatch, None, error=RuntimeError("metadata exploded"))
    assert discover_from_entry_points(object()) == 0
    assert get_discovered_plugin() == []


def test_no_entry_points_returns_zero(monkeypatch):
    _patch_entry_points(monkeypatch, [])
    assert discover_from_entry_points(object()) == 0


def test_entry_points_unknown_shape_returns_zero(monkeypatch):
    # An object exposing neither .select, dict, nor .get falls through to [].
    _patch_entry_points(monkeypatch, SimpleNamespace())
    assert discover_from_entry_points(object()) == 0


def test_importlib_metadata_missing_returns_empty(monkeypatch):
    # A None entry in sys.modules makes "from importlib.metadata import
    # entry_points" raise ImportError; the importlib_metadata backport is
    # absent, so discovery must return [] instead of crashing.
    monkeypatch.setitem(sys.modules, "importlib.metadata", None)
    monkeypatch.setitem(sys.modules, "importlib_metadata", None)

    assert discover_from_entry_points(object()) == 0
    assert get_discovered_plugin() == []


def test_entry_points_select_api(monkeypatch):
    received = []
    plugin_obj = SimpleNamespace(register=received.append)
    eps = SimpleNamespace(
        select=lambda group: [_FakeEntryPoint("ep_select", plugin_obj)]
    )
    _patch_entry_points(monkeypatch, eps)
    registry = object()

    assert discover_from_entry_points(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("ep_select", "entry_point", True)]


def test_entry_points_dict_api(monkeypatch):
    received = []
    plugin_obj = SimpleNamespace(te_fl_register=received.append)
    _patch_entry_points(monkeypatch, {PLUGIN_GROUP: [_FakeEntryPoint("ep_dict", plugin_obj)]})
    registry = object()

    assert discover_from_entry_points(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("ep_dict", "entry_point", True)]


def test_entry_points_get_api(monkeypatch):
    received = []
    plugin_obj = SimpleNamespace(register=received.append)
    eps = SimpleNamespace(
        get=lambda group, default: [_FakeEntryPoint("ep_get", plugin_obj)]
    )
    _patch_entry_points(monkeypatch, eps)
    registry = object()

    assert discover_from_entry_points(registry) == 1
    assert received == [registry]
    assert get_discovered_plugin() == [("ep_get", "entry_point", True)]


# ---------------------------------------------------------------------------
# discover_plugin integration (both channels together)
# ---------------------------------------------------------------------------


def test_discover_plugin_combines_entry_points_and_env_modules(monkeypatch):
    ep_received, env_received = [], []
    plugin_obj = SimpleNamespace(register=ep_received.append)
    _patch_entry_points(monkeypatch, [_FakeEntryPoint("ep_main", plugin_obj)])
    _install_module(monkeypatch, "fake_plugin_main", te_fl_register=env_received.append)
    monkeypatch.setenv(PLUGIN_MODULES_ENV, "fake_plugin_main")
    registry = object()

    assert discover_plugin(registry) == 2
    assert get_discovered_plugin() == [
        ("ep_main", "entry_point", True),
        ("fake_plugin_main", "env_module", True),
    ]
    assert ep_received == [registry] and env_received == [registry]


# ---------------------------------------------------------------------------
# state bookkeeping
# ---------------------------------------------------------------------------


def test_get_discovered_plugin_returns_copy():
    discovery_module._discovered_plugin.append(("x", "test", True))
    snapshot = get_discovered_plugin()
    snapshot.append(("y", "test", False))  # mutate the copy
    assert get_discovered_plugin() == [("x", "test", True)]


def test_clear_discovered_plugin_resets_state():
    discovery_module._discovered_plugin.append(("x", "test", True))
    clear_discovered_plugin()
    assert get_discovered_plugin() == []
