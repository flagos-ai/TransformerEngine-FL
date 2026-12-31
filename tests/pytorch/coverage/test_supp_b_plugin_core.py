# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""【补充覆盖 / Supplementary coverage】plugin/core 纯逻辑框架（registry/manager/policy/logger/triton_dispatch）。

目标模块：
    transformer_engine/plugin/core/registry.py
    transformer_engine/plugin/core/manager.py
    transformer_engine/plugin/core/policy.py
    transformer_engine/plugin/core/logger_manager.py
    transformer_engine/plugin/core/types.py
    transformer_engine/plugin/core/builtin_ops.py
    transformer_engine/plugin/core/triton_dispatch/{entry,hook,manifest,__init__}.py

手段（见 tests/pytorch/coverage/SUPPLEMENTARY_REGISTER.md）：
    * 纯 Python：用真实 OpRegistry / OpManager / SelectionPolicy / Logger 对象
      与小型算子桩驱动全部分支。
    * triton_dispatch 用真实模块 + monkeypatch 隔离全局默认 manager 与
      原生函数注册（外部状态）。
    * 不依赖 GPU 设备与任何第三方扩展。
"""

import logging
import sys
import types

import pytest

from transformer_engine.plugin.core import builtin_ops
from transformer_engine.plugin.core import logger_manager
from transformer_engine.plugin.core import manager as manager_mod
from transformer_engine.plugin.core import policy as policy_mod
from transformer_engine.plugin.core import registry as registry_mod
from transformer_engine.plugin.core import types as types_mod
from transformer_engine.plugin.core.manager import OpManager
from transformer_engine.plugin.core.policy import SelectionPolicy
from transformer_engine.plugin.core.registry import OpRegistry
from transformer_engine.plugin.core.triton_dispatch import entry as td_entry
from transformer_engine.plugin.core.triton_dispatch import hook as td_hook
from transformer_engine.plugin.core.triton_dispatch import manifest as td_manifest
from transformer_engine.plugin.core.types import (
    BackendImplKind,
    OpImpl,
    match_token,
)

# ---------------------------------------------------------------------------
# types / match_token / OpImpl
# ---------------------------------------------------------------------------


def test_types_impl_kind_and_opimpl():
    assert BackendImplKind.DEFAULT.value == "flagos"
    assert BackendImplKind.REFERENCE.value == "reference"
    assert BackendImplKind.VENDOR.value == "vendor"
    assert str(BackendImplKind.DEFAULT) == "flagos"

    impl = OpImpl(op_name="op", impl_id="x", kind=BackendImplKind.REFERENCE, fn=lambda: 1)
    assert impl.is_available() is True
    assert impl.vendor is None
    assert impl.priority == 0

    def fn_with_avail(x):
        return x

    fn_with_avail._is_available = lambda: False
    impl2 = OpImpl(op_name="op", impl_id="y", kind=BackendImplKind.DEFAULT, fn=fn_with_avail)
    assert impl2.is_available() is False

    def fn_raises():
        return None

    def bad_avail():
        raise RuntimeError("boom")

    fn_raises._is_available = bad_avail
    impl3 = OpImpl(op_name="op", impl_id="z", kind=BackendImplKind.DEFAULT, fn=fn_raises)
    assert impl3.is_available() is False

    with pytest.raises(ValueError, match="must specify vendor name"):
        OpImpl(op_name="op", impl_id="v", kind=BackendImplKind.VENDOR, fn=lambda: None)

    impl_v = OpImpl(
        op_name="op", impl_id="v", kind=BackendImplKind.VENDOR, fn=lambda: None, vendor="CUDA"
    )
    assert match_token(impl_v, "vendor") is True
    assert match_token(impl_v, "vendor:CUDA") is True
    assert match_token(impl_v, "vendor:HYGON") is False
    assert match_token(impl_v, "impl:v") is True
    assert match_token(impl_v, "impl:other") is False
    assert match_token(impl_v, "flagos") is False
    assert match_token(impl_v, "reference") is False
    assert match_token(impl_v, "nope") is False


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def test_registry_register_get_snapshot_and_duplicates():
    reg = OpRegistry()
    assert reg.list_operators() == []
    assert reg.generation == 0
    a = OpImpl(op_name="op1", impl_id="a", kind=BackendImplKind.DEFAULT, fn=lambda: "a", priority=1)
    b = OpImpl(
        op_name="op1", impl_id="b", kind=BackendImplKind.REFERENCE, fn=lambda: "b", priority=2
    )
    c = OpImpl(op_name="op2", impl_id="c", kind=BackendImplKind.DEFAULT, fn=lambda: "c", priority=3)
    reg.register_impl(a)
    reg.register_impl(b)
    assert reg.generation == 2
    assert set(reg.list_operators()) == {"op1"}
    assert reg.get_implementation("op1", "a") is a
    assert reg.get_implementation("op1", "zzz") is None
    assert reg.get_implementation("none", "a") is None
    assert len(reg.get_implementations("op1")) == 2
    assert reg.get_implementations("none") == []
    with pytest.raises(ValueError, match="Duplicate impl_id"):
        reg.register_impl(a)

    # register_many happy path
    reg.register_many([c])
    assert reg.generation == 3
    # duplicate within batch
    with pytest.raises(ValueError, match="in batch"):
        reg.register_many(
            [
                OpImpl(op_name="op3", impl_id="d", kind=BackendImplKind.DEFAULT, fn=lambda: None),
                OpImpl(op_name="op3", impl_id="d", kind=BackendImplKind.DEFAULT, fn=lambda: None),
            ]
        )
    # duplicate with existing
    with pytest.raises(ValueError, match="Duplicate impl_id"):
        reg.register_many([a])
    # empty batch is a no-op
    gen = reg.generation
    reg.register_many([])
    assert reg.generation == gen

    snap = reg.snapshot()
    assert snap.generation == reg.generation
    assert len(snap.impls_by_op["op1"]) == 2

    reg.clear()
    assert reg.list_operators() == []


# ---------------------------------------------------------------------------
# manager
# ---------------------------------------------------------------------------


def _mk_impl(op, iid, kind=BackendImplKind.DEFAULT, vendor=None, fn=None, priority=100):
    return OpImpl(
        op_name=op,
        impl_id=iid,
        kind=kind,
        fn=fn or (lambda *a, **k: iid),
        vendor=vendor,
        priority=priority,
    )


@pytest.fixture()
def isolated_manager(monkeypatch):
    """Fresh OpManager whose ensure_initialized does NOT register builtins."""
    reg = OpRegistry()
    mgr = OpManager(reg)
    monkeypatch.setattr(OpManager, "ensure_initialized", lambda self: None)
    return reg, mgr


def test_manager_resolve_and_cache(isolated_manager):
    reg, mgr = isolated_manager
    reg.register_impl(_mk_impl("op", "a.flagos", BackendImplKind.DEFAULT, priority=100))
    reg.register_impl(_mk_impl("op", "b.reference", BackendImplKind.REFERENCE, priority=50))
    old = policy_mod.get_policy()
    try:
        policy_mod.set_global_policy(SelectionPolicy(prefer=policy_mod.PREFER_DEFAULT))
        fn = mgr.resolve("op")
        assert fn() == "a.flagos"
        assert mgr.resolve("op") is fn  # cache hit
        assert mgr.get_selected_impl_id("op") == "a.flagos"

        policy_mod.set_global_policy(SelectionPolicy(prefer=policy_mod.PREFER_REFERENCE))
        # policy epoch changed -> cache miss -> different fn
        fn2 = mgr.resolve("op")
        assert fn2() == "b.reference"

        # per-op order override
        pol = SelectionPolicy.from_dict(prefer="flagos", per_op_order={"op": ["reference"]})
        policy_mod.set_global_policy(pol)
        assert mgr.resolve("op")() == "b.reference"
        # wildcard per-op order
        pol2 = SelectionPolicy.from_dict(prefer="flagos", per_op_order={"*": ["reference"]})
        policy_mod.set_global_policy(pol2)
        assert mgr.resolve("op")() == "b.reference"
    finally:
        policy_mod.set_global_policy(old)


def test_manager_resolve_no_impl_and_unavailable(isolated_manager):
    reg, mgr = isolated_manager
    reg.register_impl(_mk_impl("op", "a", BackendImplKind.DEFAULT))
    with pytest.raises(RuntimeError, match="No available implementation"):
        mgr.resolve("missing_op")
    with pytest.raises(RuntimeError, match="No available implementation"):
        mgr.resolve_candidates("missing_op")

    def fn_unavail():
        return 1

    fn_unavail._is_available = lambda: False
    reg.register_impl(
        OpImpl(op_name="op2", impl_id="u", kind=BackendImplKind.DEFAULT, fn=fn_unavail)
    )
    with pytest.raises(RuntimeError, match="No available implementation"):
        mgr.resolve("op2")

    def fn_bad_avail():
        return 2

    def bad():
        raise ValueError("x")

    fn_bad_avail._is_available = bad
    reg.register_impl(
        OpImpl(op_name="op3", impl_id="bad", kind=BackendImplKind.DEFAULT, fn=fn_bad_avail)
    )
    with pytest.raises(RuntimeError, match="No available implementation"):
        mgr.resolve("op3")

    # no matching token under any preference: impl id kind REFERENCE but
    # referenced only by a vendor-only + reference preference? Use per_op_order
    # with a token matching nothing.
    reg.register_impl(_mk_impl("op4", "impl-x", BackendImplKind.REFERENCE))
    old = policy_mod.get_policy()
    try:
        policy_mod.set_global_policy(
            SelectionPolicy.from_dict(prefer="reference", per_op_order={"op4": ["impl:other"]})
        )
        with pytest.raises(RuntimeError, match="No implementation selected"):
            mgr.resolve("op4")
        policy_mod.set_global_policy(
            SelectionPolicy.from_dict(
                prefer="reference", strict=True, per_op_order={"op4": ["impl:other"]}
            )
        )
        with pytest.raises(RuntimeError, match="No implementation available"):
            mgr.resolve("op4")
    finally:
        policy_mod.set_global_policy(old)


def test_manager_vendor_filters(isolated_manager):
    reg, mgr = isolated_manager
    reg.register_impl(_mk_impl("op", "v.cu", BackendImplKind.VENDOR, vendor="CUDA", priority=300))
    reg.register_impl(_mk_impl("op", "v.hy", BackendImplKind.VENDOR, vendor="HYGON", priority=200))
    reg.register_impl(_mk_impl("op", "ref", BackendImplKind.REFERENCE, priority=50))
    old = policy_mod.get_policy()
    try:
        policy_mod.set_global_policy(
            SelectionPolicy.from_dict(prefer="vendor", deny_vendors={"CUDA"})
        )
        assert mgr.resolve("op")() == "v.hy"
        policy_mod.set_global_policy(
            SelectionPolicy.from_dict(prefer="vendor", allow_vendors={"CUDA"})
        )
        assert mgr.resolve("op")() == "v.cu"
        policy_mod.set_global_policy(
            SelectionPolicy.from_dict(prefer="vendor", allow_vendors={"HYGON"})
        )
        assert mgr.resolve("op")() == "v.hy"
        # None vendor on VENDOR impl filtered out
        reg.register_impl(
            OpImpl(op_name="op", impl_id="v.none", kind=BackendImplKind.DEFAULT, fn=lambda: "z")
        )
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="vendor"))
        assert mgr.resolve("op")() == "v.cu"
    finally:
        policy_mod.set_global_policy(old)


def test_manager_call_fallback_and_strict(isolated_manager):
    reg, mgr = isolated_manager
    calls = []

    def fail(x):
        calls.append("fail")
        raise ValueError("primary failed")

    def ok(x):
        calls.append("ok")
        return x + 1

    reg.register_impl(
        OpImpl(
            op_name="op", impl_id="a.primary", kind=BackendImplKind.DEFAULT, fn=fail, priority=200
        )
    )
    reg.register_impl(
        OpImpl(
            op_name="op", impl_id="b.fallback", kind=BackendImplKind.REFERENCE, fn=ok, priority=50
        )
    )
    old = policy_mod.get_policy()
    try:
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="flagos"))
        assert mgr.call("op", 1) == 2
        assert calls == ["fail", "ok"]
        # cached impl path (successful fallback is cached)
        assert mgr.call("op", 5) == 6
        assert calls == ["fail", "ok", "ok"]

        # strict mode: primary failure propagates
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="flagos", strict=True))
        mgr_strict = OpManager(reg)
        with pytest.raises(ValueError, match="primary failed"):
            mgr_strict.call("op", 1)

        # all implementations fail
        reg2 = OpRegistry()
        mgr2 = OpManager(reg2)
        reg2.register_impl(
            _mk_impl(
                "op_fail",
                "a.x",
                BackendImplKind.DEFAULT,
                fn=lambda *a: (_ for _ in ()).throw(ValueError("boom")),
            )
        )
        policy_mod.set_global_policy(SelectionPolicy())
        with pytest.raises(RuntimeError, match="implementation\\(s\\) failed"):
            mgr2.call("op_fail")
        # unknown op
        with pytest.raises(RuntimeError, match="No available implementation"):
            mgr2.call("unknown_op")

        # strict branch: non-fallback resolve + cache update
        reg3 = OpRegistry()
        mgr3 = OpManager(reg3)
        reg3.register_impl(_mk_impl("op_s", "s.a", BackendImplKind.DEFAULT, fn=lambda x: x * 2))
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="flagos", strict=True))
        assert mgr3.call("op_s", 4) == 8
        assert mgr3.get_selected_impl_id("op_s") == "s.a"
    finally:
        policy_mod.set_global_policy(old)


def test_manager_call_with_custom_impl(isolated_manager):
    reg, mgr = isolated_manager

    class _ClsA:
        def __init__(self):
            pass

    class _ClsB:
        pass

    reg.register_impl(
        OpImpl(
            op_name="get_fa",
            impl_id="a.fa",
            kind=BackendImplKind.DEFAULT,
            fn=lambda: _ClsA,
            priority=200,
        )
    )
    reg.register_impl(
        OpImpl(
            op_name="get_fa",
            impl_id="b.fa",
            kind=BackendImplKind.REFERENCE,
            fn=lambda: _ClsB,
            priority=50,
        )
    )
    old = policy_mod.get_policy()
    try:
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="flagos"))
        assert mgr.call_with_custom_impl("get_fa", _ClsA, lambda c: c.__name__) == "_ClsA"
        # second call hits cache; if impl fn fails, fallback is triggered
        assert mgr.call_with_custom_impl("get_fa", _ClsA, lambda c: c.__name__) == "_ClsA"

        # custom impl where call_impl_fn raises for first class -> fallback
        def call_impl(cls):
            if cls is _ClsA:
                raise ValueError("A fails")
            return cls.__name__

        mgr2 = OpManager(reg)
        assert mgr2.call_with_custom_impl("get_fa", _ClsA, call_impl) == "_ClsB"

        # strict policy path
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="reference", strict=True))
        mgr3 = OpManager(reg)
        assert mgr3.call_with_custom_impl("get_fa", _ClsB, lambda c: c.__name__) == "_ClsB"

        # all fail -> RuntimeError
        policy_mod.set_global_policy(SelectionPolicy.from_dict(prefer="flagos"))
        mgr4 = OpManager(reg)

        def always_fail(cls):
            raise ValueError("all fail")

        with pytest.raises(RuntimeError, match="implementation\\(s\\) failed"):
            mgr4.call_with_custom_impl("get_fa", _ClsA, always_fail)
    finally:
        policy_mod.set_global_policy(old)


def test_manager_state_fork_and_default_singleton(monkeypatch):
    old_default = manager_mod._default_manager
    try:
        manager_mod._default_manager = None
        m1 = manager_mod.get_default_manager()
        assert manager_mod.get_default_manager() is m1
        manager_mod.reset_default_manager()
        assert manager_mod._default_manager is None
    finally:
        manager_mod._default_manager = old_default

    mgr = OpManager(OpRegistry())
    mgr._state.initialized = True
    mgr._state.init_pid = 1
    mgr._state.policy_epoch = 3
    mgr._dispatch_cache["k"] = lambda: None
    mgr._impl_cache["op"] = object()
    mgr._impl_cache_meta["op"] = ("m",)
    mgr._reset_after_fork()
    assert mgr._state.initialized is False
    assert mgr._state.init_pid == -1
    assert mgr._state.policy_epoch == 4
    assert mgr._dispatch_cache == {}
    assert mgr._impl_cache == {}
    assert mgr._get_last_impl_id("op") is None
    assert mgr._is_cache_valid("op") is False
    mgr._update_cache("op2", _mk_impl("op2", "x"))
    assert mgr._is_cache_valid("op2") is True
    assert mgr._get_last_impl_id("op2") == "x"
    mgr._invalidate_cache("op2")
    assert mgr._get_last_impl_id("op2") is None


def test_manager_ensure_initialized_registers_builtins(monkeypatch):
    # avoid loading all vendor registrar modules: patch builtin_ops.register_builtins
    seen = []

    def fake_builtins(reg):
        reg.register_impl(_mk_impl("builtin_op", "default.builtin", fn=lambda: "ok"))

    monkeypatch.setattr(builtin_ops, "register_builtins", fake_builtins)
    reg = OpRegistry()
    mgr = OpManager(reg)
    mgr.ensure_initialized()
    assert mgr._state.initialized is True
    assert "builtin_op" in reg.list_operators()
    # second call early return (same pid)
    mgr.ensure_initialized()
    assert len(reg.get_implementations("builtin_op")) == 1


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


def test_policy_parse_env_and_fingerprint(monkeypatch):
    pm = policy_mod.PolicyManager.get_instance()
    assert pm.get_policy_epoch() >= 0

    assert pm._parse_csv_set("") == set()
    assert pm._parse_csv_set("A, B,,C") == {"A", "B", "C"}
    assert pm._parse_per_op("") == {}
    parsed = pm._parse_per_op("op1=a|b|; bad; op2=vendor:cu")
    assert parsed == {"op1": ["a", "b"], "op2": ["vendor:cu"]}

    monkeypatch.setenv("TE_FL_PREFER", "bogus")
    monkeypatch.delenv("TE_FL_PREFER_VENDOR", raising=False)
    p = pm._policy_from_env()
    assert p.prefer == policy_mod.PREFER_DEFAULT

    monkeypatch.setenv("TE_FL_PREFER", "reference")
    monkeypatch.setenv("TE_FL_STRICT", "1")
    monkeypatch.setenv("TE_FL_DENY_VENDORS", "HYGON, MetaX")
    monkeypatch.setenv("TE_FL_ALLOW_VENDORS", "CUDA")
    monkeypatch.setenv("TE_FL_PER_OP", "op=a|b")
    p2 = pm._policy_from_env()
    assert p2.prefer == policy_mod.PREFER_REFERENCE
    assert p2.strict is True
    assert p2.deny_vendors == frozenset({"HYGON", "MetaX"})
    assert p2.allow_vendors == frozenset({"CUDA"})
    assert p2.get_per_op_order("op") == ["a", "b"]
    assert p2.get_per_op_order("nope") is None
    assert p2.per_op_order_dict == {"op": ["a", "b"]}
    assert p2.is_vendor_allowed("CUDA") is True
    assert p2.is_vendor_allowed("HYGON") is False
    assert p2.get_default_order() == ["reference", "flagos", "vendor"]
    assert "per=op=a|b" in p2.fingerprint()
    assert p2.fingerprint().count("allow=CUDA") == 1

    # legacy TE_FL_PREFER_VENDOR=1 / 0
    monkeypatch.delenv("TE_FL_PREFER", raising=False)
    monkeypatch.setenv("TE_FL_PREFER_VENDOR", "1")
    assert pm._policy_from_env().prefer == policy_mod.PREFER_VENDOR
    monkeypatch.setenv("TE_FL_PREFER_VENDOR", "0")
    assert pm._policy_from_env().prefer == policy_mod.PREFER_DEFAULT
    # no env vars -> default flagos
    monkeypatch.delenv("TE_FL_PREFER_VENDOR", raising=False)
    monkeypatch.delenv("TE_FL_STRICT", raising=False)
    monkeypatch.delenv("TE_FL_DENY_VENDORS", raising=False)
    monkeypatch.delenv("TE_FL_ALLOW_VENDORS", raising=False)
    monkeypatch.delenv("TE_FL_PER_OP", raising=False)
    p3 = pm._policy_from_env()
    assert p3.prefer == policy_mod.PREFER_DEFAULT and p3.strict is False
    assert p3.deny_vendors == frozenset() and p3.allow_vendors is None


def test_policy_context_managers_and_global(monkeypatch):
    old = policy_mod.get_policy()
    try:
        sp = SelectionPolicy.from_dict(prefer="vendor")
        policy_mod.set_global_policy(sp)
        assert policy_mod.get_policy().prefer == "vendor"
        assert SelectionPolicy.from_dict(prefer="reference").prefer == "reference"
        with pytest.raises(ValueError, match="Invalid prefer value"):
            SelectionPolicy(prefer="invalid")

        with policy_mod.policy_context(SelectionPolicy(strict=True)):
            assert policy_mod.get_policy().strict is True
        assert policy_mod.get_policy().strict is False

        with policy_mod.with_strict_mode():
            assert policy_mod.get_policy().strict is True
        with policy_mod.with_preference("reference"):
            assert policy_mod.get_policy().prefer == "reference"
        with policy_mod.with_allowed_vendors("CUDA", "HYGON"):
            pol = policy_mod.get_policy()
            assert pol.allow_vendors == frozenset({"CUDA", "HYGON"})
        with policy_mod.with_denied_vendors("X", "Y"):
            pol = policy_mod.get_policy()
            assert pol.deny_vendors == frozenset({"X", "Y"})

        e = policy_mod.get_policy_epoch()
        assert policy_mod.bump_policy_epoch() == e + 1
        assert policy_mod.get_policy_epoch() == e + 1
    finally:
        policy_mod.set_global_policy(old)


# ---------------------------------------------------------------------------
# logger_manager
# ---------------------------------------------------------------------------


def test_logger_and_logger_manager(monkeypatch):
    mgr = logger_manager.LoggerManager.get_instance()
    assert logger_manager.LoggerManager.get_instance() is mgr
    old_logger = mgr._global_logger
    try:
        mgr._global_logger = None
        monkeypatch.setenv("TEFL_LOG_LEVEL", "DEBUG")
        log = mgr.get_logger()
        assert log is mgr.get_logger()
        assert isinstance(log, logger_manager.Logger)
        log.debug("d")
        log.info("i")
        log.warning("w")
        log.error("e")
        log.critical("c")
        log.info_once("once-msg")
        log.info_once("once-msg")
        log.warning_once("once-warn")
        log.error_once("once-err")
        log.debug_once("once-debug")
        assert "once-msg" in log._printed_once

        mgr.print_once("p-once")
        mgr.print_once("p-once")
        mgr.debug_print_once("fn", "Backend", 1, 2, k=1)
        mgr.debug_print_once("fn", "Backend", 1)

        # module-level get_logger / print_once wrappers
        gl = logger_manager.get_logger()
        assert gl is mgr.get_logger()
        logger_manager.print_once("mod-once")
        logger_manager.debug_print_once("fn2")
    finally:
        mgr.reset()
        mgr._global_logger = old_logger


# ---------------------------------------------------------------------------
# builtin_ops
# ---------------------------------------------------------------------------


def test_builtin_ops_registers_flagos_and_reference(monkeypatch):
    reg = OpRegistry()
    docs = []
    reg.register_impl = lambda impl: docs.append(impl.impl_id)  # not used; registry needs real
    # use a fresh registry and monkeypatch vendor registrars to failing? Real registrars
    # are pure Python and fast; run the real registration path.
    reg = OpRegistry()
    builtin_ops.register_builtins(reg)
    ops = reg.list_operators()
    # default.flagos + reference.torch always registered
    impl_ids = {i.impl_id for impls in reg.snapshot().impls_by_op.values() for i in impls}
    assert "default.flagos" in impl_ids
    assert "reference.torch" in impl_ids
    assert "rmsnorm_fwd" in ops


# ---------------------------------------------------------------------------
# triton_dispatch
# ---------------------------------------------------------------------------


def test_triton_dispatch_manifest_and_install_status():
    assert td_manifest.TARGET_MODULES == frozenset(td_manifest.TARGET_APIS)
    assert (
        td_manifest.TARGET_OPS[
            ("transformer_engine.pytorch.triton.pad", "pad_columnwise_scale_inv")
        ]
        == "triton_pad_columnwise_scale_inv"
    )
    assert (
        "check_deterministic"
        in td_manifest.EXCLUDED_PUBLIC_FUNCTIONS["transformer_engine.pytorch.triton.mhc"]
    )
    from transformer_engine.plugin.core.triton_dispatch import is_installed, install

    # hook installed during plugin.core import
    assert is_installed() is True


def test_triton_dispatch_entry_make_entry_and_registration(monkeypatch):
    reg = OpRegistry()
    mgr = OpManager(reg)
    monkeypatch.setattr(OpManager, "ensure_initialized", lambda self: None)
    monkeypatch.setattr(td_entry, "get_default_manager", lambda: mgr)

    # clean native state (restore afterwards)
    old_natives = dict(td_entry._native_functions)
    old_fast = dict(td_entry._fast_path)
    old_gen = td_entry._native_generation
    try:
        td_entry._native_functions.clear()
        td_entry._fast_path.clear()

        def native_fn(x):
            return ("native", x)

        natives = {"triton_test_op": native_fn}
        td_entry.remember_natives(natives)
        # duplicate remember rejected
        with pytest.raises(RuntimeError, match="already captured"):
            td_entry.remember_natives(natives)
        assert td_entry.captured_natives()["triton_test_op"] is native_fn

        td_entry.ensure_native_registered(mgr)
        assert "te.native" in [i.impl_id for i in reg.get_implementations("triton_test_op")]
        # re-running registration is idempotent
        td_entry.ensure_native_registered(mgr)
        assert len(reg.get_implementations("triton_test_op")) == 1

        # entry dispatches to registered native via manager.resolve
        entry = td_entry.make_entry("triton_test_op", native_fn)
        assert entry.__name__ == "native_fn"
        assert entry(5) == ("native", 5)
        # second call hits fast path cache
        assert entry(6) == ("native", 6)

        # a higher-priority vendor impl registered later takes over
        reg.register_impl(
            OpImpl(
                op_name="triton_test_op",
                impl_id="vendor.fake",
                kind=BackendImplKind.VENDOR,
                fn=lambda x: ("vendor", x),
                vendor="FAKE",
                priority=300,
            )
        )
        old = policy_mod.get_policy()
        try:
            policy_mod.set_global_policy(SelectionPolicy(prefer="vendor"))
            assert entry(7) == ("vendor", 7)
        finally:
            policy_mod.set_global_policy(old)

        # forget_natives rolls back
        td_entry.forget_natives(natives)
        assert "triton_test_op" not in td_entry.captured_natives()
        with pytest.raises(RuntimeError, match="Cannot roll back"):
            td_entry.forget_natives(natives)
    finally:
        td_entry._native_functions.clear()
        td_entry._native_functions.update(old_natives)
        td_entry._fast_path.clear()
        td_entry._fast_path.update(old_fast)
        td_entry._native_generation = old_gen


def test_triton_dispatch_entry_errors():
    with pytest.raises(RuntimeError, match="Cannot roll back"):
        td_entry.forget_natives({"never:op": lambda: None})
    # reset_after_fork clears fast path bookkeeping
    td_entry._fast_path["x"] = (1,)
    td_entry._reset_after_fork()
    assert td_entry._fast_path == {}


def test_triton_dispatch_hook_build_replacements_and_finder():
    # fake module matching a manifest entry: pad
    mod_name = "transformer_engine.pytorch.triton.pad"
    fake_mod = types.ModuleType(mod_name)

    def pad_columnwise_scale_inv(x):
        return x

    pad_columnwise_scale_inv.__module__ = mod_name
    fake_mod.pad_columnwise_scale_inv = pad_columnwise_scale_inv
    # private helper & imported names ignored
    fake_mod._helper = lambda: None
    fake_mod.imported = td_entry.remember_natives

    repls = td_hook._build_replacements(fake_mod)
    assert len(repls) == 1
    api_name, op_name, native, entry = repls[0]
    assert api_name == "pad_columnwise_scale_inv"
    assert op_name == "triton_pad_columnwise_scale_inv"
    assert native is pad_columnwise_scale_inv
    assert callable(entry)

    # unexpected public function -> ImportError
    def rogue(x):
        return x

    rogue.__module__ = mod_name
    fake_mod.rogue = rogue
    with pytest.raises(ImportError, match="manifest mismatch"):
        td_hook._build_replacements(fake_mod)
    del fake_mod.rogue
    # missing expected function -> ImportError
    del fake_mod.pad_columnwise_scale_inv
    with pytest.raises(ImportError, match="manifest mismatch"):
        td_hook._build_replacements(fake_mod)

    # finder skips non-target modules
    finder = td_hook.TritonDispatchFinder()
    assert finder.find_spec("some.other.module") is None
    # reload rejected for target module
    with pytest.raises(ImportError, match="Reload is not supported"):
        finder.find_spec(mod_name, target=types.ModuleType(mod_name))

    # _public_module_functions picks only public functions defined in module
    m2 = types.ModuleType("m2")

    def pub():
        return None

    def priv():
        return None

    pub.__module__ = "m2"
    priv.__module__ = "m2"
    m2.pub = pub
    m2._priv = priv
    m2.ext = (
        lambda: None
    )  # lambda has __module__ == m2 actually; exclude by name? lambdas defined here have __module__ "m2" too
    assert "_priv" not in td_hook._public_module_functions(m2)
    assert "pub" in td_hook._public_module_functions(m2)


def test_triton_dispatch_loader_wrapping(monkeypatch):
    # Loader __getattr__ delegation
    class _Inner:
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.loaded = True

        def extra_attr(self):
            return "extra"

    # Stub build_replacements for the loader test so a synthetic dummy module
    # (not in the manifest) does not raise KeyError
    monkeypatch.setattr(td_hook, "_build_replacements", lambda module: [])
    monkeypatch.setattr(td_hook, "remember_natives", lambda natives: None)
    monkeypatch.setattr(td_hook, "ensure_native_registered", lambda manager: None)
    loader = td_hook.TritonDispatchLoader(_Inner())
    assert loader.create_module(None) is None
    assert loader.extra_attr() == "extra"
    mod = types.ModuleType("dummy_mod")
    loader.exec_module(mod)
    assert mod.loaded is True
    assert getattr(mod, td_hook._PROCESSED_MARKER) is True

    # wrapper without create_module / exec_module
    class _NoCreate:
        def exec_module(self, module):
            module.loaded = True

        def get_extra_info(self, *a):
            return ("info",)

    loader2 = td_hook.TritonDispatchLoader(_NoCreate())
    assert loader2.create_module(None) is None
    assert loader2.extra_attr if False else loader2.get_extra_info("x") == ("info",)

    class _NoExec:
        def create_module(self, spec):
            return None

    loader3 = td_hook.TritonDispatchLoader(_NoExec())
    with pytest.raises(ImportError, match="no exec_module"):
        loader3.exec_module(types.ModuleType("x"))

    # exec_module on already processed module rejects reload
    processed = types.ModuleType("processed")
    setattr(processed, td_hook._PROCESSED_MARKER, True)
    with pytest.raises(ImportError, match="Reload is not supported"):
        loader.exec_module(processed)
