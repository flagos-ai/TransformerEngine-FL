# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""CPU contract regressions for MetaX Attention dual-layout compatibility.

Verifies that both `MetaxBackend.get_attention_backend` and `FlashAttentionMETAX`:
1. Remain backward-compatible with legacy `transformer_engine_metax` (MetaX TE <= 2.9)
   while emitting a deprecation warning.
2. Fall back seamlessly to TE-FL's native attention backend selector and FlashAttention
   wrapper when `transformer_engine_metax` is absent (MetaX TE >= 2.13).
3. Repeat K/V heads for GQA when `cp_comm_type="a2a"` and `num_kv_heads < cp_size`.
"""

import builtins
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from transformer_engine.plugin.core.backends.vendor.metax import flash_attention, metax


def _make_legacy_modules(utils_mod=None, backends_mod=None):
    """Build a minimal fake `transformer_engine_metax` package hierarchy."""
    root = ModuleType("transformer_engine_metax")
    pytorch_mod = ModuleType("transformer_engine_metax.pytorch")
    attn_mod = ModuleType("transformer_engine_metax.pytorch.attention")
    dpa_mod = ModuleType("transformer_engine_metax.pytorch.attention.dot_product_attention")

    root.pytorch = pytorch_mod
    pytorch_mod.attention = attn_mod
    attn_mod.dot_product_attention = dpa_mod

    modules = {
        "transformer_engine_metax": root,
        "transformer_engine_metax.pytorch": pytorch_mod,
        "transformer_engine_metax.pytorch.attention": attn_mod,
        "transformer_engine_metax.pytorch.attention.dot_product_attention": dpa_mod,
    }
    if utils_mod is not None:
        dpa_mod.utils = utils_mod
        modules["transformer_engine_metax.pytorch.attention.dot_product_attention.utils"] = (
            utils_mod
        )
    if backends_mod is not None:
        dpa_mod.backends = backends_mod
        modules["transformer_engine_metax.pytorch.attention.dot_product_attention.backends"] = (
            backends_mod
        )
    return modules


class _WarningCapture:
    def __init__(self):
        self.warnings = []

    def warning_once(self, message):
        self.warnings.append(message)


class MetaXAttentionCompatibility(unittest.TestCase):
    def _block_legacy_import(self):
        real_import = builtins.__import__

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "transformer_engine_metax" or name.startswith("transformer_engine_metax."):
                raise ModuleNotFoundError(f"No module named '{name}'")
            return real_import(name, globals, locals, fromlist, level)

        return guarded_import

    def test_get_attention_backend_legacy_warns_and_delegates(self):
        expected = (True, "2.6.3", False, None, False, [True, False, False])
        calls = []
        utils_mod = ModuleType(
            "transformer_engine_metax.pytorch.attention.dot_product_attention.utils"
        )
        utils_mod.get_attention_backend = lambda params: (calls.append(params), expected)[1]

        legacy_modules = _make_legacy_modules(utils_mod=utils_mod)
        capture = _WarningCapture()
        backend = metax.MetaxBackend()
        params = SimpleNamespace(tag="legacy-params")

        with patch.dict(sys.modules, legacy_modules), patch(
            "transformer_engine.plugin.core.logger_manager.get_logger", return_value=capture
        ):
            result = backend.get_attention_backend(params)

        self.assertEqual(result, expected)
        self.assertEqual(calls, [params])
        self.assertEqual(len(capture.warnings), 1)
        self.assertIn("transformer_engine_metax", capture.warnings[0])
        self.assertIn("deprecated", capture.warnings[0])

    def test_get_attention_backend_vanilla_uses_native_tefl(self):
        expected = (True, "2.6.3", False, None, False, [True, False, False])
        calls = []
        native_utils = ModuleType(
            "transformer_engine.pytorch.attention.dot_product_attention.utils"
        )
        native_utils.FlashAttentionUtils = SimpleNamespace(is_installed=True)
        native_utils._original_get_attention_backend = lambda params: (
            calls.append(params),
            expected,
        )[1]
        native_utils.get_attention_backend = lambda params: self.fail(
            "should call _original_get_attention_backend when present"
        )
        native_dpa = ModuleType("transformer_engine.pytorch.attention.dot_product_attention")
        native_dpa.utils = native_utils

        fake_modules = {
            "transformer_engine.pytorch.attention.dot_product_attention": native_dpa,
            "transformer_engine.pytorch.attention.dot_product_attention.utils": native_utils,
        }
        capture = _WarningCapture()
        backend = metax.MetaxBackend()
        params = SimpleNamespace(tag="vanilla-params")

        with patch.dict(sys.modules, fake_modules), patch(
            "builtins.__import__", side_effect=self._block_legacy_import()
        ), patch("transformer_engine.plugin.core.logger_manager.get_logger", return_value=capture):
            result = backend.get_attention_backend(params)

        self.assertEqual(result, expected)
        self.assertEqual(calls, [params])
        self.assertEqual(capture.warnings, [])

    def test_get_attention_backend_error_formats_attention_params(self):
        native_utils = ModuleType(
            "transformer_engine.pytorch.attention.dot_product_attention.utils"
        )
        native_utils.FlashAttentionUtils = SimpleNamespace(is_installed=True)

        def boom(params):
            raise ValueError("bad shape")

        native_utils._original_get_attention_backend = boom
        native_dpa = ModuleType("transformer_engine.pytorch.attention.dot_product_attention")
        native_dpa.utils = native_utils

        fake_modules = {
            "transformer_engine.pytorch.attention.dot_product_attention": native_dpa,
            "transformer_engine.pytorch.attention.dot_product_attention.utils": native_utils,
        }
        backend = metax.MetaxBackend()
        params = SimpleNamespace(tag="sentinel-params")

        with patch.dict(sys.modules, fake_modules), patch(
            "builtins.__import__", side_effect=self._block_legacy_import()
        ):
            with self.assertRaisesRegex(RuntimeError, "sentinel-params"):
                backend.get_attention_backend(params)

    def test_flash_attention_legacy_warns_and_instantiates(self):
        created = []

        class LegacyFA:
            def __init__(self, **kwargs):
                created.append(kwargs)

        backends_mod = ModuleType(
            "transformer_engine_metax.pytorch.attention.dot_product_attention.backends"
        )
        backends_mod.FlashAttention = LegacyFA
        legacy_modules = _make_legacy_modules(backends_mod=backends_mod)
        capture = _WarningCapture()

        fa = flash_attention.FlashAttentionMETAX(softmax_scale=0.125, layer_number=3)
        with patch.dict(sys.modules, legacy_modules), patch.object(
            flash_attention, "get_logger", return_value=capture
        ):
            fa._ensure_metax_flash_attn()

        self.assertIsInstance(fa._metax_flash_attn, LegacyFA)
        self.assertEqual(created[0]["softmax_scale"], 0.125)
        self.assertEqual(created[0]["layer_number"], 3)
        self.assertEqual(len(capture.warnings), 1)
        self.assertIn("deprecated", capture.warnings[0])

    def test_flash_attention_vanilla_uses_native_tefl(self):
        created = []

        class NativeFA:
            def __init__(self, **kwargs):
                created.append(kwargs)

        native_backends = ModuleType(
            "transformer_engine.pytorch.attention.dot_product_attention.backends"
        )
        native_backends.FlashAttention = NativeFA
        fake_modules = {
            "transformer_engine.pytorch.attention.dot_product_attention.backends": native_backends,
        }
        capture = _WarningCapture()

        fa = flash_attention.FlashAttentionMETAX(softmax_scale=0.0625, deterministic=True)
        with patch.dict(sys.modules, fake_modules), patch(
            "builtins.__import__", side_effect=self._block_legacy_import()
        ), patch.object(flash_attention, "get_logger", return_value=capture):
            fa._ensure_metax_flash_attn()

        self.assertIsInstance(fa._metax_flash_attn, NativeFA)
        self.assertEqual(created[0]["softmax_scale"], 0.0625)
        self.assertTrue(created[0]["deterministic"])
        self.assertEqual(capture.warnings, [])

    def test_forward_impl_repeats_kv_for_gqa_a2a_cp(self):
        recorded = {}

        def fake_impl(**kwargs):
            recorded["k_shape"] = tuple(kwargs["key_layer"].shape)
            recorded["v_shape"] = tuple(kwargs["value_layer"].shape)
            return (
                kwargs["query_layer"].sum()
                + kwargs["key_layer"].sum()
                + kwargs["value_layer"].sum()
            )

        fa = flash_attention.FlashAttentionMETAX(softmax_scale=0.125)
        fa._metax_flash_attn = fake_impl

        q = torch.randn(4, 1, 16, 8, requires_grad=True)
        k = torch.randn(4, 1, 2, 8, requires_grad=True)
        v = torch.randn(4, 1, 2, 8, requires_grad=True)
        dummy_group = object()

        with patch.object(flash_attention.dist, "get_world_size", return_value=4):
            out = fa._forward_impl(
                q,
                k,
                v,
                qkv_layout="sbhd_sbhd_sbhd",
                cp_group=dummy_group,
                cp_comm_type="a2a",
            )
            out.backward()

        self.assertEqual(recorded["k_shape"], (4, 1, 4, 8))
        self.assertEqual(recorded["v_shape"], (4, 1, 4, 8))
        # Each original KV head was repeated twice, so d(sum)/dk == 2 everywhere.
        self.assertTrue(torch.allclose(k.grad, torch.full_like(k, 2.0)))
        self.assertTrue(torch.allclose(v.grad, torch.full_like(v, 2.0)))

    def test_forward_impl_rejects_indivisible_gqa_a2a_cp(self):
        fa = flash_attention.FlashAttentionMETAX(softmax_scale=0.125)
        fa._metax_flash_attn = lambda **kwargs: kwargs["query_layer"]

        q = torch.randn(4, 1, 12, 8)
        k = torch.randn(4, 1, 3, 8)
        v = torch.randn(4, 1, 3, 8)

        with patch.object(flash_attention.dist, "get_world_size", return_value=4):
            with self.assertRaisesRegex(ValueError, "divisible by num_kv_heads"):
                fa._forward_impl(
                    q,
                    k,
                    v,
                    qkv_layout="sbhd_sbhd_sbhd",
                    cp_group=object(),
                    cp_comm_type="a2a",
                )

    def test_forward_impl_leaves_kv_unchanged_for_non_a2a_or_enough_heads(self):
        seen_k_shapes = []

        def fake_impl(**kwargs):
            seen_k_shapes.append(tuple(kwargs["key_layer"].shape))
            return kwargs["query_layer"]

        fa = flash_attention.FlashAttentionMETAX(softmax_scale=0.125)
        fa._metax_flash_attn = fake_impl

        q = torch.randn(4, 1, 16, 8)
        k2 = torch.randn(4, 1, 2, 8)
        v2 = torch.randn(4, 1, 2, 8)
        k4 = torch.randn(4, 1, 4, 8)
        v4 = torch.randn(4, 1, 4, 8)

        with patch.object(flash_attention.dist, "get_world_size", return_value=4):
            fa._forward_impl(
                q, k2, v2, qkv_layout="sbhd_sbhd_sbhd", cp_group=object(), cp_comm_type="p2p"
            )
            fa._forward_impl(
                q, k4, v4, qkv_layout="sbhd_sbhd_sbhd", cp_group=object(), cp_comm_type="a2a"
            )

        self.assertEqual(seen_k_shapes, [(4, 1, 2, 8), (4, 1, 4, 8)])


if __name__ == "__main__":
    unittest.main()
