from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

from open_conductor.adapters import (
    AdapterDescriptor,
    AdapterRegistry,
    BaseHarnessAdapter,
    create_default_registry,
)
from open_conductor.adapters.optional_claude import ClaudeCliAdapter
from open_conductor.contracts import parse_json_file, parse_overlay_config
from open_conductor.types import (
    AdapterAuthMode,
    AdapterCapability,
    AdapterHealthStatus,
    AdapterId,
    ContractError,
    LocalSlotBinding,
    OverlayConfig,
    SlotId,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _CustomSwapAdapter(BaseHarnessAdapter):
    def __init__(self, adapter_id: str = "custom-next-v2") -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId(adapter_id),
                harness_family="custom",
                protocol_version=1,
                auth_mode=AdapterAuthMode.API_KEY,
                optional_separate=False,
                capabilities=(
                    AdapterCapability.STREAMING,
                    AdapterCapability.TOOL_CALLS,
                ),
                default_adapter_cmd=("/harness/custom/adapter",),
                description="Drop-in replacement adapter for swap verification.",
            )
        )


class _BrokenDescriptorAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        bad_ip = ".".join(("192", "168", "1", "20"))
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("broken-hygiene-v1"),
                harness_family="custom",
                protocol_version=1,
                auth_mode=AdapterAuthMode.API_KEY,
                optional_separate=False,
                capabilities=(AdapterCapability.STREAMING,),
                description=f"Unsafe endpoint {bad_ip}",
            )
        )


class TestAdapters(unittest.TestCase):
    def test_default_registry_excludes_optional_claude(self) -> None:
        default_reg = create_default_registry(discover_entry_points=False)
        ids = {str(desc.adapter_id) for desc in default_reg.list_descriptors()}
        self.assertEqual(
            ids,
            {
                "antigravity-cli-v1",
                "codex-cli-v1",
                "http-chat-v1",
                "local-process-v1",
                "omp-cli-v1",
                "opencode-cli-v1",
                "pi-sdk-v1",
            },
        )
        self.assertFalse(default_reg.has("claude-cli-v1"))

        with_opt = create_default_registry(include_optional=True, discover_entry_points=False)
        self.assertTrue(with_opt.has("claude-cli-v1"))
        claude_desc = with_opt.get("claude-cli-v1").descriptor
        self.assertTrue(claude_desc.optional_separate)
        self.assertEqual(claude_desc.harness_family, "claude")

        only_default = with_opt.list_descriptors(include_optional=False)
        self.assertNotIn("claude-cli-v1", {str(d.adapter_id) for d in only_default})

    def test_register_replace_and_atomic_swap(self) -> None:
        reg = create_default_registry(discover_entry_points=False)
        with self.assertRaises(ContractError):
            reg.register(_CustomSwapAdapter("codex-cli-v1"))

        replaced = reg.register(_CustomSwapAdapter("codex-cli-v1"), replace=True)
        self.assertEqual(replaced.harness_family, "custom")

        swapped = reg.swap("codex-cli-v1", _CustomSwapAdapter("codex-cli-v2"))
        self.assertEqual(str(swapped.adapter_id), "codex-cli-v2")
        self.assertFalse(reg.has("codex-cli-v1"))
        self.assertTrue(reg.has("codex-cli-v2"))

        with self.assertRaises(ContractError):
            reg.swap("codex-cli-v2", _BrokenDescriptorAdapter())
        self.assertTrue(reg.has("codex-cli-v2"))
        self.assertFalse(reg.has("broken-hygiene-v1"))

    def test_dynamic_plugin_loading_manifests_and_symlink_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "plugins"
            plugin_dir.mkdir()
            outside_dir = Path(tmpdir) / "outside"
            outside_dir.mkdir()

            module_name = "oc_test_dropin_plugin_mod"
            module_file = plugin_dir / f"{module_name}.py"
            module_file.write_text(
                "\n".join(
                    [
                        "from __future__ import annotations",
                        "from open_conductor.adapters import (",
                        "    AdapterDescriptor,",
                        "    BaseHarnessAdapter,",
                        ")",
                        "from open_conductor.types import (",
                        "    AdapterAuthMode,",
                        "    AdapterCapability,",
                        "    AdapterId,",
                        ")",
                        "def build_plugin() -> BaseHarnessAdapter:",
                        "    return BaseHarnessAdapter(",
                        "        AdapterDescriptor(",
                        "            adapter_id=AdapterId('dropin-cli-v1'),",
                        "            harness_family='dropin',",
                        "            protocol_version=1,",
                        "            auth_mode=AdapterAuthMode.API_KEY,",
                        "            optional_separate=False,",
                        "            capabilities=(AdapterCapability.STREAMING,),",
                        "            default_adapter_cmd=('/harness/dropin/adapter',),",
                        "            description='External drop-in test plugin.',",
                        "        )",
                        "    )",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            manifest_payload = {
                "schema_version": "1.0",
                "adapter_id": "dropin-cli-v1",
                "harness_family": "dropin",
                "protocol_version": 1,
                "auth_mode": "api_key",
                "optional_separate": False,
                "capabilities": ["streaming"],
                "entry_point": f"{module_name}:build_plugin",
                "default_adapter_cmd": ["/harness/dropin/adapter"],
            }
            manifest_path = plugin_dir / "dropin.adapter.json"
            manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")

            bad_manifest = dict(manifest_payload)
            bad_manifest["adapter_id"] = "wrong-id-v1"
            bad_path = plugin_dir / "mismatch.adapter.json"
            bad_path.write_text(json.dumps(bad_manifest), encoding="utf-8")

            sys.path.insert(0, str(plugin_dir))
            try:
                reg = AdapterRegistry()
                loaded = reg.load_manifest_file(manifest_path)
                self.assertEqual(str(loaded.adapter_id), "dropin-cli-v1")

                with self.assertRaises(ContractError):
                    AdapterRegistry().load_manifest_file(bad_path)

                bad_path.unlink()
                opt_manifest = dict(manifest_payload)
                opt_manifest["adapter_id"] = "claude-cli-v1"
                opt_manifest["harness_family"] = "claude"
                opt_manifest["optional_separate"] = True
                opt_manifest["entry_point"] = (
                    "open_conductor.adapters.optional_claude:create_adapter"
                )
                (plugin_dir / "opt.adapter.json").write_text(
                    json.dumps(opt_manifest),
                    encoding="utf-8",
                )

                default_loaded = AdapterRegistry().load_manifests_dir(plugin_dir)
                self.assertEqual([str(d.adapter_id) for d in default_loaded], ["dropin-cli-v1"])

                all_loaded = AdapterRegistry().load_manifests_dir(
                    plugin_dir,
                    include_optional=True,
                )
                self.assertEqual(
                    {str(d.adapter_id) for d in all_loaded},
                    {"claude-cli-v1", "dropin-cli-v1"},
                )

                escaped = outside_dir / "evil.adapter.json"
                escaped.write_text(json.dumps(manifest_payload), encoding="utf-8")
                link_path = plugin_dir / "evil.adapter.json"
                os.symlink(escaped, link_path)
                with self.assertRaises(ContractError):
                    AdapterRegistry().load_manifests_dir(plugin_dir)
            finally:
                sys.path.remove(str(plugin_dir))
                sys.modules.pop(module_name, None)

    def test_load_entry_points_respects_optional_flag(self) -> None:
        fake_ep_active = importlib.metadata.EntryPoint(
            name="custom_next",
            value=f"{_CustomSwapAdapter.__module__}:{_CustomSwapAdapter.__qualname__}",
            group="open_conductor.adapters",
        )
        fake_ep_opt = importlib.metadata.EntryPoint(
            name="optional_claude",
            value="open_conductor.adapters.optional_claude:create_adapter",
            group="open_conductor.adapters",
        )
        with patch(
            "importlib.metadata.entry_points",
            return_value=[fake_ep_active, fake_ep_opt],
        ):
            reg_default = AdapterRegistry()
            loaded_default = reg_default.load_entry_points(include_optional=False)
            self.assertEqual([str(d.adapter_id) for d in loaded_default], ["custom-next-v2"])
            self.assertFalse(reg_default.has("claude-cli-v1"))

            reg_all = AdapterRegistry()
            loaded_all = reg_all.load_entry_points(include_optional=True)
            self.assertEqual(
                {str(d.adapter_id) for d in loaded_all},
                {"claude-cli-v1", "custom-next-v2"},
            )

    def test_multi_agent_overlay_check_and_factoryd_export(self) -> None:
        overlay_path = REPO_ROOT / "overlays" / "example" / "multi-agent.overlay.example.json"
        overlay = parse_overlay_config(parse_json_file(overlay_path))
        reg = create_default_registry(discover_entry_points=False)

        secret_sentinel = "sk-" + "z" * 24
        env = {
            "CONDUCTOR_CODEX_MODEL": "codex-slot-tier",
            "CONDUCTOR_AGY_MODEL": "agy-slot-tier",
            "CONDUCTOR_OMO_MODEL": "omo-slot-tier",
            "CONDUCTOR_PI_ENDPOINT": "https://api.example.com/v1",
            "CONDUCTOR_PI_MODEL": "provider/model-tier",
            "CONDUCTOR_PI_API_KEY": secret_sentinel,
        }
        items = reg.check_overlay(overlay, env=env)
        by_slot = {str(item.slot_id): item for item in items}
        self.assertEqual(by_slot["slot-codex"].status, AdapterHealthStatus.READY)
        self.assertEqual(by_slot["slot-antigravity"].status, AdapterHealthStatus.READY)
        self.assertEqual(by_slot["slot-opencode"].status, AdapterHealthStatus.READY)
        self.assertEqual(by_slot["slot-pi"].status, AdapterHealthStatus.READY)
        self.assertEqual(by_slot["slot-claude"].status, AdapterHealthStatus.DISABLED)
        self.assertFalse(by_slot["slot-claude"].enabled)
        serialized_items = json.dumps(
            [{"detail": item.detail, "missing": list(item.missing_env)} for item in items]
        )
        self.assertNotIn(secret_sentinel, serialized_items)

        harnesses = reg.project_overlay_to_factoryd(overlay, env=env)
        self.assertEqual(set(harnesses.keys()), {"codex", "agy", "omo", "pi"})
        for entry in harnesses.values():
            self.assertEqual(set(entry.keys()), {"image", "adapter", "keeper"})

        missing_env_items = reg.check_overlay(overlay, env={})
        missing_by_slot = {str(item.slot_id): item for item in missing_env_items}
        self.assertEqual(missing_by_slot["slot-pi"].status, AdapterHealthStatus.MISSING_ENV)
        self.assertEqual(
            missing_by_slot["slot-pi"].missing_env,
            ("CONDUCTOR_PI_ENDPOINT", "CONDUCTOR_PI_MODEL", "CONDUCTOR_PI_API_KEY"),
        )

        claude_enabled_binding = LocalSlotBinding(
            endpoint_ref="cli://claude",
            model_ref="${CONDUCTOR_CLAUDE_MODEL}",
            api_key_env=None,
            adapter="claude-cli-v1",
            enabled=True,
            plugin_ref="open_conductor.adapters.optional_claude:create_adapter",
            factory_image="ghcr.io/example/factory-harness-claude:v1",
        )
        enabled_overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="claude-on",
            slots=MappingProxyType({SlotId("slot-claude"): claude_enabled_binding}),
        )
        unloaded = reg.check_overlay(enabled_overlay, env={}, load_plugins=False)
        self.assertEqual(unloaded[0].status, AdapterHealthStatus.OPTIONAL_UNLOADED)
        with self.assertRaises(ContractError):
            reg.resolve_for_binding(
                SlotId("slot-claude"),
                claude_enabled_binding,
                load_plugins=False,
            )

        dynamic_reg = create_default_registry(discover_entry_points=False)
        loaded_items = dynamic_reg.check_overlay(
            enabled_overlay,
            env={"CONDUCTOR_CLAUDE_MODEL": "tier-c"},
            load_plugins=True,
        )
        self.assertEqual(loaded_items[0].status, AdapterHealthStatus.READY)
        exported_with_claude = dynamic_reg.project_overlay_to_factoryd(
            enabled_overlay,
            env={"CONDUCTOR_CLAUDE_MODEL": "tier-c"},
        )
        self.assertEqual(set(exported_with_claude.keys()), {"claude"})
        self.assertEqual(
            exported_with_claude["claude"]["adapter"],
            ["/opt/factory-harness/plugin", "run", "claude-cli-v1", "--include-optional"],
        )
        self.assertEqual(
            exported_with_claude["claude"]["keeper"],
            ["/opt/factory-harness/plugin", "keeper", "claude-cli-v1", "--include-optional"],
        )

    def test_factory_plugin_defaults_and_keeper_export(self) -> None:
        reg = create_default_registry(include_optional=True, discover_entry_points=False)
        expected = {
            "codex-cli-v1": ("codex", False),
            "antigravity-cli-v1": ("agy", False),
            "opencode-cli-v1": ("omo", False),
            "omp-cli-v1": ("omp", False),
            "pi-sdk-v1": ("pi", False),
            "claude-cli-v1": ("claude", True),
        }
        plugin_bin = "/opt/factory-harness/plugin"
        for adapter_id, (harness_name, is_opt) in expected.items():
            desc = reg.get(adapter_id).descriptor
            opt_flags = ("--include-optional",) if is_opt else ()
            self.assertEqual(desc.default_harness_name, harness_name)
            self.assertEqual(
                desc.default_adapter_cmd,
                (plugin_bin, "run", adapter_id, *opt_flags),
            )
            self.assertEqual(
                desc.default_keeper_cmd,
                (plugin_bin, "keeper", adapter_id, *opt_flags),
            )
            as_dict = desc.to_dict()
            self.assertEqual(as_dict["default_harness_name"], harness_name)
            self.assertEqual(
                as_dict["default_keeper_cmd"],
                [plugin_bin, "keeper", adapter_id, *opt_flags],
            )

        minimal_overlay = OverlayConfig(
            schema_version="1.0",
            overlay_id="minimal-defaults",
            slots=MappingProxyType(
                {
                    SlotId("slot-antigravity"): LocalSlotBinding(
                        endpoint_ref="cli://antigravity",
                        model_ref="${CONDUCTOR_AGY_MODEL}",
                        api_key_env=None,
                        adapter="antigravity-cli-v1",
                        factory_image="ghcr.io/example/factory-harness-cli:v1",
                    ),
                    SlotId("slot-opencode"): LocalSlotBinding(
                        endpoint_ref="cli://opencode",
                        model_ref="${CONDUCTOR_OMO_MODEL}",
                        api_key_env=None,
                        adapter="opencode-cli-v1",
                        factory_image="ghcr.io/example/factory-harness-cli:v1",
                    ),
                    SlotId("slot-omp"): LocalSlotBinding(
                        endpoint_ref="cli://omp",
                        model_ref="${CONDUCTOR_OMP_MODEL}",
                        api_key_env=None,
                        adapter="omp-cli-v1",
                        factory_image="ghcr.io/example/factory-harness-cli:v1",
                    ),
                }
            ),
        )
        exported = reg.project_overlay_to_factoryd(minimal_overlay, env={})
        self.assertEqual(set(exported.keys()), {"agy", "omo", "omp"})
        self.assertEqual(
            exported["agy"],
            {
                "image": "ghcr.io/example/factory-harness-cli:v1",
                "adapter": [plugin_bin, "run", "antigravity-cli-v1"],
                "keeper": [plugin_bin, "keeper", "antigravity-cli-v1"],
            },
        )
        self.assertEqual(
            exported["omo"],
            {
                "image": "ghcr.io/example/factory-harness-cli:v1",
                "adapter": [plugin_bin, "run", "opencode-cli-v1"],
                "keeper": [plugin_bin, "keeper", "opencode-cli-v1"],
            },
        )
        self.assertEqual(
            exported["omp"],
            {
                "image": "ghcr.io/example/factory-harness-cli:v1",
                "adapter": [plugin_bin, "run", "omp-cli-v1"],
                "keeper": [plugin_bin, "keeper", "omp-cli-v1"],
            },
        )

    def test_pi_adapter_validates_provider_prefix(self) -> None:
        reg = create_default_registry(discover_entry_points=False)
        bad_binding = LocalSlotBinding(
            endpoint_ref="${CONDUCTOR_PI_ENDPOINT}",
            model_ref="${CONDUCTOR_PI_MODEL}",
            api_key_env=None,
            adapter="pi-sdk-v1",
            options=MappingProxyType({"provider_prefix": "   "}),
        )
        with self.assertRaises(ContractError):
            reg.resolve_for_binding(SlotId("slot-pi"), bad_binding)

        self.assertEqual(
            ClaudeCliAdapter().descriptor.auth_mode,
            AdapterAuthMode.OAUTH_SUBSCRIPTION,
        )
