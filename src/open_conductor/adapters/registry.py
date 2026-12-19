from __future__ import annotations

import importlib
import importlib.metadata
import os
import re
from collections.abc import Mapping
from pathlib import Path

from open_conductor.adapters.builtins import BUILTIN_ADAPTER_FACTORIES
from open_conductor.adapters.optional_claude import ClaudeCliAdapter
from open_conductor.adapters.protocol import (
    AdapterCheckItem,
    AdapterDescriptor,
    AgentAdapter,
)
from open_conductor.contracts import (
    parse_adapter_plugin_manifest,
    parse_json_file,
    validate_public_hygiene,
)
from open_conductor.types import (
    AdapterHealthStatus,
    AdapterId,
    ContractError,
    LocalSlotBinding,
    OverlayConfig,
    SlotId,
)

ENTRY_POINT_GROUP = "open_conductor.adapters"
KNOWN_OPTIONAL_ADAPTER_IDS = frozenset({"claude-cli-v1"})

_ENTRY_POINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*$")


def _instantiate_plugin(target: object, entry_point: str) -> AgentAdapter:
    candidate = target
    if isinstance(candidate, type) or (
        not isinstance(candidate, AgentAdapter) and callable(candidate)
    ):
        try:
            candidate = candidate()
        except Exception as exc:
            raise ContractError(f"plugin {entry_point!r} factory failed: {exc}") from exc
    if isinstance(candidate, type) or not isinstance(candidate, AgentAdapter):
        raise ContractError(f"plugin {entry_point!r} did not produce a valid AgentAdapter")
    return candidate


class AdapterRegistry:
    def __init__(self) -> None:
        self._adapters: dict[AdapterId, AgentAdapter] = {}

    def register(self, adapter: AgentAdapter, *, replace: bool = False) -> AdapterDescriptor:
        """Register an AgentAdapter instance after validating protocol and BYOM hygiene."""
        if not isinstance(adapter, AgentAdapter):
            raise ContractError("adapter must satisfy the AgentAdapter protocol")
        descriptor = adapter.descriptor
        validate_public_hygiene(
            descriptor.to_dict(),
            field=f"adapter.{descriptor.adapter_id}",
        )
        adapter_id = descriptor.adapter_id
        if adapter_id in self._adapters and not replace:
            raise ContractError(f"adapter {adapter_id!r} is already registered")
        self._adapters[adapter_id] = adapter
        return descriptor

    def unregister(self, adapter_id: AdapterId | str) -> AgentAdapter:
        """Remove and return a registered adapter by identifier."""
        key = AdapterId(str(adapter_id))
        if key not in self._adapters:
            raise ContractError(f"unknown adapter {key!r}")
        return self._adapters.pop(key)

    def swap(self, target_id: AdapterId | str, replacement: AgentAdapter) -> AdapterDescriptor:
        """Atomically replace a registered adapter with another adapter or newer revision."""
        old_key = AdapterId(str(target_id))
        if old_key not in self._adapters:
            raise ContractError(f"cannot swap unknown adapter {old_key!r}")
        previous = self._adapters[old_key]
        if not isinstance(replacement, AgentAdapter):
            raise ContractError("replacement must satisfy the AgentAdapter protocol")
        new_id = replacement.descriptor.adapter_id
        if new_id == old_key:
            return self.register(replacement, replace=True)

        del self._adapters[old_key]
        try:
            return self.register(replacement, replace=False)
        except Exception:
            self._adapters[old_key] = previous
            raise

    def get(self, adapter_id: AdapterId | str) -> AgentAdapter:
        """Return a registered adapter by identifier or raise ContractError."""
        key = AdapterId(str(adapter_id))
        adapter = self._adapters.get(key)
        if adapter is None:
            raise ContractError(f"unknown adapter {key!r}")
        return adapter

    def has(self, adapter_id: AdapterId | str) -> bool:
        """Return whether an adapter identifier is currently registered."""
        return AdapterId(str(adapter_id)) in self._adapters

    def list_descriptors(self, *, include_optional: bool = True) -> tuple[AdapterDescriptor, ...]:
        """Return registered adapter descriptors sorted deterministically by adapter_id."""
        items = [
            adapter.descriptor
            for adapter in self._adapters.values()
            if include_optional or not adapter.descriptor.optional_separate
        ]
        items.sort(key=lambda desc: str(desc.adapter_id))
        return tuple(items)

    def load_plugin_ref(
        self,
        entry_point: str,
        *,
        expected_adapter_id: str | None = None,
        replace: bool = False,
    ) -> AdapterDescriptor:
        """Dynamically import and register an adapter from a 'module.path:attr' reference."""
        if _ENTRY_POINT_RE.fullmatch(entry_point) is None:
            raise ContractError(f"invalid plugin entry point {entry_point!r}")
        module_name, attr_name = entry_point.split(":", 1)
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ContractError(f"unable to import plugin module {module_name!r}: {exc}") from exc
        if not hasattr(module, attr_name):
            raise ContractError(f"plugin module {module_name!r} has no attribute {attr_name!r}")
        target: object = getattr(module, attr_name)
        adapter = _instantiate_plugin(target, entry_point)
        actual_id = str(adapter.descriptor.adapter_id)
        if expected_adapter_id is not None and actual_id != expected_adapter_id:
            raise ContractError(
                f"plugin {entry_point!r} registered adapter_id {actual_id!r}, "
                f"expected {expected_adapter_id!r}"
            )
        return self.register(adapter, replace=replace)

    def load_manifest_file(self, path: Path, *, replace: bool = False) -> AdapterDescriptor:
        """Validate a *.adapter.json manifest and dynamically load its declared plugin."""
        manifest = parse_adapter_plugin_manifest(parse_json_file(path))
        return self.load_plugin_ref(
            manifest.entry_point,
            expected_adapter_id=str(manifest.adapter_id),
            replace=replace,
        )

    def load_manifests_dir(
        self,
        directory: Path,
        *,
        include_optional: bool = False,
        replace: bool = False,
    ) -> tuple[AdapterDescriptor, ...]:
        """Load all *.adapter.json manifests within directory, rejecting symlink escapes."""
        if not directory.is_dir():
            raise ContractError(f"plugin directory does not exist: {directory}")
        base_dir = directory.resolve()
        loaded: list[AdapterDescriptor] = []
        for manifest_path in sorted(directory.glob("*.adapter.json")):
            resolved = manifest_path.resolve()
            if not resolved.is_relative_to(base_dir):
                raise ContractError(f"plugin manifest escapes directory: {manifest_path}")
            manifest = parse_adapter_plugin_manifest(parse_json_file(resolved))
            if manifest.optional_separate and not include_optional:
                continue
            descriptor = self.load_plugin_ref(
                manifest.entry_point,
                expected_adapter_id=str(manifest.adapter_id),
                replace=replace,
            )
            loaded.append(descriptor)
        return tuple(loaded)

    def load_entry_points(
        self,
        *,
        group: str = ENTRY_POINT_GROUP,
        include_optional: bool = False,
        replace: bool = False,
    ) -> tuple[AdapterDescriptor, ...]:
        """Discover and register installed adapter plugins from Python entry points."""
        loaded: list[AdapterDescriptor] = []
        discovered = importlib.metadata.entry_points(group=group)
        for ep in sorted(discovered, key=lambda item: item.name):
            ep_ref = ep.value
            try:
                target: object = ep.load()
            except Exception as exc:
                raise ContractError(f"entry point {ep.name!r} failed to load: {exc}") from exc
            adapter = _instantiate_plugin(target, ep_ref)
            descriptor = adapter.descriptor
            if descriptor.optional_separate and not include_optional:
                continue
            if self.has(descriptor.adapter_id) and not replace:
                continue
            loaded.append(self.register(adapter, replace=replace))
        return tuple(loaded)

    def resolve_for_binding(
        self,
        slot_id: SlotId,
        binding: LocalSlotBinding,
        *,
        load_plugins: bool = False,
    ) -> AgentAdapter:
        """Resolve and validate the adapter registered for an overlay slot binding."""
        if not self.has(binding.adapter) and load_plugins and binding.plugin_ref is not None:
            self.load_plugin_ref(
                binding.plugin_ref,
                expected_adapter_id=binding.adapter,
            )
        if not self.has(binding.adapter):
            if binding.adapter in KNOWN_OPTIONAL_ADAPTER_IDS:
                raise ContractError(
                    f"slot {slot_id!r}: optional adapter {binding.adapter!r} is not loaded"
                )
            raise ContractError(f"slot {slot_id!r}: unknown adapter {binding.adapter!r}")
        adapter = self.get(binding.adapter)
        adapter.validate_binding(slot_id, binding)
        return adapter

    def check_overlay(
        self,
        overlay: OverlayConfig,
        *,
        env: Mapping[str, str] | None = None,
        load_plugins: bool = False,
    ) -> tuple[AdapterCheckItem, ...]:
        """Inspect overlay slot readiness without exposing secret values."""
        effective_env = env if env is not None else os.environ
        items: list[AdapterCheckItem] = []
        for slot_id in sorted(overlay.slots.keys(), key=str):
            binding = overlay.slots[slot_id]
            if not binding.enabled:
                items.append(
                    AdapterCheckItem(
                        slot_id=slot_id,
                        adapter_id=binding.adapter,
                        enabled=False,
                        status=AdapterHealthStatus.DISABLED,
                        missing_env=(),
                        detail="slot disabled in overlay",
                    )
                )
                continue
            if not self.has(binding.adapter) and load_plugins and binding.plugin_ref is not None:
                try:
                    self.load_plugin_ref(
                        binding.plugin_ref,
                        expected_adapter_id=binding.adapter,
                    )
                except ContractError as exc:
                    items.append(
                        AdapterCheckItem(
                            slot_id=slot_id,
                            adapter_id=binding.adapter,
                            enabled=True,
                            status=AdapterHealthStatus.UNKNOWN_ADAPTER,
                            missing_env=(),
                            detail=str(exc),
                        )
                    )
                    continue
            if not self.has(binding.adapter):
                if binding.adapter in KNOWN_OPTIONAL_ADAPTER_IDS:
                    status = AdapterHealthStatus.OPTIONAL_UNLOADED
                    detail = f"optional adapter {binding.adapter!r} is not loaded"
                else:
                    status = AdapterHealthStatus.UNKNOWN_ADAPTER
                    detail = f"unknown adapter {binding.adapter!r}"
                items.append(
                    AdapterCheckItem(
                        slot_id=slot_id,
                        adapter_id=binding.adapter,
                        enabled=True,
                        status=status,
                        missing_env=(),
                        detail=detail,
                    )
                )
                continue
            adapter = self.get(binding.adapter)
            items.append(adapter.check_binding(slot_id, binding, env=effective_env))
        return tuple(items)

    def project_overlay_to_factoryd(
        self,
        overlay: OverlayConfig,
        *,
        env: Mapping[str, str] | None = None,
        load_plugins: bool = False,
    ) -> dict[str, dict[str, object]]:
        """Project enabled overlay bindings to strict factoryd {image, adapter} harness entries."""
        effective_env = env if env is not None else os.environ
        projected: dict[str, dict[str, object]] = {}
        for slot_id in sorted(overlay.slots.keys(), key=str):
            binding = overlay.slots[slot_id]
            if not binding.enabled:
                continue
            adapter = self.resolve_for_binding(slot_id, binding, load_plugins=load_plugins)
            runtime = adapter.resolve_runtime(slot_id, binding, env=effective_env)
            entry = runtime.to_factoryd_entry()
            existing = projected.get(runtime.harness_name)
            if existing is not None and existing != entry:
                raise ContractError(
                    f"conflicting factoryd harness definition for {runtime.harness_name!r}"
                )
            projected[runtime.harness_name] = entry
        return projected


def create_default_registry(
    *,
    include_optional: bool = False,
    discover_entry_points: bool = True,
    plugin_dir: Path | None = None,
) -> AdapterRegistry:
    """Create the default AdapterRegistry with built-ins and optional plugin discovery."""
    registry = AdapterRegistry()
    for factory in BUILTIN_ADAPTER_FACTORIES:
        registry.register(factory())
    if include_optional:
        registry.register(ClaudeCliAdapter())
    if discover_entry_points:
        registry.load_entry_points(include_optional=include_optional)
    if plugin_dir is not None:
        registry.load_manifests_dir(plugin_dir, include_optional=include_optional)
    return registry
