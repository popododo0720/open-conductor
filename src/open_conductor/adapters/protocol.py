from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from open_conductor.factory_adapter import (
    FactoryConversionResult,
    build_factory_agent_patch,
    convert_factory_records,
    project_factoryd_harnesses,
)
from open_conductor.types import (
    AdapterAuthMode,
    AdapterCapability,
    AdapterHealthStatus,
    AdapterId,
    ContractError,
    LocalSlotBinding,
    PolicyId,
    PolicyParamValue,
    SlotId,
    TaskKey,
    TrajectoryRecord,
)

_ENV_REF_EXTRACT_RE = re.compile(r"^\$\{([A-Z][A-Z0-9_]{1,63})\}$")


@dataclass(frozen=True, slots=True)
class AdapterDescriptor:
    adapter_id: AdapterId
    harness_family: str
    protocol_version: int
    auth_mode: AdapterAuthMode
    optional_separate: bool
    capabilities: tuple[AdapterCapability, ...]
    default_harness_name: str | None = None
    default_adapter_cmd: tuple[str, ...] = ()
    default_keeper_cmd: tuple[str, ...] = ()
    required_env_vars: tuple[str, ...] = ()
    description: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "adapter_id": str(self.adapter_id),
            "harness_family": self.harness_family,
            "protocol_version": self.protocol_version,
            "auth_mode": self.auth_mode.value,
            "optional_separate": self.optional_separate,
            "capabilities": [cap.value for cap in self.capabilities],
            "default_harness_name": self.default_harness_name or self.harness_family,
            "default_adapter_cmd": list(self.default_adapter_cmd),
            "default_keeper_cmd": list(self.default_keeper_cmd),
            "required_env_vars": list(self.required_env_vars),
            "description": self.description,
        }


@dataclass(frozen=True, slots=True)
class ResolvedSlotRuntime:
    slot_id: SlotId
    adapter_id: AdapterId
    harness_name: str
    endpoint_ref: str
    model_ref: str
    auth_mode: AdapterAuthMode
    credentials_present: bool
    factory_image: str | None
    factory_adapter: tuple[str, ...]
    factory_keeper: tuple[str, ...] = ()

    def to_factoryd_entry(self) -> dict[str, object]:
        if self.factory_image is None or not self.factory_image.strip():
            raise ContractError(
                f"slot {self.slot_id!r}: factory_image is required to export factoryd config"
            )
        if not self.factory_adapter:
            raise ContractError(
                f"slot {self.slot_id!r}: factory_adapter is required to export factoryd config"
            )
        raw_entry: dict[str, object] = {
            "image": self.factory_image,
            "adapter": list(self.factory_adapter),
        }
        if self.factory_keeper:
            raw_entry["keeper"] = list(self.factory_keeper)
        projected = project_factoryd_harnesses({self.harness_name: raw_entry})
        return projected[self.harness_name]


@dataclass(frozen=True, slots=True)
class AdapterCheckItem:
    slot_id: SlotId
    adapter_id: str
    enabled: bool
    status: AdapterHealthStatus
    missing_env: tuple[str, ...]
    detail: str


@runtime_checkable
class AgentAdapter(Protocol):
    @property
    def descriptor(self) -> AdapterDescriptor: ...

    def validate_binding(self, slot_id: SlotId, binding: LocalSlotBinding) -> None: ...

    def check_binding(
        self,
        slot_id: SlotId,
        binding: LocalSlotBinding,
        *,
        env: Mapping[str, str],
    ) -> AdapterCheckItem: ...

    def resolve_runtime(
        self,
        slot_id: SlotId,
        binding: LocalSlotBinding,
        *,
        env: Mapping[str, str],
    ) -> ResolvedSlotRuntime: ...

    def normalize_records(
        self,
        raw_records: Sequence[Mapping[str, object]],
        *,
        slot_id: SlotId,
        policy_id: PolicyId,
        task_key: TaskKey,
    ) -> FactoryConversionResult: ...

    def build_agent_patch(
        self,
        *,
        current_harness: str,
        target_harness: str,
        model: str,
        instructions: str | None = None,
    ) -> dict[str, object]: ...


def _collect_env_refs(
    binding: LocalSlotBinding,
    descriptor: AdapterDescriptor,
) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(name: str | None) -> None:
        if name is not None and name not in seen:
            seen.add(name)
            ordered.append(name)

    for value in (binding.endpoint_ref, binding.model_ref):
        match = _ENV_REF_EXTRACT_RE.fullmatch(value)
        if match is not None:
            _add(match.group(1))
    _add(binding.api_key_env)
    for env_name in descriptor.required_env_vars:
        _add(env_name)
    return tuple(ordered)


class BaseHarnessAdapter:
    def __init__(self, descriptor: AdapterDescriptor) -> None:
        self._descriptor = descriptor

    @property
    def descriptor(self) -> AdapterDescriptor:
        return self._descriptor

    def validate_binding(self, slot_id: SlotId, binding: LocalSlotBinding) -> None:
        expected_id = str(self._descriptor.adapter_id)
        if binding.adapter != expected_id:
            raise ContractError(
                f"slot {slot_id!r}: binding adapter {binding.adapter!r} "
                f"does not match {expected_id!r}"
            )
        if binding.factory_adapter:
            for idx, arg in enumerate(binding.factory_adapter):
                if "\x00" in arg:
                    raise ContractError(
                        f"slot {slot_id!r}: factory_adapter[{idx}] contains NUL byte"
                    )
            if not binding.factory_adapter[0].strip():
                raise ContractError(
                    f"slot {slot_id!r}: factory_adapter[0] must be non-empty"
                )
        if binding.factory_keeper:
            for idx, arg in enumerate(binding.factory_keeper):
                if "\x00" in arg:
                    raise ContractError(
                        f"slot {slot_id!r}: factory_keeper[{idx}] contains NUL byte"
                    )
            if not binding.factory_keeper[0].strip():
                raise ContractError(
                    f"slot {slot_id!r}: factory_keeper[0] must be non-empty"
                )

    def check_binding(
        self,
        slot_id: SlotId,
        binding: LocalSlotBinding,
        *,
        env: Mapping[str, str],
    ) -> AdapterCheckItem:
        adapter_id = str(self._descriptor.adapter_id)
        if not binding.enabled:
            return AdapterCheckItem(
                slot_id=slot_id,
                adapter_id=adapter_id,
                enabled=False,
                status=AdapterHealthStatus.DISABLED,
                missing_env=(),
                detail="slot disabled in overlay",
            )
        self.validate_binding(slot_id, binding)
        required_envs = _collect_env_refs(binding, self._descriptor)
        missing = tuple(name for name in required_envs if not env.get(name, "").strip())
        if missing:
            return AdapterCheckItem(
                slot_id=slot_id,
                adapter_id=adapter_id,
                enabled=True,
                status=AdapterHealthStatus.MISSING_ENV,
                missing_env=missing,
                detail=f"missing environment variables: {', '.join(missing)}",
            )
        return AdapterCheckItem(
            slot_id=slot_id,
            adapter_id=adapter_id,
            enabled=True,
            status=AdapterHealthStatus.READY,
            missing_env=(),
            detail="binding and required environment references are present",
        )

    def resolve_runtime(
        self,
        slot_id: SlotId,
        binding: LocalSlotBinding,
        *,
        env: Mapping[str, str],
    ) -> ResolvedSlotRuntime:
        self.validate_binding(slot_id, binding)
        required_envs = _collect_env_refs(binding, self._descriptor)
        credentials_present = all(bool(env.get(name, "").strip()) for name in required_envs)
        harness_name = (
            binding.harness_name
            or self._descriptor.default_harness_name
            or self._descriptor.harness_family
        )
        factory_adapter = binding.factory_adapter or self._descriptor.default_adapter_cmd
        factory_keeper = binding.factory_keeper or self._descriptor.default_keeper_cmd
        return ResolvedSlotRuntime(
            slot_id=slot_id,
            adapter_id=self._descriptor.adapter_id,
            harness_name=harness_name,
            endpoint_ref=binding.endpoint_ref,
            model_ref=binding.model_ref,
            auth_mode=self._descriptor.auth_mode,
            credentials_present=credentials_present,
            factory_image=binding.factory_image,
            factory_adapter=factory_adapter,
            factory_keeper=factory_keeper,
        )

    def normalize_records(
        self,
        raw_records: Sequence[Mapping[str, object]],
        *,
        slot_id: SlotId,
        policy_id: PolicyId,
        task_key: TaskKey,
        existing_records: Sequence[TrajectoryRecord] = (),
        policy_params: Mapping[str, PolicyParamValue] | None = None,
    ) -> FactoryConversionResult:
        return convert_factory_records(
            raw_records,
            slot_id=slot_id,
            policy_id=policy_id,
            task_key=task_key,
            existing_records=existing_records,
            policy_params=policy_params,
        )

    def build_agent_patch(
        self,
        *,
        current_harness: str,
        target_harness: str,
        model: str,
        instructions: str | None = None,
    ) -> dict[str, object]:
        return build_factory_agent_patch(
            current_harness=current_harness,
            target_harness=target_harness,
            model=model,
            instructions=instructions,
        )
