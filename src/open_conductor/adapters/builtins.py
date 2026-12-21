from __future__ import annotations

from collections.abc import Callable

from open_conductor.adapters.protocol import AdapterDescriptor, AgentAdapter, BaseHarnessAdapter
from open_conductor.types import (
    AdapterAuthMode,
    AdapterCapability,
    AdapterId,
    ContractError,
    LocalSlotBinding,
    SlotId,
)

_FACTORY_PLUGIN_BIN = "/opt/factory-harness/plugin"

_CLI_CORE_CAPABILITIES = (
    AdapterCapability.STREAMING,
    AdapterCapability.SESSION_RESUME,
    AdapterCapability.MODEL_HOTSWAP,
    AdapterCapability.TOOL_CALLS,
    AdapterCapability.REASONING,
)


class CodexCliAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("codex-cli-v1"),
                harness_family="codex",
                protocol_version=1,
                auth_mode=AdapterAuthMode.OAUTH_SUBSCRIPTION,
                optional_separate=False,
                capabilities=_CLI_CORE_CAPABILITIES,
                default_harness_name="codex",
                default_adapter_cmd=(_FACTORY_PLUGIN_BIN, "run", "codex-cli-v1"),
                default_keeper_cmd=(_FACTORY_PLUGIN_BIN, "keeper", "codex-cli-v1"),
                description="Protocol 1 adapter for Codex CLI subscription sessions.",
            )
        )


class AntigravityCliAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("antigravity-cli-v1"),
                harness_family="antigravity",
                protocol_version=1,
                auth_mode=AdapterAuthMode.OAUTH_SUBSCRIPTION,
                optional_separate=False,
                capabilities=_CLI_CORE_CAPABILITIES,
                default_harness_name="agy",
                default_adapter_cmd=(_FACTORY_PLUGIN_BIN, "run", "antigravity-cli-v1"),
                default_keeper_cmd=(_FACTORY_PLUGIN_BIN, "keeper", "antigravity-cli-v1"),
                description="Protocol 1 adapter for Antigravity CLI subscription sessions.",
            )
        )


class OpenCodeCliAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("opencode-cli-v1"),
                harness_family="opencode",
                protocol_version=1,
                auth_mode=AdapterAuthMode.API_KEY,
                optional_separate=False,
                capabilities=_CLI_CORE_CAPABILITIES,
                default_harness_name="omo",
                default_adapter_cmd=(_FACTORY_PLUGIN_BIN, "run", "opencode-cli-v1"),
                default_keeper_cmd=(_FACTORY_PLUGIN_BIN, "keeper", "opencode-cli-v1"),
                description="Protocol 1 adapter for OpenCode CLI sessions.",
            )
        )


class OmpCliAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("omp-cli-v1"),
                harness_family="omp",
                protocol_version=1,
                auth_mode=AdapterAuthMode.API_KEY,
                optional_separate=False,
                capabilities=(*_CLI_CORE_CAPABILITIES, AdapterCapability.OPENAI_COMPAT),
                default_harness_name="omp",
                default_adapter_cmd=(_FACTORY_PLUGIN_BIN, "run", "omp-cli-v1"),
                default_keeper_cmd=(_FACTORY_PLUGIN_BIN, "keeper", "omp-cli-v1"),
                description="Protocol 1 adapter for OMP CLI sessions.",
            )
        )


class PiSdkAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("pi-sdk-v1"),
                harness_family="pi",
                protocol_version=1,
                auth_mode=AdapterAuthMode.OPENAI_COMPAT,
                optional_separate=False,
                capabilities=(
                    *_CLI_CORE_CAPABILITIES,
                    AdapterCapability.BLOB_ATTACHMENTS,
                    AdapterCapability.OPENAI_COMPAT,
                ),
                default_harness_name="pi",
                default_adapter_cmd=(_FACTORY_PLUGIN_BIN, "run", "pi-sdk-v1"),
                default_keeper_cmd=(_FACTORY_PLUGIN_BIN, "keeper", "pi-sdk-v1"),
                description="Protocol 1 SDK adapter for Pi with OpenAI-compatible backends.",
            )
        )

    def validate_binding(self, slot_id: SlotId, binding: LocalSlotBinding) -> None:
        super().validate_binding(slot_id, binding)
        if "provider_prefix" in binding.options:
            raw_prefix = binding.options["provider_prefix"]
            if not isinstance(raw_prefix, str) or not raw_prefix.strip() or "\x00" in raw_prefix:
                raise ContractError(
                    f"slot {slot_id!r}: options.provider_prefix must be a non-empty string"
                )


class HttpChatAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("http-chat-v1"),
                harness_family="http",
                protocol_version=1,
                auth_mode=AdapterAuthMode.API_KEY,
                optional_separate=False,
                capabilities=(
                    AdapterCapability.STREAMING,
                    AdapterCapability.MODEL_HOTSWAP,
                    AdapterCapability.TOOL_CALLS,
                ),
                description="Generic HTTP chat completion adapter for remote abstract slots.",
            )
        )


class LocalProcessAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("local-process-v1"),
                harness_family="local",
                protocol_version=1,
                auth_mode=AdapterAuthMode.LOCAL_PROCESS,
                optional_separate=False,
                capabilities=(
                    AdapterCapability.STREAMING,
                    AdapterCapability.TOOL_CALLS,
                    AdapterCapability.OPENAI_COMPAT,
                ),
                description="Generic local process adapter for self-hosted inference slots.",
            )
        )


BUILTIN_ADAPTER_FACTORIES: tuple[Callable[[], AgentAdapter], ...] = (
    CodexCliAdapter,
    AntigravityCliAdapter,
    OpenCodeCliAdapter,
    OmpCliAdapter,
    PiSdkAdapter,
    HttpChatAdapter,
    LocalProcessAdapter,
)
