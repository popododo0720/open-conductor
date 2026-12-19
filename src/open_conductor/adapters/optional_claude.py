from __future__ import annotations

from collections.abc import Callable

from open_conductor.adapters.protocol import AdapterDescriptor, AgentAdapter, BaseHarnessAdapter
from open_conductor.types import AdapterAuthMode, AdapterCapability, AdapterId


class ClaudeCliAdapter(BaseHarnessAdapter):
    def __init__(self) -> None:
        super().__init__(
            AdapterDescriptor(
                adapter_id=AdapterId("claude-cli-v1"),
                harness_family="claude",
                protocol_version=1,
                auth_mode=AdapterAuthMode.OAUTH_SUBSCRIPTION,
                optional_separate=True,
                capabilities=(
                    AdapterCapability.STREAMING,
                    AdapterCapability.SESSION_RESUME,
                    AdapterCapability.MODEL_HOTSWAP,
                    AdapterCapability.TOOL_CALLS,
                    AdapterCapability.REASONING,
                ),
                default_harness_name="claude",
                default_adapter_cmd=(
                    "/opt/factory-harness/plugin",
                    "run",
                    "claude-cli-v1",
                    "--include-optional",
                ),
                default_keeper_cmd=(
                    "/opt/factory-harness/plugin",
                    "keeper",
                    "claude-cli-v1",
                    "--include-optional",
                ),
                description="Optional separate Protocol 1 adapter for Claude Code CLI.",
            )
        )


def create_adapter() -> AgentAdapter:
    """Factory entry point for dynamically loading the isolated optional Claude adapter."""
    return ClaudeCliAdapter()


OPTIONAL_ADAPTER_FACTORIES: tuple[Callable[[], AgentAdapter], ...] = (create_adapter,)
