from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from open_conductor.adapters import AdapterRegistry, BaseHarnessAdapter, create_default_registry
from open_conductor.admission import filter_admitted_records
from open_conductor.compaction import run_sleep_compaction
from open_conductor.distillation import DeltaFilterConfig, build_distillation_manifest
from open_conductor.evolution import dream_rsi_offline_replay, propose_harness_mutations
from open_conductor.factory_adapter import convert_factory_records
from open_conductor.factory_client import (
    FactoryAgentSummary,
    FactoryApiClient,
    FactoryLoginSummary,
)
from open_conductor.router import UCB1Router
from open_conductor.types import (
    ContractError,
    HarnessConfig,
    OverlayConfig,
    PolicyId,
    RouterPolicy,
    SlotId,
    SlotSpec,
    TaskKey,
)
from open_conductor.vault import AppendStatus, TrajectoryVault


@dataclass(frozen=True, slots=True)
class CycleReport:
    imported_records: int
    vault_added: int
    vault_total: int
    admitted_count: int
    active_slots: tuple[SlotId, ...]
    skipped_unbound_slots: tuple[SlotId, ...]
    selected_slot: SlotId
    route_reason: str
    compaction_files_written: tuple[str, ...]
    replay_samples: int
    evolution_proposals: int
    distillation_ready: bool
    unready_slots: tuple[SlotId, ...] = ()
    applied_patches: tuple[str, ...] = ()
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class FactoryLiveReport:
    agents_count: int
    active_harnesses: tuple[str, ...]
    expected_harnesses: tuple[str, ...]
    missing_harnesses: tuple[str, ...]
    unexpected_disabled_harnesses: tuple[str, ...]
    mapped_agents: Mapping[str, SlotId]
    logins: tuple[FactoryLoginSummary, ...]
    records_fetched: int
    converted_trajectories: int
    skipped_deltas: int
    deduplicated_events: int
    fallback_triggers: tuple[str, ...]
    ok: bool


def filter_policy_by_overlay(
    policy: RouterPolicy,
    overlay: OverlayConfig | None,
    *,
    registry: AdapterRegistry | None = None,
    load_plugins: bool = False,
) -> tuple[RouterPolicy, tuple[SlotId, ...]]:
    """Filter router slots to enabled bindings in overlay and validate active adapters."""
    if overlay is None:
        return policy, ()

    active_slot_list = []
    skipped_slot_list: list[SlotId] = []
    for slot in policy.slots:
        binding = overlay.slots.get(slot.slot_id)
        if binding is None or not binding.enabled:
            skipped_slot_list.append(slot.slot_id)
            continue
        if registry is not None:
            registry.resolve_for_binding(
                slot.slot_id,
                binding,
                load_plugins=load_plugins,
            )
        active_slot_list.append(slot)

    active_slots = tuple(active_slot_list)
    skipped_slots = tuple(skipped_slot_list)
    if not active_slots:
        raise ContractError("overlay binds no enabled slots present in router_policy")

    active_id_set = frozenset(slot.slot_id for slot in active_slots)
    filtered_fallback = tuple(
        slot_id for slot_id in policy.fallback_order if slot_id in active_id_set
    )
    if not filtered_fallback:
        filtered_fallback = tuple(
            slot.slot_id
            for slot in sorted(active_slots, key=lambda item: (item.priority, str(item.slot_id)))
        )

    filtered_policy = RouterPolicy(
        schema_version=policy.schema_version,
        policy_id=policy.policy_id,
        exploration_c=policy.exploration_c,
        slots=active_slots,
        fallback_order=filtered_fallback,
    )
    return filtered_policy, skipped_slots


def filter_ready_slots(
    policy: RouterPolicy,
    overlay: OverlayConfig | None,
    logins: Sequence[FactoryLoginSummary],
    *,
    registry: AdapterRegistry | None = None,
    load_plugins: bool = False,
) -> tuple[RouterPolicy, tuple[SlotId, ...]]:
    """Exclude slots whose harness logins exist yet none are ready, falling back if all down."""
    if overlay is None or not logins:
        return policy, ()

    effective_registry = registry if registry is not None else create_default_registry()
    states_by_harness: dict[str, set[str]] = {}
    for login in logins:
        states_by_harness.setdefault(login.harness, set()).add(login.state_type)

    ready_slots: list[SlotSpec] = []
    unready_slots: list[SlotId] = []
    for slot in policy.slots:
        binding = overlay.slots.get(slot.slot_id)
        if binding is None or not binding.enabled:
            ready_slots.append(slot)
            continue
        adapter = effective_registry.resolve_for_binding(
            slot.slot_id,
            binding,
            load_plugins=load_plugins,
        )
        harness_name = adapter.resolve_runtime(slot.slot_id, binding, env={}).harness_name
        login_states = states_by_harness.get(harness_name)
        if login_states is not None and "ready" not in login_states:
            unready_slots.append(slot.slot_id)
            continue
        ready_slots.append(slot)

    if not unready_slots:
        return policy, ()
    if not ready_slots:
        return policy, tuple(unready_slots)

    ready_id_set = frozenset(slot.slot_id for slot in ready_slots)
    filtered_fallback = tuple(
        slot_id for slot_id in policy.fallback_order if slot_id in ready_id_set
    )
    if not filtered_fallback:
        filtered_fallback = tuple(
            slot.slot_id
            for slot in sorted(ready_slots, key=lambda item: (item.priority, str(item.slot_id)))
        )

    filtered_policy = RouterPolicy(
        schema_version=policy.schema_version,
        policy_id=policy.policy_id,
        exploration_c=policy.exploration_c,
        slots=tuple(ready_slots),
        fallback_order=filtered_fallback,
    )
    return filtered_policy, tuple(unready_slots)


def apply_route_to_factory(
    client: FactoryApiClient,
    agents: Sequence[FactoryAgentSummary],
    overlay: OverlayConfig,
    selected_slot: SlotId,
    *,
    registry: AdapterRegistry | None = None,
    load_plugins: bool = False,
) -> tuple[str, ...]:
    """Patch live same-harness Factory agents to match the selected slot's model."""
    binding = overlay.slots.get(selected_slot)
    if binding is None or not binding.enabled or binding.model_ref.startswith("${"):
        return ()

    effective_registry = registry if registry is not None else create_default_registry()
    adapter = effective_registry.resolve_for_binding(
        selected_slot,
        binding,
        load_plugins=load_plugins,
    )
    harness_name = adapter.resolve_runtime(selected_slot, binding, env={}).harness_name

    patched: list[str] = []
    for agent in sorted(agents, key=lambda item: item.agent_id):
        if agent.deleted or agent.harness != harness_name:
            continue
        if agent.model == binding.model_ref:
            continue
        client.patch_agent(
            agent_id=agent.agent_id,
            current_harness=agent.harness,
            target_harness=harness_name,
            model=binding.model_ref,
        )
        patched.append(agent.agent_id)
    return tuple(patched)


def map_agents_to_slots(
    agents: Sequence[FactoryAgentSummary],
    overlay: OverlayConfig,
    *,
    registry: AdapterRegistry | None = None,
    load_plugins: bool = False,
) -> dict[str, SlotId]:
    """Map live non-deleted Factory agents to enabled overlay slots deterministically."""
    effective_registry = registry if registry is not None else create_default_registry()
    by_harness: dict[str, list[tuple[SlotId, str]]] = {}
    for slot_id in sorted(overlay.slots.keys(), key=str):
        binding = overlay.slots[slot_id]
        if not binding.enabled:
            continue
        adapter = effective_registry.resolve_for_binding(
            slot_id,
            binding,
            load_plugins=load_plugins,
        )
        runtime = adapter.resolve_runtime(slot_id, binding, env={})
        by_harness.setdefault(runtime.harness_name, []).append((slot_id, binding.model_ref))

    mapped: dict[str, SlotId] = {}
    for agent in agents:
        if agent.deleted:
            continue
        candidates = by_harness.get(agent.harness)
        if not candidates:
            continue
        matched_slot = candidates[0][0]
        for slot_id, model_ref in candidates:
            if model_ref == agent.model:
                matched_slot = slot_id
                break
        mapped[agent.agent_id] = matched_slot
    return mapped


def verify_factory_live(
    client: FactoryApiClient,
    overlay: OverlayConfig,
    *,
    registry: AdapterRegistry | None = None,
    load_plugins: bool = False,
    record_limit: int = 50,
    policy_id: PolicyId | None = None,
    task_key: TaskKey | None = None,
) -> FactoryLiveReport:
    """Verify live Factory agents, logins, and records against an overlay configuration."""
    effective_registry = registry if registry is not None else create_default_registry()
    effective_policy_id = policy_id if policy_id is not None else PolicyId("live-verify")
    effective_task_key = task_key if task_key is not None else TaskKey("factory/verify")
    expected_set: set[str] = set()
    disabled_set: set[str] = set()
    fallback_slot: SlotId | None = None

    for slot_id in sorted(overlay.slots.keys(), key=str):
        binding = overlay.slots[slot_id]
        if binding.enabled:
            adapter = effective_registry.resolve_for_binding(
                slot_id,
                binding,
                load_plugins=load_plugins,
            )
            runtime = adapter.resolve_runtime(slot_id, binding, env={})
            expected_set.add(runtime.harness_name)
            if fallback_slot is None:
                fallback_slot = slot_id
        elif binding.harness_name:
            disabled_set.add(binding.harness_name)
        elif effective_registry.has(binding.adapter):
            desc = effective_registry.get(binding.adapter).descriptor
            disabled_set.add(desc.default_harness_name or desc.harness_family)

    if fallback_slot is None:
        raise ContractError("overlay defines no enabled slots for factory verification")

    agents = client.list_agents()
    logins = client.list_logins()
    records_page = client.fetch_records_page(limit=record_limit)

    live_agents = tuple(agent for agent in agents if not agent.deleted)
    live_harness_set = {agent.harness for agent in live_agents}
    disabled_only = disabled_set - expected_set
    missing_harnesses = tuple(sorted(expected_set - live_harness_set))
    unexpected_disabled = tuple(sorted(disabled_only & live_harness_set))

    agent_slot_map = map_agents_to_slots(
        live_agents,
        overlay,
        registry=effective_registry,
        load_plugins=load_plugins,
    )
    converted = convert_factory_records(
        records_page.records,
        slot_id=fallback_slot,
        policy_id=effective_policy_id,
        task_key=effective_task_key,
        agent_slot_map=agent_slot_map,
    )

    return FactoryLiveReport(
        agents_count=len(live_agents),
        active_harnesses=tuple(sorted(live_harness_set)),
        expected_harnesses=tuple(sorted(expected_set)),
        missing_harnesses=missing_harnesses,
        unexpected_disabled_harnesses=unexpected_disabled,
        mapped_agents=agent_slot_map,
        logins=logins,
        records_fetched=len(records_page.records),
        converted_trajectories=len(converted.records),
        skipped_deltas=converted.skipped_deltas,
        deduplicated_events=converted.deduplicated_events,
        fallback_triggers=tuple(trig.value for trig in converted.fallback_triggers),
        ok=not missing_harnesses and not unexpected_disabled,
    )


def run_pipeline_cycle(
    policy: RouterPolicy,
    harness_config: HarnessConfig,
    vault_path: Path,
    repo_root: Path,
    *,
    overlay: OverlayConfig | None = None,
    registry: AdapterRegistry | None = None,
    load_plugins: bool = False,
    raw_factory_records: Sequence[Mapping[str, object]] = (),
    factory_logins: Sequence[FactoryLoginSummary] = (),
    agent_slot_map: Mapping[str, SlotId] | None = None,
    ingest_slot_id: SlotId | None = None,
    ingest_policy_id: PolicyId | None = None,
    ingest_task_key: TaskKey | None = None,
    now: datetime | None = None,
    delta_config: DeltaFilterConfig | None = None,
    local_distillation_slot: SlotId | None = None,
    next_cursor: str | None = None,
    applied_patches: tuple[str, ...] = (),
) -> CycleReport:
    """Run one end-to-end self-improvement cycle without requiring local inference."""
    effective_now = now if now is not None else datetime.now(UTC)
    effective_registry = (
        registry
        if registry is not None
        else (create_default_registry() if overlay is not None else None)
    )
    active_policy, skipped_slots = filter_policy_by_overlay(
        policy,
        overlay,
        registry=effective_registry,
        load_plugins=load_plugins,
    )
    routable_policy, unready_slots = filter_ready_slots(
        active_policy,
        overlay,
        factory_logins,
        registry=effective_registry,
        load_plugins=load_plugins,
    )
    active_slot_ids = tuple(slot.slot_id for slot in active_policy.slots)

    vault = TrajectoryVault(vault_path)
    existing_records = vault.load_all()
    imported_records = 0
    vault_added = 0
    if raw_factory_records:
        target_slot = (
            ingest_slot_id if ingest_slot_id is not None else active_policy.slots[0].slot_id
        )
        target_policy = (
            ingest_policy_id if ingest_policy_id is not None else active_policy.policy_id
        )
        target_task = ingest_task_key if ingest_task_key is not None else TaskKey("factory/sync")
        if agent_slot_map:
            converted = convert_factory_records(
                raw_factory_records,
                slot_id=target_slot,
                policy_id=target_policy,
                task_key=target_task,
                agent_slot_map=agent_slot_map,
                existing_records=existing_records,
            )
        elif (
            overlay is not None
            and effective_registry is not None
            and target_slot in overlay.slots
            and overlay.slots[target_slot].enabled
        ):
            adapter = effective_registry.resolve_for_binding(
                target_slot,
                overlay.slots[target_slot],
                load_plugins=load_plugins,
            )
            if (
                isinstance(adapter, BaseHarnessAdapter)
                and type(adapter).normalize_records is BaseHarnessAdapter.normalize_records
            ):
                converted = adapter.normalize_records(
                    raw_factory_records,
                    slot_id=target_slot,
                    policy_id=target_policy,
                    task_key=target_task,
                    existing_records=existing_records,
                )
            else:
                converted = adapter.normalize_records(
                    raw_factory_records,
                    slot_id=target_slot,
                    policy_id=target_policy,
                    task_key=target_task,
                )
        else:
            converted = convert_factory_records(
                raw_factory_records,
                slot_id=target_slot,
                policy_id=target_policy,
                task_key=target_task,
                existing_records=existing_records,
            )
        imported_records = len(converted.records)
        for rec in converted.records:
            if vault.append(rec) is AppendStatus.ADDED:
                vault_added += 1

    all_records = vault.load_all()
    admitted = filter_admitted_records(all_records)

    router = UCB1Router(routable_policy)
    router.seed_from_records(all_records)
    decision = router.select_slot(now=effective_now)

    compaction = run_sleep_compaction(
        repo_root, harness_config, all_records, now=effective_now
    )

    samples = dream_rsi_offline_replay(all_records)
    proposals = propose_harness_mutations(samples)

    distillation_ready = False
    if (
        local_distillation_slot is not None
        and local_distillation_slot in frozenset(active_slot_ids)
    ):
        manifest = build_distillation_manifest(
            candidate_id="candidate-local",
            base_slot=local_distillation_slot,
            artifact_ref="overlays/local/distill/candidate-local",
            records=all_records,
            config=delta_config if delta_config is not None else DeltaFilterConfig(),
        )
        distillation_ready = manifest.delta_passed

    return CycleReport(
        imported_records=imported_records,
        vault_added=vault_added,
        vault_total=len(all_records),
        admitted_count=len(admitted),
        active_slots=active_slot_ids,
        skipped_unbound_slots=skipped_slots,
        selected_slot=decision.slot_id,
        route_reason=decision.reason,
        compaction_files_written=compaction.files_written,
        replay_samples=len(samples),
        evolution_proposals=len(proposals),
        distillation_ready=distillation_ready,
        unready_slots=unready_slots,
        applied_patches=applied_patches,
        next_cursor=next_cursor,
    )
