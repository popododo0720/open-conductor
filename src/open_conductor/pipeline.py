from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from open_conductor.adapters import AdapterRegistry, create_default_registry
from open_conductor.admission import filter_admitted_records
from open_conductor.compaction import run_sleep_compaction
from open_conductor.distillation import DeltaFilterConfig, build_distillation_manifest
from open_conductor.evolution import dream_rsi_offline_replay, propose_harness_mutations
from open_conductor.factory_adapter import convert_factory_records
from open_conductor.router import UCB1Router
from open_conductor.types import (
    ContractError,
    HarnessConfig,
    OverlayConfig,
    PolicyId,
    RouterPolicy,
    SlotId,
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
    ingest_slot_id: SlotId | None = None,
    ingest_policy_id: PolicyId | None = None,
    ingest_task_key: TaskKey | None = None,
    now: datetime | None = None,
    delta_config: DeltaFilterConfig | None = None,
    local_distillation_slot: SlotId | None = None,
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
    active_slot_ids = tuple(slot.slot_id for slot in active_policy.slots)

    vault = TrajectoryVault(vault_path)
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
        if (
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
            )
        imported_records = len(converted.records)
        for rec in converted.records:
            if vault.append(rec) is AppendStatus.ADDED:
                vault_added += 1

    all_records = vault.load_all()
    admitted = filter_admitted_records(all_records)

    router = UCB1Router(active_policy)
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
    )
