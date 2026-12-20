from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from open_conductor import (
    ContractError,
    SlotId,
    SyncState,
    SyncStateStore,
    parse_sync_state,
    sync_state_to_dict,
)


class TestSyncState(unittest.TestCase):
    def test_store_defaults_advance_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "nested" / "state.json"
            store = SyncStateStore(state_path)
            initial = store.load()
            self.assertEqual(initial, SyncState())
            self.assertIsNone(initial.last_record_cursor)
            self.assertEqual(initial.total_cycles, 0)
            self.assertEqual(initial.total_records_imported, 0)

            t1 = datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC)
            after_first = store.advance(
                last_record_cursor="42",
                run_at=t1,
                selected_slot=SlotId("slot-codex"),
                imported_count=5,
            )
            self.assertEqual(after_first.last_record_cursor, "42")
            self.assertEqual(after_first.last_selected_slot, SlotId("slot-codex"))
            self.assertEqual(after_first.total_cycles, 1)
            self.assertEqual(after_first.total_records_imported, 5)

            t2 = datetime(2026, 12, 20, 12, 5, 0, tzinfo=UTC)
            after_second = store.advance(
                last_record_cursor=None,
                run_at=t2,
                selected_slot=SlotId("slot-opencode"),
                imported_count=0,
            )
            self.assertEqual(after_second.last_record_cursor, "42")
            self.assertEqual(after_second.last_selected_slot, SlotId("slot-opencode"))
            self.assertEqual(after_second.total_cycles, 2)
            self.assertEqual(after_second.total_records_imported, 5)

            reloaded = store.load()
            self.assertEqual(reloaded, after_second)
            raw = sync_state_to_dict(reloaded)
            self.assertEqual(raw["last_run_at"], "2026-12-20T12:05:00Z")
            self.assertEqual(parse_sync_state(raw), reloaded)

    def test_parse_sync_state_validation_errors(self) -> None:
        base: dict[str, object] = {
            "schema_version": "1.0",
            "last_record_cursor": "10",
            "last_run_at": "2026-12-20T12:00:00Z",
            "last_selected_slot": "slot-primary",
            "total_cycles": 1,
            "total_records_imported": 2,
        }
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "extra": True})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "schema_version": "2.0"})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "last_record_cursor": ""})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "last_record_cursor": "bad\x00cursor"})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "last_run_at": "2026-12-20T12:00:00"})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "last_selected_slot": "INVALID"})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "total_cycles": True})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "total_records_imported": -1})
        with self.assertRaises(ContractError):
            parse_sync_state({**base, "last_record_cursor": "sk-" + "a" * 24})

        with tempfile.TemporaryDirectory() as tmpdir:
            store = SyncStateStore(Path(tmpdir) / "state.json")
            with self.assertRaises(ContractError):
                store.advance(
                    last_record_cursor="1",
                    run_at=datetime(2026, 12, 20, 12, 0, 0),
                    selected_slot=SlotId("slot-primary"),
                    imported_count=1,
                )
            with self.assertRaises(ContractError):
                store.advance(
                    last_record_cursor="1",
                    run_at=datetime(2026, 12, 20, 12, 0, 0, tzinfo=UTC),
                    selected_slot=SlotId("slot-primary"),
                    imported_count=-2,
                )
