from __future__ import annotations

import os
import tempfile
import unittest

from stenter_weft_accum.stenter_state_wal import (
    OptimisticLockError,
    StenterStateWALStore,
    UnknownRuleVersionError,
)


class TestStenterStateWAL(unittest.TestCase):
    def test_wal_schema_initializes_default_v1_rule_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "stenter.db")
            store = StenterStateWALStore(db_path=db_path)
            try:
                rule = store.get_active_rule()
                self.assertEqual(rule.rule_version, 1)
                self.assertEqual(rule.generation_id, 1)
                self.assertTrue(rule.active)
                self.assertTrue(os.path.exists(db_path))
            finally:
                store.close()

    def test_publish_rule_enforces_optimistic_lock(self) -> None:
        store = StenterStateWALStore(":memory:")
        try:
            v2 = store.publish_rule_version(
                expected_version=1,
                rule_label="twill-v2",
                target_width_mm=1640.0,
                max_skew_deg=2.0,
                overfeed_lr=0.03,
                clip_norm=1.2,
            )
            self.assertEqual(v2.rule_version, 2)
            self.assertEqual(v2.generation_id, 2)

            with self.assertRaises(OptimisticLockError):
                store.publish_rule_version(
                    expected_version=1,
                    rule_label="stale-write",
                    target_width_mm=1600.0,
                    max_skew_deg=2.5,
                    overfeed_lr=0.04,
                    clip_norm=1.5,
                )
        finally:
            store.close()

    def test_idempotent_batch_registration_deduplicates_replay(self) -> None:
        store = StenterStateWALStore(":memory:")
        try:
            first = store.register_batch_idempotent(
                batch_key="batch-001",
                expected_version=1,
                lot_id="LOT-001",
                sample_count=16,
                valid_count=14,
                digest="abc123",
            )
            replay = store.register_batch_idempotent(
                batch_key="batch-001",
                expected_version=1,
                lot_id="LOT-001",
                sample_count=16,
                valid_count=14,
                digest="abc123",
            )
            self.assertFalse(first.duplicate_replay)
            self.assertTrue(replay.duplicate_replay)
            self.assertEqual(replay.digest, "abc123")
        finally:
            store.close()

    def test_batch_registration_rejects_stale_rule_version(self) -> None:
        store = StenterStateWALStore(":memory:")
        try:
            store.publish_rule_version(1, "v2", 1620.0, 2.2, 0.035, 1.4)
            with self.assertRaises(OptimisticLockError):
                store.register_batch_idempotent(
                    batch_key="stale-batch",
                    expected_version=1,
                    lot_id="LOT-009",
                    sample_count=8,
                    valid_count=8,
                    digest="deadbeef",
                )
        finally:
            store.close()

    def test_checkpoint_save_and_generation_lock(self) -> None:
        store = StenterStateWALStore(":memory:")
        try:
            ckpt = store.save_checkpoint(
                expected_version=1,
                expected_generation=1,
                watermark_ms=10_000,
                step_count=1,
                total_valid_count=12,
                width_scaled_sum=12345,
                skew_scaled_sum=-6789,
                overfeed_param=-0.012,
                expand_param=0.008,
                parity_digest="dig-1",
                note="first",
            )
            self.assertEqual(ckpt.checkpoint_id, 1)
            self.assertEqual(store.latest_checkpoint(1).parity_digest, "dig-1")

            with self.assertRaises(OptimisticLockError):
                store.save_checkpoint(
                    expected_version=1,
                    expected_generation=99,
                    watermark_ms=12_000,
                    step_count=2,
                    total_valid_count=20,
                    width_scaled_sum=0,
                    skew_scaled_sum=0,
                    overfeed_param=0.0,
                    expand_param=0.0,
                    parity_digest="stale",
                )
        finally:
            store.close()

    def test_retract_lot_marks_applied_batches_retracted(self) -> None:
        store = StenterStateWALStore(":memory:")
        try:
            store.register_batch_idempotent("b1", 1, "LOT-X", 10, 10, "d1")
            store.register_batch_idempotent("b2", 1, "LOT-X", 8, 8, "d2")
            store.register_batch_idempotent("b3", 1, "LOT-Y", 8, 8, "d3")
            retracted = store.retract_lot_batches("LOT-X")
            self.assertEqual(retracted, 2)
            summary = store.audit_summary()
            self.assertEqual(summary["batch_status_counts"]["RETRACTED"], 2)
            self.assertEqual(summary["batch_status_counts"]["APPLIED"], 1)
        finally:
            store.close()

    def test_rollback_invalidates_generation_and_restores_checkpoint(self) -> None:
        store = StenterStateWALStore(":memory:")
        try:
            store.register_batch_idempotent("b-v1", 1, "LOT-1", 10, 10, "d1")
            store.save_checkpoint(1, 1, 5000, 1, 10, 100, 200, -0.02, 0.03, "ckpt-v1")

            v2 = store.publish_rule_version(1, "v2", 1650.0, 1.8, 0.05, 1.0)
            store.register_batch_idempotent("b-v2", v2.rule_version, "LOT-2", 12, 12, "d2")

            audit = store.rollback_to_version(
                target_version=1, expected_current_version=2, reason="drift_spike"
            )
            self.assertEqual(audit.restored_version, 1)
            self.assertEqual(audit.new_generation, 3)
            self.assertEqual(audit.invalidated_batches, 1)
            self.assertIsNotNone(audit.restored_checkpoint)
            self.assertEqual(audit.restored_checkpoint.parity_digest, "ckpt-v1")

            with self.assertRaises(UnknownRuleVersionError):
                store.rollback_to_version(target_version=99, expected_current_version=1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
