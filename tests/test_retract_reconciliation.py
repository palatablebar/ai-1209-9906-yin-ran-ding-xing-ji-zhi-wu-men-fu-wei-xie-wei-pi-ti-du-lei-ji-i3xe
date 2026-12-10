from __future__ import annotations

import os
import tempfile
import unittest

from stenter_weft_accum.runner import (
    TUNING_REASON_DEFERRED,
    TUNING_REASON_STABLE,
    StenterWeftRunner,
)
from stenter_weft_accum.weft_order_probe import generate_stenter_samples

BASE_TS = 1_700_000_000_000
WATERMARK = BASE_TS + 20_000


def _drop_lot(samples, lot_id):
    return [sample for sample in samples if sample.lot_id != lot_id]


class TestRetractReconciliation(unittest.TestCase):
    def _state_signature(self, runner):
        state = runner.get_state()
        return (
            state["parity_digest"],
            state["stepper"],
            state["drift"],
            state["accumulator"],
        )

    def test_retract_refreshes_overfeed_params_and_drift(self) -> None:
        samples = generate_stenter_samples(48, 4, 4, seed=41, base_ts_ms=BASE_TS)
        runner = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            submitted = runner.submit_batch("mix", samples, watermark_ms=WATERMARK)
            receipt = runner.retract_lot("LOT-002")
            state = runner.get_state()
            self.assertTrue(receipt["tuning"]["resumed"])
            self.assertEqual(receipt["tuning"]["reason"], TUNING_REASON_STABLE)
            self.assertNotEqual(
                receipt["tuning"]["overfeed_param_before"],
                receipt["tuning"]["overfeed_param_after"],
            )
            self.assertAlmostEqual(
                state["stepper"]["overfeed_param"],
                receipt["tuning"]["overfeed_param_after"],
                places=15,
            )
            self.assertNotEqual(receipt["drift"], submitted["drift"])
        finally:
            runner.close()

    def test_mixed_batch_retraction_equals_batch_without_lot(self) -> None:
        samples = generate_stenter_samples(72, 5, 6, seed=11, base_ts_ms=BASE_TS)
        for lot_id in ("LOT-001", "LOT-003", "LOT-006"):
            with self.subTest(lot_id=lot_id):
                retracted = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
                clean = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
                try:
                    retracted.submit_batch("mix", samples, watermark_ms=WATERMARK)
                    receipt = retracted.retract_lot(lot_id)
                    clean.submit_batch("mix", _drop_lot(samples, lot_id), watermark_ms=WATERMARK)
                    self.assertEqual(
                        self._state_signature(retracted), self._state_signature(clean)
                    )
                    self.assertEqual(receipt["drift"], clean.get_state()["drift"])
                finally:
                    retracted.close()
                    clean.close()

    def test_retraction_is_idempotent_under_out_of_order_retry(self) -> None:
        samples = generate_stenter_samples(48, 4, 4, seed=99, base_ts_ms=BASE_TS)
        runner = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            runner.submit_batch("mix", samples, watermark_ms=WATERMARK)
            first = runner.retract_lot("LOT-002")
            after_first = runner.get_state()
            replay = runner.retract_lot("LOT-002")
            after_replay = runner.get_state()
            self.assertTrue(replay["already_retracted"])
            self.assertEqual(first["tuning"]["overfeed_param_after"], replay["tuning"]["overfeed_param_after"])
            self.assertEqual(after_first["stepper"], after_replay["stepper"])
            self.assertEqual(after_first["parity_digest"], after_replay["parity_digest"])
        finally:
            runner.close()

    def test_retraction_order_is_commutative(self) -> None:
        samples = generate_stenter_samples(60, 4, 5, seed=5, base_ts_ms=BASE_TS)
        ab = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        ba = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            ab.submit_batch("mix", samples, watermark_ms=WATERMARK)
            ab.retract_lot("LOT-001")
            ab.retract_lot("LOT-003")
            ba.submit_batch("mix", samples, watermark_ms=WATERMARK)
            ba.retract_lot("LOT-003")
            ba.retract_lot("LOT-001")
            self.assertEqual(self._state_signature(ab), self._state_signature(ba))
        finally:
            ab.close()
            ba.close()

    def test_crash_recovery_restores_unsettled_batches_exactly(self) -> None:
        samples = generate_stenter_samples(54, 4, 4, seed=21, base_ts_ms=BASE_TS)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "runner.db")
            runner = StenterWeftRunner(db_path, initial_watermark_ms=WATERMARK)
            runner.submit_batch("b1", samples[:18], watermark_ms=WATERMARK)
            runner.submit_batch("b2", samples[18:36], watermark_ms=WATERMARK)
            runner.submit_batch("b3", samples[36:], watermark_ms=WATERMARK)
            before = runner.get_state()
            runner.close()

            import sqlite3

            conn = sqlite3.connect(db_path)
            conn.execute("UPDATE batch_ledger SET settled=0")
            conn.commit()
            conn.close()

            recovered = StenterWeftRunner(db_path, initial_watermark_ms=WATERMARK)
            try:
                after = recovered.get_state()
                self.assertEqual(after["recovered_batches"], 3)
                self.assertEqual(self._state_signature(recovered), (
                    before["parity_digest"], before["stepper"], before["drift"], before["accumulator"]
                ))
            finally:
                recovered.close()

    def test_retraction_survives_restart_without_double_subtract(self) -> None:
        samples = generate_stenter_samples(48, 4, 4, seed=3, base_ts_ms=BASE_TS)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "runner.db")
            runner = StenterWeftRunner(db_path, initial_watermark_ms=WATERMARK)
            runner.submit_batch("mix", samples, watermark_ms=WATERMARK)
            runner.retract_lot("LOT-002")
            before = runner.get_state()
            runner.close()

            reopened = StenterWeftRunner(db_path, initial_watermark_ms=WATERMARK)
            try:
                self.assertEqual(self._state_signature(reopened), (
                    before["parity_digest"], before["stepper"], before["drift"], before["accumulator"]
                ))
                replay = reopened.retract_lot("LOT-002")
                self.assertTrue(replay["already_retracted"])
                self.assertEqual(reopened.get_state()["stepper"], before["stepper"])
            finally:
                reopened.close()

    def test_tuning_pauses_while_future_frames_are_deferred(self) -> None:
        samples = generate_stenter_samples(
            48, 4, 4, seed=9906, base_ts_ms=BASE_TS, include_future=True
        )
        extra = generate_stenter_samples(8, 4, 2, seed=5, base_ts_ms=BASE_TS + 900_000)
        runner = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            runner.submit_batch("b1", samples, watermark_ms=WATERMARK)
            receipt = runner.retract_lot("LOT-002")
            self.assertTrue(receipt["tuning"]["pending"])
            self.assertEqual(receipt["tuning"]["reason"], TUNING_REASON_DEFERRED)
            # The retraction itself still re-judges tuning from surviving lots...
            clean = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
            try:
                clean.submit_batch("b1", _drop_lot(samples, "LOT-002"), watermark_ms=WATERMARK)
                self.assertAlmostEqual(
                    receipt["tuning"]["overfeed_param_after"],
                    clean.get_state()["stepper"]["overfeed_param"],
                    places=15,
                )
            finally:
                clean.close()

            # ...but subsequent commits stay held until the deferred frames land.
            advanced = runner.submit_batch("b2", extra, watermark_ms=BASE_TS + 2_000_000)
            self.assertTrue(advanced["commit_held"])
            self.assertFalse(runner._baseline["tuning_pending"])
        finally:
            runner.close()

    def test_resumed_tuning_matches_clean_two_batch_run(self) -> None:
        samples = generate_stenter_samples(
            48, 4, 4, seed=9906, base_ts_ms=BASE_TS, include_future=True
        )
        extra = generate_stenter_samples(8, 4, 2, seed=5, base_ts_ms=BASE_TS + 900_000)
        advance_wm = BASE_TS + 2_000_000
        paused = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        clean = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            paused.submit_batch("b1", samples, watermark_ms=WATERMARK)
            paused.retract_lot("LOT-002")
            paused.submit_batch("b2", extra, watermark_ms=advance_wm)

            clean.submit_batch("b1", _drop_lot(samples, "LOT-002"), watermark_ms=WATERMARK)
            clean.submit_batch("b2", _drop_lot(extra, "LOT-002"), watermark_ms=advance_wm)

            self.assertEqual(self._state_signature(paused), self._state_signature(clean))
        finally:
            paused.close()
            clean.close()

    def test_retraction_of_lot_spanning_multiple_batches(self) -> None:
        first = generate_stenter_samples(24, 3, 3, seed=1, base_ts_ms=BASE_TS)
        second = generate_stenter_samples(24, 3, 3, seed=2, base_ts_ms=BASE_TS + 5_000)
        runner = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        clean = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            runner.submit_batch("b1", first, watermark_ms=WATERMARK)
            runner.submit_batch("b2", second, watermark_ms=WATERMARK)
            runner.retract_lot("LOT-002")

            clean.submit_batch("b1", _drop_lot(first, "LOT-002"), watermark_ms=WATERMARK)
            clean.submit_batch("b2", _drop_lot(second, "LOT-002"), watermark_ms=WATERMARK)
            self.assertEqual(self._state_signature(runner), self._state_signature(clean))
        finally:
            runner.close()
            clean.close()

    def test_unknown_lot_retraction_is_safe_noop(self) -> None:
        samples = generate_stenter_samples(24, 3, 3, seed=8, base_ts_ms=BASE_TS)
        runner = StenterWeftRunner(":memory:", initial_watermark_ms=WATERMARK)
        try:
            runner.submit_batch("mix", samples, watermark_ms=WATERMARK)
            before = runner.get_state()
            receipt = runner.retract_lot("LOT-UNKNOWN")
            after = runner.get_state()
            self.assertEqual(receipt["retracted_batch_rows"], 0)
            self.assertEqual(before["retracted_lots"], [])
            self.assertEqual(after["stepper"], before["stepper"])
            self.assertEqual(after["parity_digest"], before["parity_digest"])
        finally:
            runner.close()


if __name__ == "__main__":
    unittest.main()
