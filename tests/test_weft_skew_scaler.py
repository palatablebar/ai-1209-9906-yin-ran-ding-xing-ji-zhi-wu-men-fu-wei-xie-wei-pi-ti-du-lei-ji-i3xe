from __future__ import annotations

import math
import unittest

from stenter_weft_accum.selvedge_pin_ingest import SanitizedPinFrame
from stenter_weft_accum.stenter_state_wal import RuleVersionRecord
from stenter_weft_accum.weft_skew_scaler import (
    WeftSkewScaler,
    merge_bucket_maps,
    merge_chamber_buckets,
)


class TestWeftSkewScaler(unittest.TestCase):
    def _rule(self, target_width: float = 1600.0, max_skew: float = 2.5) -> RuleVersionRecord:
        return RuleVersionRecord(
            rule_version=1,
            generation_id=1,
            rule_label="v1",
            target_width_mm=target_width,
            max_skew_deg=max_skew,
            overfeed_lr=0.04,
            clip_norm=1.5,
            drift_temperature=1.0,
        )

    def _frame(
        self,
        chamber_idx: int,
        seq_no: int,
        width_mm: float,
        skew_deg: float,
        active: bool = True,
    ) -> SanitizedPinFrame:
        return SanitizedPinFrame(
            canonical_key=("LOT-01", chamber_idx, seq_no),
            lot_id="LOT-01",
            chamber_idx=chamber_idx,
            seq_no=seq_no,
            event_ts_ms=1000 + seq_no,
            width_mm=width_mm,
            weft_skew_deg=skew_deg,
            pin_tension_n=50.0,
            active=active,
            mask_reason="" if active else "seam_pad",
        )

    def test_high_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        base = 100_000_000.0
        offsets = [0.01, 0.02, 0.03, 0.04, 0.05]
        frames = [
            self._frame(1, idx + 1, base + off, 0.1 * (idx + 1))
            for idx, off in enumerate(offsets)
        ]
        scaler = WeftSkewScaler()
        report = scaler.scale_frames(frames, self._rule(target_width=base))
        bucket = report.buckets[1]
        expected_std = math.sqrt(0.0002)
        self.assertAlmostEqual(bucket.width_mean, base + 0.03, places=10)
        self.assertAlmostEqual(bucket.width_std, expected_std, places=12)
        self.assertFalse(bucket.zero_var_guarded)

    def test_zero_variance_chamber_guarded(self) -> None:
        frames = [
            self._frame(2, i, 1600.0, 0.5) for i in range(1, 6)
        ]
        scaler = WeftSkewScaler()
        report = scaler.scale_frames(frames, self._rule())
        bucket = report.buckets[2]
        self.assertTrue(bucket.zero_var_guarded)
        self.assertEqual(bucket.width_std, 0.0)
        self.assertEqual(bucket.skew_std, 0.0)
        self.assertIn(2, report.zero_var_chambers)

    def test_empty_and_all_masked_chamber_no_nan(self) -> None:
        frames = [
            self._frame(3, 1, 0.0, 0.0, active=False),
            self._frame(3, 2, 0.0, 0.0, active=False),
        ]
        scaler = WeftSkewScaler()
        report = scaler.scale_frames(frames, self._rule())
        self.assertIn(3, report.empty_chambers)
        bucket = report.buckets[3]
        self.assertEqual(bucket.valid_count, 0)
        self.assertEqual(bucket.masked_count, 2)
        self.assertTrue(math.isfinite(bucket.width_mean))
        self.assertTrue(math.isfinite(bucket.width_std))

    def test_parallel_bucket_merge_matches_full_batch_exactly(self) -> None:
        scaler = WeftSkewScaler()
        rule = self._rule()
        base = 10_000_000.0
        frames = [
            self._frame(1, i, base + 0.15 * i + (i % 3) * 0.02, -0.4 + 0.11 * i)
            for i in range(1, 13)
        ]
        full_bucket = scaler.scale_frames(frames, rule).buckets[1]

        single_maps = [scaler.scale_frames([f], rule).buckets for f in reversed(frames)]
        merged_single = merge_bucket_maps(single_maps)[1]

        self.assertEqual(merged_single.valid_count, full_bucket.valid_count)
        self.assertAlmostEqual(merged_single.width_mean, full_bucket.width_mean, places=12)
        self.assertAlmostEqual(merged_single.width_std, full_bucket.width_std, places=12)
        self.assertAlmostEqual(merged_single.skew_mean, full_bucket.skew_mean, places=12)
        self.assertAlmostEqual(merged_single.skew_std, full_bucket.skew_std, places=12)

    def test_active_rule_target_width_and_max_skew_propagate(self) -> None:
        scaler = WeftSkewScaler(width_tolerance_mm=20.0)
        frame = self._frame(1, 1, 1620.0, 1.5)
        res_v1 = scaler.scale_frames([frame], self._rule(target_width=1600.0, max_skew=3.0))
        res_v2 = scaler.scale_frames([frame], self._rule(target_width=1610.0, max_skew=1.5))

        self.assertAlmostEqual(res_v1.signals[0].width_residual, 1.0, places=12)
        self.assertAlmostEqual(res_v1.signals[0].skew_residual, 0.5, places=12)
        self.assertAlmostEqual(res_v2.signals[0].width_residual, 0.5, places=12)
        self.assertAlmostEqual(res_v2.signals[0].skew_residual, 1.0, places=12)

    def test_reference_bucket_scaling_handles_zero_std_safely(self) -> None:
        scaler = WeftSkewScaler()
        rule = self._rule()
        frames = [self._frame(1, 1, 1600.0, 0.5), self._frame(1, 2, 1600.0, 0.5)]
        ref = scaler.scale_frames(frames, rule).buckets
        res = scaler.scale_frames(frames, rule, reference_buckets=ref)
        for sig in res.signals:
            self.assertEqual(sig.width_residual, 0.0)
            self.assertEqual(sig.skew_residual, 0.0)

    def test_merge_mismatched_chambers_raises(self) -> None:
        scaler = WeftSkewScaler()
        rule = self._rule()
        b1 = scaler.scale_frames([self._frame(1, 1, 1600.0, 0.2)], rule).buckets[1]
        b2 = scaler.scale_frames([self._frame(2, 1, 1600.0, 0.2)], rule).buckets[2]
        with self.assertRaises(ValueError):
            merge_chamber_buckets(b1, b2)


if __name__ == "__main__":
    unittest.main()
