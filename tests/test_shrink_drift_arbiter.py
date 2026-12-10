from __future__ import annotations

import math
import unittest

from stenter_weft_accum.chamber_shard_fold import ChamberShardFolder
from stenter_weft_accum.selvedge_pin_ingest import SanitizedPinFrame
from stenter_weft_accum.shrink_drift_arbiter import (
    DriftPolicy,
    ShrinkDriftArbiter,
    stable_normalized_weights,
)
from stenter_weft_accum.stenter_state_wal import RuleVersionRecord
from stenter_weft_accum.weft_skew_scaler import WeftSkewScaler


class TestShrinkDriftArbiter(unittest.TestCase):
    def _rule(self, max_skew: float = 2.5, temp: float = 1.0) -> RuleVersionRecord:
        return RuleVersionRecord(
            rule_version=1,
            generation_id=1,
            rule_label="v1",
            target_width_mm=1600.0,
            max_skew_deg=max_skew,
            overfeed_lr=0.04,
            clip_norm=1.5,
            drift_temperature=temp,
        )

    def test_extreme_positive_logits_avoid_overflow(self) -> None:
        weights, max_scaled = stable_normalized_weights([10_000.0, 10_001.0, 9_999.0])
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights))
        self.assertAlmostEqual(max_scaled, 10_001.0, places=9)
        self.assertGreater(weights[1], weights[0])

    def test_extreme_negative_logits_avoid_underflow_nan(self) -> None:
        weights, _ = stable_normalized_weights([-10_000.0, -10_000.5, -10_002.0])
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertGreater(weights[0], weights[1])

    def test_masked_and_empty_chambers_have_zero_weight(self) -> None:
        arbiter = ShrinkDriftArbiter()
        verdict = arbiter.score_raw_logits(
            chamber_logits={1: 1.0, 2: 9999.0, 3: 1.0},
            active_counts={1: 10, 2: 0, 3: 10},
            rule=self._rule(),
        )
        by_cid = {score.chamber_idx: score for score in verdict.chamber_scores}
        self.assertEqual(by_cid[2].stable_weight, 0.0)
        self.assertEqual(by_cid[2].reason, "empty_or_masked")
        self.assertAlmostEqual(by_cid[1].stable_weight, 0.5, places=12)
        self.assertAlmostEqual(by_cid[3].stable_weight, 0.5, places=12)
        self.assertAlmostEqual(verdict.weight_sum, 1.0, places=12)

    def test_rule_temperature_sharpens_drift_distribution(self) -> None:
        arbiter = ShrinkDriftArbiter()
        logits = {1: 0.4, 2: 1.4}
        counts = {1: 8, 2: 8}
        warm = arbiter.score_raw_logits(logits, counts, self._rule(temp=2.0))
        sharp = arbiter.score_raw_logits(logits, counts, self._rule(temp=0.25))
        self.assertGreater(warm.shannon_entropy, sharp.shannon_entropy)
        self.assertGreater(sharp.chamber_scores[1].stable_weight, warm.chamber_scores[1].stable_weight)

    def test_outlier_chamber_isolated_by_threshold_and_weight(self) -> None:
        arbiter = ShrinkDriftArbiter(
            policy=DriftPolicy(isolation_logit_threshold=2.0, max_single_chamber_weight=0.7)
        )
        verdict = arbiter.score_raw_logits(
            chamber_logits={1: 0.2, 2: 0.3, 3: 4.5},
            active_counts={1: 12, 2: 12, 3: 12},
            rule=self._rule(),
        )
        self.assertTrue(verdict.global_alert)
        self.assertEqual(verdict.isolated_chambers, [3])

    def test_all_empty_chambers_return_safe_neutral_verdict(self) -> None:
        arbiter = ShrinkDriftArbiter()
        verdict = arbiter.score_raw_logits(
            chamber_logits={1: 0.0, 2: 0.0},
            active_counts={1: 0, 2: 0},
            rule=self._rule(),
        )
        self.assertEqual(verdict.active_chamber_count, 0)
        self.assertEqual(verdict.weight_sum, 0.0)
        self.assertFalse(verdict.global_alert)

    def test_end_to_end_arbitration_with_scaler_and_folder(self) -> None:
        rule = self._rule(max_skew=2.0)
        frames = [
            SanitizedPinFrame(("L1", 1, 1), "L1", 1, 1, 1000, 1601.0, 0.2, 50.0, True),
            SanitizedPinFrame(("L1", 1, 2), "L1", 1, 2, 1010, 1599.5, -0.1, 50.0, True),
            SanitizedPinFrame(("L1", 2, 3), "L1", 2, 3, 1020, 1665.0, 5.2, 55.0, True),
            SanitizedPinFrame(("L1", 2, 4), "L1", 2, 4, 1030, 1672.0, 5.8, 56.0, True),
        ]
        scaler = WeftSkewScaler()
        folder = ChamberShardFolder()
        scaled = scaler.scale_frames(frames, rule)
        accum = folder.fold_shard(scaled.signals, rule.rule_version, "arb")
        verdict = ShrinkDriftArbiter().arbitrate(scaled.buckets, accum, rule)

        self.assertTrue(verdict.global_alert)
        self.assertIn(2, verdict.isolated_chambers)
        self.assertAlmostEqual(verdict.weight_sum, 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
