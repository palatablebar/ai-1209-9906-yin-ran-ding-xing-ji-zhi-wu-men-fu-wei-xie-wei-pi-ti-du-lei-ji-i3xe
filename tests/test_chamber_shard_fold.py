from __future__ import annotations

import random
import unittest

from stenter_weft_accum.chamber_shard_fold import (
    ChamberShardFolder,
    SCALE_FACTOR,
    compute_accum_parity_digest,
    quantize_scaled_int,
)
from stenter_weft_accum.weft_skew_scaler import NormalizedPinSignal


class TestChamberShardFold(unittest.TestCase):
    def _signal(
        self,
        lot_id: str,
        chamber_idx: int,
        seq_no: int,
        w_res: float,
        s_res: float,
        t_ratio: float = 1.02,
        active: bool = True,
        rule_version: int = 1,
    ) -> NormalizedPinSignal:
        return NormalizedPinSignal(
            canonical_key=(lot_id, chamber_idx, seq_no),
            lot_id=lot_id,
            chamber_idx=chamber_idx,
            seq_no=seq_no,
            width_residual=w_res,
            skew_residual=s_res,
            tension_ratio=t_ratio,
            active=active,
            rule_version=rule_version,
        )

    def test_quantize_scaled_int_precision(self) -> None:
        self.assertEqual(quantize_scaled_int(0.12345678), 12_345_678)
        self.assertEqual(quantize_scaled_int(-1.5), -150_000_000)
        self.assertEqual(SCALE_FACTOR, 10**8)

    def test_five_slicing_and_order_modes_exact_equivalence(self) -> None:
        folder = ChamberShardFolder()
        signals = [
            self._signal(f"LOT-{(i % 3) + 1}", (i % 4) + 1, i + 1, 0.13 * (i - 5), -0.07 * (i - 3))
            for i in range(18)
        ]

        full = folder.fold_shard(signals, rule_version=1, shard_id="full")
        full_digest = compute_accum_parity_digest(full)

        # Single-record fold + merge
        single_shards = [folder.fold_shard([s], 1, f"s-{idx}") for idx, s in enumerate(signals)]
        merged_single = folder.merge_shards(single_shards, rule_version=1)

        # Micro-batch fold + merge
        micro_shards = [
            folder.fold_shard(signals[i : i + 5], 1, f"m-{i}")
            for i in range(0, len(signals), 5)
        ]
        merged_micro = folder.merge_shards(micro_shards, rule_version=1)

        # Shuffled order
        shuffled = list(signals)
        random.Random(101).shuffle(shuffled)
        merged_shuf = folder.merge_shards([folder.fold_shard(shuffled, 1, "shuf")], 1)

        # Multi-shard by chamber reversed
        by_chamber = {}
        for s in shuffled:
            by_chamber.setdefault(s.chamber_idx, []).append(s)
        chamber_shards = [
            folder.fold_shard(by_chamber[c], 1, f"c-{c}")
            for c in sorted(by_chamber.keys(), reverse=True)
        ]
        merged_chamber = folder.merge_shards(chamber_shards, 1)

        for result in (merged_single, merged_micro, merged_shuf, merged_chamber):
            self.assertEqual(result.parity_digest, full_digest)
            self.assertEqual(result.merged_accum.width_scaled_sum, full.width_scaled_sum)
            self.assertEqual(result.merged_accum.skew_scaled_sum, full.skew_scaled_sum)
            self.assertEqual(result.merged_accum.cross_scaled, full.cross_scaled)

    def test_masked_signals_contribute_strict_zero(self) -> None:
        folder = ChamberShardFolder()
        base = [
            self._signal("LOT-1", 1, 1, 0.4, -0.2),
            self._signal("LOT-1", 2, 2, -0.1, 0.3),
        ]
        padded = base + [
            self._signal("LOT-PAD", 1, 99, 999.0, 999.0, active=False),
            self._signal("LOT-PAD", 2, 100, -500.0, 500.0, active=False),
        ]
        acc_base = folder.fold_shard(base, 1, "base")
        acc_pad = folder.fold_shard(padded, 1, "padded")
        self.assertEqual(
            compute_accum_parity_digest(acc_base),
            compute_accum_parity_digest(acc_pad),
        )
        self.assertEqual(acc_pad.valid_count, 2)
        self.assertEqual(acc_pad.masked_count, 2)

    def test_late_lot_retraction_is_bit_exact(self) -> None:
        folder = ChamberShardFolder()
        lot_a = [
            self._signal("LOT-A", 1, 1, 0.25, 0.10),
            self._signal("LOT-A", 2, 2, -0.35, 0.22),
        ]
        lot_b = [
            self._signal("LOT-B", 1, 3, 1.45, -0.88),
            self._signal("LOT-B", 2, 4, 0.91, -0.44),
        ]
        combined = folder.fold_shard(lot_a + lot_b, 1, "ab")
        retracted = folder.retract_lot(combined, "LOT-B")
        only_a = folder.fold_shard(lot_a, 1, "a")

        self.assertEqual(retracted.parity_digest, compute_accum_parity_digest(only_a))
        self.assertEqual(retracted.merged_accum.valid_count, only_a.valid_count)
        self.assertEqual(retracted.merged_accum.width_scaled_sum, only_a.width_scaled_sum)
        self.assertEqual(retracted.merged_accum.skew_scaled_sum, only_a.skew_scaled_sum)
        self.assertIn("LOT-B", retracted.retracted_lots)

    def test_retract_unknown_lot_is_noop(self) -> None:
        folder = ChamberShardFolder()
        acc = folder.fold_shard([self._signal("LOT-A", 1, 1, 0.5, 0.2)], 1, "a")
        res = folder.retract_lot(acc, "LOT-NONEXISTENT")
        self.assertEqual(res.parity_digest, compute_accum_parity_digest(acc))
        self.assertEqual(res.merged_accum.valid_count, 1)

    def test_merge_mismatched_rule_version_raises(self) -> None:
        folder = ChamberShardFolder()
        s1 = folder.fold_shard([self._signal("LOT-A", 1, 1, 0.2, 0.1, rule_version=1)], 1, "v1")
        s2 = folder.fold_shard([self._signal("LOT-B", 1, 2, 0.3, 0.2, rule_version=2)], 2, "v2")
        with self.assertRaises(ValueError):
            folder.merge_shards([s1, s2], rule_version=1)

    def test_merge_empty_shards_returns_clean_zero_state(self) -> None:
        folder = ChamberShardFolder()
        res = folder.merge_shards([], rule_version=1)
        self.assertEqual(res.shard_count, 0)
        self.assertEqual(res.merged_accum.valid_count, 0)
        self.assertEqual(res.merged_accum.width_mean_residual, 0.0)


if __name__ == "__main__":
    unittest.main()
