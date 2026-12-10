from __future__ import annotations

import math
import random
import unittest

from stenter_weft_accum.selvedge_pin_ingest import (
    PinFrameSample,
    SelvedgePinIngestor,
    WatermarkPolicy,
    partition_by_chamber,
)


class TestSelvedgePinIngest(unittest.TestCase):
    def _make_sample(
        self,
        lot_id: str = "LOT-001",
        chamber_idx: int = 1,
        seq_no: int = 1,
        event_ts_ms: int = 1000,
        width_mm: float = 1602.5,
        weft_skew_deg: float = 0.45,
        pin_tension_n: float = 48.0,
        is_seam_pad: bool = False,
        is_pin_drop: bool = False,
        sentinel_flag: bool = False,
    ) -> PinFrameSample:
        return PinFrameSample(
            lot_id=lot_id,
            chamber_idx=chamber_idx,
            seq_no=seq_no,
            event_ts_ms=event_ts_ms,
            width_mm=width_mm,
            weft_skew_deg=weft_skew_deg,
            pin_tension_n=pin_tension_n,
            is_seam_pad=is_seam_pad,
            is_pin_drop=is_pin_drop,
            sentinel_flag=sentinel_flag,
        )

    def test_canonical_sort_order_invariance(self) -> None:
        samples = [
            self._make_sample("LOT-B", 2, 3, 1000, 1601.0, 0.2),
            self._make_sample("LOT-A", 1, 2, 1010, 1598.5, -0.3),
            self._make_sample("LOT-A", 1, 1, 1020, 1600.0, 0.1),
            self._make_sample("LOT-B", 1, 1, 1030, 1604.2, 0.5),
        ]
        shuffled = list(samples)
        random.Random(7).shuffle(shuffled)

        ing1 = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=2000))
        ing2 = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=2000))
        res1 = ing1.ingest_batch(samples)
        res2 = ing2.ingest_batch(shuffled)

        self.assertEqual(res1.canonical_digest, res2.canonical_digest)
        self.assertEqual(
            [f.canonical_key for f in res1.accepted_frames],
            [("LOT-A", 1, 1), ("LOT-A", 1, 2), ("LOT-B", 1, 1), ("LOT-B", 2, 3)],
        )

    def test_causal_watermark_fences_future_samples(self) -> None:
        samples = [
            self._make_sample(seq_no=1, event_ts_ms=1000),
            self._make_sample(seq_no=2, event_ts_ms=1500),
            self._make_sample(seq_no=3, event_ts_ms=1501),
            self._make_sample(seq_no=4, event_ts_ms=9999),
        ]
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=1500))
        res = ingestor.ingest_batch(samples)

        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.future_quarantined_count, 2)
        self.assertEqual(ingestor.deferred_count, 2)
        self.assertEqual([f.seq_no for f in res.accepted_frames], [1, 2])

    def test_advance_watermark_releases_deferred_frames(self) -> None:
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=1000))
        samples = [
            self._make_sample(seq_no=1, event_ts_ms=1000),
            self._make_sample(seq_no=2, event_ts_ms=1200),
            self._make_sample(seq_no=3, event_ts_ms=1800),
        ]
        ingestor.ingest_batch(samples)
        released = ingestor.advance_watermark(1500)
        self.assertEqual([s.seq_no for s in released], [2])
        self.assertEqual(ingestor.deferred_count, 1)

    def test_backward_watermark_rejected(self) -> None:
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=2000))
        with self.assertRaises(ValueError):
            ingestor.advance_watermark(1999)

    def test_seam_pin_drop_sentinel_and_non_finite_masked_zero(self) -> None:
        samples = [
            self._make_sample(seq_no=1, width_mm=1600.0, weft_skew_deg=0.4),
            self._make_sample(seq_no=2, width_mm=1600.0, is_seam_pad=True),
            self._make_sample(seq_no=3, width_mm=1600.0, is_pin_drop=True),
            self._make_sample(seq_no=4, width_mm=-999.0),
            self._make_sample(seq_no=5, width_mm=math.nan),
            self._make_sample(seq_no=6, weft_skew_deg=math.inf),
            self._make_sample(seq_no=7, sentinel_flag=True),
        ]
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=2000))
        res = ingestor.ingest_batch(samples)

        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 6)
        masked_frames = [f for f in res.accepted_frames if not f.active]
        for frame in masked_frames:
            self.assertEqual(frame.width_mm, 0.0)
            self.assertEqual(frame.weft_skew_deg, 0.0)
            self.assertEqual(frame.pin_tension_n, 0.0)

    def test_duplicate_canonical_key_deduplication(self) -> None:
        samples = [
            self._make_sample("LOT-1", 1, 10, 1000, 1601.0),
            self._make_sample("LOT-1", 1, 10, 1000, 1605.0),
            self._make_sample("LOT-1", 1, 11, 1005, 1602.0),
        ]
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=2000))
        res1 = ingestor.ingest_batch(samples, deduplicate_session=True)
        res2 = ingestor.ingest_batch(samples, deduplicate_session=True)
        self.assertEqual(res1.active_count, 2)
        self.assertEqual(res1.duplicate_skipped_count, 1)
        self.assertEqual(res2.active_count, 0)
        self.assertEqual(res2.duplicate_skipped_count, 3)

    def test_partition_by_chamber_preserves_canonical_order(self) -> None:
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=2000))
        samples = [
            self._make_sample("LOT-2", 3, 2),
            self._make_sample("LOT-1", 1, 5),
            self._make_sample("LOT-1", 3, 1),
            self._make_sample("LOT-1", 1, 2),
        ]
        res = ingestor.ingest_batch(samples)
        grouped = partition_by_chamber(res.accepted_frames)
        self.assertEqual(sorted(grouped.keys()), [1, 3])
        self.assertEqual([f.seq_no for f in grouped[1]], [2, 5])
        self.assertEqual([f.lot_id for f in grouped[3]], ["LOT-1", "LOT-2"])


if __name__ == "__main__":
    unittest.main()
