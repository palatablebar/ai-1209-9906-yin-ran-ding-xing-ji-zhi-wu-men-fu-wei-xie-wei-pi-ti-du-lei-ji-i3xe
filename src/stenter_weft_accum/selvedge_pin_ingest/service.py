from __future__ import annotations

import hashlib
import math
from collections import deque
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Tuple

from .contracts import (
    CanonicalKey,
    IngestBatchResult,
    PinFrameSample,
    SanitizedPinFrame,
    SENTINEL_SKEW_LIMIT_DEG,
    SENTINEL_WIDTH_FLOOR_MM,
    WatermarkPolicy,
)


class SelvedgePinIngestor:
    """Ingests stenter pin-frame sensor streams with causal watermark fencing."""

    def __init__(self, policy: WatermarkPolicy) -> None:
        self._policy = policy
        self._deferred_ring: Deque[PinFrameSample] = deque(
            maxlen=max(16, policy.max_deferred_capacity)
        )
        self._seen_keys_ring: Deque[CanonicalKey] = deque(maxlen=65536)
        self._seen_keys_set: set[CanonicalKey] = set()

    @property
    def watermark_ms(self) -> int:
        return self._policy.watermark_ms

    @property
    def deferred_count(self) -> int:
        return len(self._deferred_ring)

    def advance_watermark(self, new_watermark_ms: int) -> List[PinFrameSample]:
        if new_watermark_ms < self._policy.watermark_ms:
            raise ValueError("Watermark cannot move backward monotonically")
        self._policy = WatermarkPolicy(
            watermark_ms=new_watermark_ms,
            max_skew_window_ms=self._policy.max_skew_window_ms,
            max_deferred_capacity=self._policy.max_deferred_capacity,
            min_width_mm=self._policy.min_width_mm,
            max_tension_n=self._policy.max_tension_n,
        )
        released: List[PinFrameSample] = []
        retained: List[PinFrameSample] = []
        while self._deferred_ring:
            item = self._deferred_ring.popleft()
            if item.event_ts_ms <= new_watermark_ms:
                released.append(item)
            else:
                retained.append(item)
        for item in retained:
            self._deferred_ring.append(item)
        return released

    def _classify_mask(self, sample: PinFrameSample) -> Tuple[bool, str]:
        if sample.is_seam_pad:
            return False, "seam_pad"
        if sample.is_pin_drop:
            return False, "pin_drop"
        if sample.sentinel_flag:
            return False, "sentinel_flag"
        values = (sample.width_mm, sample.weft_skew_deg, sample.pin_tension_n)
        if not all(math.isfinite(val) for val in values):
            return False, "non_finite"
        if sample.width_mm <= SENTINEL_WIDTH_FLOOR_MM or sample.width_mm < self._policy.min_width_mm:
            return False, "width_sentinel"
        if abs(sample.weft_skew_deg) > SENTINEL_SKEW_LIMIT_DEG:
            return False, "skew_out_of_range"
        if sample.pin_tension_n < 0.0 or sample.pin_tension_n > self._policy.max_tension_n:
            return False, "tension_out_of_range"
        return True, ""

    def _remember_key(self, key: CanonicalKey) -> bool:
        if key in self._seen_keys_set:
            return False
        if len(self._seen_keys_ring) == self._seen_keys_ring.maxlen:
            evicted = self._seen_keys_ring.popleft()
            self._seen_keys_set.discard(evicted)
        self._seen_keys_ring.append(key)
        self._seen_keys_set.add(key)
        return True

    def ingest_batch(
        self,
        samples: Iterable[PinFrameSample],
        override_watermark_ms: Optional[int] = None,
        deduplicate_session: bool = False,
    ) -> IngestBatchResult:
        cutoff_ms = (
            self._policy.watermark_ms
            if override_watermark_ms is None
            else override_watermark_ms
        )
        causal_cutoff = cutoff_ms + self._policy.max_skew_window_ms

        eligible_by_key: Dict[CanonicalKey, PinFrameSample] = {}
        future_count = 0
        duplicate_count = 0

        for sample in samples:
            if sample.event_ts_ms > causal_cutoff:
                future_count += 1
                self._deferred_ring.append(sample)
                continue
            key = sample.canonical_key
            if key in eligible_by_key:
                duplicate_count += 1
                continue
            if deduplicate_session and not self._remember_key(key):
                duplicate_count += 1
                continue
            eligible_by_key[key] = sample

        ordered_keys = sorted(eligible_by_key.keys())
        accepted: List[SanitizedPinFrame] = []
        active_count = 0
        masked_count = 0
        mask_breakdown: Dict[str, int] = {}

        for key in ordered_keys:
            sample = eligible_by_key[key]
            active, reason = self._classify_mask(sample)
            if active:
                active_count += 1
                frame = SanitizedPinFrame(
                    canonical_key=key,
                    lot_id=sample.lot_id,
                    chamber_idx=sample.chamber_idx,
                    seq_no=sample.seq_no,
                    event_ts_ms=sample.event_ts_ms,
                    width_mm=sample.width_mm,
                    weft_skew_deg=sample.weft_skew_deg,
                    pin_tension_n=sample.pin_tension_n,
                    active=True,
                    mask_reason="",
                )
            else:
                masked_count += 1
                mask_breakdown[reason] = mask_breakdown.get(reason, 0) + 1
                frame = SanitizedPinFrame(
                    canonical_key=key,
                    lot_id=sample.lot_id,
                    chamber_idx=sample.chamber_idx,
                    seq_no=sample.seq_no,
                    event_ts_ms=sample.event_ts_ms,
                    width_mm=0.0,
                    weft_skew_deg=0.0,
                    pin_tension_n=0.0,
                    active=False,
                    mask_reason=reason,
                )
            accepted.append(frame)

        digest = compute_canonical_stream_digest(accepted)
        return IngestBatchResult(
            accepted_frames=accepted,
            active_count=active_count,
            masked_count=masked_count,
            future_quarantined_count=future_count,
            duplicate_skipped_count=duplicate_count,
            effective_watermark_ms=causal_cutoff,
            canonical_digest=digest,
            mask_breakdown=mask_breakdown,
        )


def compute_canonical_stream_digest(frames: Sequence[SanitizedPinFrame]) -> str:
    hasher = hashlib.sha256()
    for frame in frames:
        if not frame.active:
            continue
        token = (
            f"{frame.lot_id}|{frame.chamber_idx}|{frame.seq_no}|"
            f"{frame.width_mm:.6f}|{frame.weft_skew_deg:.6f}|{frame.pin_tension_n:.4f}\n"
        )
        hasher.update(token.encode("utf-8"))
    return hasher.hexdigest()[:16]


def partition_by_chamber(
    frames: Sequence[SanitizedPinFrame],
) -> Dict[int, List[SanitizedPinFrame]]:
    grouped: Dict[int, List[SanitizedPinFrame]] = {}
    for frame in frames:
        grouped.setdefault(frame.chamber_idx, []).append(frame)
    for chamber_idx in grouped:
        grouped[chamber_idx].sort(key=lambda item: item.canonical_key)
    return grouped
