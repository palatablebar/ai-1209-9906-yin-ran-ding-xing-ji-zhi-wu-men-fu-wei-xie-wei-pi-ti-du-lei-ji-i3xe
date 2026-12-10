from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

CanonicalKey = Tuple[str, int, int]

SENTINEL_WIDTH_FLOOR_MM = -900.0
SENTINEL_SKEW_LIMIT_DEG = 89.0


@dataclass(frozen=True)
class PinFrameSample:
    lot_id: str
    chamber_idx: int
    seq_no: int
    event_ts_ms: int
    width_mm: float
    weft_skew_deg: float
    pin_tension_n: float
    is_seam_pad: bool = False
    is_pin_drop: bool = False
    sentinel_flag: bool = False

    @property
    def canonical_key(self) -> CanonicalKey:
        return (self.lot_id, self.chamber_idx, self.seq_no)

    def to_dict(self) -> Dict[str, object]:
        return {
            "lot_id": self.lot_id,
            "chamber_idx": self.chamber_idx,
            "seq_no": self.seq_no,
            "event_ts_ms": self.event_ts_ms,
            "width_mm": self.width_mm,
            "weft_skew_deg": self.weft_skew_deg,
            "pin_tension_n": self.pin_tension_n,
            "is_seam_pad": self.is_seam_pad,
            "is_pin_drop": self.is_pin_drop,
            "sentinel_flag": self.sentinel_flag,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "PinFrameSample":
        return cls(
            lot_id=str(payload["lot_id"]),
            chamber_idx=int(payload["chamber_idx"]),
            seq_no=int(payload["seq_no"]),
            event_ts_ms=int(payload["event_ts_ms"]),
            width_mm=float(payload["width_mm"]),
            weft_skew_deg=float(payload["weft_skew_deg"]),
            pin_tension_n=float(payload.get("pin_tension_n", 42.0)),
            is_seam_pad=bool(payload.get("is_seam_pad", False)),
            is_pin_drop=bool(payload.get("is_pin_drop", False)),
            sentinel_flag=bool(payload.get("sentinel_flag", False)),
        )


@dataclass(frozen=True)
class SanitizedPinFrame:
    canonical_key: CanonicalKey
    lot_id: str
    chamber_idx: int
    seq_no: int
    event_ts_ms: int
    width_mm: float
    weft_skew_deg: float
    pin_tension_n: float
    active: bool
    mask_reason: str = ""


@dataclass(frozen=True)
class WatermarkPolicy:
    watermark_ms: int
    max_skew_window_ms: int = 0
    max_deferred_capacity: int = 2048
    min_width_mm: float = 100.0
    max_tension_n: float = 5000.0


@dataclass(frozen=True)
class IngestBatchResult:
    accepted_frames: List[SanitizedPinFrame]
    active_count: int
    masked_count: int
    future_quarantined_count: int
    duplicate_skipped_count: int
    effective_watermark_ms: int
    canonical_digest: str
    mask_breakdown: Dict[str, int] = field(default_factory=dict)

    def to_summary(self) -> Dict[str, object]:
        return {
            "accepted_total": len(self.accepted_frames),
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_quarantined_count": self.future_quarantined_count,
            "duplicate_skipped_count": self.duplicate_skipped_count,
            "effective_watermark_ms": self.effective_watermark_ms,
            "canonical_digest": self.canonical_digest,
            "mask_breakdown": dict(self.mask_breakdown),
        }
