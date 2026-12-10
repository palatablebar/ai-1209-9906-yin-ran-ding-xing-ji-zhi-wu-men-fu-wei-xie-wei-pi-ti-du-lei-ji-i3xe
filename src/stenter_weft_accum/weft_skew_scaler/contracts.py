from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from stenter_weft_accum.selvedge_pin_ingest.contracts import CanonicalKey


@dataclass(frozen=True)
class ChamberMomentBucket:
    chamber_idx: int
    valid_count: int
    masked_count: int
    width_anchor: str
    width_offset_sum: str
    width_m2: str
    skew_anchor: str
    skew_offset_sum: str
    skew_m2: str
    width_mean: float
    width_std: float
    skew_mean: float
    skew_std: float
    zero_var_guarded: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "chamber_idx": self.chamber_idx,
            "valid_count": self.valid_count,
            "masked_count": self.masked_count,
            "width_mean": self.width_mean,
            "width_std": self.width_std,
            "skew_mean": self.skew_mean,
            "skew_std": self.skew_std,
            "zero_var_guarded": self.zero_var_guarded,
        }


@dataclass(frozen=True)
class NormalizedPinSignal:
    canonical_key: CanonicalKey
    lot_id: str
    chamber_idx: int
    seq_no: int
    width_residual: float
    skew_residual: float
    tension_ratio: float
    active: bool
    rule_version: int


@dataclass(frozen=True)
class ScalingReport:
    rule_version: int
    total_frames: int
    valid_frames: int
    masked_frames: int
    empty_chambers: List[int]
    zero_var_chambers: List[int]
    buckets: Dict[int, ChamberMomentBucket] = field(default_factory=dict)
    signals: List[NormalizedPinSignal] = field(default_factory=list)

    def to_summary(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "total_frames": self.total_frames,
            "valid_frames": self.valid_frames,
            "masked_frames": self.masked_frames,
            "empty_chambers": list(self.empty_chambers),
            "zero_var_chambers": list(self.zero_var_chambers),
            "buckets": {str(k): v.to_dict() for k, v in sorted(self.buckets.items())},
        }
