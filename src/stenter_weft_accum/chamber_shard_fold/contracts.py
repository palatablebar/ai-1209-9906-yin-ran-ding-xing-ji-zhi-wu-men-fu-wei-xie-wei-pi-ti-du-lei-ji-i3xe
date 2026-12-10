from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

SCALE_FACTOR = 10**8
KEY_HASH_MODULUS = 1 << 128


@dataclass(frozen=True)
class ChamberScaledSlot:
    chamber_idx: int
    valid_count: int
    masked_count: int
    width_scaled_sum: int
    skew_scaled_sum: int
    width_sq_scaled: int
    skew_sq_scaled: int
    tension_scaled_sum: int

    @property
    def width_mean_residual(self) -> float:
        return 0.0 if self.valid_count == 0 else (self.width_scaled_sum / self.valid_count) / SCALE_FACTOR

    @property
    def skew_mean_residual(self) -> float:
        return 0.0 if self.valid_count == 0 else (self.skew_scaled_sum / self.valid_count) / SCALE_FACTOR

    def to_dict(self) -> Dict[str, object]:
        return {
            "chamber_idx": self.chamber_idx, "valid_count": self.valid_count,
            "masked_count": self.masked_count, "width_scaled_sum": self.width_scaled_sum,
            "skew_scaled_sum": self.skew_scaled_sum, "width_mean_residual": self.width_mean_residual,
            "skew_mean_residual": self.skew_mean_residual,
        }


@dataclass(frozen=True)
class LotScaledDelta:
    lot_id: str
    valid_count: int
    width_scaled_sum: int
    skew_scaled_sum: int
    width_sq_scaled: int
    skew_sq_scaled: int
    cross_scaled: int
    tension_scaled_sum: int
    key_hash_mod_sum: int
    per_chamber: Dict[int, ChamberScaledSlot] = field(default_factory=dict)


@dataclass(frozen=True)
class ScaledMicroAccum:
    shard_id: str
    rule_version: int
    valid_count: int
    masked_count: int
    width_scaled_sum: int
    skew_scaled_sum: int
    width_sq_scaled: int
    skew_sq_scaled: int
    cross_scaled: int
    tension_scaled_sum: int
    key_hash_mod_sum: int
    chamber_slots: Dict[int, ChamberScaledSlot] = field(default_factory=dict)
    lot_deltas: Dict[str, LotScaledDelta] = field(default_factory=dict)
    retracted_lots: List[str] = field(default_factory=list)

    @property
    def width_mean_residual(self) -> float:
        return 0.0 if self.valid_count == 0 else (self.width_scaled_sum / self.valid_count) / SCALE_FACTOR

    @property
    def skew_mean_residual(self) -> float:
        return 0.0 if self.valid_count == 0 else (self.skew_scaled_sum / self.valid_count) / SCALE_FACTOR

    def to_summary(self) -> Dict[str, object]:
        return {
            "shard_id": self.shard_id, "rule_version": self.rule_version,
            "valid_count": self.valid_count, "masked_count": self.masked_count,
            "width_scaled_sum": self.width_scaled_sum, "skew_scaled_sum": self.skew_scaled_sum,
            "width_mean_residual": self.width_mean_residual, "skew_mean_residual": self.skew_mean_residual,
            "retracted_lots": list(self.retracted_lots),
            "chambers": {str(cid): slot.to_dict() for cid, slot in sorted(self.chamber_slots.items())},
        }


@dataclass(frozen=True)
class ShardFoldResult:
    rule_version: int
    merged_accum: ScaledMicroAccum
    parity_digest: str
    shard_count: int
    retracted_lots: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version, "shard_count": self.shard_count,
            "parity_digest": self.parity_digest, "retracted_lots": list(self.retracted_lots),
            "merged": self.merged_accum.to_summary(),
        }
