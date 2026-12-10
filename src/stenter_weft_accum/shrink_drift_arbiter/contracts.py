from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class DriftPolicy:
    width_drift_ratio_limit: float = 0.85
    skew_drift_ratio_limit: float = 1.0
    std_amplification: float = 0.65
    isolation_logit_threshold: float = 2.4
    max_single_chamber_weight: float = 0.72


@dataclass(frozen=True)
class ChamberDriftScore:
    chamber_idx: int
    valid_count: int
    raw_logit: float
    stable_weight: float
    drift_severity: float
    isolated: bool
    reason: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "chamber_idx": self.chamber_idx,
            "valid_count": self.valid_count,
            "raw_logit": self.raw_logit,
            "stable_weight": self.stable_weight,
            "drift_severity": self.drift_severity,
            "isolated": self.isolated,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DriftVerdict:
    rule_version: int
    active_chamber_count: int
    max_logit: float
    weight_sum: float
    shannon_entropy: float
    global_alert: bool
    isolated_chambers: List[int] = field(default_factory=list)
    chamber_scores: List[ChamberDriftScore] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "active_chamber_count": self.active_chamber_count,
            "max_logit": self.max_logit,
            "weight_sum": self.weight_sum,
            "shannon_entropy": self.shannon_entropy,
            "global_alert": self.global_alert,
            "isolated_chambers": list(self.isolated_chambers),
            "chamber_scores": [item.to_dict() for item in self.chamber_scores],
        }
