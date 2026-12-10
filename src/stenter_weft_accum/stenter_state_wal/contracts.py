from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple


class OptimisticLockError(RuntimeError):
    """Raised when an expected rule version or generation conflicts with WAL state."""


class UnknownRuleVersionError(KeyError):
    """Raised when attempting to activate or roll back to a non-existent rule version."""


@dataclass(frozen=True)
class RuleVersionRecord:
    rule_version: int
    generation_id: int
    rule_label: str
    target_width_mm: float
    max_skew_deg: float
    overfeed_lr: float
    clip_norm: float
    drift_temperature: float
    active: bool = True

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BatchReceipt:
    batch_key: str
    rule_version: int
    generation_id: int
    lot_id: str
    sample_count: int
    valid_count: int
    digest: str
    status: str
    duplicate_replay: bool = False

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointSnapshot:
    checkpoint_id: int
    rule_version: int
    generation_id: int
    watermark_ms: int
    step_count: int
    total_valid_count: int
    width_scaled_sum: int
    skew_scaled_sum: int
    overfeed_param: float
    expand_param: float
    parity_digest: str
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BatchLedgerMeta:
    batch_key: str
    rule_version: int
    generation_id: int
    lot_id: str
    ordinal: int
    watermark_ms: int
    commit_step: bool
    settled: bool
    status: str
    digest: str
    lot_ids: Tuple[str, ...] = ()
    commit_held: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "batch_key": self.batch_key, "rule_version": self.rule_version,
            "generation_id": self.generation_id, "lot_id": self.lot_id,
            "ordinal": self.ordinal, "watermark_ms": self.watermark_ms,
            "commit_step": self.commit_step, "settled": self.settled,
            "status": self.status, "digest": self.digest,
            "lot_ids": list(self.lot_ids), "commit_held": self.commit_held,
        }


@dataclass(frozen=True)
class RollbackAudit:
    previous_version: int
    previous_generation: int
    restored_version: int
    new_generation: int
    invalidated_batches: int
    restored_checkpoint: Optional[CheckpointSnapshot]
    reason: str

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        if self.restored_checkpoint is not None:
            data["restored_checkpoint"] = self.restored_checkpoint.to_dict()
        return data
