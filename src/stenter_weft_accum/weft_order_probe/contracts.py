from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class ParityCaseResult:
    mode_name: str
    valid_count: int
    masked_count: int
    width_mean: float
    skew_mean: float
    overfeed_param: float
    expand_param: float
    parity_digest: str
    step_digest: str
    max_abs_delta: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ParityProbeReport:
    passed: bool
    tolerance: float
    max_abs_delta: float
    baseline_digest: str
    baseline_step_digest: str
    cases: List[ParityCaseResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed, "tolerance": self.tolerance, "max_abs_delta": self.max_abs_delta,
            "baseline_digest": self.baseline_digest, "baseline_step_digest": self.baseline_step_digest,
            "cases": [item.to_dict() for item in self.cases],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    passed: bool
    parity_report: ParityProbeReport
    retraction_exact: bool
    rollback_isolated: bool
    future_fenced_count: int
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "passed": self.passed, "retraction_exact": self.retraction_exact,
            "rollback_isolated": self.rollback_isolated, "future_fenced_count": self.future_fenced_count,
            "parity": self.parity_report.to_dict(), "details": dict(self.details),
        }


@dataclass(frozen=True)
class BenchReport:
    items: int
    batches: int
    elapsed_sec: float
    throughput_items_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_kb: float
    bytes_per_item: float
    linear_memory_ok: bool

    def to_dict(self) -> Dict[str, object]:
        return {
            "items": self.items, "batches": self.batches,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4), "p95_ms": round(self.p95_ms, 4),
            "peak_kb": round(self.peak_kb, 2), "bytes_per_item": round(self.bytes_per_item, 2),
            "linear_memory_ok": self.linear_memory_ok,
        }
