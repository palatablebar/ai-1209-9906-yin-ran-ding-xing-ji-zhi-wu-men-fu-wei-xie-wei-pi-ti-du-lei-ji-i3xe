from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class GradStepConfig:
    decay_rate: float = 0.08
    weight_decay: float = 0.005
    cross_coupling_num: int = 15
    cross_coupling_den: int = 100
    tension_coupling_num: int = 10
    tension_coupling_den: int = 100
    initial_overfeed: float = 0.0
    initial_expand: float = 0.0


@dataclass(frozen=True)
class GradAccumulatorSnapshot:
    rule_version: int
    generation_id: int
    step_count: int
    micro_batches_folded: int
    accum_valid_count: int
    overfeed_grad_scaled: int
    expand_grad_scaled: int
    overfeed_param: float
    expand_param: float
    stale_generation_resets: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "rule_version": self.rule_version,
            "generation_id": self.generation_id,
            "step_count": self.step_count,
            "micro_batches_folded": self.micro_batches_folded,
            "accum_valid_count": self.accum_valid_count,
            "overfeed_grad_scaled": self.overfeed_grad_scaled,
            "expand_grad_scaled": self.expand_grad_scaled,
            "overfeed_param": self.overfeed_param,
            "expand_param": self.expand_param,
            "stale_generation_resets": self.stale_generation_resets,
        }


@dataclass(frozen=True)
class StepDecision:
    applied: bool
    rule_version: int
    generation_id: int
    step_count: int
    valid_count: int
    isolated_stale_generation: bool
    raw_overfeed_grad: float
    raw_expand_grad: float
    grad_norm: float
    clip_ratio: float
    effective_lr: float
    new_overfeed_param: float
    new_expand_param: float
    step_digest: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "applied": self.applied,
            "rule_version": self.rule_version,
            "generation_id": self.generation_id,
            "step_count": self.step_count,
            "valid_count": self.valid_count,
            "isolated_stale_generation": self.isolated_stale_generation,
            "raw_overfeed_grad": self.raw_overfeed_grad,
            "raw_expand_grad": self.raw_expand_grad,
            "grad_norm": self.grad_norm,
            "clip_ratio": self.clip_ratio,
            "effective_lr": self.effective_lr,
            "new_overfeed_param": self.new_overfeed_param,
            "new_expand_param": self.new_expand_param,
            "step_digest": self.step_digest,
        }
