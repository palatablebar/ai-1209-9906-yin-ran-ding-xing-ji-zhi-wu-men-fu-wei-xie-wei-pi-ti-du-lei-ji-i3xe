from __future__ import annotations

import hashlib
import math
from typing import Optional

from stenter_weft_accum.chamber_shard_fold.contracts import (
    SCALE_FACTOR,
    ScaledMicroAccum,
)
from stenter_weft_accum.stenter_state_wal.contracts import RuleVersionRecord

from .contracts import (
    GradAccumulatorSnapshot,
    GradStepConfig,
    StepDecision,
)


def _int_ratio(value: int, num: int, den: int) -> int:
    if value >= 0:
        return (value * num + den // 2) // den
    return -((-value * num + den // 2) // den)


class OverfeedGradStepper:
    """Batch-invariant micro-batch gradient accumulator with generation isolation."""

    def __init__(
        self,
        initial_rule: RuleVersionRecord,
        config: Optional[GradStepConfig] = None,
    ) -> None:
        self._cfg = config or GradStepConfig()
        self._rule_version = initial_rule.rule_version
        self._generation_id = initial_rule.generation_id
        self._step_count = 0
        self._micro_batches_folded = 0
        self._accum_valid_count = 0
        self._skew_scaled_sum = 0
        self._cross_scaled_sum = 0
        self._width_scaled_sum = 0
        self._tension_bias_scaled_sum = 0
        self._overfeed_param = self._cfg.initial_overfeed
        self._expand_param = self._cfg.initial_expand
        self._stale_resets = 0
        self._last_isolated_stale = False

    def _effective_grad_scaled(self) -> tuple[int, int]:
        cross_term = _int_ratio(
            self._cross_scaled_sum,
            self._cfg.cross_coupling_num,
            self._cfg.cross_coupling_den,
        )
        tension_term = _int_ratio(
            self._tension_bias_scaled_sum,
            self._cfg.tension_coupling_num,
            self._cfg.tension_coupling_den,
        )
        return (
            self._skew_scaled_sum + cross_term,
            self._width_scaled_sum + tension_term,
        )

    def snapshot(self) -> GradAccumulatorSnapshot:
        overfeed_scaled, expand_scaled = self._effective_grad_scaled()
        return GradAccumulatorSnapshot(
            rule_version=self._rule_version,
            generation_id=self._generation_id,
            step_count=self._step_count,
            micro_batches_folded=self._micro_batches_folded,
            accum_valid_count=self._accum_valid_count,
            overfeed_grad_scaled=overfeed_scaled,
            expand_grad_scaled=expand_scaled,
            overfeed_param=self._overfeed_param,
            expand_param=self._expand_param,
            stale_generation_resets=self._stale_resets,
        )

    def _clear_pending_micro_grads(self) -> None:
        self._micro_batches_folded = 0
        self._accum_valid_count = 0
        self._skew_scaled_sum = 0
        self._cross_scaled_sum = 0
        self._width_scaled_sum = 0
        self._tension_bias_scaled_sum = 0

    def isolate_generation(
        self,
        rule: RuleVersionRecord,
        restored_overfeed: Optional[float] = None,
        restored_expand: Optional[float] = None,
        restored_step_count: Optional[int] = None,
    ) -> bool:
        changed = (
            rule.rule_version != self._rule_version
            or rule.generation_id != self._generation_id
        )
        if not changed:
            return False
        self._clear_pending_micro_grads()
        self._rule_version = rule.rule_version
        self._generation_id = rule.generation_id
        self._stale_resets += 1
        self._last_isolated_stale = True
        if restored_overfeed is not None:
            self._overfeed_param = restored_overfeed
        if restored_expand is not None:
            self._expand_param = restored_expand
        if restored_step_count is not None:
            self._step_count = restored_step_count
        return True

    def restore_baseline(
        self,
        rule: RuleVersionRecord,
        overfeed_param: float,
        expand_param: float,
        step_count: int,
    ) -> None:
        """Reset the stepper to a generation's deterministic replay origin."""
        self._clear_pending_micro_grads()
        self._rule_version = rule.rule_version
        self._generation_id = rule.generation_id
        self._overfeed_param = overfeed_param
        self._expand_param = expand_param
        self._step_count = step_count
        self._last_isolated_stale = False

    def accumulate_micro_batch(
        self,
        accum: ScaledMicroAccum,
        rule: RuleVersionRecord,
    ) -> bool:
        """Fold one scaled micro-batch into the integer gradient buffer."""
        if accum.rule_version != rule.rule_version:
            raise ValueError(
                f"Micro-batch rule_version={accum.rule_version} mismatches active rule {rule.rule_version}"
            )
        isolated = self.isolate_generation(rule)
        if accum.valid_count == 0:
            return isolated

        self._skew_scaled_sum += accum.skew_scaled_sum
        self._cross_scaled_sum += accum.cross_scaled
        self._width_scaled_sum += accum.width_scaled_sum
        self._tension_bias_scaled_sum += (
            accum.tension_scaled_sum - accum.valid_count * SCALE_FACTOR
        )
        self._accum_valid_count += accum.valid_count
        self._micro_batches_folded += 1
        return isolated

    def compute_effective_lr(self, rule: RuleVersionRecord) -> float:
        denom = math.sqrt(1.0 + self._step_count * max(0.0, self._cfg.decay_rate))
        return max(1e-9, rule.overfeed_lr / denom)

    def commit_step(self, rule: RuleVersionRecord) -> StepDecision:
        """Materialize accumulated micro-batch gradients into one exact optimizer step."""
        isolated = self.isolate_generation(rule)
        reported_isolated = isolated or self._last_isolated_stale
        self._last_isolated_stale = False

        if self._accum_valid_count == 0:
            digest = self._compute_step_digest(0, 0.0, 0.0)
            return StepDecision(
                applied=False,
                rule_version=self._rule_version,
                generation_id=self._generation_id,
                step_count=self._step_count,
                valid_count=0,
                isolated_stale_generation=reported_isolated,
                raw_overfeed_grad=0.0,
                raw_expand_grad=0.0,
                grad_norm=0.0,
                clip_ratio=1.0,
                effective_lr=self.compute_effective_lr(rule),
                new_overfeed_param=self._overfeed_param,
                new_expand_param=self._expand_param,
                step_digest=digest,
            )

        n = self._accum_valid_count
        overfeed_grad_scaled, expand_grad_scaled = self._effective_grad_scaled()
        mean_overfeed = (overfeed_grad_scaled / n) / SCALE_FACTOR
        mean_expand = (expand_grad_scaled / n) / SCALE_FACTOR

        raw_overfeed = mean_overfeed + self._cfg.weight_decay * self._overfeed_param
        raw_expand = mean_expand + self._cfg.weight_decay * self._expand_param

        grad_norm = math.hypot(raw_overfeed, raw_expand)
        max_norm = max(1e-6, rule.clip_norm)
        clip_ratio = 1.0 if grad_norm <= max_norm else (max_norm / grad_norm)

        clipped_overfeed = raw_overfeed * clip_ratio
        clipped_expand = raw_expand * clip_ratio
        eff_lr = self.compute_effective_lr(rule)

        self._overfeed_param -= eff_lr * clipped_overfeed
        self._expand_param -= eff_lr * clipped_expand
        self._step_count += 1
        self._clear_pending_micro_grads()

        digest = self._compute_step_digest(n, clipped_overfeed, clipped_expand)
        return StepDecision(
            applied=True,
            rule_version=self._rule_version,
            generation_id=self._generation_id,
            step_count=self._step_count,
            valid_count=n,
            isolated_stale_generation=reported_isolated,
            raw_overfeed_grad=raw_overfeed,
            raw_expand_grad=raw_expand,
            grad_norm=grad_norm,
            clip_ratio=clip_ratio,
            effective_lr=eff_lr,
            new_overfeed_param=self._overfeed_param,
            new_expand_param=self._expand_param,
            step_digest=digest,
        )

    def _compute_step_digest(
        self, valid_count: int, grad_o: float, grad_e: float
    ) -> str:
        payload = (
            f"v{self._rule_version}|g{self._generation_id}|s{self._step_count}|"
            f"n{valid_count}|o={self._overfeed_param:.10f}|e={self._expand_param:.10f}|"
            f"go={grad_o:.10f}|ge={grad_e:.10f}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
