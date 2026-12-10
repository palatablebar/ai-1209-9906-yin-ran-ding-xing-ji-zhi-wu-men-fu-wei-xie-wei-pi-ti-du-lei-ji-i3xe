from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from stenter_weft_accum.chamber_shard_fold.contracts import ScaledMicroAccum
from stenter_weft_accum.stenter_state_wal.contracts import RuleVersionRecord
from stenter_weft_accum.weft_skew_scaler.contracts import ChamberMomentBucket

from .contracts import ChamberDriftScore, DriftPolicy, DriftVerdict

_EXP_UNDERFLOW_FLOOR = -700.0


def stable_normalized_weights(
    logits: Sequence[float],
    active_mask: Optional[Sequence[bool]] = None,
    temperature: float = 1.0,
) -> Tuple[List[float], float]:
    """Max-shifted exponential normalization immune to overflow and underflow."""
    if not logits:
        return [], 0.0
    temp = max(1e-6, abs(temperature))
    if active_mask is None:
        mask = [math.isfinite(val) for val in logits]
    else:
        if len(active_mask) != len(logits):
            raise ValueError("active_mask length must match logits length")
        mask = [bool(m) and math.isfinite(val) for m, val in zip(active_mask, logits)]

    active_indices = [idx for idx, flag in enumerate(mask) if flag]
    if not active_indices:
        return [0.0 for _ in logits], 0.0

    scaled = [logits[idx] / temp for idx in active_indices]
    max_scaled = max(scaled)
    exps: List[float] = []
    for val in scaled:
        shifted = val - max_scaled
        if shifted < _EXP_UNDERFLOW_FLOOR:
            exps.append(0.0)
        else:
            exps.append(math.exp(shifted))

    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(active_indices)
        weights = [0.0 for _ in logits]
        for idx in active_indices:
            weights[idx] = uniform
        return weights, max_scaled

    weights = [0.0 for _ in logits]
    for idx, exp_val in zip(active_indices, exps):
        weights[idx] = exp_val / total
    return weights, max_scaled


class ShrinkDriftArbiter:
    """Monitors per-chamber warp/weft shrinkage drift and isolates outlier chambers."""

    def __init__(self, policy: Optional[DriftPolicy] = None) -> None:
        self._policy = policy or DriftPolicy()

    def score_raw_logits(
        self,
        chamber_logits: Dict[int, float],
        active_counts: Dict[int, int],
        rule: RuleVersionRecord,
    ) -> DriftVerdict:
        ordered_ids = sorted(chamber_logits.keys())
        logits = [chamber_logits[cid] for cid in ordered_ids]
        counts = [active_counts.get(cid, 0) for cid in ordered_ids]
        mask = [cnt > 0 for cnt in counts]

        weights, max_scaled = stable_normalized_weights(
            logits=logits,
            active_mask=mask,
            temperature=rule.drift_temperature,
        )

        scores: List[ChamberDriftScore] = []
        isolated: List[int] = []
        active_chambers = sum(1 for flag in mask if flag)

        for cid, cnt, raw_logit, weight in zip(ordered_ids, counts, logits, weights):
            if cnt <= 0:
                scores.append(
                    ChamberDriftScore(
                        chamber_idx=cid,
                        valid_count=0,
                        raw_logit=0.0,
                        stable_weight=0.0,
                        drift_severity=0.0,
                        isolated=False,
                        reason="empty_or_masked",
                    )
                )
                continue

            reasons: List[str] = []
            if raw_logit >= self._policy.isolation_logit_threshold:
                reasons.append("drift_logit_exceeded")
            if active_chambers >= 2 and weight > self._policy.max_single_chamber_weight:
                reasons.append("dominant_drift_weight")
            is_isolated = bool(reasons)
            if is_isolated:
                isolated.append(cid)
            scores.append(
                ChamberDriftScore(
                    chamber_idx=cid,
                    valid_count=cnt,
                    raw_logit=raw_logit,
                    stable_weight=weight,
                    drift_severity=max(0.0, raw_logit),
                    isolated=is_isolated,
                    reason=",".join(reasons) if reasons else "nominal",
                )
            )

        entropy = 0.0
        for weight in weights:
            if weight > 0.0:
                entropy -= weight * math.log(weight)

        return DriftVerdict(
            rule_version=rule.rule_version,
            active_chamber_count=active_chambers,
            max_logit=max_scaled,
            weight_sum=sum(weights),
            shannon_entropy=entropy,
            global_alert=len(isolated) > 0,
            isolated_chambers=isolated,
            chamber_scores=scores,
        )

    def arbitrate(
        self,
        buckets: Dict[int, ChamberMomentBucket],
        accum: ScaledMicroAccum,
        rule: RuleVersionRecord,
    ) -> DriftVerdict:
        all_chambers = sorted(set(buckets.keys()) | set(accum.chamber_slots.keys()))
        chamber_logits: Dict[int, float] = {}
        active_counts: Dict[int, int] = {}

        skew_limit = max(1e-6, abs(rule.max_skew_deg))

        for cid in all_chambers:
            bucket = buckets.get(cid)
            slot = accum.chamber_slots.get(cid)
            cnt = 0
            if slot is not None:
                cnt = slot.valid_count
            elif bucket is not None:
                cnt = bucket.valid_count
            active_counts[cid] = cnt

            if cnt <= 0:
                chamber_logits[cid] = 0.0
                continue

            width_res_mag = abs(slot.width_mean_residual) if slot is not None else 0.0
            skew_res_mag = abs(slot.skew_mean_residual) if slot is not None else 0.0

            std_term = 0.0
            if bucket is not None and bucket.valid_count > 0:
                std_term = (
                    (bucket.width_std / 25.0) + (bucket.skew_std / skew_limit)
                ) * self._policy.std_amplification

            raw_logit = (
                (width_res_mag / max(1e-6, self._policy.width_drift_ratio_limit))
                + (skew_res_mag / max(1e-6, self._policy.skew_drift_ratio_limit))
                + std_term
            )
            chamber_logits[cid] = raw_logit

        return self.score_raw_logits(chamber_logits, active_counts, rule)
