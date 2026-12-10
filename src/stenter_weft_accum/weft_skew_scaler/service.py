from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from stenter_weft_accum.selvedge_pin_ingest.contracts import SanitizedPinFrame
from stenter_weft_accum.stenter_state_wal.contracts import RuleVersionRecord

from .contracts import ChamberMomentBucket, NormalizedPinSignal, ScalingReport

DECIMAL_PRECISION = 34
ZERO_VAR_EPS = 1e-12
DEFAULT_WIDTH_TOLERANCE_MM = 25.0
DEFAULT_NOMINAL_TENSION_N = 50.0


def _dec(value: float | str | int | Decimal) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(repr(value)) if isinstance(value, float) else Decimal(value)


def _compute_shifted_stats(
    values: Sequence[float],
) -> Tuple[Decimal, Decimal, Decimal, float, float, bool]:
    """Anchor-shifted centered moments avoiding cancellation under large baselines."""
    if not values:
        zero = Decimal(0)
        return zero, zero, zero, 0.0, 0.0, True
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        dec_vals = [_dec(v) for v in values]
        anchor = min(dec_vals)
        shifted = [v - anchor for v in dec_vals]
        count = Decimal(len(shifted))
        offset_sum = sum(shifted, Decimal(0))
        shifted_mean = offset_sum / count
        m2 = sum((s - shifted_mean) * (s - shifted_mean) for s in shifted)
        variance = max(0.0, float(m2 / count))
        zero_var = variance <= ZERO_VAR_EPS
        return anchor, offset_sum, m2, float(anchor + shifted_mean), (0.0 if zero_var else math.sqrt(variance)), zero_var


def _merge_axis_moments(
    n_a: Decimal, a_anchor: str, a_sum: str, a_m2: str,
    n_b: Decimal, b_anchor: str, b_sum: str, b_m2: str,
) -> Tuple[str, str, str, float, float, bool]:
    n_tot = n_a + n_b
    aa, sa, m2a = _dec(a_anchor), _dec(a_sum), _dec(a_m2)
    ab, sb, m2b = _dec(b_anchor), _dec(b_sum), _dec(b_m2)
    anchor = min(aa, ab)
    sum_tot = sa + n_a * (aa - anchor) + sb + n_b * (ab - anchor)
    delta = (ab + sb / n_b) - (aa + sa / n_a)
    m2_tot = m2a + m2b + (delta * delta * n_a * n_b / n_tot)
    mean_tot = anchor + (sum_tot / n_tot)
    var = max(0.0, float(m2_tot / n_tot))
    zero_var = var <= ZERO_VAR_EPS
    return str(anchor), str(sum_tot), str(m2_tot), float(mean_tot), (0.0 if zero_var else math.sqrt(var)), zero_var


def empty_chamber_bucket(chamber_idx: int, masked_count: int = 0) -> ChamberMomentBucket:
    return ChamberMomentBucket(
        chamber_idx, 0, masked_count, "0", "0", "0", "0", "0", "0", 0.0, 0.0, 0.0, 0.0, True
    )


def _compute_bucket_map(
    frames: Sequence[SanitizedPinFrame],
) -> Tuple[Dict[int, ChamberMomentBucket], List[int], List[int]]:
    """Build per-chamber centered-moment buckets from a frame slice."""
    by_chamber_active: Dict[int, List[SanitizedPinFrame]] = {}
    by_chamber_masked: Dict[int, int] = {}
    for frame in frames:
        by_chamber_active.setdefault(frame.chamber_idx, [])
        by_chamber_masked.setdefault(frame.chamber_idx, 0)
        if frame.active:
            by_chamber_active[frame.chamber_idx].append(frame)
        else:
            by_chamber_masked[frame.chamber_idx] += 1

    buckets: Dict[int, ChamberMomentBucket] = {}
    empty_chambers: List[int] = []
    zero_var_chambers: List[int] = []

    for cid in sorted(by_chamber_active.keys()):
        active_list = by_chamber_active[cid]
        masked_cnt = by_chamber_masked[cid]
        if not active_list:
            buckets[cid] = empty_chamber_bucket(cid, masked_count=masked_cnt)
            empty_chambers.append(cid)
            zero_var_chambers.append(cid)
            continue
        wa, ws, wm2, w_mean, w_std, w_zero = _compute_shifted_stats([f.width_mm for f in active_list])
        sa, ss, sm2, s_mean, s_std, s_zero = _compute_shifted_stats([f.weft_skew_deg for f in active_list])
        zero_guard = w_zero or s_zero
        if zero_guard:
            zero_var_chambers.append(cid)
        buckets[cid] = ChamberMomentBucket(
            cid, len(active_list), masked_cnt,
            str(wa), str(ws), str(wm2), str(sa), str(ss), str(sm2),
            w_mean, w_std, s_mean, s_std, zero_guard,
        )
    return buckets, empty_chambers, zero_var_chambers


def merge_chamber_buckets(
    left: ChamberMomentBucket, right: ChamberMomentBucket
) -> ChamberMomentBucket:
    """Exact order-invariant parallel combination of two centered-moment buckets."""
    if left.chamber_idx != right.chamber_idx:
        raise ValueError(f"Cannot merge mismatched chambers {left.chamber_idx} and {right.chamber_idx}")
    total_masked = left.masked_count + right.masked_count
    if left.valid_count == 0 and right.valid_count == 0:
        return empty_chamber_bucket(left.chamber_idx, masked_count=total_masked)
    if left.valid_count == 0 or right.valid_count == 0:
        src = right if left.valid_count == 0 else left
        return ChamberMomentBucket(
            src.chamber_idx, src.valid_count, total_masked,
            src.width_anchor, src.width_offset_sum, src.width_m2,
            src.skew_anchor, src.skew_offset_sum, src.skew_m2,
            src.width_mean, src.width_std, src.skew_mean, src.skew_std, src.zero_var_guarded,
        )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        n_a, n_b = Decimal(left.valid_count), Decimal(right.valid_count)
        wa, ws, wm2, w_mean, w_std, w_zero = _merge_axis_moments(
            n_a, left.width_anchor, left.width_offset_sum, left.width_m2,
            n_b, right.width_anchor, right.width_offset_sum, right.width_m2,
        )
        sa, ss, sm2, s_mean, s_std, s_zero = _merge_axis_moments(
            n_a, left.skew_anchor, left.skew_offset_sum, left.skew_m2,
            n_b, right.skew_anchor, right.skew_offset_sum, right.skew_m2,
        )
        return ChamberMomentBucket(
            left.chamber_idx, left.valid_count + right.valid_count, total_masked,
            wa, ws, wm2, sa, ss, sm2, w_mean, w_std, s_mean, s_std, w_zero or s_zero,
        )


def merge_bucket_maps(
    maps: Iterable[Dict[int, ChamberMomentBucket]],
) -> Dict[int, ChamberMomentBucket]:
    merged: Dict[int, ChamberMomentBucket] = {}
    for bucket_map in maps:
        for cid in sorted(bucket_map.keys()):
            merged[cid] = (
                bucket_map[cid]
                if cid not in merged
                else merge_chamber_buckets(merged[cid], bucket_map[cid])
            )
    return dict(sorted(merged.items()))


class WeftSkewScaler:
    """Computes cancellation-safe chamber moments and rule-anchored residuals."""

    def __init__(
        self,
        width_tolerance_mm: float = DEFAULT_WIDTH_TOLERANCE_MM,
        nominal_tension_n: float = DEFAULT_NOMINAL_TENSION_N,
    ) -> None:
        self._width_tol = max(1e-6, width_tolerance_mm)
        self._nominal_tension = max(1e-6, nominal_tension_n)

    def scale_frames(
        self,
        frames: Sequence[SanitizedPinFrame],
        rule: RuleVersionRecord,
        reference_buckets: Optional[Dict[int, ChamberMomentBucket]] = None,
    ) -> ScalingReport:
        buckets, empty_chambers, zero_var_chambers = _compute_bucket_map(frames)

        signals: List[NormalizedPinSignal] = []
        valid_frames = 0
        masked_frames = 0
        skew_scale = max(abs(rule.max_skew_deg), 1e-6)

        for frame in sorted(frames, key=lambda item: item.canonical_key):
            if not frame.active:
                masked_frames += 1
                signals.append(
                    NormalizedPinSignal(
                        frame.canonical_key, frame.lot_id, frame.chamber_idx, frame.seq_no,
                        0.0, 0.0, 0.0, False, rule.rule_version,
                    )
                )
                continue
            valid_frames += 1
            if reference_buckets and frame.chamber_idx in reference_buckets:
                ref = reference_buckets[frame.chamber_idx]
                w_res = 0.0 if ref.width_std <= ZERO_VAR_EPS else (frame.width_mm - ref.width_mean) / ref.width_std
                s_res = 0.0 if ref.skew_std <= ZERO_VAR_EPS else (frame.weft_skew_deg - ref.skew_mean) / ref.skew_std
            else:
                w_res = (frame.width_mm - rule.target_width_mm) / self._width_tol
                s_res = frame.weft_skew_deg / skew_scale
            signals.append(
                NormalizedPinSignal(
                    frame.canonical_key, frame.lot_id, frame.chamber_idx, frame.seq_no,
                    w_res, s_res, frame.pin_tension_n / self._nominal_tension, True, rule.rule_version,
                )
            )

        return ScalingReport(
            rule.rule_version, len(frames), valid_frames, masked_frames,
            empty_chambers, zero_var_chambers, buckets, signals,
        )
