from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Dict, List, Optional, Sequence, Tuple

from stenter_weft_accum.chamber_shard_fold.service import ChamberShardFolder, compute_accum_parity_digest
from stenter_weft_accum.overfeed_grad_step.service import OverfeedGradStepper
from stenter_weft_accum.selvedge_pin_ingest.contracts import PinFrameSample, WatermarkPolicy
from stenter_weft_accum.selvedge_pin_ingest.service import SelvedgePinIngestor
from stenter_weft_accum.shrink_drift_arbiter.service import ShrinkDriftArbiter
from stenter_weft_accum.stenter_state_wal.contracts import RuleVersionRecord
from stenter_weft_accum.weft_skew_scaler.contracts import ChamberMomentBucket
from stenter_weft_accum.weft_skew_scaler.service import WeftSkewScaler, merge_bucket_maps

from .contracts import BenchReport, FaultReplayReport, ParityCaseResult, ParityProbeReport


def generate_stenter_samples(
    count: int = 64, chambers: int = 4, lots: int = 4, seed: int = 9906,
    base_width_mm: float = 1600.0, base_ts_ms: int = 1_700_000_000_000,
    include_masked: bool = True, include_future: bool = False,
) -> List[PinFrameSample]:
    rng = random.Random(seed)
    samples: List[PinFrameSample] = []
    for idx in range(count):
        lot_id = f"LOT-{(idx % max(1, lots)) + 1:03d}"
        chamber_idx = (idx // max(1, lots)) % max(1, chambers) + 1
        ts_ms = base_ts_ms + (999_999 if (include_future and idx % 17 == 16) else idx * 50)
        seam_pad = include_masked and (idx % 13 == 12)
        pin_drop = include_masked and (idx % 19 == 18) and not seam_pad
        samples.append(
            PinFrameSample(
                lot_id, chamber_idx, idx + 1, ts_ms,
                base_width_mm + rng.uniform(-12.5, 14.5) + (chamber_idx - 2) * 1.35,
                rng.uniform(-1.9, 2.2) + (chamber_idx - 2.5) * 0.22,
                46.0 + rng.uniform(-5.0, 9.0) + chamber_idx * 1.2,
                seam_pad, pin_drop,
            )
        )
    return samples


class WeftOrderProbe:
    """Verifies six-mode batch invariance, fault recovery, and streaming memory bounds."""

    def __init__(self, tolerance: float = 1e-12) -> None:
        self._tolerance = tolerance
        self._scaler = WeftSkewScaler()
        self._folder = ChamberShardFolder()
        self._arbiter = ShrinkDriftArbiter()

    def _execute_sliced_mode(
        self, mode_name: str, slices: Sequence[Sequence[PinFrameSample]],
        rule: RuleVersionRecord, watermark_ms: int,
    ) -> Tuple[ParityCaseResult, Dict[int, ChamberMomentBucket]]:
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=watermark_ms))
        stepper = OverfeedGradStepper(initial_rule=rule)
        shard_accums = []
        bucket_maps: List[Dict[int, ChamberMomentBucket]] = []

        for shard_idx, batch in enumerate(slices):
            ingest_res = ingestor.ingest_batch(batch)
            scale_res = self._scaler.scale_frames(ingest_res.accepted_frames, rule)
            accum = self._folder.fold_shard(scale_res.signals, rule.rule_version, f"{mode_name}-{shard_idx}")
            shard_accums.append(accum)
            bucket_maps.append(scale_res.buckets)
            stepper.accumulate_micro_batch(accum, rule)

        merged_fold = self._folder.merge_shards(shard_accums, rule.rule_version)
        merged_buckets = merge_bucket_maps(bucket_maps)
        step = stepper.commit_step(rule)
        self._arbiter.arbitrate(merged_buckets, merged_fold.merged_accum, rule)

        total_valid = merged_fold.merged_accum.valid_count
        w_mean = sum(b.width_mean * b.valid_count for b in merged_buckets.values() if b.valid_count > 0) / total_valid if total_valid else 0.0
        s_mean = sum(b.skew_mean * b.valid_count for b in merged_buckets.values() if b.valid_count > 0) / total_valid if total_valid else 0.0
        case = ParityCaseResult(
            mode_name, total_valid, merged_fold.merged_accum.masked_count,
            w_mean, s_mean, step.new_overfeed_param, step.new_expand_param,
            merged_fold.parity_digest, step.step_digest, 0.0,
        )
        return case, merged_buckets

    def run_parity_probe(
        self, samples: Sequence[PinFrameSample], rule: RuleVersionRecord,
        watermark_ms: int, micro_batch_size: int = 7,
    ) -> ParityProbeReport:
        base_list = list(samples)
        rng = random.Random(4242)
        shuffled = list(base_list)
        rng.shuffle(shuffled)
        step_sz = max(1, micro_batch_size)
        micro_slices = [base_list[i : i + step_sz] for i in range(0, len(base_list), step_sz)]
        by_chamber: Dict[int, List[PinFrameSample]] = {}
        for item in shuffled:
            by_chamber.setdefault(item.chamber_idx, []).append(item)
        shard_slices = [by_chamber[cid] for cid in sorted(by_chamber.keys(), reverse=True)]
        padded = list(base_list) + [
            PinFrameSample(
                "LOT-PAD", (p % 4) + 1, 90_000 + p, watermark_ms - 10,
                -999.0 if p % 2 == 0 else 1600.0, 0.0, 0.0, p % 2 == 1, p % 2 == 0,
            )
            for p in range(6)
        ]
        rng.shuffle(padded)

        mode_specs = [
            ("full_batch", [base_list]), ("single_record", [[x] for x in base_list]),
            ("micro_batch", micro_slices), ("shuffled_order", [shuffled]),
            ("multi_shard", shard_slices), ("padded_seam", [padded]),
        ]
        raw_cases = [self._execute_sliced_mode(name, sl, rule, watermark_ms)[0] for name, sl in mode_specs]
        baseline = raw_cases[0]
        evaluated: List[ParityCaseResult] = []
        global_max = 0.0
        all_match = True
        for case in raw_cases:
            delta = max(
                abs(case.width_mean - baseline.width_mean),
                abs(case.skew_mean - baseline.skew_mean),
                abs(case.overfeed_param - baseline.overfeed_param),
                abs(case.expand_param - baseline.expand_param),
            )
            global_max = max(global_max, delta)
            ok = (
                delta <= self._tolerance
                and case.parity_digest == baseline.parity_digest
                and case.step_digest == baseline.step_digest
                and case.valid_count == baseline.valid_count
            )
            all_match = all_match and ok
            evaluated.append(
                ParityCaseResult(
                    case.mode_name, case.valid_count, case.masked_count, case.width_mean,
                    case.skew_mean, case.overfeed_param, case.expand_param,
                    case.parity_digest, case.step_digest, delta,
                )
            )
        return ParityProbeReport(all_match, self._tolerance, global_max, baseline.parity_digest, baseline.step_digest, evaluated)

    def run_fault_replay(self, rule_v1: RuleVersionRecord) -> FaultReplayReport:
        base_ts = 1_700_000_000_000
        wm = base_ts + 20_000
        samples = generate_stenter_samples(48, 4, 4, 9906, rule_v1.target_width_mm, base_ts, True, True)
        ingest_check = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=wm)).ingest_batch(samples)
        parity_report = self.run_parity_probe(samples, rule_v1, watermark_ms=wm)

        scale_all = self._scaler.scale_frames(ingest_check.accepted_frames, rule_v1)
        accum_all = self._folder.fold_shard(scale_all.signals, rule_v1.rule_version, "all")
        retracted = self._folder.retract_lot(accum_all, "LOT-002")
        without_lot2 = [f for f in ingest_check.accepted_frames if f.lot_id != "LOT-002"]
        accum_clean = self._folder.fold_shard(
            self._scaler.scale_frames(without_lot2, rule_v1).signals, rule_v1.rule_version, "clean"
        )
        clean_digest = compute_accum_parity_digest(accum_clean)
        retraction_exact = (
            retracted.parity_digest == clean_digest
            and retracted.merged_accum.width_scaled_sum == accum_clean.width_scaled_sum
            and retracted.merged_accum.skew_scaled_sum == accum_clean.skew_scaled_sum
        )

        rule_v2 = RuleVersionRecord(
            rule_v1.rule_version + 1, rule_v1.generation_id + 1, "canary-v2",
            rule_v1.target_width_mm + 40.0, rule_v1.max_skew_deg * 0.8,
            rule_v1.overfeed_lr * 1.5, rule_v1.clip_norm, rule_v1.drift_temperature, True,
        )
        rule_restored = RuleVersionRecord(
            rule_v1.rule_version, rule_v2.generation_id + 1, rule_v1.rule_label,
            rule_v1.target_width_mm, rule_v1.max_skew_deg, rule_v1.overfeed_lr,
            rule_v1.clip_norm, rule_v1.drift_temperature, True,
        )
        stepper = OverfeedGradStepper(initial_rule=rule_v1)
        accum_v2 = self._folder.fold_shard(
            self._scaler.scale_frames(ingest_check.accepted_frames[:12], rule_v2).signals, rule_v2.rule_version, "v2"
        )
        stepper.accumulate_micro_batch(accum_v2, rule_v2)
        isolated = stepper.isolate_generation(rule_restored, 0.0, 0.0, 0)
        stepper.accumulate_micro_batch(accum_clean, rule_restored)
        step_rb = stepper.commit_step(rule_restored)

        clean_stepper = OverfeedGradStepper(initial_rule=rule_restored)
        clean_stepper.accumulate_micro_batch(accum_clean, rule_restored)
        step_clean = clean_stepper.commit_step(rule_restored)
        rollback_isolated = (
            isolated
            and math.isclose(step_rb.new_overfeed_param, step_clean.new_overfeed_param, abs_tol=self._tolerance)
            and math.isclose(step_rb.new_expand_param, step_clean.new_expand_param, abs_tol=self._tolerance)
        )
        return FaultReplayReport(
            parity_report.passed and retraction_exact and rollback_isolated,
            parity_report, retraction_exact, rollback_isolated, ingest_check.future_quarantined_count,
            {
                "retracted_digest": retracted.parity_digest, "clean_digest": clean_digest,
                "rollback_overfeed_param": step_rb.new_overfeed_param,
                "clean_overfeed_param": step_clean.new_overfeed_param,
            },
        )

    def run_streaming_benchmark(
        self, items: int = 800, batches: int = 16, rule: Optional[RuleVersionRecord] = None
    ) -> BenchReport:
        active_rule = rule or RuleVersionRecord(1, 1, "bench-v1", 1600.0, 2.5, 0.04, 1.5, 1.0, True)
        n_items = max(16, items)
        n_batches = max(1, min(batches, n_items))
        per_batch = max(1, n_items // n_batches)
        base_ts = 1_700_000_000_000
        folder = ChamberShardFolder(track_lot_deltas=False)
        ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=base_ts + n_items * 100))
        stepper = OverfeedGradStepper(initial_rule=active_rule)

        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        latencies_ms: List[float] = []
        t_start = time.perf_counter()
        processed = 0
        for b_idx in range(n_batches):
            batch_samples = generate_stenter_samples(
                per_batch, 4, 2, 9906 + b_idx, active_rule.target_width_mm,
                base_ts + b_idx * per_batch * 50, True, False,
            )
            b_t0 = time.perf_counter()
            ing = ingestor.ingest_batch(batch_samples)
            scaled = self._scaler.scale_frames(ing.accepted_frames, active_rule)
            accum = folder.fold_shard(scaled.signals, active_rule.rule_version, f"b-{b_idx}")
            stepper.accumulate_micro_batch(accum, active_rule)
            stepper.commit_step(active_rule)
            latencies_ms.append((time.perf_counter() - b_t0) * 1000.0)
            processed += len(batch_samples)
        elapsed = max(1e-6, time.perf_counter() - t_start)
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        latencies_ms.sort()
        p50 = latencies_ms[len(latencies_ms) // 2]
        p95 = latencies_ms[max(0, min(len(latencies_ms) - 1, int(math.ceil(len(latencies_ms) * 0.95)) - 1))]
        return BenchReport(
            processed, n_batches, elapsed, processed / elapsed, p50, p95,
            peak_bytes / 1024.0, peak_bytes / max(1, processed),
            peak_bytes < max(2 * 1024 * 1024, processed * 8192),
        )
