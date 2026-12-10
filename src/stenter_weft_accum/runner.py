from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .chamber_shard_fold import (
    ChamberShardFolder,
    ScaledMicroAccum,
    compute_accum_parity_digest,
    empty_scaled_accum,
)
from .overfeed_grad_step import OverfeedGradStepper
from .selvedge_pin_ingest import (
    PinFrameSample,
    SanitizedPinFrame,
    SelvedgePinIngestor,
    WatermarkPolicy,
)
from .shrink_drift_arbiter import ShrinkDriftArbiter
from .stenter_state_wal import BatchLedgerMeta, RuleVersionRecord, StenterStateWALStore
from .weft_order_probe import WeftOrderProbe, generate_stenter_samples
from .weft_skew_scaler import (
    ChamberMomentBucket,
    ScalingReport,
    WeftSkewScaler,
    merge_bucket_maps,
)

#: Reasons surfaced in retraction receipts for the autonomous tuning-resume decision.
TUNING_REASON_STABLE = "reconciled_stable"
TUNING_REASON_DEFERRED = "awaiting_deferred_frames"
TUNING_REASON_UNSETTLED = "awaiting_unsettled_batches"


@dataclass(frozen=True)
class _BatchScaledShards:
    merged_accum: ScaledMicroAccum
    scaling: ScalingReport
    slices: Dict[str, Sequence[SanitizedPinFrame]]


class StenterWeftRunner:
    """End-to-end orchestrator propagating active stenter rules across all stages.

    Every accepted micro-batch is durably recorded in a WAL ledger. Retraction,
    out-of-order retry, and post-crash recovery all converge by deterministically
    replaying that ledger from a per-generation baseline, so overfeed tuning and
    drift alerts are always recomputed from the surviving lots rather than patched
    in place.
    """

    def __init__(
        self, db_path: str = ":memory:", initial_watermark_ms: int = 1_700_000_050_000
    ) -> None:
        self._lock = threading.RLock()
        self._store = StenterStateWALStore(db_path=db_path)
        self._active_rule: RuleVersionRecord = self._store.get_active_rule()
        self._ingestor = SelvedgePinIngestor(WatermarkPolicy(watermark_ms=initial_watermark_ms))
        self._scaler = WeftSkewScaler()
        self._folder = ChamberShardFolder(track_lot_deltas=True)
        self._stepper = OverfeedGradStepper(initial_rule=self._active_rule)
        self._arbiter = ShrinkDriftArbiter()
        self._probe = WeftOrderProbe()
        self._generation_accum: ScaledMicroAccum = empty_scaled_accum(self._active_rule.rule_version, "gen-accum")
        self._generation_buckets: Dict[int, ChamberMomentBucket] = {}
        self._last_drift_summary: Optional[Dict[str, object]] = None
        self._baseline: Dict[str, object] = self._store.ensure_generation_baseline(
            self._active_rule.generation_id, self._active_rule.rule_version,
            0.0, 0.0, 0, self._ingestor.watermark_ms,
        )
        self._recovered_batches = 0
        self._scaled_cache: Dict[Tuple[str, int], Tuple[Dict[int, ChamberMomentBucket], ScaledMicroAccum]] = {}
        self._frames_cache: Dict[str, List[SanitizedPinFrame]] = {}
        self._recover_generation()

    @property
    def store(self) -> StenterStateWALStore:
        return self._store

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _sync_rule_state(self) -> RuleVersionRecord:
        self._active_rule = self._store.get_active_rule()
        return self._active_rule

    # ------------------------------------------------------------------
    # Deterministic ledger replay
    # ------------------------------------------------------------------

    @staticmethod
    def _frame_from_ledger(row: Tuple[str, int, int, int, float, float, float, bool]) -> SanitizedPinFrame:
        lot_id, chamber_idx, seq_no, ts_ms, width_mm, skew_deg, tension_n, active = row
        return SanitizedPinFrame(
            (str(lot_id), int(chamber_idx), int(seq_no)), str(lot_id), int(chamber_idx), int(seq_no),
            int(ts_ms), float(width_mm), float(skew_deg), float(tension_n), bool(active),
            "" if active else "ledger_retained_mask",
        )

    def _fold_into_shards(
        self, frames: Sequence[SanitizedPinFrame], rule: RuleVersionRecord, batch_key: str,
    ) -> "_BatchScaledShards":
        """Fold a batch after slicing frames by lot.

        Scaling each lot slice against its own anchor makes the slice moments
        independent of other lots, so a later retraction can rescale just that
        slice. For an unretracted lot the combination is bit-identical to
        scaling the whole batch at once (see ``_replay_generation``).
        """
        by_lot: Dict[str, List[SanitizedPinFrame]] = {}
        for frame in frames:
            by_lot.setdefault(frame.lot_id, []).append(frame)
        slices: Dict[str, Sequence[SanitizedPinFrame]] = {}
        shards: List[ScaledMicroAccum] = []
        combined_buckets: Dict[int, ChamberMomentBucket] = {}
        valid = masked = 0
        empty: set[int] = set()
        zero_var: set[int] = set()
        for lot_id in sorted(by_lot):
            lot_frames = by_lot[lot_id]
            slice_report = self._scaler.scale_frames(lot_frames, rule)
            slice_accum = self._folder.fold_shard(slice_report.signals, rule.rule_version, f"{batch_key}:{lot_id}")
            slices[f"{batch_key}:{lot_id}"] = lot_frames
            shards.append(slice_accum)
            combined_buckets = merge_bucket_maps([combined_buckets, slice_report.buckets])
            valid += slice_report.valid_frames
            masked += slice_report.masked_frames
            empty.update(slice_report.empty_chambers)
            zero_var.update(slice_report.zero_var_chambers)
        merged = self._folder.merge_shards(shards, rule.rule_version)
        scaling = ScalingReport(
            rule.rule_version, len(frames), valid, masked, sorted(empty), sorted(zero_var),
            combined_buckets, [],
        )
        return _BatchScaledShards(merged.merged_accum, scaling, slices)

    def _slice_buckets(
        self, frames: Sequence[SanitizedPinFrame], rule: RuleVersionRecord,
    ) -> Tuple[Dict[int, ChamberMomentBucket], ScaledMicroAccum]:
        report = self._scaler.scale_frames(frames, rule)
        return report.buckets, self._folder.fold_shard(report.signals, rule.rule_version, "slice")

    def _batch_frames(self, batch_key: str) -> List[SanitizedPinFrame]:
        """Decode a ledger batch's immutable frames once and memoize them."""
        cached = self._frames_cache.get(batch_key)
        if cached is None:
            cached = [
                self._frame_from_ledger(row)
                for row in self._store.load_ledger_frames(batch_key)
            ]
            if len(self._frames_cache) >= 4096:
                self._frames_cache.clear()
            self._frames_cache[batch_key] = cached
        return cached

    def _scaled_batch(
        self, meta: BatchLedgerMeta, rule: RuleVersionRecord,
        retracted_lots: set[str],
    ) -> Tuple[Dict[int, ChamberMomentBucket], Optional[ScaledMicroAccum]]:
        """Recombine a batch's cached lot slices, dropping retracted lots.

        Rescaling only the surviving slices (not post-hoc subtraction) is what makes
        the retracted result identical to a fold that never saw the lot, while
        staying O(surviving slices x chambers) rather than rebuilding every frame.
        """
        frames = self._batch_frames(meta.batch_key)
        surviving_lots = sorted({frame.lot_id for frame in frames} - retracted_lots)
        if not surviving_lots:
            return {}, None
        buckets: Dict[int, ChamberMomentBucket] = {}
        shards: List[ScaledMicroAccum] = []
        for lot_id in surviving_lots:
            cache_key = (f"{meta.batch_key}:{lot_id}", rule.rule_version)
            cached = self._scaled_cache.get(cache_key)
            if cached is None:
                lot_frames = [frame for frame in frames if frame.lot_id == lot_id]
                cached = self._slice_buckets(lot_frames, rule)
                self._scaled_cache[cache_key] = cached
            slice_buckets, slice_accum = cached
            buckets = merge_bucket_maps([buckets, slice_buckets])
            shards.append(slice_accum)
        merged = self._folder.merge_shards(shards, rule.rule_version)
        return buckets, merged.merged_accum

    def _evaluate_tuning(self, rule: RuleVersionRecord) -> bool:
        """Decide whether held tuning may resume; persist and return the decision.

        Tuning is only stable once no causal frames remain deferred and no
        unsettled ledger rows exist. Until then commits stay held so the resumed
        replay judges one stable frame set.
        """
        deferred = self._ingestor.deferred_count
        unsettled = self._store.list_unsettled_batch_keys(rule.generation_id)
        if deferred > 0:
            pending, reason = True, TUNING_REASON_DEFERRED
        elif unsettled:
            pending, reason = True, TUNING_REASON_UNSETTLED
        else:
            pending, reason = False, TUNING_REASON_STABLE
        if pending != bool(self._baseline.get("tuning_pending")) or reason != self._baseline.get("tuning_reason"):
            self._store.set_tuning_pending(rule.generation_id, pending, reason)
            self._baseline = self._store.get_generation_baseline(rule.generation_id) or self._baseline
        return not pending

    def _replay_generation(self) -> List[BatchLedgerMeta]:
        """Rebuild accumulator, buckets, stepper and drift from the WAL ledger alone."""
        rule = self._sync_rule_state()
        gen = rule.generation_id
        baseline = self._store.get_generation_baseline(gen)
        if baseline is None:
            baseline = self._store.ensure_generation_baseline(
                gen, rule.rule_version, 0.0, 0.0, 0, self._ingestor.watermark_ms,
            )
        self._baseline = baseline
        self._generation_accum = empty_scaled_accum(rule.rule_version, "gen-replay")
        self._generation_buckets = {}
        self._last_drift_summary = None
        self._stepper.restore_baseline(
            rule, float(baseline["overfeed_param"]), float(baseline["expand_param"]),
            int(baseline["step_count"]),
        )
        applied = self._store.list_ledger_batches(gen)
        retracted_lots = set(self._store.list_retracted_lots())
        for meta in applied:
            buckets, shard = self._scaled_batch(meta, rule, retracted_lots)
            if shard is None:
                continue
            merged = self._folder.merge_shards([self._generation_accum, shard], rule.rule_version)
            self._generation_accum = merged.merged_accum
            self._generation_buckets = merge_bucket_maps([self._generation_buckets, buckets])
            if meta.commit_held:
                # Held commits are folded into the stepper by _settle_held_commits
                # at resume time, in ordinal order, exactly once.
                continue
            self._stepper.accumulate_micro_batch(shard, rule)
            if meta.commit_step:
                self._stepper.commit_step(rule)
        if applied:
            self._last_drift_summary = self._arbiter.arbitrate(
                self._generation_buckets, self._generation_accum, rule
            ).to_dict()
        return applied

    def _settle_held_commits(self, rule: RuleVersionRecord) -> bool:
        """Commit previously held batches exactly when tuning becomes stable.

        Held batches are already folded into the accumulator/buckets by replay;
        only their stepper commits were withheld, so we fold them in ordinal order.
        """
        if not self._evaluate_tuning(rule):
            return False
        held = [meta for meta in self._store.list_ledger_batches(rule.generation_id) if meta.commit_held]
        if not held:
            return False
        # Rebuild the stepper from the generation baseline, then re-apply every
        # non-held batch and the now-unheld batch in ledger order, once each.
        baseline = self._baseline
        self._stepper.restore_baseline(
            rule, float(baseline["overfeed_param"]), float(baseline["expand_param"]),
            int(baseline["step_count"]),
        )
        retracted_lots = set(self._store.list_retracted_lots())
        for meta in self._store.list_ledger_batches(rule.generation_id):
            _, shard = self._scaled_batch(meta, rule, retracted_lots)
            if shard is None:
                continue
            self._stepper.accumulate_micro_batch(shard, rule)
            if meta.commit_step:
                self._stepper.commit_step(rule)
        for meta in held:
            self._store.clear_commit_held(meta.batch_key)
        return True

    def _recover_generation(self) -> None:
        rule = self._sync_rule_state()
        self._replay_generation()
        pending = self._store.list_unsettled_batch_keys(rule.generation_id)
        if pending:
            self._recovered_batches = len(pending)
            self._store.mark_ledger_settled(pending)
        # Held commits left over from an interrupted pause are applied if the
        # recovered view is now stable (no deferred frames survive a restart).
        self._settle_held_commits(rule)
        self._persist_checkpoint(rule, note="recover")

    def _persist_checkpoint(self, rule: RuleVersionRecord, note: str) -> Dict[str, object]:
        snap = self._stepper.snapshot()
        digest = compute_accum_parity_digest(self._generation_accum)
        ckpt = self._store.save_checkpoint(
            rule.rule_version, rule.generation_id, self._ingestor.watermark_ms,
            snap.step_count, self._generation_accum.valid_count,
            self._generation_accum.width_scaled_sum, self._generation_accum.skew_scaled_sum,
            snap.overfeed_param, snap.expand_param, digest, note,
        )
        return ckpt.to_dict()

    # ------------------------------------------------------------------
    # Public operations
    # ------------------------------------------------------------------

    def submit_batch(
        self, batch_key: str, samples: Sequence[PinFrameSample],
        expected_version: Optional[int] = None, watermark_ms: Optional[int] = None, commit_step: bool = True,
    ) -> Dict[str, object]:
        with self._lock:
            rule = self._sync_rule_state()
            target_version = rule.rule_version if expected_version is None else expected_version
            effective_wm = self._ingestor.watermark_ms if watermark_ms is None else watermark_ms
            tuning_pending = bool(self._baseline.get("tuning_pending"))
            released: List[PinFrameSample] = []
            if watermark_ms is not None and watermark_ms > self._ingestor.watermark_ms:
                released = self._ingestor.advance_watermark(watermark_ms)
            # While reconciliation is pending, hold the commit so the resumed
            # replay judges exactly the surviving frame set. The batch is still
            # ledgered with commit_step intact; commit_held only defers execution.
            commit_held = bool(commit_step and tuning_pending)

            ingest_res = self._ingestor.ingest_batch(
                list(released) + list(samples), override_watermark_ms=effective_wm
            )
            scale_shards = self._fold_into_shards(ingest_res.accepted_frames, rule, batch_key)
            shard_accum = scale_shards.merged_accum
            scale_res = scale_shards.scaling
            shard_digest = compute_accum_parity_digest(shard_accum)
            primary_lot = samples[0].lot_id if samples else "LOT-EMPTY"
            ledger_rows = [
                (
                    frame.lot_id, frame.chamber_idx, frame.seq_no, frame.event_ts_ms,
                    frame.width_mm, frame.weft_skew_deg, frame.pin_tension_n, frame.active,
                )
                for frame in ingest_res.accepted_frames
            ]

            receipt, ledger_meta = self._store.register_batch_with_ledger(
                batch_key, target_version, primary_lot, len(samples), shard_accum.valid_count,
                shard_digest, effective_wm, commit_step, ledger_rows, commit_held=commit_held,
            )
            if receipt.duplicate_replay:
                ckpt = self._store.latest_checkpoint(rule.rule_version)
                return {
                    "batch_receipt": receipt.to_dict(), "duplicate_replay": True,
                    "active_rule": rule.to_dict(), "parity_digest": shard_digest,
                    "checkpoint": None if ckpt is None else ckpt.to_dict(),
                }

            touched_lots = sorted({str(row[0]) for row in ledger_rows})
            held_now = commit_held
            if tuning_pending or any(self._store.is_lot_retracted(lot) for lot in touched_lots):
                # Pending reconciliation or a batch touching a retracted lot: rebuild
                # the whole generation from the ledger (which filters retracted lots
                # out of every batch, past and present).
                self._store.mark_ledger_settled([batch_key])
                self._replay_generation()
                for slice_key, frames in scale_shards.slices.items():
                    self._scaled_cache[(slice_key, rule.rule_version)] = self._slice_buckets(frames, rule)
                step_decision = None
            else:
                merged_fold = self._folder.merge_shards([self._generation_accum, shard_accum], rule.rule_version)
                self._generation_accum = merged_fold.merged_accum
                self._generation_buckets = merge_bucket_maps([self._generation_buckets, scale_res.buckets])
                self._stepper.accumulate_micro_batch(shard_accum, rule)
                step_decision = self._stepper.commit_step(rule) if commit_step else None
                # Scale per sub-lot slice so a later retraction only rescales the
                # affected slice instead of the whole (possibly 100-chamber) batch.
                for slice_key, frames in scale_shards.slices.items():
                    self._scaled_cache[(slice_key, rule.rule_version)] = self._slice_buckets(frames, rule)
                self._store.mark_ledger_settled([batch_key])

            # If tuning was pending, a commit may only resume once the pending
            # reconciliation is genuinely resolvable (no deferred/unsettled work).
            if tuning_pending:
                resumed = self._settle_held_commits(rule)
                if resumed:
                    step_decision = self._stepper.snapshot()
            self._last_drift_summary = self._arbiter.arbitrate(
                self._generation_buckets, self._generation_accum, rule
            ).to_dict()

            ckpt = self._persist_checkpoint(rule, note=f"batch:{batch_key}")
            fold_dict = self._generation_accum.to_summary()
            return {
                "batch_receipt": receipt.to_dict(), "duplicate_replay": False,
                "active_rule": rule.to_dict(), "ingest": ingest_res.to_summary(),
                "scaling": scale_res.to_summary(), "fold": fold_dict,
                "step": None if step_decision is None else step_decision.to_dict(),
                "commit_held": held_now,
                "drift": self._last_drift_summary, "checkpoint": ckpt,
            }

    def publish_rule(
        self, expected_version: int, rule_label: str, target_width_mm: float,
        max_skew_deg: float, overfeed_lr: float, clip_norm: float, drift_temperature: float = 1.0,
    ) -> Dict[str, object]:
        with self._lock:
            new_rule = self._store.publish_rule_version(
                expected_version, rule_label, target_width_mm, max_skew_deg, overfeed_lr, clip_norm, drift_temperature
            )
            self._active_rule = new_rule
            self._stepper.isolate_generation(new_rule)
            self._generation_accum = empty_scaled_accum(new_rule.rule_version, "gen-accum")
            self._generation_buckets = {}
            self._last_drift_summary = None
            self._scaled_cache.clear()
            self._baseline = self._store.ensure_generation_baseline(
                new_rule.generation_id, new_rule.rule_version,
                self._stepper.snapshot().overfeed_param, self._stepper.snapshot().expand_param,
                self._stepper.snapshot().step_count, self._ingestor.watermark_ms,
            )
            return {"active_rule": new_rule.to_dict(), "stepper": self._stepper.snapshot().to_dict()}

    def rollback_version(
        self, target_version: int, expected_current_version: int, reason: str = "operator_rollback"
    ) -> Dict[str, object]:
        with self._lock:
            audit = self._store.rollback_to_version(target_version, expected_current_version, reason)
            restored_rule = self._sync_rule_state()
            ckpt = audit.restored_checkpoint
            base_overfeed = 0.0 if ckpt is None else ckpt.overfeed_param
            base_expand = 0.0 if ckpt is None else ckpt.expand_param
            base_steps = 0 if ckpt is None else ckpt.step_count
            self._baseline = self._store.ensure_generation_baseline(
                restored_rule.generation_id, restored_rule.rule_version,
                base_overfeed, base_expand, base_steps, self._ingestor.watermark_ms,
            )
            self._stepper.isolate_generation(restored_rule, base_overfeed, base_expand, base_steps)
            self._generation_accum = empty_scaled_accum(restored_rule.rule_version, "gen-accum-restored")
            self._generation_buckets = {}
            self._last_drift_summary = None
            self._scaled_cache.clear()
            # The restored generation may already own surviving ledger rows; rebuild
            # them so the live view matches a restart (which always replays).
            if self._store.list_ledger_batches(restored_rule.generation_id):
                self._replay_generation()
            return {
                "rollback_audit": audit.to_dict(), "active_rule": restored_rule.to_dict(),
                "stepper": self._stepper.snapshot().to_dict(),
            }

    def retract_lot(self, lot_id: str) -> Dict[str, object]:
        """Retract a lot and re-judge overfeed tuning + drift alerts from surviving lots.

        Idempotent: replaying the same retraction (or an out-of-order retry) never
        double-subtracts. The receipt states whether tuning resumed immediately and why.
        """
        with self._lock:
            rule = self._sync_rule_state()
            before = self._stepper.snapshot()
            known = any(
                lot_id in meta.lot_ids
                for meta in self._store.list_ledger_batches(rule.generation_id)
            )
            if not known:
                return {
                    "lot_id": lot_id,
                    "already_retracted": False,
                    "retracted_batch_rows": 0,
                    "fold": {
                        "rule_version": rule.rule_version,
                        "parity_digest": compute_accum_parity_digest(self._generation_accum),
                        "merged": self._generation_accum.to_summary(),
                    },
                    "drift": self._last_drift_summary,
                    "tuning": {
                        "resumed": not bool(self._baseline.get("tuning_pending")),
                        "pending": bool(self._baseline.get("tuning_pending")),
                        "reason": str(self._baseline.get("tuning_reason", TUNING_REASON_STABLE)),
                        "overfeed_param_before": before.overfeed_param,
                        "overfeed_param_after": before.overfeed_param,
                        "expand_param_before": before.expand_param,
                        "expand_param_after": before.expand_param,
                        "step_count_after": before.step_count,
                    },
                    "checkpoint": None,
                }
            first_time = self._store.mark_lot_retracted(lot_id)
            retracted_rows = self._store.retract_lot_batches(lot_id)
            if first_time:
                # Frame-filtered replay is the single source of truth for the
                # post-retraction accumulator, overfeed params, and drift verdict.
                self._replay_generation()
            # else: out-of-order/duplicate retry -> state is already reconciled,
            # so we deliberately do not replay or subtract again.

            # Autonomous decision: resume tuning only when reconciliation is stable.
            resumed = self._settle_held_commits(rule)
            tuning_pending = bool(self._baseline.get("tuning_pending"))
            reason = str(self._baseline.get("tuning_reason", TUNING_REASON_STABLE))
            if resumed:
                self._last_drift_summary = self._arbiter.arbitrate(
                    self._generation_buckets, self._generation_accum, rule
                ).to_dict()

            ckpt = self._persist_checkpoint(rule, note=f"retract:{lot_id}")
            after = self._stepper.snapshot()
            return {
                "lot_id": lot_id,
                "already_retracted": not first_time,
                "retracted_batch_rows": retracted_rows,
                "fold": {
                    "rule_version": rule.rule_version,
                    "parity_digest": ckpt["parity_digest"],
                    "merged": self._generation_accum.to_summary(),
                },
                "drift": self._last_drift_summary,
                "tuning": {
                    "resumed": not tuning_pending,
                    "pending": tuning_pending,
                    "reason": reason,
                    "overfeed_param_before": before.overfeed_param,
                    "overfeed_param_after": after.overfeed_param,
                    "expand_param_before": before.expand_param,
                    "expand_param_after": after.expand_param,
                    "step_count_after": after.step_count,
                },
                "checkpoint": ckpt,
            }

    def get_state(self) -> Dict[str, object]:
        with self._lock:
            rule = self._sync_rule_state()
            latest = self._store.latest_checkpoint(rule.rule_version)
            return {
                "active_rule": rule.to_dict(), "watermark_ms": self._ingestor.watermark_ms,
                "deferred_future_count": self._ingestor.deferred_count,
                "stepper": self._stepper.snapshot().to_dict(),
                "accumulator": self._generation_accum.to_summary(),
                "parity_digest": compute_accum_parity_digest(self._generation_accum),
                "drift": self._last_drift_summary,
                "retracted_lots": self._store.list_retracted_lots(),
                "recovered_batches": self._recovered_batches,
                "latest_checkpoint": None if latest is None else latest.to_dict(),
            }

    def get_audit(self) -> Dict[str, object]:
        with self._lock:
            summary = self._store.audit_summary()
            summary["rules"] = [r.to_dict() for r in self._store.list_rules()]
            summary["retracted_lots"] = self._store.list_retracted_lots()
            return summary

    def run_demo(self) -> Dict[str, object]:
        base_ts = 1_700_000_000_000
        wm = base_ts + 25_000
        samples = generate_stenter_samples(64, 4, 4, 9906, self._active_rule.target_width_mm, base_ts, True, True)
        batch_res = self.submit_batch("demo-batch-001", samples, watermark_ms=wm, commit_step=True)
        parity = self._probe.run_parity_probe(samples, self._active_rule, watermark_ms=wm)
        return {
            "active_rule_version": self._active_rule.rule_version,
            "generation_id": self._active_rule.generation_id,
            "watermark_ms": wm,
            "ingest": batch_res["ingest"],
            "parity_passed": parity.passed,
            "parity_max_abs_delta": parity.max_abs_delta,
            "parity_digest": parity.baseline_digest,
            "isolated_chambers": batch_res["drift"]["isolated_chambers"],
            "checkpoint_digest": batch_res["checkpoint"]["parity_digest"],
            "overfeed_param": batch_res["step"]["new_overfeed_param"],
            "expand_param": batch_res["step"]["new_expand_param"],
        }

    def run_fault_replay(self) -> Dict[str, object]:
        return self._probe.run_fault_replay(self._sync_rule_state()).to_dict()

    def run_bench(self, items: int = 800, batches: int = 16) -> Dict[str, object]:
        return self._probe.run_streaming_benchmark(items, batches, self._sync_rule_state()).to_dict()
