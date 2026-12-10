from __future__ import annotations

import threading
from typing import Dict, Optional, Sequence

from .chamber_shard_fold import (
    ChamberShardFolder,
    ScaledMicroAccum,
    compute_accum_parity_digest,
    empty_scaled_accum,
)
from .overfeed_grad_step import OverfeedGradStepper
from .selvedge_pin_ingest import PinFrameSample, SelvedgePinIngestor, WatermarkPolicy
from .shrink_drift_arbiter import ShrinkDriftArbiter
from .stenter_state_wal import RuleVersionRecord, StenterStateWALStore
from .weft_order_probe import WeftOrderProbe, generate_stenter_samples
from .weft_skew_scaler import ChamberMomentBucket, WeftSkewScaler, merge_bucket_maps


class StenterWeftRunner:
    """End-to-end orchestrator propagating active stenter rules across all stages."""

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

    @property
    def store(self) -> StenterStateWALStore:
        return self._store

    def close(self) -> None:
        with self._lock:
            self._store.close()

    def _sync_rule_state(self) -> RuleVersionRecord:
        self._active_rule = self._store.get_active_rule()
        return self._active_rule

    def submit_batch(
        self, batch_key: str, samples: Sequence[PinFrameSample],
        expected_version: Optional[int] = None, watermark_ms: Optional[int] = None, commit_step: bool = True,
    ) -> Dict[str, object]:
        with self._lock:
            rule = self._sync_rule_state()
            target_version = rule.rule_version if expected_version is None else expected_version
            effective_wm = self._ingestor.watermark_ms if watermark_ms is None else watermark_ms
            if watermark_ms is not None and watermark_ms > self._ingestor.watermark_ms:
                self._ingestor.advance_watermark(watermark_ms)

            ingest_res = self._ingestor.ingest_batch(samples, override_watermark_ms=effective_wm)
            scale_res = self._scaler.scale_frames(ingest_res.accepted_frames, rule)
            shard_accum = self._folder.fold_shard(scale_res.signals, rule.rule_version, batch_key)
            shard_digest = compute_accum_parity_digest(shard_accum)
            primary_lot = samples[0].lot_id if samples else "LOT-EMPTY"

            receipt = self._store.register_batch_idempotent(
                batch_key, target_version, primary_lot, len(samples), shard_accum.valid_count, shard_digest
            )
            if receipt.duplicate_replay:
                ckpt = self._store.latest_checkpoint(rule.rule_version)
                return {
                    "batch_receipt": receipt.to_dict(), "duplicate_replay": True,
                    "active_rule": rule.to_dict(), "parity_digest": shard_digest,
                    "checkpoint": None if ckpt is None else ckpt.to_dict(),
                }

            merged_fold = self._folder.merge_shards([self._generation_accum, shard_accum], rule.rule_version)
            self._generation_accum = merged_fold.merged_accum
            self._generation_buckets = merge_bucket_maps([self._generation_buckets, scale_res.buckets])

            self._stepper.accumulate_micro_batch(shard_accum, rule)
            step_decision = self._stepper.commit_step(rule) if commit_step else None
            self._last_drift_summary = self._arbiter.arbitrate(
                self._generation_buckets, self._generation_accum, rule
            ).to_dict()

            snap = self._stepper.snapshot()
            ckpt = self._store.save_checkpoint(
                rule.rule_version, rule.generation_id, ingest_res.effective_watermark_ms,
                snap.step_count, self._generation_accum.valid_count,
                self._generation_accum.width_scaled_sum, self._generation_accum.skew_scaled_sum,
                snap.overfeed_param, snap.expand_param, merged_fold.parity_digest, f"batch:{batch_key}",
            )
            return {
                "batch_receipt": receipt.to_dict(), "duplicate_replay": False,
                "active_rule": rule.to_dict(), "ingest": ingest_res.to_summary(),
                "scaling": scale_res.to_summary(), "fold": merged_fold.to_dict(),
                "step": None if step_decision is None else step_decision.to_dict(),
                "drift": self._last_drift_summary, "checkpoint": ckpt.to_dict(),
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
            return {"active_rule": new_rule.to_dict(), "stepper": self._stepper.snapshot().to_dict()}

    def rollback_version(
        self, target_version: int, expected_current_version: int, reason: str = "operator_rollback"
    ) -> Dict[str, object]:
        with self._lock:
            audit = self._store.rollback_to_version(target_version, expected_current_version, reason)
            restored_rule = self._sync_rule_state()
            ckpt = audit.restored_checkpoint
            self._stepper.isolate_generation(
                restored_rule,
                0.0 if ckpt is None else ckpt.overfeed_param,
                0.0 if ckpt is None else ckpt.expand_param,
                0 if ckpt is None else ckpt.step_count,
            )
            self._generation_accum = empty_scaled_accum(restored_rule.rule_version, "gen-accum-restored")
            self._generation_buckets = {}
            self._last_drift_summary = None
            return {
                "rollback_audit": audit.to_dict(), "active_rule": restored_rule.to_dict(),
                "stepper": self._stepper.snapshot().to_dict(),
            }

    def retract_lot(self, lot_id: str) -> Dict[str, object]:
        with self._lock:
            rule = self._sync_rule_state()
            retracted_rows = self._store.retract_lot_batches(lot_id)
            fold_res = self._folder.retract_lot(self._generation_accum, lot_id)
            self._generation_accum = fold_res.merged_accum
            snap = self._stepper.snapshot()
            ckpt = self._store.save_checkpoint(
                rule.rule_version, rule.generation_id, self._ingestor.watermark_ms,
                snap.step_count, self._generation_accum.valid_count,
                self._generation_accum.width_scaled_sum, self._generation_accum.skew_scaled_sum,
                snap.overfeed_param, snap.expand_param, fold_res.parity_digest, f"retract:{lot_id}",
            )
            return {
                "lot_id": lot_id, "retracted_batch_rows": retracted_rows,
                "fold": fold_res.to_dict(), "checkpoint": ckpt.to_dict(),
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
                "latest_checkpoint": None if latest is None else latest.to_dict(),
            }

    def get_audit(self) -> Dict[str, object]:
        with self._lock:
            summary = self._store.audit_summary()
            summary["rules"] = [r.to_dict() for r in self._store.list_rules()]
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
