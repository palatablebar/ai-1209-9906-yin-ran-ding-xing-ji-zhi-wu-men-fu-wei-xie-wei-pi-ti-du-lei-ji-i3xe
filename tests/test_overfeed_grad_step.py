from __future__ import annotations

import math
import unittest

from stenter_weft_accum.chamber_shard_fold import ChamberShardFolder
from stenter_weft_accum.overfeed_grad_step import GradStepConfig, OverfeedGradStepper
from stenter_weft_accum.stenter_state_wal import RuleVersionRecord
from stenter_weft_accum.weft_skew_scaler import NormalizedPinSignal


class TestOverfeedGradStep(unittest.TestCase):
    def _rule(
        self,
        version: int = 1,
        generation: int = 1,
        lr: float = 0.05,
        clip: float = 1.5,
    ) -> RuleVersionRecord:
        return RuleVersionRecord(
            rule_version=version,
            generation_id=generation,
            rule_label=f"v{version}",
            target_width_mm=1600.0,
            max_skew_deg=2.5,
            overfeed_lr=lr,
            clip_norm=clip,
            drift_temperature=1.0,
        )

    def _signals(self, count: int = 10, version: int = 1) -> list[NormalizedPinSignal]:
        return [
            NormalizedPinSignal(
                canonical_key=(f"LOT-{(i % 2) + 1}", (i % 3) + 1, i + 1),
                lot_id=f"LOT-{(i % 2) + 1}",
                chamber_idx=(i % 3) + 1,
                seq_no=i + 1,
                width_residual=0.22 * (i - 4),
                skew_residual=-0.18 * (i - 3),
                tension_ratio=1.05 + 0.01 * i,
                active=True,
                rule_version=version,
            )
            for i in range(count)
        ]

    def test_micro_batch_accumulation_equals_full_batch_step(self) -> None:
        rule = self._rule()
        folder = ChamberShardFolder()
        signals = self._signals(12)

        full_stepper = OverfeedGradStepper(initial_rule=rule)
        full_stepper.accumulate_micro_batch(folder.fold_shard(signals, 1, "full"), rule)
        full_step = full_stepper.commit_step(rule)

        micro_stepper = OverfeedGradStepper(initial_rule=rule)
        for idx in range(0, len(signals), 3):
            shard = folder.fold_shard(signals[idx : idx + 3], 1, f"m-{idx}")
            micro_stepper.accumulate_micro_batch(shard, rule)
        micro_step = micro_stepper.commit_step(rule)

        self.assertEqual(micro_step.step_digest, full_step.step_digest)
        self.assertAlmostEqual(
            micro_step.new_overfeed_param, full_step.new_overfeed_param, places=14
        )
        self.assertAlmostEqual(
            micro_step.new_expand_param, full_step.new_expand_param, places=14
        )

    def test_gradient_norm_clipping_enforced(self) -> None:
        rule = self._rule(clip=0.5, lr=0.1)
        folder = ChamberShardFolder()
        extreme = [
            NormalizedPinSignal(("L1", 1, 1), "L1", 1, 1, 10.0, 12.0, 1.0, True, 1)
        ]
        stepper = OverfeedGradStepper(initial_rule=rule)
        stepper.accumulate_micro_batch(folder.fold_shard(extreme, 1, "ext"), rule)
        decision = stepper.commit_step(rule)

        self.assertTrue(decision.applied)
        self.assertLess(decision.clip_ratio, 1.0)
        delta_norm = math.hypot(decision.new_overfeed_param, decision.new_expand_param)
        self.assertAlmostEqual(delta_norm, 0.5 * 0.1, places=10)

    def test_learning_rate_decays_monotonically(self) -> None:
        rule = self._rule(lr=0.1)
        folder = ChamberShardFolder()
        shard = folder.fold_shard(self._signals(4), 1, "s")
        stepper = OverfeedGradStepper(
            initial_rule=rule, config=GradStepConfig(decay_rate=0.5)
        )
        lrs = []
        for _ in range(3):
            stepper.accumulate_micro_batch(shard, rule)
            lrs.append(stepper.commit_step(rule).effective_lr)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])

    def test_generation_switch_isolates_stale_pending_gradients(self) -> None:
        rule_v1 = self._rule(version=1, generation=1)
        rule_v2 = self._rule(version=2, generation=2)
        folder = ChamberShardFolder()

        stepper = OverfeedGradStepper(initial_rule=rule_v1)
        stepper.accumulate_micro_batch(folder.fold_shard(self._signals(4, 1), 1, "v1"), rule_v1)
        self.assertEqual(stepper.snapshot().accum_valid_count, 4)

        isolated = stepper.accumulate_micro_batch(
            folder.fold_shard(self._signals(2, 2), 2, "v2"), rule_v2
        )
        self.assertTrue(isolated)
        self.assertEqual(stepper.snapshot().accum_valid_count, 2)
        self.assertEqual(stepper.snapshot().stale_generation_resets, 1)

    def test_rollback_restores_checkpoint_without_stale_bleed(self) -> None:
        rule_v1 = self._rule(version=1, generation=1)
        rule_v2 = self._rule(version=2, generation=2)
        rule_v1_back = self._rule(version=1, generation=3)
        folder = ChamberShardFolder()

        stepper = OverfeedGradStepper(initial_rule=rule_v1)
        stepper.accumulate_micro_batch(folder.fold_shard(self._signals(4, 1), 1, "v1"), rule_v1)
        ckpt_step = stepper.commit_step(rule_v1)

        stepper.accumulate_micro_batch(folder.fold_shard(self._signals(4, 2), 2, "v2"), rule_v2)
        stepper.commit_step(rule_v2)

        stepper.isolate_generation(
            rule_v1_back,
            restored_overfeed=ckpt_step.new_overfeed_param,
            restored_expand=ckpt_step.new_expand_param,
            restored_step_count=ckpt_step.step_count,
        )
        snap = stepper.snapshot()
        self.assertEqual(snap.accum_valid_count, 0)
        self.assertEqual(snap.overfeed_param, ckpt_step.new_overfeed_param)
        self.assertEqual(snap.expand_param, ckpt_step.new_expand_param)

    def test_empty_commit_is_safe_noop(self) -> None:
        rule = self._rule()
        stepper = OverfeedGradStepper(initial_rule=rule)
        decision = stepper.commit_step(rule)
        self.assertFalse(decision.applied)
        self.assertEqual(decision.step_count, 0)
        self.assertEqual(decision.valid_count, 0)

    def test_mismatched_accum_rule_version_raises(self) -> None:
        rule_v1 = self._rule(version=1, generation=1)
        folder = ChamberShardFolder()
        v2_shard = folder.fold_shard(self._signals(2, 2), rule_version=2, shard_id="v2")
        stepper = OverfeedGradStepper(initial_rule=rule_v1)
        with self.assertRaises(ValueError):
            stepper.accumulate_micro_batch(v2_shard, rule_v1)


if __name__ == "__main__":
    unittest.main()
