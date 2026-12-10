from __future__ import annotations

import unittest

from stenter_weft_accum.stenter_state_wal import RuleVersionRecord
from stenter_weft_accum.weft_order_probe import (
    WeftOrderProbe,
    generate_stenter_samples,
)


class TestWeftOrderProbe(unittest.TestCase):
    def _default_rule(self, base_width: float = 1600.0) -> RuleVersionRecord:
        return RuleVersionRecord(
            rule_version=1,
            generation_id=1,
            rule_label="probe-v1",
            target_width_mm=base_width,
            max_skew_deg=2.5,
            overfeed_lr=0.04,
            clip_norm=1.5,
            drift_temperature=1.0,
        )

    def test_six_mode_parity_probe_passes_within_tolerance(self) -> None:
        rule = self._default_rule()
        base_ts = 1_700_000_000_000
        samples = generate_stenter_samples(
            count=36,
            chambers=4,
            lots=3,
            seed=1234,
            base_width_mm=1600.0,
            base_ts_ms=base_ts,
            include_masked=True,
        )
        probe = WeftOrderProbe(tolerance=1e-12)
        report = probe.run_parity_probe(
            samples=samples,
            rule=rule,
            watermark_ms=base_ts + 20_000,
            micro_batch_size=5,
        )
        self.assertTrue(report.passed)
        self.assertEqual(len(report.cases), 6)
        self.assertLessEqual(report.max_abs_delta, 1e-12)
        digests = {case.parity_digest for case in report.cases}
        self.assertEqual(len(digests), 1)

    def test_high_baseline_offset_parity_probe_passes(self) -> None:
        base_width = 10_000_000.0
        rule = self._default_rule(base_width=base_width)
        base_ts = 1_700_000_000_000
        samples = generate_stenter_samples(
            count=24,
            chambers=3,
            lots=2,
            seed=777,
            base_width_mm=base_width,
            base_ts_ms=base_ts,
            include_masked=False,
        )
        report = WeftOrderProbe(tolerance=1e-11).run_parity_probe(
            samples=samples, rule=rule, watermark_ms=base_ts + 20_000, micro_batch_size=4
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_abs_delta, 1e-11)

    def test_fault_replay_verifies_retraction_rollback_and_fencing(self) -> None:
        report = WeftOrderProbe().run_fault_replay(self._default_rule())
        self.assertTrue(report.passed)
        self.assertTrue(report.retraction_exact)
        self.assertTrue(report.rollback_isolated)
        self.assertGreater(report.future_fenced_count, 0)

    def test_streaming_benchmark_reports_linear_memory_and_latency(self) -> None:
        report = WeftOrderProbe().run_streaming_benchmark(
            items=160, batches=8, rule=self._default_rule()
        )
        self.assertTrue(report.linear_memory_ok)
        self.assertEqual(report.items, 160)
        self.assertEqual(report.batches, 8)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_ms, report.p50_ms)

    def test_synthetic_generator_is_deterministic(self) -> None:
        a = generate_stenter_samples(count=20, seed=99)
        b = generate_stenter_samples(count=20, seed=99)
        self.assertEqual(a, b)

    def test_padded_seam_case_has_more_masked_but_same_valid_and_digest(self) -> None:
        rule = self._default_rule()
        base_ts = 1_700_000_000_000
        samples = generate_stenter_samples(count=20, base_ts_ms=base_ts, include_masked=False)
        report = WeftOrderProbe().run_parity_probe(
            samples=samples, rule=rule, watermark_ms=base_ts + 20_000
        )
        by_mode = {case.mode_name: case for case in report.cases}
        self.assertGreater(by_mode["padded_seam"].masked_count, by_mode["full_batch"].masked_count)
        self.assertEqual(by_mode["padded_seam"].valid_count, by_mode["full_batch"].valid_count)
        self.assertEqual(by_mode["padded_seam"].parity_digest, by_mode["full_batch"].parity_digest)


if __name__ == "__main__":
    unittest.main()
