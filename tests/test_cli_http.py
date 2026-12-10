from __future__ import annotations

import io
import json
import threading
import unittest
from contextlib import redirect_stdout
from urllib.request import urlopen

from stenter_weft_accum.cli import main as cli_main
from stenter_weft_accum.http_api import StenterRouter, create_http_server
from stenter_weft_accum.runner import StenterWeftRunner
from stenter_weft_accum.weft_order_probe import generate_stenter_samples


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_valid_diagnostics_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["parity_passed"])
        self.assertLessEqual(payload["parity_max_abs_delta"], 1e-12)
        self.assertEqual(payload["active_rule_version"], 1)

    def test_cli_bench_outputs_linear_memory_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "120", "--batches", "6"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["linear_memory_ok"])
        self.assertEqual(payload["items"], 120)

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["passed"])
        self.assertTrue(payload["retraction_exact"])
        self.assertTrue(payload["rollback_isolated"])

    def test_router_healthz_routes_and_404(self) -> None:
        runner = StenterWeftRunner(":memory:")
        try:
            router = StenterRouter(runner)
            status, body = router.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(body["status"], "ok")

            status, routes_body = router.dispatch("GET", "/routes")
            self.assertEqual(status, 200)
            paths = {r["path"] for r in routes_body["routes"]}
            self.assertIn("/api/v1/stenter/batches", paths)
            self.assertIn("/api/v1/stenter/rollback", paths)

            status, not_found = router.dispatch("GET", "/api/v1/stenter/missing")
            self.assertEqual(status, 404)
            self.assertEqual(not_found["error"], "not_found")
        finally:
            runner.close()

    def test_router_batch_submit_idempotent_state_and_audit(self) -> None:
        runner = StenterWeftRunner(":memory:")
        try:
            router = StenterRouter(runner)
            samples = [
                s.to_dict()
                for s in generate_stenter_samples(
                    count=12, base_ts_ms=1_700_000_000_000, include_masked=True
                )
            ]
            req = {
                "batch_key": "http-batch-1",
                "expected_version": 1,
                "watermark_ms": 1_700_000_020_000,
                "samples": samples,
            }
            status1, res1 = router.dispatch("POST", "/api/v1/stenter/batches", req)
            self.assertEqual(status1, 200)
            self.assertFalse(res1["duplicate_replay"])

            status2, res2 = router.dispatch("POST", "/api/v1/stenter/batches", req)
            self.assertEqual(status2, 200)
            self.assertTrue(res2["duplicate_replay"])

            st_code, state = router.dispatch("GET", "/api/v1/stenter/state")
            self.assertEqual(st_code, 200)
            self.assertEqual(state["stepper"]["step_count"], 1)

            au_code, audit = router.dispatch("GET", "/api/v1/stenter/audit")
            self.assertEqual(au_code, 200)
            self.assertEqual(audit["batch_status_counts"]["APPLIED"], 1)
        finally:
            runner.close()

    def test_router_rule_publish_rollback_conflict_and_retract(self) -> None:
        runner = StenterWeftRunner(":memory:")
        try:
            router = StenterRouter(runner)
            samples = [
                s.to_dict()
                for s in generate_stenter_samples(count=8, lots=2, base_ts_ms=1_700_000_000_000)
            ]
            router.dispatch(
                "POST",
                "/api/v1/stenter/batches",
                {"batch_key": "b-v1", "expected_version": 1, "samples": samples},
            )
            pub_code, pub_res = router.dispatch(
                "POST",
                "/api/v1/stenter/rules",
                {
                    "expected_version": 1,
                    "rule_label": "linen-v2",
                    "target_width_mm": 1620.0,
                    "max_skew_deg": 2.0,
                    "overfeed_lr": 0.03,
                    "clip_norm": 1.2,
                },
            )
            self.assertEqual(pub_code, 200)
            self.assertEqual(pub_res["active_rule"]["rule_version"], 2)

            # Stale expected version returns 409 Conflict
            conflict_code, _ = router.dispatch(
                "POST",
                "/api/v1/stenter/batches",
                {"batch_key": "b-stale", "expected_version": 1, "samples": samples},
            )
            self.assertEqual(conflict_code, 409)

            rb_code, rb_res = router.dispatch(
                "POST",
                "/api/v1/stenter/rollback",
                {"target_version": 1, "expected_current_version": 2, "reason": "test_rb"},
            )
            self.assertEqual(rb_code, 200)
            self.assertEqual(rb_res["active_rule"]["rule_version"], 1)
            self.assertEqual(rb_res["active_rule"]["generation_id"], 3)

            ret_code, ret_res = router.dispatch(
                "POST", "/api/v1/stenter/retract", {"lot_id": "LOT-001"}
            )
            self.assertEqual(ret_code, 200)
            self.assertEqual(ret_res["lot_id"], "LOT-001")
        finally:
            runner.close()

    def test_live_ephemeral_http_server_smoke(self) -> None:
        runner = StenterWeftRunner(":memory:")
        server = create_http_server(host="127.0.0.1", port=0, runner=runner)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            runner.close()


if __name__ == "__main__":
    unittest.main()
