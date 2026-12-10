from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from .runner import StenterWeftRunner
from .selvedge_pin_ingest import PinFrameSample
from .stenter_state_wal import OptimisticLockError, UnknownRuleVersionError

ROUTE_TABLE: List[Dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version probe"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API endpoints"},
    {"method": "POST", "path": "/api/v1/stenter/batches", "summary": "Submit fabric width/skew micro-batch"},
    {"method": "GET", "path": "/api/v1/stenter/state", "summary": "Inspect active accumulator, drift, and checkpoint"},
    {"method": "GET", "path": "/api/v1/stenter/audit", "summary": "Inspect WAL rule versions and batch receipts"},
    {"method": "POST", "path": "/api/v1/stenter/rules", "summary": "Publish a new stenter tension rule version"},
    {"method": "POST", "path": "/api/v1/stenter/rollback", "summary": "Roll back active rule version and isolate stale state"},
    {"method": "POST", "path": "/api/v1/stenter/retract", "summary": "Retract a late-recalled fabric lot from accumulator"},
]


class StenterRouter:
    """Pure-stdlib JSON router dispatching HTTP calls directly to StenterWeftRunner."""

    def __init__(self, runner: StenterWeftRunner) -> None:
        self._runner = runner

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Dict[str, object]]:
        path = urlparse(raw_path).path.rstrip("/") or "/"
        upper_method = method.upper()
        payload = body or {}

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self._runner.get_state()
                return int(HTTPStatus.OK), {
                    "status": "ok",
                    "service": "stenter_weft_accum",
                    "active_rule_version": state["active_rule"]["rule_version"],
                    "generation_id": state["active_rule"]["generation_id"],
                }

            if upper_method == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(ROUTE_TABLE)}

            if upper_method == "GET" and path == "/api/v1/stenter/state":
                return int(HTTPStatus.OK), self._runner.get_state()

            if upper_method == "GET" and path == "/api/v1/stenter/audit":
                return int(HTTPStatus.OK), self._runner.get_audit()

            if upper_method == "POST" and path == "/api/v1/stenter/batches":
                return self._handle_submit_batch(payload)

            if upper_method == "POST" and path == "/api/v1/stenter/rules":
                return self._handle_publish_rule(payload)

            if upper_method == "POST" and path == "/api/v1/stenter/rollback":
                return self._handle_rollback(payload)

            if upper_method == "POST" and path == "/api/v1/stenter/retract":
                return self._handle_retract(payload)

            return int(HTTPStatus.NOT_FOUND), {
                "error": "not_found",
                "message": f"No route for {upper_method} {path}",
            }
        except OptimisticLockError as exc:
            return int(HTTPStatus.CONFLICT), {
                "error": "optimistic_lock_conflict",
                "message": str(exc),
            }
        except UnknownRuleVersionError as exc:
            return int(HTTPStatus.NOT_FOUND), {
                "error": "unknown_rule_version",
                "message": str(exc),
            }
        except (KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {
                "error": "invalid_request",
                "message": str(exc),
            }

    def _handle_submit_batch(
        self, payload: Dict[str, Any]
    ) -> Tuple[int, Dict[str, object]]:
        batch_key = str(payload["batch_key"]).strip()
        if not batch_key:
            raise ValueError("batch_key must be non-empty")
        raw_samples = payload.get("samples", [])
        if not isinstance(raw_samples, list):
            raise ValueError("samples must be a list of pin-frame objects")
        samples = [PinFrameSample.from_dict(item) for item in raw_samples]
        expected_version = (
            None
            if payload.get("expected_version") is None
            else int(payload["expected_version"])
        )
        watermark_ms = (
            None
            if payload.get("watermark_ms") is None
            else int(payload["watermark_ms"])
        )
        commit_step = bool(payload.get("commit_step", True))
        result = self._runner.submit_batch(
            batch_key=batch_key,
            samples=samples,
            expected_version=expected_version,
            watermark_ms=watermark_ms,
            commit_step=commit_step,
        )
        return int(HTTPStatus.OK), result

    def _handle_publish_rule(
        self, payload: Dict[str, Any]
    ) -> Tuple[int, Dict[str, object]]:
        result = self._runner.publish_rule(
            expected_version=int(payload["expected_version"]),
            rule_label=str(payload["rule_label"]),
            target_width_mm=float(payload["target_width_mm"]),
            max_skew_deg=float(payload["max_skew_deg"]),
            overfeed_lr=float(payload["overfeed_lr"]),
            clip_norm=float(payload["clip_norm"]),
            drift_temperature=float(payload.get("drift_temperature", 1.0)),
        )
        return int(HTTPStatus.OK), result

    def _handle_rollback(
        self, payload: Dict[str, Any]
    ) -> Tuple[int, Dict[str, object]]:
        result = self._runner.rollback_version(
            target_version=int(payload["target_version"]),
            expected_current_version=int(payload["expected_current_version"]),
            reason=str(payload.get("reason", "api_rollback")),
        )
        return int(HTTPStatus.OK), result

    def _handle_retract(
        self, payload: Dict[str, Any]
    ) -> Tuple[int, Dict[str, object]]:
        lot_id = str(payload["lot_id"]).strip()
        if not lot_id:
            raise ValueError("lot_id must be non-empty")
        result = self._runner.retract_lot(lot_id=lot_id)
        return int(HTTPStatus.OK), result


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    runner: Optional[StenterWeftRunner] = None,
) -> ThreadingHTTPServer:
    active_runner = runner or StenterWeftRunner()
    router = StenterRouter(active_runner)

    class StenterRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: Dict[str, object]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            length_header = self.headers.get("Content-Length")
            if not length_header:
                return {}
            length = int(length_header)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            status_code, response = router.dispatch("GET", self.path)
            self._send_json(status_code, response)

        def do_POST(self) -> None:
            try:
                body = self._read_json_body()
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": "invalid_json", "message": str(exc)},
                )
                return
            status_code, response = router.dispatch("POST", self.path, body=body)
            self._send_json(status_code, response)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), StenterRequestHandler)
    return server
