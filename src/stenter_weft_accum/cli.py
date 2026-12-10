from __future__ import annotations

import argparse
import json
import sys
from typing import Optional, Sequence

from .http_api import create_http_server
from .runner import StenterWeftRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stenter_weft_accum",
        description="Stenter fabric width and weft skew batch-invariant micro-batch accumulator.",
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="SQLite database path for WAL state store (default: :memory:)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "demo",
        help="Run end-to-end stenter alignment pipeline and emit JSON diagnostics",
    )

    bench_parser = subparsers.add_parser(
        "bench",
        help="Measure streaming throughput, P95 latency, and tracemalloc peak memory",
    )
    bench_parser.add_argument("--items", type=int, default=800, help="Total pin-frame samples")
    bench_parser.add_argument("--batches", type=int, default=16, help="Number of micro-batches")

    subparsers.add_parser(
        "fault-replay",
        help="Run 6-mode parity probe, late-lot retraction, and rollback isolation replay",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start pure-stdlib ThreadingHTTPServer exposing /api/v1/stenter/ endpoints",
    )
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runner = StenterWeftRunner(db_path=args.db)

    try:
        if args.command == "demo":
            result = runner.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("parity_passed") else 1

        if args.command == "bench":
            result = runner.run_bench(items=args.items, batches=args.batches)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("linear_memory_ok") else 1

        if args.command == "fault-replay":
            result = runner.run_fault_replay()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("passed") else 1

        if args.command == "serve":
            server = create_http_server(
                host=args.host, port=args.port, runner=runner
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0
    finally:
        runner.close()

    return 2


if __name__ == "__main__":
    sys.exit(main())
