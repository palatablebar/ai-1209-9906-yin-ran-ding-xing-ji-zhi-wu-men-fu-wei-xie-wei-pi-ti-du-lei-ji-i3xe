from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from .contracts import (
    BatchLedgerMeta,
    BatchReceipt,
    CheckpointSnapshot,
    OptimisticLockError,
    RollbackAudit,
    RuleVersionRecord,
    UnknownRuleVersionError,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS stenter_rules (
    rule_version INTEGER PRIMARY KEY, generation_id INTEGER NOT NULL,
    rule_label TEXT NOT NULL, target_width_mm REAL NOT NULL,
    max_skew_deg REAL NOT NULL, overfeed_lr REAL NOT NULL,
    clip_norm REAL NOT NULL, drift_temperature REAL NOT NULL,
    active INTEGER NOT NULL DEFAULT 0, updated_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS chamber_batches (
    batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL,
    generation_id INTEGER NOT NULL, lot_id TEXT NOT NULL,
    sample_count INTEGER NOT NULL, valid_count INTEGER NOT NULL,
    digest TEXT NOT NULL, status TEXT NOT NULL, created_ms INTEGER NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES stenter_rules(rule_version)
);
CREATE TABLE IF NOT EXISTS weft_checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL,
    generation_id INTEGER NOT NULL, watermark_ms INTEGER NOT NULL,
    step_count INTEGER NOT NULL, total_valid_count INTEGER NOT NULL,
    width_scaled_sum INTEGER NOT NULL, skew_scaled_sum INTEGER NOT NULL,
    overfeed_param REAL NOT NULL, expand_param REAL NOT NULL,
    parity_digest TEXT NOT NULL, note TEXT NOT NULL DEFAULT '',
    created_ms INTEGER NOT NULL,
    FOREIGN KEY (rule_version) REFERENCES stenter_rules(rule_version)
);
CREATE TABLE IF NOT EXISTS batch_ledger (
    batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL,
    generation_id INTEGER NOT NULL, lot_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL, watermark_ms INTEGER NOT NULL,
    commit_step INTEGER NOT NULL DEFAULT 1, commit_held INTEGER NOT NULL DEFAULT 0,
    settled INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'APPLIED', digest TEXT NOT NULL DEFAULT '',
    lot_ids TEXT NOT NULL DEFAULT '[]', frames_json TEXT NOT NULL DEFAULT '[]',
    created_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_batch_ledger_generation ON batch_ledger(generation_id, ordinal);
CREATE TABLE IF NOT EXISTS generation_baselines (
    generation_id INTEGER PRIMARY KEY, rule_version INTEGER NOT NULL,
    overfeed_param REAL NOT NULL, expand_param REAL NOT NULL,
    step_count INTEGER NOT NULL, watermark_ms INTEGER NOT NULL,
    tuning_pending INTEGER NOT NULL DEFAULT 0, tuning_reason TEXT NOT NULL DEFAULT '',
    created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS retracted_lots (
    lot_id TEXT PRIMARY KEY, first_ordinal INTEGER NOT NULL,
    retracted_ms INTEGER NOT NULL
);
"""


class StenterStateWALStore:
    """SQLite WAL state store for stenter rules, idempotent batches, and checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute("PRAGMA busy_timeout = 3000")
        self._conn.executescript(_SCHEMA_SQL)
        self._ensure_default_rule()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _ensure_default_rule(self) -> None:
        with self._immediate_tx() as cur:
            if cur.execute("SELECT COUNT(*) FROM stenter_rules").fetchone()[0] == 0:
                cur.execute(
                    "INSERT INTO stenter_rules VALUES (1,1,'cotton-poplin-v1',1600.0,2.5,0.04,1.5,1.0,1,?)",
                    (int(time.time() * 1000),),
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> RuleVersionRecord:
        return RuleVersionRecord(
            int(row["rule_version"]), int(row["generation_id"]), str(row["rule_label"]),
            float(row["target_width_mm"]), float(row["max_skew_deg"]), float(row["overfeed_lr"]),
            float(row["clip_norm"]), float(row["drift_temperature"]), bool(row["active"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: sqlite3.Row) -> CheckpointSnapshot:
        return CheckpointSnapshot(
            int(row["checkpoint_id"]), int(row["rule_version"]), int(row["generation_id"]),
            int(row["watermark_ms"]), int(row["step_count"]), int(row["total_valid_count"]),
            int(row["width_scaled_sum"]), int(row["skew_scaled_sum"]),
            float(row["overfeed_param"]), float(row["expand_param"]),
            str(row["parity_digest"]), str(row["note"]),
        )

    def get_active_rule(self) -> RuleVersionRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM stenter_rules WHERE active=1 ORDER BY rule_version DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise UnknownRuleVersionError("No active stenter rule version")
            return self._row_to_rule(row)

    def list_rules(self) -> List[RuleVersionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM stenter_rules ORDER BY rule_version ASC").fetchall()
            return [self._row_to_rule(r) for r in rows]

    def publish_rule_version(
        self, expected_version: int, rule_label: str, target_width_mm: float,
        max_skew_deg: float, overfeed_lr: float, clip_norm: float, drift_temperature: float = 1.0,
    ) -> RuleVersionRecord:
        with self._immediate_tx() as cur:
            active = cur.execute("SELECT rule_version FROM stenter_rules WHERE active=1 LIMIT 1").fetchone()
            if active is None or int(active["rule_version"]) != expected_version:
                found = None if active is None else int(active["rule_version"])
                raise OptimisticLockError(f"Expected active rule_version={expected_version}, found {found}")
            new_ver = int(cur.execute("SELECT MAX(rule_version) FROM stenter_rules").fetchone()[0]) + 1
            new_gen = int(cur.execute("SELECT MAX(generation_id) FROM stenter_rules").fetchone()[0]) + 1
            cur.execute("UPDATE stenter_rules SET active=0 WHERE active=1")
            cur.execute(
                "INSERT INTO stenter_rules VALUES (?,?,?,?,?,?,?,?,1,?)",
                (
                    new_ver, new_gen, rule_label, target_width_mm, max_skew_deg,
                    overfeed_lr, clip_norm, drift_temperature, int(time.time() * 1000),
                ),
            )
            return self._row_to_rule(
                cur.execute("SELECT * FROM stenter_rules WHERE rule_version=?", (new_ver,)).fetchone()
            )

    def register_batch_idempotent(
        self, batch_key: str, expected_version: int, lot_id: str,
        sample_count: int, valid_count: int, digest: str,
    ) -> BatchReceipt:
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM chamber_batches WHERE batch_key=?", (batch_key,)).fetchone()
            if existing is not None:
                return BatchReceipt(
                    str(existing["batch_key"]), int(existing["rule_version"]), int(existing["generation_id"]),
                    str(existing["lot_id"]), int(existing["sample_count"]), int(existing["valid_count"]),
                    str(existing["digest"]), str(existing["status"]), duplicate_replay=True,
                )
            active = cur.execute(
                "SELECT rule_version, generation_id FROM stenter_rules WHERE active=1 LIMIT 1"
            ).fetchone()
            if active is None or int(active["rule_version"]) != expected_version:
                found = None if active is None else int(active["rule_version"])
                raise OptimisticLockError(f"Batch {batch_key} expected rule_version={expected_version}, active={found}")
            gen_id = int(active["generation_id"])
            cur.execute(
                "INSERT INTO chamber_batches VALUES (?,?,?,?,?,?,?,'APPLIED',?)",
                (batch_key, expected_version, gen_id, lot_id, sample_count, valid_count, digest, int(time.time() * 1000)),
            )
            return BatchReceipt(batch_key, expected_version, gen_id, lot_id, sample_count, valid_count, digest, "APPLIED", False)

    def retract_lot_batches(self, lot_id: str) -> int:
        """Mark a lot's batch receipts RETRACTED for audit.

        The replay ledger rows stay APPLIED on purpose: a batch may mix several
        lots, so frame-level filtering during replay (not row status) decides
        which samples survive a retraction.
        """
        with self._immediate_tx() as cur:
            return int(cur.execute(
                "UPDATE chamber_batches SET status='RETRACTED' WHERE lot_id=? AND status='APPLIED'", (lot_id,)
            ).rowcount)

    # ------------------------------------------------------------------
    # Batch ledger: durable, replayable record of every accepted micro-batch.
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_ledger_meta(row: sqlite3.Row) -> BatchLedgerMeta:
        return BatchLedgerMeta(
            str(row["batch_key"]), int(row["rule_version"]), int(row["generation_id"]),
            str(row["lot_id"]), int(row["ordinal"]), int(row["watermark_ms"]),
            bool(row["commit_step"]), bool(row["settled"]), str(row["status"]),
            str(row["digest"]), tuple(json.loads(str(row["lot_ids"]))), bool(row["commit_held"]),
        )

    def register_batch_with_ledger(
        self, batch_key: str, expected_version: int, lot_id: str,
        sample_count: int, valid_count: int, digest: str, watermark_ms: int,
        commit_step: bool,
        frames: Sequence[Tuple[str, int, int, int, float, float, float, bool]],
        commit_held: bool = False,
    ) -> Tuple[BatchReceipt, Optional[BatchLedgerMeta]]:
        """Atomically register a batch receipt and its replayable frame ledger."""
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM chamber_batches WHERE batch_key=?", (batch_key,)).fetchone()
            if existing is not None:
                receipt = BatchReceipt(
                    str(existing["batch_key"]), int(existing["rule_version"]), int(existing["generation_id"]),
                    str(existing["lot_id"]), int(existing["sample_count"]), int(existing["valid_count"]),
                    str(existing["digest"]), str(existing["status"]), duplicate_replay=True,
                )
                ledger = cur.execute("SELECT * FROM batch_ledger WHERE batch_key=?", (batch_key,)).fetchone()
                return receipt, None if ledger is None else self._row_to_ledger_meta(ledger)
            active = cur.execute(
                "SELECT rule_version, generation_id FROM stenter_rules WHERE active=1 LIMIT 1"
            ).fetchone()
            if active is None or int(active["rule_version"]) != expected_version:
                found = None if active is None else int(active["rule_version"])
                raise OptimisticLockError(f"Batch {batch_key} expected rule_version={expected_version}, active={found}")
            gen_id = int(active["generation_id"])
            now_ms = int(time.time() * 1000)
            cur.execute(
                "INSERT INTO chamber_batches VALUES (?,?,?,?,?,?,?,'APPLIED',?)",
                (batch_key, expected_version, gen_id, lot_id, sample_count, valid_count, digest, now_ms),
            )
            ordinal = int(cur.execute(
                "SELECT COALESCE(MAX(ordinal), 0) + 1 FROM batch_ledger"
            ).fetchone()[0])
            lot_ids = sorted({str(frame[0]) for frame in frames})
            cur.execute(
                "INSERT INTO batch_ledger (batch_key,rule_version,generation_id,lot_id,ordinal,"
                "watermark_ms,commit_step,commit_held,settled,status,digest,lot_ids,frames_json,created_ms) "
                "VALUES (?,?,?,?,?,?,?,?,0,'APPLIED',?,?,?,?)",
                (
                    batch_key, expected_version, gen_id, lot_id, ordinal, watermark_ms,
                    int(bool(commit_step)), int(bool(commit_held)), digest, json.dumps(lot_ids),
                    json.dumps([list(frame) for frame in frames]), now_ms,
                ),
            )
            receipt = BatchReceipt(
                batch_key, expected_version, gen_id, lot_id, sample_count, valid_count,
                digest, "APPLIED", False,
            )
            return receipt, self._row_to_ledger_meta(
                cur.execute("SELECT * FROM batch_ledger WHERE batch_key=?", (batch_key,)).fetchone()
            )

    def list_ledger_batches(
        self, generation_id: Optional[int] = None, statuses: Sequence[str] = ("APPLIED",),
    ) -> List[BatchLedgerMeta]:
        with self._lock:
            sql = "SELECT * FROM batch_ledger"
            clauses: List[str] = []
            params: List[object] = []
            if generation_id is not None:
                clauses.append("generation_id=?")
                params.append(generation_id)
            if statuses:
                clauses.append("status IN (%s)" % ",".join("?" for _ in statuses))
                params.extend(statuses)
            if clauses:
                sql += " WHERE " + " AND ".join(clauses)
            sql += " ORDER BY ordinal ASC"
            return [self._row_to_ledger_meta(r) for r in self._conn.execute(sql, params).fetchall()]

    def load_ledger_frames(
        self, batch_key: str,
    ) -> List[Tuple[str, int, int, int, float, float, float, bool]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT frames_json FROM batch_ledger WHERE batch_key=?", (batch_key,)
            ).fetchone()
            if row is None:
                return []
            return [tuple(frame) for frame in json.loads(str(row["frames_json"]))]

    def mark_ledger_settled(self, batch_keys: Sequence[str]) -> int:
        if not batch_keys:
            return 0
        with self._immediate_tx() as cur:
            cur.executemany(
                "UPDATE batch_ledger SET settled=1 WHERE batch_key=?", [(key,) for key in batch_keys]
            )
            return len(batch_keys)

    def list_unsettled_batch_keys(self, generation_id: Optional[int] = None) -> List[str]:
        with self._lock:
            if generation_id is None:
                rows = self._conn.execute(
                    "SELECT batch_key FROM batch_ledger WHERE settled=0 AND status='APPLIED' ORDER BY ordinal ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT batch_key FROM batch_ledger WHERE settled=0 AND status='APPLIED' "
                    "AND generation_id=? ORDER BY ordinal ASC",
                    (generation_id,),
                ).fetchall()
            return [str(r["batch_key"]) for r in rows]

    def mark_lot_retracted(self, lot_id: str, first_ordinal: int = 0) -> bool:
        """Idempotently register a retracted lot; returns True only on first registration."""
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT OR IGNORE INTO retracted_lots (lot_id, first_ordinal, retracted_ms) VALUES (?,?,?)",
                (lot_id, first_ordinal, int(time.time() * 1000)),
            )
            return int(cur.rowcount) > 0

    def is_lot_retracted(self, lot_id: str) -> bool:
        with self._lock:
            return self._conn.execute(
                "SELECT 1 FROM retracted_lots WHERE lot_id=?", (lot_id,)
            ).fetchone() is not None

    def clear_commit_held(self, batch_key: str) -> None:
        with self._immediate_tx() as cur:
            cur.execute("UPDATE batch_ledger SET commit_held=0 WHERE batch_key=?", (batch_key,))

    def list_retracted_lots(self) -> List[str]:
        with self._lock:
            rows = self._conn.execute("SELECT lot_id FROM retracted_lots ORDER BY lot_id ASC").fetchall()
            return [str(r["lot_id"]) for r in rows]

    # ------------------------------------------------------------------
    # Generation baselines: deterministic replay origin for retraction/crash recovery.
    # ------------------------------------------------------------------

    def get_generation_baseline(self, generation_id: int) -> Optional[Dict[str, object]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM generation_baselines WHERE generation_id=?", (generation_id,)
            ).fetchone()
            if row is None:
                return None
            return {
                "generation_id": int(row["generation_id"]), "rule_version": int(row["rule_version"]),
                "overfeed_param": float(row["overfeed_param"]), "expand_param": float(row["expand_param"]),
                "step_count": int(row["step_count"]), "watermark_ms": int(row["watermark_ms"]),
                "tuning_pending": bool(row["tuning_pending"]), "tuning_reason": str(row["tuning_reason"]),
            }

    def ensure_generation_baseline(
        self, generation_id: int, rule_version: int, overfeed_param: float,
        expand_param: float, step_count: int, watermark_ms: int,
    ) -> Dict[str, object]:
        with self._immediate_tx() as cur:
            cur.execute(
                "INSERT OR IGNORE INTO generation_baselines "
                "(generation_id,rule_version,overfeed_param,expand_param,step_count,watermark_ms,"
                "tuning_pending,tuning_reason,created_ms) VALUES (?,?,?,?,?,?,0,'',?)",
                (generation_id, rule_version, overfeed_param, expand_param, step_count, watermark_ms,
                 int(time.time() * 1000)),
            )
        baseline = self.get_generation_baseline(generation_id)
        assert baseline is not None
        return baseline

    def set_tuning_pending(self, generation_id: int, pending: bool, reason: str = "") -> None:
        with self._immediate_tx() as cur:
            cur.execute(
                "UPDATE generation_baselines SET tuning_pending=?, tuning_reason=? WHERE generation_id=?",
                (int(bool(pending)), reason, generation_id),
            )

    def save_checkpoint(
        self, expected_version: int, expected_generation: int, watermark_ms: int,
        step_count: int, total_valid_count: int, width_scaled_sum: int, skew_scaled_sum: int,
        overfeed_param: float, expand_param: float, parity_digest: str, note: str = "",
    ) -> CheckpointSnapshot:
        with self._immediate_tx() as cur:
            active = cur.execute(
                "SELECT rule_version, generation_id FROM stenter_rules WHERE active=1 LIMIT 1"
            ).fetchone()
            if (
                active is None
                or int(active["rule_version"]) != expected_version
                or int(active["generation_id"]) != expected_generation
            ):
                raise OptimisticLockError(f"Checkpoint stale state: expected v{expected_version}/g{expected_generation}")
            cur.execute(
                "INSERT INTO weft_checkpoints (rule_version,generation_id,watermark_ms,step_count,"
                "total_valid_count,width_scaled_sum,skew_scaled_sum,overfeed_param,expand_param,"
                "parity_digest,note,created_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    expected_version, expected_generation, watermark_ms, step_count, total_valid_count,
                    width_scaled_sum, skew_scaled_sum, overfeed_param, expand_param,
                    parity_digest, note, int(time.time() * 1000),
                ),
            )
            ckpt_id = int(cur.lastrowid)
            return self._row_to_checkpoint(
                cur.execute("SELECT * FROM weft_checkpoints WHERE checkpoint_id=?", (ckpt_id,)).fetchone()
            )

    def latest_checkpoint(self, rule_version: Optional[int] = None) -> Optional[CheckpointSnapshot]:
        with self._lock:
            if rule_version is None:
                row = self._conn.execute("SELECT * FROM weft_checkpoints ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM weft_checkpoints WHERE rule_version=? ORDER BY checkpoint_id DESC LIMIT 1",
                    (rule_version,),
                ).fetchone()
            return None if row is None else self._row_to_checkpoint(row)

    def rollback_to_version(
        self, target_version: int, expected_current_version: int, reason: str = "operator_rollback"
    ) -> RollbackAudit:
        with self._immediate_tx() as cur:
            active = cur.execute(
                "SELECT rule_version, generation_id FROM stenter_rules WHERE active=1 LIMIT 1"
            ).fetchone()
            if active is None or int(active["rule_version"]) != expected_current_version:
                found = None if active is None else int(active["rule_version"])
                raise OptimisticLockError(f"Rollback expected active v{expected_current_version}, found {found}")
            if cur.execute("SELECT 1 FROM stenter_rules WHERE rule_version=?", (target_version,)).fetchone() is None:
                raise UnknownRuleVersionError(f"Rule version {target_version} not found")
            prev_ver, prev_gen = int(active["rule_version"]), int(active["generation_id"])
            new_gen = int(cur.execute("SELECT MAX(generation_id) FROM stenter_rules").fetchone()[0]) + 1
            cur.execute("UPDATE stenter_rules SET active=0 WHERE active=1")
            cur.execute(
                "UPDATE stenter_rules SET active=1, generation_id=?, updated_ms=? WHERE rule_version=?",
                (new_gen, int(time.time() * 1000), target_version),
            )
            cur.execute("UPDATE chamber_batches SET status='ROLLED_BACK' WHERE generation_id=? AND status='APPLIED'", (prev_gen,))
            invalidated = int(cur.rowcount)
            ckpt_row = cur.execute(
                "SELECT * FROM weft_checkpoints WHERE rule_version=? ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            restored = None if ckpt_row is None else self._row_to_checkpoint(ckpt_row)
            return RollbackAudit(prev_ver, prev_gen, target_version, new_gen, invalidated, restored, reason)

    def audit_summary(self) -> Dict[str, object]:
        with self._lock:
            active = self.get_active_rule()
            status_rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM chamber_batches GROUP BY status").fetchall()
            ckpt_cnt = int(self._conn.execute("SELECT COUNT(*) FROM weft_checkpoints").fetchone()[0])
            latest = self.latest_checkpoint(active.rule_version)
            return {
                "active_rule": active.to_dict(),
                "rule_count": len(self.list_rules()),
                "batch_status_counts": {str(r["status"]): int(r["cnt"]) for r in status_rows},
                "checkpoint_count": ckpt_cnt,
                "latest_checkpoint": None if latest is None else latest.to_dict(),
            }
