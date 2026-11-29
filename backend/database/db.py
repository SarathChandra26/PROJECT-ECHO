"""SQLite database manager for persistent gameplay, training, and prediction history."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


DEFAULT_DB_PATH = os.path.join(os.path.dirname(__file__), "echo_ai.db")


class DatabaseManager:
    """Thread-safe SQLite manager for PROJECT ECHO AI memory."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or os.environ.get("ECHO_DB_PATH", DEFAULT_DB_PATH)
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def _connect(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    current_round INTEGER NOT NULL DEFAULT 1,
                    notes TEXT
                );

                CREATE TABLE IF NOT EXISTS rounds (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    round_number INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    outcome TEXT,
                    survival_time_sec REAL DEFAULT 0.0,
                    enemies_defeated INTEGER DEFAULT 0,
                    samples_collected INTEGER DEFAULT 0,
                    ai_mode TEXT DEFAULT 'traditional',
                    FOREIGN KEY (session_id) REFERENCES sessions(id)
                );

                CREATE TABLE IF NOT EXISTS movement_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    round_id INTEGER,
                    round_number INTEGER NOT NULL DEFAULT 1,
                    timestamp_ms REAL NOT NULL,
                    pos_x REAL NOT NULL,
                    pos_z REAL NOT NULL,
                    move_x REAL NOT NULL,
                    move_z REAL NOT NULL,
                    velocity REAL NOT NULL,
                    move_direction INTEGER NOT NULL,
                    sprint_state INTEGER NOT NULL,
                    jump_state INTEGER NOT NULL,
                    dodge_state INTEGER NOT NULL,
                    nearest_enemy_dist REAL NOT NULL,
                    nearest_cover_dist REAL NOT NULL,
                    next_movement_label INTEGER
                );

                CREATE INDEX IF NOT EXISTS idx_movement_session_round
                    ON movement_records(session_id, round_number, timestamp_ms);

                CREATE TABLE IF NOT EXISTS training_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    round_number INTEGER NOT NULL DEFAULT 1,
                    model_version INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    dataset_size INTEGER NOT NULL,
                    num_sequences INTEGER NOT NULL,
                    train_size INTEGER NOT NULL,
                    val_size INTEGER NOT NULL,
                    test_size INTEGER NOT NULL DEFAULT 0,
                    epochs_trained INTEGER NOT NULL,
                    best_epoch INTEGER NOT NULL,
                    final_train_loss REAL NOT NULL,
                    final_val_loss REAL NOT NULL,
                    best_val_loss REAL NOT NULL,
                    lstm_accuracy REAL NOT NULL,
                    lstm_precision REAL NOT NULL,
                    lstm_recall REAL NOT NULL,
                    lstm_f1 REAL NOT NULL,
                    baseline_freq_accuracy REAL NOT NULL,
                    baseline_rule_accuracy REAL NOT NULL,
                    confusion_matrix_json TEXT NOT NULL,
                    history_json TEXT NOT NULL,
                    class_distribution_json TEXT NOT NULL,
                    spatial_metrics_json TEXT DEFAULT '{}',
                    model_path TEXT NOT NULL
                );
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(training_runs)").fetchall()}
            if "spatial_metrics_json" not in cols:
                conn.execute("ALTER TABLE training_runs ADD COLUMN spatial_metrics_json TEXT DEFAULT '{}' ")
            conn.executescript(
                """

                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    round_number INTEGER NOT NULL DEFAULT 1,
                    timestamp_ms REAL NOT NULL,
                    predicted_class INTEGER NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    actual_class INTEGER,
                    is_correct INTEGER,
                    model_version INTEGER NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_predictions_session_round
                    ON predictions(session_id, round_number, id);
                """
            )

    # ------------------------------------------------------------------
    # Sessions & Rounds
    # ------------------------------------------------------------------
    def create_or_resume_session(self, session_id: str, round_number: int = 1, notes: Optional[str] = None) -> Dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sessions (id, created_at, status, current_round, notes) VALUES (?, ?, 'active', ?, ?)",
                    (session_id, now, round_number, notes),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET status = 'active', current_round = ?, ended_at = NULL WHERE id = ?",
                    (round_number, session_id),
                )
            ai_mode = "traditional" if round_number <= 1 else ("lstm" if round_number == 2 else "hybrid")
            cur = conn.execute(
                "INSERT INTO rounds (session_id, round_number, started_at, ai_mode) VALUES (?, ?, ?, ?)",
                (session_id, round_number, now, ai_mode),
            )
            round_id = cur.lastrowid
            session_row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return {
                "session": dict(session_row),
                "round_id": round_id,
                "round_number": round_number,
                "ai_mode": ai_mode,
            }

    def end_session(
        self,
        session_id: str,
        round_id: Optional[int] = None,
        outcome: str = "completed",
        survival_time_sec: float = 0.0,
        enemies_defeated: int = 0,
    ) -> Dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            if round_id is not None:
                count_row = conn.execute(
                    "SELECT COUNT(*) AS c FROM movement_records WHERE session_id = ? AND round_id = ?",
                    (session_id, round_id),
                ).fetchone()
                samples = int(count_row["c"]) if count_row else 0
                conn.execute(
                    """
                    UPDATE rounds
                    SET ended_at = ?, outcome = ?, survival_time_sec = ?, enemies_defeated = ?, samples_collected = ?
                    WHERE id = ? AND session_id = ?
                    """,
                    (now, outcome, survival_time_sec, enemies_defeated, samples, round_id, session_id),
                )
            conn.execute(
                "UPDATE sessions SET ended_at = ?, status = 'ended' WHERE id = ?",
                (now, session_id),
            )
            return {"session_id": session_id, "ended_at": now, "outcome": outcome}

    # ------------------------------------------------------------------
    # Movement Records
    # ------------------------------------------------------------------
    def insert_movement_records(self, records: List[Dict[str, Any]]) -> int:
        if not records:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO movement_records (
                    session_id, round_id, round_number, timestamp_ms,
                    pos_x, pos_z, move_x, move_z, velocity, move_direction,
                    sprint_state, jump_state, dodge_state,
                    nearest_enemy_dist, nearest_cover_dist, next_movement_label
                ) VALUES (
                    :session_id, :round_id, :round_number, :timestamp_ms,
                    :pos_x, :pos_z, :move_x, :move_z, :velocity, :move_direction,
                    :sprint_state, :jump_state, :dodge_state,
                    :nearest_enemy_dist, :nearest_cover_dist, :next_movement_label
                )
                """,
                records,
            )
            return len(records)

    def fetch_movement_records(
        self,
        session_id: Optional[str] = None,
        round_number: Optional[int] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM movement_records"
        clauses: List[str] = []
        params: List[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if round_number is not None:
            clauses.append("round_number = ?")
            params.append(round_number)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY id ASC"
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def count_movement_records(self, session_id: Optional[str] = None) -> int:
        with self._connect() as conn:
            if session_id:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM movement_records WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM movement_records").fetchone()
            return int(row["c"]) if row else 0

    def get_movement_distribution(self, session_id: Optional[str] = None) -> Dict[int, int]:
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    "SELECT move_direction, COUNT(*) AS c FROM movement_records WHERE session_id = ? GROUP BY move_direction",
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT move_direction, COUNT(*) AS c FROM movement_records GROUP BY move_direction"
                ).fetchall()
            return {int(r["move_direction"]): int(r["c"]) for r in rows}

    # ------------------------------------------------------------------
    # Training Runs
    # ------------------------------------------------------------------
    def insert_training_run(self, run: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO training_runs (
                    session_id, round_number, model_version, created_at,
                    dataset_size, num_sequences, train_size, val_size, test_size,
                    epochs_trained, best_epoch, final_train_loss, final_val_loss, best_val_loss,
                    lstm_accuracy, lstm_precision, lstm_recall, lstm_f1,
                    baseline_freq_accuracy, baseline_rule_accuracy,
                    confusion_matrix_json, history_json, class_distribution_json, spatial_metrics_json, model_path
                ) VALUES (
                    :session_id, :round_number, :model_version, :created_at,
                    :dataset_size, :num_sequences, :train_size, :val_size, :test_size,
                    :epochs_trained, :best_epoch, :final_train_loss, :final_val_loss, :best_val_loss,
                    :lstm_accuracy, :lstm_precision, :lstm_recall, :lstm_f1,
                    :baseline_freq_accuracy, :baseline_rule_accuracy,
                    :confusion_matrix_json, :history_json, :class_distribution_json, :spatial_metrics_json, :model_path
                )
                """,
                {
                    "session_id": run.get("session_id"),
                    "round_number": run.get("round_number", 1),
                    "model_version": run["model_version"],
                    "created_at": run.get("created_at") or _utc_now(),
                    "dataset_size": run["dataset_size"],
                    "num_sequences": run["num_sequences"],
                    "train_size": run["train_size"],
                    "val_size": run["val_size"],
                    "test_size": run.get("test_size", 0),
                    "epochs_trained": run["epochs_trained"],
                    "best_epoch": run["best_epoch"],
                    "final_train_loss": run["final_train_loss"],
                    "final_val_loss": run["final_val_loss"],
                    "best_val_loss": run["best_val_loss"],
                    "lstm_accuracy": run["lstm_accuracy"],
                    "lstm_precision": run["lstm_precision"],
                    "lstm_recall": run["lstm_recall"],
                    "lstm_f1": run["lstm_f1"],
                    "baseline_freq_accuracy": run["baseline_freq_accuracy"],
                    "baseline_rule_accuracy": run["baseline_rule_accuracy"],
                    "confusion_matrix_json": json.dumps(run["confusion_matrix"]),
                    "history_json": json.dumps(run["history"]),
                    "class_distribution_json": json.dumps(run.get("class_distribution", {})),
                    "spatial_metrics_json": json.dumps(
                        {
                            "lstm_coin_accuracy": run.get("lstm_coin_accuracy", 0.0),
                            "baseline_coin_accuracy": run.get("baseline_coin_accuracy", 0.0),
                            "lstm_spatial_error_m": run.get("lstm_spatial_error_m", 0.0),
                            "baseline_spatial_error_m": run.get("baseline_spatial_error_m", 0.0),
                            "visited_coin_route": run.get("visited_coin_route", []),
                            "drone_assignments": run.get("drone_assignments", []),
                            "coin_hotspots": run.get("coin_hotspots", []),
                        }
                    ),
                    "model_path": run["model_path"],
                },
            )
            return int(cur.lastrowid)

    def get_training_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM training_runs ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["confusion_matrix"] = json.loads(d.pop("confusion_matrix_json"))
                d["history"] = json.loads(d.pop("history_json"))
                d["class_distribution"] = json.loads(d.pop("class_distribution_json"))
                spatial = json.loads(d.pop("spatial_metrics_json", "{}") or "{}")
                d.update(spatial)
                out.append(d)
            return out

    def get_latest_training_run(self) -> Optional[Dict[str, Any]]:
        runs = self.get_training_runs(limit=1)
        return runs[0] if runs else None

    # ------------------------------------------------------------------
    # Predictions
    # ------------------------------------------------------------------
    def insert_prediction(
        self,
        session_id: str,
        round_number: int,
        timestamp_ms: float,
        predicted_class: int,
        confidence: float,
        probabilities: List[float],
        model_version: int,
        actual_class: Optional[int] = None,
    ) -> int:
        is_correct = None
        if actual_class is not None:
            is_correct = 1 if int(actual_class) == int(predicted_class) else 0
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    session_id, round_number, timestamp_ms, predicted_class,
                    confidence, probabilities_json, actual_class, is_correct, model_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    round_number,
                    timestamp_ms,
                    predicted_class,
                    confidence,
                    json.dumps(probabilities),
                    actual_class,
                    is_correct,
                    model_version,
                ),
            )
            return int(cur.lastrowid)

    def update_prediction_actual(self, prediction_id: int, actual_class: int) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT predicted_class FROM predictions WHERE id = ?", (prediction_id,)
            ).fetchone()
            if row is not None:
                is_correct = 1 if int(row["predicted_class"]) == int(actual_class) else 0
                conn.execute(
                    "UPDATE predictions SET actual_class = ?, is_correct = ? WHERE id = ?",
                    (actual_class, is_correct, prediction_id),
                )

    def get_prediction_stats(self, session_id: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
        with self._connect() as conn:
            where = "WHERE session_id = ?" if session_id else ""
            params = (session_id,) if session_id else ()
            total_row = conn.execute(f"SELECT COUNT(*) AS c FROM predictions {where}", params).fetchone()
            eval_where = (where + " AND is_correct IS NOT NULL") if where else "WHERE is_correct IS NOT NULL"
            eval_row = conn.execute(
                f"SELECT COUNT(*) AS evaluated, SUM(is_correct) AS correct FROM predictions {eval_where}",
                params,
            ).fetchone()
            recent_rows = conn.execute(
                f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ?",
                params + (int(limit),),
            ).fetchall()

            evaluated = int(eval_row["evaluated"] or 0) if eval_row else 0
            correct = int(eval_row["correct"] or 0) if eval_row else 0
            live_accuracy = (correct / evaluated) if evaluated > 0 else 0.0

            recent = []
            for r in reversed(recent_rows):
                d = dict(r)
                d["probabilities"] = json.loads(d.pop("probabilities_json"))
                recent.append(d)

            round_rows = conn.execute(
                f"""
                SELECT round_number,
                       COUNT(*) AS total,
                       SUM(CASE WHEN is_correct IS NOT NULL THEN 1 ELSE 0 END) AS evaluated,
                       SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS correct,
                       AVG(confidence) AS avg_confidence
                FROM predictions
                {where}
                GROUP BY round_number
                ORDER BY round_number ASC
                """,
                params,
            ).fetchall()
            per_round = [
                {
                    "round_number": int(r["round_number"]),
                    "total": int(r["total"]),
                    "evaluated": int(r["evaluated"] or 0),
                    "correct": int(r["correct"] or 0),
                    "accuracy": (int(r["correct"] or 0) / int(r["evaluated"])) if int(r["evaluated"] or 0) > 0 else 0.0,
                    "avg_confidence": float(r["avg_confidence"] or 0.0),
                }
                for r in round_rows
            ]

            return {
                "total_predictions": int(total_row["c"]) if total_row else 0,
                "evaluated_predictions": evaluated,
                "correct_predictions": correct,
                "live_accuracy": live_accuracy,
                "recent": recent,
                "per_round": per_round,
            }

    def get_rounds_summary(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rounds ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_previous_path_points(self, max_points: int = 90) -> List[Dict[str, float]]:
        """Return downsampled (x, z) coordinates from the latest recorded round for visual trail."""
        with self._connect() as conn:
            last_row = conn.execute(
                "SELECT session_id, round_number FROM movement_records ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not last_row:
                return []
            rows = conn.execute(
                """
                SELECT pos_x, pos_z FROM movement_records
                WHERE session_id = ? AND round_number = ?
                ORDER BY id ASC
                """,
                (last_row["session_id"], last_row["round_number"]),
            ).fetchall()
            if not rows:
                return []

            filtered: List[Dict[str, float]] = []
            for r in rows:
                px, pz = float(r["pos_x"]), float(r["pos_z"])
                if not filtered:
                    filtered.append({"x": round(px, 2), "z": round(pz, 2)})
                else:
                    dx = px - filtered[-1]["x"]
                    dz = pz - filtered[-1]["z"]
                    if dx * dx + dz * dz >= 2.25:  # >= 1.5m spacing
                        filtered.append({"x": round(px, 2), "z": round(pz, 2)})

            if len(filtered) > max_points:
                step = len(filtered) / max_points
                filtered = [filtered[int(i * step)] for i in range(max_points)]
            return filtered

    # ------------------------------------------------------------------
    # Reset AI Memory
    # ------------------------------------------------------------------
    def reset_all(self) -> Dict[str, int]:
        with self._connect() as conn:
            counts = {}
            for tbl in ("predictions", "training_runs", "movement_records", "rounds", "sessions"):
                row = conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()
                counts[tbl] = int(row["c"]) if row else 0
                conn.execute(f"DELETE FROM {tbl}")
            return counts
