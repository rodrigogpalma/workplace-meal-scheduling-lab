import atexit
import os
import shutil
import sqlite3
import tempfile
from typing import List, Optional
from src.domain.models import AdminDecision, AdminFeedbackRecord, EmployeeFeedbackSignal


def create_isolated_session_db_path() -> str:
    """Return a session-isolated SQLite path unless MEAL_SCHEDULER_DB_PATH is set."""
    env_path = os.getenv("MEAL_SCHEDULER_DB_PATH", "").strip()
    if env_path:
        return env_path

    tmp_dir = tempfile.mkdtemp(prefix="meal_scheduler_session_")
    atexit.register(shutil.rmtree, tmp_dir, True)
    return os.path.join(tmp_dir, "meal_scheduler.db")


class FeedbackRepository:
    """SQLite-backed persistence for Admin overrides and synthetic employee signals."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            env_path = os.getenv("MEAL_SCHEDULER_DB_PATH", "").strip()
            if env_path:
                os.makedirs(os.path.dirname(os.path.abspath(env_path)), exist_ok=True)
                self.db_path = env_path
            else:
                base_dir = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), "..", "..", "data")
                )
                os.makedirs(base_dir, exist_ok=True)
                self.db_path = os.path.join(base_dir, "meal_scheduler.db")
        else:
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
            self.db_path = db_path

        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS admin_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    company_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    scheduled_place_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    replacement_place_id TEXT,
                    reason_code TEXT,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(company_id, date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS employee_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    company_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    place_id TEXT NOT NULL,
                    participation_rate REAL NOT NULL,
                    average_rating REAL NOT NULL,
                    dietary_satisfaction REAL NOT NULL,
                    repeat_request INTEGER NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(company_id, date)
                )
                """
            )
            self._migrate_schema(conn)
            conn.commit()

    def _migrate_schema(self, conn: sqlite3.Connection) -> None:
        """Safe transactional migration path for existing SQLite databases.

        Preserves existing data, deterministically deduplicates rows by (company_id, date),
        and creates unique indexes required for idempotent upserts.
        """
        # Deduplicate admin_feedback keeping latest rowid per (company_id, date)
        conn.execute(
            """
            DELETE FROM admin_feedback
            WHERE rowid NOT IN (
                SELECT MAX(rowid) FROM admin_feedback GROUP BY company_id, date
            )
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_admin_feedback_company_date
            ON admin_feedback (company_id, date)
            """
        )

        # Deduplicate employee_feedback keeping latest rowid per (company_id, date)
        conn.execute(
            """
            DELETE FROM employee_feedback
            WHERE rowid NOT IN (
                SELECT MAX(rowid) FROM employee_feedback GROUP BY company_id, date
            )
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_employee_feedback_company_date
            ON employee_feedback (company_id, date)
            """
        )

    def save_admin_feedback(self, record: AdminFeedbackRecord) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO admin_feedback (
                    feedback_id, company_id, date, scheduled_place_id,
                    decision, replacement_place_id, reason_code, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (company_id, date) DO UPDATE SET
                    feedback_id = excluded.feedback_id,
                    scheduled_place_id = excluded.scheduled_place_id,
                    decision = excluded.decision,
                    replacement_place_id = excluded.replacement_place_id,
                    reason_code = excluded.reason_code,
                    notes = excluded.notes
                """,
                (
                    record.feedback_id,
                    record.company_id,
                    record.date,
                    record.scheduled_place_id,
                    record.decision.value if isinstance(record.decision, AdminDecision) else str(record.decision),
                    record.replacement_place_id,
                    record.reason_code,
                    record.notes,
                ),
            )
            conn.commit()

    def get_admin_feedback(self, company_id: Optional[str] = None) -> List[AdminFeedbackRecord]:
        with self._get_connection() as conn:
            if company_id:
                cursor = conn.execute(
                    "SELECT * FROM admin_feedback WHERE company_id = ? ORDER BY date ASC",
                    (company_id,),
                )
            else:
                cursor = conn.execute("SELECT * FROM admin_feedback ORDER BY date ASC")

            rows = cursor.fetchall()

        records: List[AdminFeedbackRecord] = []
        for r in rows:
            decision_enum = AdminDecision(r["decision"])
            records.append(
                AdminFeedbackRecord(
                    feedback_id=r["feedback_id"],
                    company_id=r["company_id"],
                    date=r["date"],
                    scheduled_place_id=r["scheduled_place_id"],
                    decision=decision_enum,
                    replacement_place_id=r["replacement_place_id"],
                    reason_code=r["reason_code"],
                    notes=r["notes"],
                    created_at=r["created_at"],
                )
            )
        return records

    def save_employee_feedback(self, signal: EmployeeFeedbackSignal) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO employee_feedback (
                    company_id, date, place_id, participation_rate,
                    average_rating, dietary_satisfaction, repeat_request
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(company_id, date) DO UPDATE SET
                    place_id=excluded.place_id,
                    participation_rate=excluded.participation_rate,
                    average_rating=excluded.average_rating,
                    dietary_satisfaction=excluded.dietary_satisfaction,
                    repeat_request=excluded.repeat_request,
                    created_at=CURRENT_TIMESTAMP
                """,
                (
                    signal.company_id,
                    signal.date,
                    signal.place_id,
                    signal.participation_rate,
                    signal.average_rating,
                    signal.dietary_satisfaction,
                    1 if signal.repeat_request else 0,
                ),
            )
            conn.commit()

    def delete_employee_feedback(self, company_id: str, date: str) -> None:
        """Deletes employee feedback when an Admin rejects or cancels a scheduled meal."""
        with self._get_connection() as conn:
            conn.execute(
                "DELETE FROM employee_feedback WHERE company_id = ? AND date = ?",
                (company_id, date),
            )
            conn.commit()

    def get_employee_feedback(self, company_id: Optional[str] = None) -> List[EmployeeFeedbackSignal]:
        with self._get_connection() as conn:
            if company_id:
                cursor = conn.execute(
                    "SELECT * FROM employee_feedback WHERE company_id = ? ORDER BY date ASC",
                    (company_id,),
                )
            else:
                cursor = conn.execute("SELECT * FROM employee_feedback ORDER BY date ASC")

            rows = cursor.fetchall()

        signals: List[EmployeeFeedbackSignal] = []
        for r in rows:
            signals.append(
                EmployeeFeedbackSignal(
                    company_id=r["company_id"],
                    date=r["date"],
                    place_id=r["place_id"],
                    participation_rate=float(r["participation_rate"]),
                    average_rating=float(r["average_rating"]),
                    dietary_satisfaction=float(r["dietary_satisfaction"]),
                    repeat_request=bool(r["repeat_request"]),
                )
            )
        return signals

    def clear_all(self) -> None:
        with self._get_connection() as conn:
            conn.execute("DELETE FROM admin_feedback")
            conn.execute("DELETE FROM employee_feedback")
            conn.commit()
