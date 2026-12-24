import sqlite3
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.init()

    @contextmanager
    def connect(self):
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    def init(self):
        with self.connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")
            con.execute("""CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            )""")
            con.execute("""CREATE TABLE IF NOT EXISTS reviews (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                user_id TEXT,
                image_id TEXT NOT NULL,
                image_name TEXT NOT NULL DEFAULT '',
                model_version TEXT,
                prediction TEXT,
                score REAL,
                threshold REAL,
                summary TEXT,
                generated_summary TEXT NOT NULL DEFAULT '',
                summary_version TEXT,
                flagged INTEGER NOT NULL DEFAULT 0,
                evidence_json TEXT NOT NULL DEFAULT '{}',
                reviewer_notes TEXT,
                human_modifications TEXT,
                accepted INTEGER,
                rejected INTEGER,
                approval_status TEXT NOT NULL
            )""")
            for column, definition in (
                ("user_id", "TEXT"),
                ("image_name", "TEXT NOT NULL DEFAULT ''"),
                ("generated_summary", "TEXT NOT NULL DEFAULT ''"),
                ("flagged", "INTEGER NOT NULL DEFAULT 0"),
                ("evidence_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("human_decision", "TEXT"),
                ("correction", "TEXT"),
                ("rejection_reason", "TEXT"),
                ("reviewed_at", "TEXT"),
            ):
                existing = {row["name"] for row in con.execute("PRAGMA table_info(reviews)").fetchall()}
                if column not in existing:
                    con.execute(f"ALTER TABLE reviews ADD COLUMN {column} {definition}")
            con.execute("""CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                review_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT
            )""")
            con.execute("""CREATE TABLE IF NOT EXISTS summary_evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                summary_id TEXT NOT NULL,
                evaluator_type TEXT NOT NULL,
                factual_accuracy INTEGER,
                completeness INTEGER,
                invented_findings INTEGER,
                clarity INTEGER,
                cautious_wording INTEGER,
                total_score INTEGER,
                unsupported_claims TEXT,
                improvement_suggestions TEXT,
                reviewer TEXT,
                comments TEXT,
                raw_result TEXT,
                created_at TEXT NOT NULL
            )""")
            summary_columns = {row["name"] for row in con.execute("PRAGMA table_info(summary_evaluations)").fetchall()}
            if "user_id" not in summary_columns:
                con.execute("ALTER TABLE summary_evaluations ADD COLUMN user_id TEXT")

    def create_user(self, user_id, name, email, password_hash):
        with self.connect() as con:
            con.execute(
                "INSERT INTO users (id, name, email, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, name, email, password_hash, datetime.now(timezone.utc).isoformat()),
            )

    def get_user_by_email(self, email):
        with self.connect() as con:
            row = con.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id):
        with self.connect() as con:
            row = con.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
            return dict(row) if row else None

    def create_session(self, token, user_id, expires_at):
        with self.connect() as con:
            con.execute(
                "INSERT INTO sessions (token, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (token, user_id, expires_at, datetime.now(timezone.utc).isoformat()),
            )

    def get_session_user(self, token):
        if not token:
            return None
        with self.connect() as con:
            row = con.execute(
                """SELECT u.* FROM sessions s
                   JOIN users u ON u.id=s.user_id
                   WHERE s.token=? AND s.expires_at>?""",
                (token, datetime.now(timezone.utc).isoformat()),
            ).fetchone()
            return dict(row) if row else None

    def delete_session(self, token):
        with self.connect() as con:
            con.execute("DELETE FROM sessions WHERE token=?", (token,))

    def create_review(self, review):
        with self.connect() as con:
            con.execute(
                """INSERT INTO reviews
                (id, created_at, user_id, image_id, image_name, model_version, prediction, score, threshold,
                 summary, generated_summary, summary_version, flagged, evidence_json, reviewer_notes, human_modifications,
                 accepted, rejected, approval_status, human_decision, correction,
                 rejection_reason, reviewed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    review["id"], datetime.now(timezone.utc).isoformat(), review.get("user_id"),
                    review["image_id"], review.get("image_name", ""), review.get("model_version"),
                    review.get("prediction"), review.get("score"),
                    review.get("threshold"), review.get("summary"), review.get("summary", ""),
                    review.get("summary_version"), int(review.get("flagged", False)),
                    json.dumps(review.get("evidence", {})), review.get("reviewer_notes"),
                    review.get("human_modifications"), int(review.get("accepted", 0)),
                    int(review.get("rejected", 0)), review.get("approval_status", "draft"),
                    review.get("human_decision", "pending"),
                    review.get("correction", ""),
                    review.get("rejection_reason", ""),
                    datetime.now(timezone.utc).isoformat() if review.get("human_decision") != "pending" else None,
                ),
            )
            con.execute(
                "INSERT INTO audit (review_id, timestamp, action, details) VALUES (?, ?, ?, ?)",
                (review["id"], datetime.now(timezone.utc).isoformat(), "created", "Review created"),
            )

    def record_human_decision(self, review_id, decision, correction="", reason="", notes=""):
        accepted = 1 if decision == "accept" else 0
        rejected = 1 if decision == "reject" else 0
        reviewed_at = datetime.now(timezone.utc).isoformat()
        with self.connect() as con:
            con.execute(
                """UPDATE reviews SET human_decision=?, correction=?, rejection_reason=?,
                reviewer_notes=?, accepted=?, rejected=?, reviewed_at=? WHERE id=?""",
                (decision, correction, reason, notes, accepted, rejected, reviewed_at, review_id),
            )
            con.execute(
                "INSERT INTO audit (review_id, timestamp, action, details) VALUES (?, ?, ?, ?)",
                (
                    review_id,
                    reviewed_at,
                    "human_decision",
                    json.dumps({
                        "decision": decision,
                        "correction": correction,
                        "rejection_reason": reason,
                        "reviewer_notes": notes,
                    }),
                ),
            )

    def approve_review(self, review_id):
        with self.connect() as con:
            con.execute(
                "UPDATE reviews SET approval_status='approved' WHERE id=?",
                (review_id,),
            )
            con.execute(
                "INSERT INTO audit (review_id, timestamp, action, details) VALUES (?, ?, ?, ?)",
                (review_id, datetime.now(timezone.utc).isoformat(), "approved", "Human approval"),
            )

    def update_review(self, review_id, summary, reviewer_notes):
        with self.connect() as con:
            con.execute(
                "UPDATE reviews SET summary=?, reviewer_notes=?, human_modifications=? WHERE id=?",
                (summary, reviewer_notes, "Summary or notes edited by reviewer", review_id),
            )
            con.execute(
                "INSERT INTO audit (review_id, timestamp, action, details) VALUES (?, ?, ?, ?)",
                (review_id, datetime.now(timezone.utc).isoformat(), "updated", "Human summary or notes updated"),
            )

    def list_reviews(self, user_id=None):
        with self.connect() as con:
            if user_id:
                rows = con.execute(
                    "SELECT * FROM reviews WHERE user_id=? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM reviews ORDER BY created_at DESC"
                ).fetchall()
            return [dict(row) for row in rows]

    def get_review(self, review_id, user_id):
        with self.connect() as con:
            row = con.execute(
                "SELECT * FROM reviews WHERE id=? AND user_id=?",
                (review_id, user_id),
            ).fetchone()
            return dict(row) if row else None

    def list_audit(self, user_id=None):
        with self.connect() as con:
            if user_id:
                rows = con.execute(
                    """SELECT a.* FROM audit a
                       JOIN reviews r ON r.id=a.review_id
                       WHERE r.user_id=? ORDER BY a.timestamp DESC""",
                    (user_id,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM audit ORDER BY timestamp DESC"
                ).fetchall()
            return [dict(row) for row in rows]

    def save_summary_evaluation(self, evaluation):
        with self.connect() as con:
            con.execute(
                """INSERT INTO summary_evaluations
                (user_id, summary_id, evaluator_type, factual_accuracy, completeness, invented_findings,
                 clarity, cautious_wording, total_score, unsupported_claims,
                 improvement_suggestions, reviewer, comments, raw_result, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    evaluation.get("user_id"), evaluation["summary_id"], evaluation["evaluator_type"],
                    evaluation.get("factual_accuracy"), evaluation.get("completeness"),
                    evaluation.get("invented_findings"), evaluation.get("clarity"),
                    evaluation.get("cautious_wording"), evaluation.get("total_score"),
                    evaluation.get("unsupported_claims"), evaluation.get("improvement_suggestions"),
                    evaluation.get("reviewer"), evaluation.get("comments"),
                    evaluation.get("raw_result"), datetime.now(timezone.utc).isoformat(),
                ),
            )

    def list_summary_evaluations(self, user_id=None):
        with self.connect() as con:
            if user_id:
                rows = con.execute(
                    "SELECT * FROM summary_evaluations WHERE user_id=? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM summary_evaluations ORDER BY created_at DESC"
                ).fetchall()
            return [dict(row) for row in rows]
