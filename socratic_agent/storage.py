"""SQLite 持久化存储层：管理苏格拉底导学会话历史、错题本归档与学情统计看板。"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any


class MistakeStorage:
    """基于 SQLite 的轻量级学情与错题本存储模块。"""

    def __init__(self, db_path: str | Path = "data/mistake_notebook.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    subject TEXT NOT NULL,
                    knowledge_point TEXT NOT NULL,
                    bloom_level TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    problem_text TEXT NOT NULL,
                    student_attempt TEXT NOT NULL,
                    diagnosis_summary TEXT NOT NULL,
                    reference_solution TEXT NOT NULL,
                    state TEXT NOT NULL,
                    scaffold_level INTEGER NOT NULL DEFAULT 1,
                    understanding_score INTEGER NOT NULL DEFAULT 2,
                    variant_quiz_json TEXT,
                    variant_user_answer TEXT,
                    variant_is_correct INTEGER,
                    mastery_status TEXT NOT NULL DEFAULT 'in_progress',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                """
            )

    def create_session(
        self,
        *,
        problem_text: str,
        student_attempt: str,
        subject: str,
        knowledge_point: str,
        bloom_level: str,
        error_type: str,
        diagnosis_summary: str,
        reference_solution: str,
        state: str,
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, subject, knowledge_point, bloom_level, error_type,
                    problem_text, student_attempt, diagnosis_summary, reference_solution,
                    state, scaffold_level, understanding_score, mastery_status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 2, 'in_progress', ?, ?)
                """,
                (
                    session_id,
                    subject,
                    knowledge_point,
                    bloom_level,
                    error_type,
                    problem_text,
                    student_attempt,
                    diagnosis_summary,
                    reference_solution,
                    state,
                    now,
                    now,
                ),
            )
        return session_id

    def add_message(self, session_id: str, role: str, stage: str, content: str) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO messages (session_id, role, stage, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, stage, content, now),
            )

    def update_session(self, session_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        columns = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [session_id]
        with closing(self._connect()) as conn, conn:
            conn.execute(f"UPDATE sessions SET {columns} WHERE id = ?", values)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not row:
                return None
            msgs = conn.execute(
                "SELECT role, stage, content, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()

        session = dict(row)
        # 对前端隐藏未结课时的后台标准答案锚点，但在服务端内部可通过 get_raw_session 读取
        session["messages"] = [dict(m) for m in msgs]
        if session.get("variant_quiz_json"):
            session["variant_quiz"] = json.loads(session["variant_quiz_json"])
        else:
            session["variant_quiz"] = None
        return session

    def delete_session(self, session_id: str) -> bool:
        """删除单条错题会话及其关联对话记录。"""
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn, conn:
            rows = conn.execute(
                """
                SELECT id, subject, knowledge_point, bloom_level, error_type,
                       problem_text, diagnosis_summary, state, scaffold_level,
                       understanding_score, mastery_status, variant_is_correct,
                       created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dashboard_stats(self) -> dict[str, Any]:
        """汇总错题本统计指标：总体掌握率、四类错因分布、高频薄弱知识点。"""
        with closing(self._connect()) as conn, conn:
            total = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            mastered = conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE mastery_status = 'mastered'"
            ).fetchone()[0]
            error_rows = conn.execute(
                """
                SELECT error_type, COUNT(*) AS count
                FROM sessions
                GROUP BY error_type
                ORDER BY count DESC
                """
            ).fetchall()
            kp_rows = conn.execute(
                """
                SELECT knowledge_point, subject, error_type,
                       COUNT(*) AS count,
                       SUM(CASE WHEN mastery_status = 'mastered' THEN 1 ELSE 0 END) AS mastered_count
                FROM sessions
                GROUP BY knowledge_point, subject
                ORDER BY count DESC, mastered_count ASC
                LIMIT 10
                """
            ).fetchall()

        return {
            "total_mistakes": total,
            "mastered_count": mastered,
            "mastery_rate": round((mastered / total) * 100, 1) if total else 0.0,
            "error_distribution": [dict(r) for r in error_rows],
            "weak_knowledge_points": [dict(r) for r in kp_rows],
        }
