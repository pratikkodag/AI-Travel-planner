from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.models import TravelRequest, WorkflowStage


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class PlanRepository:
    def __init__(self, database_path: Path):
        self.database_path = database_path

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS plans (
                    id TEXT PRIMARY KEY,
                    stage TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    research_json TEXT,
                    draft_json TEXT,
                    final_json TEXT,
                    feedback_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def create(self, request: TravelRequest) -> str:
        plan_id = str(uuid.uuid4())
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO plans (
                    id, stage, request_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    plan_id,
                    WorkflowStage.research.value,
                    json.dumps(request.model_dump(mode="json")),
                    now,
                    now,
                ),
            )
        return plan_id

    def get(self, plan_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM plans WHERE id = ?", (plan_id,)).fetchone()
        if row is None:
            return None
        return {
            "id": row["id"],
            "stage": row["stage"],
            "request": json.loads(row["request_json"]),
            "research": json.loads(row["research_json"]) if row["research_json"] else None,
            "draft": json.loads(row["draft_json"]) if row["draft_json"] else None,
            "final": json.loads(row["final_json"]) if row["final_json"] else None,
            "feedback": json.loads(row["feedback_json"]) if row["feedback_json"] else None,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def update(self, plan_id: str, **fields: Any) -> None:
        allowed = {
            "stage": "stage",
            "research": "research_json",
            "draft": "draft_json",
            "final": "final_json",
            "feedback": "feedback_json",
        }
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            column = allowed[key]
            assignments.append(f"{column} = ?")
            if key == "stage":
                values.append(value.value if isinstance(value, WorkflowStage) else value)
            else:
                values.append(json.dumps(value, default=str))
        assignments.append("updated_at = ?")
        values.append(utc_now())
        values.append(plan_id)
        with self.connect() as conn:
            conn.execute(
                f"UPDATE plans SET {', '.join(assignments)} WHERE id = ?",
                tuple(values),
            )
