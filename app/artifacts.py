from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ARTIFACTS_DIR = Path("artifacts")


def save_first_draft(plan_id: str, request: dict[str, Any], research: dict[str, Any], draft: dict[str, Any]) -> Path:
    return _write_plan_file(
        plan_id=plan_id,
        suffix="first_draft",
        title="First Draft",
        payload={"request": request, "research": research, "draft": draft},
    )


def save_revised_draft(
    plan_id: str,
    request: dict[str, Any],
    feedback: dict[str, Any],
    draft: dict[str, Any],
) -> Path:
    return _write_plan_file(
        plan_id=plan_id,
        suffix="revised_draft",
        title="Revised Draft",
        payload={"request": request, "feedback": feedback, "draft": draft},
    )


def save_final_plan(plan_id: str, request: dict[str, Any], feedback: dict[str, Any], final: dict[str, Any]) -> Path:
    return _write_plan_file(
        plan_id=plan_id,
        suffix="final",
        title="Final Plan",
        payload={"request": request, "feedback": feedback, "final": final},
    )


def _write_plan_file(plan_id: str, suffix: str, title: str, payload: dict[str, Any]) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS_DIR / f"{plan_id}_{suffix}.txt"
    path.write_text(_format_payload(plan_id, title, payload), encoding="utf-8")
    return path


def _format_payload(plan_id: str, title: str, payload: dict[str, Any]) -> str:
    lines = [
        f"AI Travel Planner - {title}",
        f"Plan ID: {plan_id}",
        "",
    ]
    request = payload.get("request")
    if request:
        lines.extend(["Travel Request", json.dumps(request, indent=2, ensure_ascii=False), ""])

    feedback = payload.get("feedback")
    if feedback:
        lines.extend(["Review Feedback", json.dumps(feedback, indent=2, ensure_ascii=False), ""])

    research = payload.get("research")
    if research:
        lines.extend(["Research", json.dumps(research, indent=2, ensure_ascii=False), ""])

    plan = payload.get("draft") or payload.get("final")
    if plan:
        lines.extend(_format_itinerary(plan))
        lines.extend(["", "Raw Plan JSON", json.dumps(plan, indent=2, ensure_ascii=False)])

    return "\n".join(lines) + "\n"


def _format_itinerary(plan: dict[str, Any]) -> list[str]:
    lines = ["Itinerary", plan.get("title", "Untitled itinerary"), ""]
    assumptions = plan.get("assumptions") or []
    if assumptions:
        lines.append("Assumptions")
        lines.extend(f"- {item}" for item in assumptions)
        lines.append("")

    for day in plan.get("daily_plan", []):
        lines.append(f"{day.get('date', '')} - {day.get('theme', '')}".strip())
        lines.append(f"Morning: {day.get('morning', '')}")
        lines.append(f"Afternoon: {day.get('afternoon', '')}")
        lines.append(f"Evening: {day.get('evening', '')}")
        if day.get("notes"):
            lines.append(f"Notes: {day['notes']}")
        lines.append("")

    budget = plan.get("budget")
    if budget:
        lines.append("Budget")
        lines.append(json.dumps(budget, indent=2, ensure_ascii=False))
        lines.append("")

    logistics = plan.get("logistics") or []
    if logistics:
        lines.append("Logistics")
        lines.extend(f"- {item}" for item in logistics)
    return lines
