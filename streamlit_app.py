from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import httpx
import streamlit as st


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
API_TIMEOUT_SECONDS = 300


st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="wide")


def init_state() -> None:
    defaults = {
        "api_base_url": DEFAULT_API_BASE_URL,
        "plan_id": None,
        "plan_status": None,
        "final_plan": None,
        "last_error": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def api_url(path: str) -> str:
    return f"{st.session_state.api_base_url.rstrip('/')}{path}"


def request_json(method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        with httpx.Client(timeout=API_TIMEOUT_SECONDS) as client:
            response = client.request(method, api_url(path), json=payload)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Could not reach API server: {exc}") from exc

    if response.status_code >= 400:
        detail: Any
        try:
            detail = response.json()
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API returned {response.status_code}: {detail}")
    return response.json()


def refresh_status(plan_id: str) -> None:
    with st.spinner("Checking workflow status..."):
        st.session_state.plan_status = request_json("GET", f"/plan/{plan_id}")


def create_plan(payload: dict[str, Any]) -> None:
    st.session_state.last_error = None
    st.session_state.final_plan = None
    with st.spinner("Starting workflow: research agent and itinerary planner are working..."):
        created = request_json("POST", "/plan", payload)
        st.session_state.plan_id = created["id"]
        refresh_status(created["id"])


def submit_review(plan_id: str, payload: dict[str, Any]) -> None:
    st.session_state.last_error = None
    with st.spinner("Submitting review and updating workflow..."):
        request_json("POST", f"/plan/{plan_id}/review", payload)
        refresh_status(plan_id)
        if payload["action"] == "approve":
            st.session_state.final_plan = request_json("GET", f"/plan/{plan_id}/final")


def render_status_badge(stage: str) -> None:
    labels = {
        "research": "Researching",
        "planning": "Planning",
        "awaiting_review": "Awaiting review",
        "revising": "Revising",
        "finalized": "Finalized",
    }
    st.info(f"Status: {labels.get(stage, stage)}")


def render_trip_form() -> None:
    st.subheader("Trip Request")
    with st.form("trip_request"):
        destination = st.text_input("Destination", value="Paris")
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start date", value=date.today() + timedelta(days=3))
            budget_min = st.number_input("Minimum budget", min_value=0.0, value=1200.0, step=100.0)
            travelers = st.number_input("Travelers", min_value=1, max_value=30, value=2, step=1)
        with col2:
            end_date = st.date_input("End date", value=date.today() + timedelta(days=5))
            budget_max = st.number_input("Maximum budget", min_value=0.0, value=2200.0, step=100.0)
        interests_text = st.text_input("Interests", value="art, food, history")
        submitted = st.form_submit_button("Start Planning", type="primary")

    if submitted:
        interests = [item.strip() for item in interests_text.split(",") if item.strip()]
        payload = {
            "destination": destination,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "budget_min": budget_min,
            "budget_max": budget_max,
            "interests": interests,
            "travelers": travelers,
        }
        try:
            create_plan(payload)
        except RuntimeError as exc:
            st.session_state.last_error = str(exc)


def render_plan(status: dict[str, Any]) -> None:
    render_status_badge(status["stage"])
    st.caption(f"Plan ID: {status['id']}")

    tab_draft, tab_research, tab_raw = st.tabs(["Draft", "Research", "Raw JSON"])
    with tab_draft:
        draft = status.get("draft")
        if draft:
            st.subheader(draft.get("title", "Draft itinerary"))
            if draft.get("assumptions"):
                st.write("Assumptions")
                for assumption in draft["assumptions"]:
                    st.markdown(f"- {assumption}")
            render_itinerary_days(draft)
            if draft.get("budget"):
                render_budget(draft["budget"])
            if draft.get("llm_error"):
                # Show a friendly, user-focused message while hiding raw provider text.
                err_msg = draft["llm_error"].get("message", "")
                if "rate" in err_msg.lower() or "rate limit" in err_msg.lower() or "429" in err_msg:
                    st.warning(
                        "AI service temporarily overloaded — please try again in a few seconds or refresh the page."
                    )
                else:
                    st.warning(
                        "AI service returned a warning; the draft may use fallback data. Try again later or refresh."
                    )
                with st.expander("Technical details (click to expand)"):
                    st.write(err_msg)
            if draft.get("llm_text"):
                st.warning("The AI returned unstructured text that couldn't be parsed; showing fallback content.")
        else:
            st.write("Draft is not ready yet.")

    with tab_research:
        research = status.get("research")
        if research:
            st.json(research, expanded=False)
        else:
            st.write("Research is not ready yet.")

    with tab_raw:
        st.json(status, expanded=False)


def render_review_controls(status: dict[str, Any]) -> None:
    if status["stage"] != "awaiting_review":
        return

    st.subheader("Review Draft")
    action = st.radio("Decision", ["approve", "reject", "modify"], horizontal=True)
    comments = ""
    modifications_text = ""

    if action in {"reject", "modify"}:
        comments = st.text_area("Comments", placeholder="Tell the planner what to change.")
    if action == "modify":
        modifications_text = st.text_area(
            "Specific modifications as JSON",
            value='{"day": 2, "evening": "vegetarian-friendly dinner"}',
        )

    if st.button("Submit Review", type="primary"):
        payload: dict[str, Any] = {"action": action}
        if comments:
            payload["comments"] = comments
        if modifications_text.strip():
            try:
                import json

                payload["modifications"] = json.loads(modifications_text)
            except ValueError:
                st.error("Modifications must be valid JSON.")
                return
        try:
            submit_review(status["id"], payload)
        except RuntimeError as exc:
            st.session_state.last_error = str(exc)


def render_final() -> None:
    final_plan = st.session_state.final_plan
    status = st.session_state.plan_status
    if not final_plan and status and status.get("stage") == "finalized":
        try:
            final_plan = request_json("GET", f"/plan/{status['id']}/final")
            st.session_state.final_plan = final_plan
        except RuntimeError as exc:
            st.session_state.last_error = str(exc)
            return

    if final_plan:
        st.subheader("Final Plan")
        st.success("Plan approved and finalized.")
        final = final_plan["final"]
        st.subheader(final.get("title", "Final itinerary"))
        if final.get("assumptions"):
            st.write("Assumptions")
            for assumption in final["assumptions"]:
                st.markdown(f"- {assumption}")
        render_itinerary_days(final)
        if final.get("budget"):
            render_budget(final["budget"])
        if final.get("logistics"):
            st.write("Logistics")
            for item in final["logistics"]:
                st.markdown(f"- {item}")


def render_itinerary_days(plan: dict[str, Any]) -> None:
    for day in plan.get("daily_plan", []):
        with st.container(border=True):
            st.markdown(f"**{day.get('date', '')} — {day.get('theme', '')}**")
            st.write(f"Morning: {day.get('morning', '')}")
            st.write(f"Afternoon: {day.get('afternoon', '')}")
            st.write(f"Evening: {day.get('evening', '')}")
            if day.get("notes"):
                st.caption(day["notes"])


def render_budget(budget: dict[str, Any]) -> None:
    st.write("Budget")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total midpoint", budget.get("total_midpoint", "N/A"))
    col2.metric("Per traveler", budget.get("per_traveler", "N/A"))
    col3.metric("Per day", budget.get("per_day", "N/A"))
    categories = budget.get("categories")
    if categories:
        st.table(categories)


def main() -> None:
    init_state()
    st.title("AI Travel Planner")

    with st.sidebar:
        st.text_input("FastAPI base URL", key="api_base_url")
        if st.session_state.plan_id and st.button("Refresh status"):
            try:
                refresh_status(st.session_state.plan_id)
            except RuntimeError as exc:
                st.session_state.last_error = str(exc)
        if st.button("Reset UI"):
            for key in ["plan_id", "plan_status", "final_plan", "last_error"]:
                st.session_state[key] = None
            st.rerun()

    render_trip_form()

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    status = st.session_state.plan_status
    if status:
        st.divider()
        render_plan(status)
        render_review_controls(status)
        render_final()


if __name__ == "__main__":
    main()
