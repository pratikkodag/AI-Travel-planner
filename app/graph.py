from __future__ import annotations

import json
import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app.agents import (
    ItineraryPlannerAgent,
    ItineraryOutput,
    ResearchAgent,
    ResearchOutput,
    itinerary_tools,
    research_tools,
)
from app.models import ReviewAction, TravelRequest, WorkflowStage


logger = logging.getLogger(__name__)


def _is_recoverable_llm_error(exc: Exception) -> bool:
    """Return True for provider errors where fallback output is better than a 500."""
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    return any(
        marker in name or marker in message
        for marker in (
            "ratelimit",
            "rate limit",
            "rate_limit",
            "too many requests",
            "429",
            "timeout",
            "temporarily unavailable",
            "service unavailable",
            "apierror",
            "internal server error",
            "connection",
        )
    )


# ── State ─────────────────────────────────────────────────────────────────────

class TravelPlannerState(TypedDict, total=False):
    plan_id: str
    request: dict[str, Any]
    research: dict[str, Any]
    draft: dict[str, Any]
    final: dict[str, Any]
    feedback: dict[str, Any]
    review_action: str
    stage: str
    # Per-agent message histories (carry the full tool-call / tool-result loops)
    research_messages: Annotated[list[BaseMessage], add_messages]
    planning_messages: Annotated[list[BaseMessage], add_messages]


# ── Agent singletons ──────────────────────────────────────────────────────────

research_agent = ResearchAgent()
planner_agent = ItineraryPlannerAgent()

# ── ToolNodes — one list each, passed straight in ─────────────────────────────

research_tool_node = ToolNode(research_tools)
itinerary_tool_node = ToolNode(itinerary_tools)




# ── Helper: build a rich research context string for the planner ──────────────
# FIX: previously planning_node only passed research.summary and
# research.attractions — discarding all the valuable web search snippets
# (specific venue names, food tours, cricket museum, etc.) gathered by the
# research agent.  Now we serialise the full research dict so the planner LLM
# can reference every piece of data the researcher collected.

def _format_research_for_planner(research: dict[str, Any]) -> str:
    """Serialise the full research dict into a compact but readable string."""
    if not research:
        return "No research data available."

    parts: list[str] = []

    summary = research.get("summary", "")
    if summary:
        parts.append(f"SUMMARY: {summary}")

    attractions = research.get("attractions", [])
    if attractions:
        names = [a if isinstance(a, str) else a.get("name", str(a)) for a in attractions]
        parts.append(f"ATTRACTIONS: {', '.join(names)}")

    local_tips = research.get("local_tips", [])
    if local_tips:
        parts.append(f"LOCAL TIPS: {'; '.join(local_tips)}")

    safety = research.get("safety", [])
    if safety:
        parts.append(f"SAFETY: {'; '.join(safety)}")

    seasonal = research.get("seasonal_notes", [])
    if seasonal:
        parts.append(f"SEASONAL NOTES: {'; '.join(seasonal)}")

    # Include raw web search snippets so specific venues mentioned in Serper
    # results (e.g. "Blades of Glory Cricket Museum", "Shaniwar Wada") reach
    # the planner LLM and end up in the itinerary.
    raw_search = research.get("raw_search_results", [])
    if raw_search:
        snippets = [
            f"- {r.get('title', '')}: {r.get('snippet', '')}"
            for r in raw_search
            if r.get("snippet")
        ]
        if snippets:
            parts.append("WEB SEARCH SNIPPETS (use these for specific place names):\n" + "\n".join(snippets))

    weather = research.get("weather", {})
    if weather:
        daily = weather.get("daily", {})
        temps_max = daily.get("temperature_2m_max", [])
        temps_min = daily.get("temperature_2m_min", [])
        precip = daily.get("precipitation_probability_max", [])
        times = daily.get("time", [])
        if times:
            weather_lines = []
            for i, t in enumerate(times):
                line = f"  {t}: max {temps_max[i] if i < len(temps_max) else '?'}°C, min {temps_min[i] if i < len(temps_min) else '?'}°C, rain {precip[i] if i < len(precip) else '?'}%"
                weather_lines.append(line)
            parts.append("WEATHER FORECAST:\n" + "\n".join(weather_lines))

    sources = research.get("sources", [])
    if sources:
        parts.append(f"SOURCES: {', '.join(str(s) for s in sources)}")

    return "\n\n".join(parts)


# ── Graph nodes ───────────────────────────────────────────────────────────────

async def research_node(state: TravelPlannerState) -> TravelPlannerState:
    request = TravelRequest.model_validate(state["request"])
    logger.info("Plan %s node=research destination=%s", state.get("plan_id"), request.destination)

    history = state.get("research_messages") or []
    if not history:
        feedback_ctx = ""
        if state.get("feedback"):
            feedback_ctx = (
                f"IMPORTANT — the previous plan was rejected with this feedback: "
                f"{state['feedback']}. Keep it in mind while researching so the "
                f"new plan can address the concerns directly. "
            )
        history = [HumanMessage(content=(
            f"Research {request.destination} for {request.travelers} travelers "
            f"from {request.start_date} to {request.end_date}. "
            f"Interests: {', '.join(request.interests)}. "
            f"Budget: ${request.budget_min}-${request.budget_max}. "
            f"{feedback_ctx}"
            "Use the tools to gather current information, then provide a comprehensive research summary."
        ))]

    try:
        response: AIMessage = await research_agent.run(history)
    except Exception as exc:
        if not _is_recoverable_llm_error(exc):
            raise
        logger.warning(
            "Plan %s research LLM call failed (%s), using fallback research",
            state.get("plan_id"),
            exc,
        )
        result = await research_agent.fallback(request)
        result = _enrich_research_with_snippets(result, history)
        return {
            **state,
            "research": result,
            "research_messages": history,
            "stage": WorkflowStage.planning.value,
        }

    logger.info("Plan %s research has_tool_calls=%s", state.get("plan_id"), bool(response.tool_calls))

    if response.tool_calls:
        # Still in the tool loop — let the ToolNode execute and come back
        return {**state, "research_messages": [*history, response]}

    # Tool loop is done — use structured output for the final response.
    # This bypasses _parse_json_response entirely: the schema is enforced by
    # the LLM itself so we never get prose wrappers or malformed JSON.
    updated_history = [*history, response]
    try:
        structured: ResearchOutput = await research_agent.finalize(updated_history)
        result = structured.model_dump()
    except Exception as exc:
        logger.warning("Plan %s research structured output failed (%s), using fallback", state.get("plan_id"), exc)
        result = await research_agent.fallback(request)

    # Attach raw Serper snippets so planning_node can reference specific venue names
    result = _enrich_research_with_snippets(result, updated_history)

    logger.info("Plan %s research complete, moving to planning", state.get("plan_id"))
    return {
        **state,
        "research": result,
        "research_messages": updated_history,
        "stage": WorkflowStage.planning.value,
    }


def _enrich_research_with_snippets(
    research: dict[str, Any],
    messages: list[BaseMessage],
) -> dict[str, Any]:
    """Pull web-search snippets out of ToolMessages and store them in research
    so they survive the research→planning handoff and the planner LLM can read
    specific venue names (e.g. Blades of Glory Cricket Museum, Shaniwar Wada).
    """
    snippets: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            data = json.loads(msg.content) if isinstance(msg.content, str) else msg.content
        except (json.JSONDecodeError, TypeError):
            continue
        # web_search / serper results have a "results" list
        if isinstance(data, dict) and "results" in data:
            for r in data["results"]:
                if r.get("snippet"):
                    snippets.append({
                        "title": r.get("title", ""),
                        "snippet": r.get("snippet", ""),
                        "link": r.get("link", ""),
                    })
    if snippets:
        research = {**research, "raw_search_results": snippets}
    return research


async def planning_node(state: TravelPlannerState) -> TravelPlannerState:
    request = TravelRequest.model_validate(state["request"])
    logger.info("Plan %s node=planning destination=%s", state.get("plan_id"), request.destination)

    days = (request.end_date - request.start_date).days + 1
    history = state.get("planning_messages") or []
    if not history:
        feedback = state.get("feedback") or {}
        feedback_section = ""
        if feedback:
            comments = feedback.get("comments") or ""
            modifications = feedback.get("modifications") or {}
            if comments or modifications:
                feedback_section = (
                    f"USER FEEDBACK — comments: \"{comments}\", "
                    f"specific modifications: {modifications}. "
                    "You MUST fully address this feedback in the revised itinerary. "
                    "When calling find_places, add any place types or activities the user mentioned "
                    "to the interests list — the tool handles the search automatically. "
                )

        # ── FIX: pass the FULL research context, not just summary + attractions ──
        research_context = _format_research_for_planner(state.get("research") or {})

        history = [HumanMessage(content=(
            f"Create a {days}-day itinerary for {request.destination}. "
            f"{feedback_section}"
            f"Travelers: {request.travelers}, Budget: ${request.budget_min}-${request.budget_max}. "
            f"Interests: {', '.join(request.interests)}. "
            f"Dates: {request.start_date} to {request.end_date}. "
            f"\n\nFULL RESEARCH DATA:\n{research_context}\n\n"
            "IMPORTANT: Use the specific place names, venues, and attractions mentioned in the "
            "research data above (especially the web search snippets) when building the itinerary. "
            "Do NOT use generic descriptions like 'Explore art in Pune' — always name the actual place. "
            "Use the tools to find additional places and calculate the budget, "
            "then create a coherent itinerary with smooth daily flows."
        ))]

    try:
        response: AIMessage = await planner_agent.run(history)
    except Exception as exc:
        if not _is_recoverable_llm_error(exc):
            raise
        logger.warning(
            "Plan %s planning LLM call failed (%s), using fallback draft",
            state.get("plan_id"),
            exc,
        )
        result = await planner_agent.fallback(request, state.get("research", {}), state.get("feedback"))
        return {
            **state,
            "draft": result,
            "planning_messages": history,
            "stage": WorkflowStage.awaiting_review.value,
        }

    logger.info("Plan %s planning has_tool_calls=%s", state.get("plan_id"), bool(response.tool_calls))

    if response.tool_calls:
        # Still in the tool loop — let the ToolNode execute and come back
        return {**state, "planning_messages": [*history, response]}

    # Tool loop is done — use structured output for the final itinerary.
    updated_history = [*history, response]
    try:
        structured: ItineraryOutput = await planner_agent.finalize(updated_history)
        result = structured.model_dump()
    except Exception as exc:
        logger.warning("Plan %s planning structured output failed (%s), using fallback", state.get("plan_id"), exc)
        result = await planner_agent.fallback(request, state.get("research", {}), state.get("feedback"))

    logger.info("Plan %s planning complete, moving to approval", state.get("plan_id"))
    return {
        **state,
        "draft": result,
        "planning_messages": updated_history,
        "stage": WorkflowStage.awaiting_review.value,
    }


async def approval_node(state: TravelPlannerState) -> TravelPlannerState:
    action = state.get("review_action")
    logger.info("Plan %s node=approval action=%s", state.get("plan_id"), action)
    if action == ReviewAction.approve.value:
        return {**state, "final": state["draft"], "stage": WorkflowStage.finalized.value}
    return {**state, "stage": WorkflowStage.awaiting_review.value}


# ── Routing helpers ───────────────────────────────────────────────────────────

def route_research(state: TravelPlannerState) -> str:
    msgs = state.get("research_messages") or []
    if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
        return "research_tool_node"
    return "planning"


def route_planning(state: TravelPlannerState) -> str:
    msgs = state.get("planning_messages") or []
    if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
        return "itinerary_tool_node"
    return "approval"


def after_approval(state: TravelPlannerState) -> str:
    return END


def route_planning_revision(state: TravelPlannerState) -> str:
    msgs = state.get("planning_messages") or []
    if msgs and isinstance(msgs[-1], AIMessage) and msgs[-1].tool_calls:
        return "itinerary_tool_node"
    return END


# ── ToolNode wrappers ─────────────────────────────────────────────────────────

async def research_tool_node_fn(state: TravelPlannerState) -> TravelPlannerState:
    """Run research ToolNode against research_messages, then loop back to research_node."""
    tool_state = {"messages": state.get("research_messages", [])}
    result = await research_tool_node.ainvoke(tool_state)
    updated_msgs: list[BaseMessage] = result["messages"]

    # ── FIX: only count/log the NEW ToolMessages appended this round ──────────
    # Previously the full history was passed to _save_tool_outputs, causing
    # every round to re-log all previous tool results into the file.
    new_tool_msgs = [m for m in updated_msgs if isinstance(m, ToolMessage)
                     and m not in (state.get("research_messages") or [])]
    logger.info(
        "Plan %s research_tool_node executed %d tool(s)",
        state.get("plan_id"),
        len(new_tool_msgs),
    )
    _save_tool_outputs(state.get("plan_id", "unknown"), "research", new_tool_msgs)
    return {**state, "research_messages": updated_msgs}


async def itinerary_tool_node_fn(state: TravelPlannerState) -> TravelPlannerState:
    """Run itinerary ToolNode against planning_messages, then loop back to planning_node."""
    tool_state = {"messages": state.get("planning_messages", [])}
    result = await itinerary_tool_node.ainvoke(tool_state)
    updated_msgs: list[BaseMessage] = result["messages"]

    new_tool_msgs = [m for m in updated_msgs if isinstance(m, ToolMessage)
                     and m not in (state.get("planning_messages") or [])]
    logger.info(
        "Plan %s itinerary_tool_node executed %d tool(s)",
        state.get("plan_id"),
        len(new_tool_msgs),
    )
    _save_tool_outputs(state.get("plan_id", "unknown"), "planning", new_tool_msgs)
    return {**state, "planning_messages": updated_msgs}


# ── Tool output persistence ───────────────────────────────────────────────────

def _save_tool_outputs(plan_id: str, agent: str, new_tool_messages: list[BaseMessage]) -> None:
    """Append only the NEW ToolMessage results to artifacts/tool_outputs/.

    Receives only the freshly appended ToolMessages for this round — not the
    full history — so each file round is logged exactly once.
    """
    from pathlib import Path

    out_dir = Path("artifacts/tool_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    tool_messages = [m for m in new_tool_messages if isinstance(m, ToolMessage)]
    if not tool_messages:
        return

    lines = [
        f"Tool Outputs — plan_id={plan_id}  agent={agent}",
        "=" * 60,
        "",
    ]
    for tm in tool_messages:
        lines.append(f"Tool call id : {tm.tool_call_id}")
        lines.append(f"Tool name    : {getattr(tm, 'name', 'unknown')}")
        lines.append("Result:")
        try:
            parsed = json.loads(tm.content) if isinstance(tm.content, str) else tm.content
            lines.append(json.dumps(parsed, indent=2, ensure_ascii=False))
        except (json.JSONDecodeError, TypeError):
            lines.append(str(tm.content))
        lines.append("")

    path = out_dir / f"{plan_id}_{agent}_tool_outputs.txt"
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    logger.info("Plan %s tool outputs saved path=%s", plan_id, path)


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(TravelPlannerState)

    graph.add_node("research", research_node)
    graph.add_node("research_tool_node", research_tool_node_fn)
    graph.add_node("planning", planning_node)
    graph.add_node("itinerary_tool_node", itinerary_tool_node_fn)
    graph.add_node("approval", approval_node)

    graph.set_entry_point("research")

    graph.add_conditional_edges("research", route_research)
    graph.add_edge("research_tool_node", "research")

    graph.add_conditional_edges("planning", route_planning)
    graph.add_edge("itinerary_tool_node", "planning")

    graph.add_conditional_edges("approval", after_approval)

    return graph.compile()


workflow = build_graph()


def build_revision_graph():
    """Mini-graph for HITL revision: runs the planning agent + tool loop, then ends."""
    graph = StateGraph(TravelPlannerState)

    graph.add_node("planning", planning_node)
    graph.add_node("itinerary_tool_node", itinerary_tool_node_fn)

    graph.set_entry_point("planning")

    graph.add_conditional_edges("planning", route_planning_revision)
    graph.add_edge("itinerary_tool_node", "planning")

    return graph.compile()


revision_workflow = build_revision_graph()


# ── Public API used by main.py ────────────────────────────────────────────────

async def create_draft(plan_id: str, request: TravelRequest) -> TravelPlannerState:
    logger.info("Plan %s invoking full workflow", plan_id)
    try:
        return await workflow.ainvoke(
            {"plan_id": plan_id, "request": request.model_dump(mode="json")},
            config={"recursion_limit": 20},
        )
    except Exception as exc:
        if (
            "GraphRecursionError" in type(exc).__name__
            or "recursion" in str(exc).lower()
            or _is_recoverable_llm_error(exc)
        ):
            logger.warning("Plan %s workflow failed recoverably (%s), running fallbacks", plan_id, exc)
            research = await research_agent.fallback(request)
            draft = await planner_agent.fallback(request, research, None)
            return {
                "plan_id": plan_id,
                "request": request.model_dump(mode="json"),
                "research": research,
                "draft": draft,
                "stage": WorkflowStage.awaiting_review.value,
            }
        raise


async def revise_draft(
    plan_id: str,
    request: dict[str, Any],
    research: dict[str, Any],
    feedback: dict[str, Any],
) -> TravelPlannerState:
    """Re-run the planning agent loop with feedback injected into the prompt."""
    logger.info("Plan %s invoking revision workflow", plan_id)
    state: TravelPlannerState = {
        "plan_id": plan_id,
        "request": request,
        "research": research,
        "feedback": feedback,
        "planning_messages": [],
        "stage": WorkflowStage.revising.value,
    }
    try:
        return await revision_workflow.ainvoke(state, config={"recursion_limit": 20})
    except Exception as exc:
        if (
            "GraphRecursionError" in type(exc).__name__
            or "recursion" in str(exc).lower()
            or _is_recoverable_llm_error(exc)
        ):
            logger.warning("Plan %s revision failed recoverably (%s), using fallback", plan_id, exc)
            draft = await planner_agent.fallback(
                TravelRequest.model_validate(request), research, feedback
            )
            return {**state, "draft": draft, "stage": WorkflowStage.awaiting_review.value}
        raise


async def re_research_and_draft(
    plan_id: str,
    request: dict[str, Any],
    feedback: dict[str, Any],
) -> TravelPlannerState:
    """Full research + planning pass triggered by a reject action."""
    logger.info("Plan %s invoking full re-research workflow (reject)", plan_id)
    state: TravelPlannerState = {
        "plan_id": plan_id,
        "request": request,
        "feedback": feedback,
        "research_messages": [],
        "planning_messages": [],
        "stage": WorkflowStage.research.value,
    }
    try:
        return await workflow.ainvoke(state, config={"recursion_limit": 25})
    except Exception as exc:
        if (
            "GraphRecursionError" in type(exc).__name__
            or "recursion" in str(exc).lower()
            or _is_recoverable_llm_error(exc)
        ):
            logger.warning("Plan %s re-research failed recoverably (%s), using fallbacks", plan_id, exc)
            r_request = TravelRequest.model_validate(request)
            research = await research_agent.fallback(r_request)
            draft = await planner_agent.fallback(r_request, research, feedback)
            return {
                "plan_id": plan_id,
                "request": request,
                "research": research,
                "draft": draft,
                "feedback": feedback,
                "stage": WorkflowStage.awaiting_review.value,
            }
        raise
