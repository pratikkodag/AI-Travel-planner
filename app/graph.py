from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from app.agents import ItineraryPlannerAgent, ResearchAgent
from app.models import ReviewAction, TravelRequest, WorkflowStage


logger = logging.getLogger(__name__)


class TravelPlannerState(TypedDict, total=False):
    plan_id: str
    request: dict[str, Any]
    research: dict[str, Any]
    draft: dict[str, Any]
    final: dict[str, Any]
    feedback: dict[str, Any]
    review_action: str
    stage: str


research_agent = ResearchAgent()
planner_agent = ItineraryPlannerAgent()


async def research_node(state: TravelPlannerState) -> TravelPlannerState:
    request = TravelRequest.model_validate(state["request"])
    logger.info("Plan %s entering graph node=research destination=%s", state.get("plan_id"), request.destination)
    research = await research_agent.run(request)
    logger.info("Plan %s leaving graph node=research next_stage=%s", state.get("plan_id"), WorkflowStage.planning.value)
    return {**state, "research": research, "stage": WorkflowStage.planning.value}


async def planning_node(state: TravelPlannerState) -> TravelPlannerState:
    request = TravelRequest.model_validate(state["request"])
    logger.info("Plan %s entering graph node=planning destination=%s", state.get("plan_id"), request.destination)
    draft = await planner_agent.run(request, state["research"], state.get("feedback"))
    logger.info(
        "Plan %s leaving graph node=planning next_stage=%s",
        state.get("plan_id"),
        WorkflowStage.awaiting_review.value,
    )
    return {**state, "draft": draft, "stage": WorkflowStage.awaiting_review.value}


async def approval_node(state: TravelPlannerState) -> TravelPlannerState:
    action = state.get("review_action")
    logger.info("Plan %s entering graph node=approval action=%s", state.get("plan_id"), action)
    if action == ReviewAction.approve.value:
        return {**state, "final": state["draft"], "stage": WorkflowStage.finalized.value}
    return {**state, "stage": WorkflowStage.awaiting_review.value}


async def revision_node(state: TravelPlannerState) -> TravelPlannerState:
    logger.info("Plan %s entering graph node=revision", state.get("plan_id"))
    return {**state, "stage": WorkflowStage.revising.value}


def after_approval(state: TravelPlannerState) -> str:
    return END if state.get("stage") == WorkflowStage.finalized.value else END


def build_graph():
    graph = StateGraph(TravelPlannerState)
    graph.add_node("research", research_node)
    graph.add_node("planning", planning_node)
    graph.add_node("approval", approval_node)
    graph.add_node("revision", revision_node)
    graph.set_entry_point("research")
    graph.add_edge("research", "planning")
    graph.add_edge("planning", "approval")
    graph.add_conditional_edges("approval", after_approval)
    return graph.compile()


workflow = build_graph()


async def create_draft(plan_id: str, request: TravelRequest) -> TravelPlannerState:
    logger.info("Plan %s invoking full workflow", plan_id)
    return await workflow.ainvoke({"plan_id": plan_id, "request": request.model_dump(mode="json")})


async def revise_draft(
    plan_id: str,
    request: dict[str, Any],
    research: dict[str, Any],
    feedback: dict[str, Any],
) -> TravelPlannerState:
    logger.info("Plan %s invoking revision workflow", plan_id)
    state: TravelPlannerState = {
        "plan_id": plan_id,
        "request": request,
        "research": research,
        "feedback": feedback,
        "stage": WorkflowStage.revising.value,
    }
    return await planning_node(state)
