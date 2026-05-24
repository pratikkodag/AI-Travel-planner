from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

from app.artifacts import save_final_plan, save_first_draft, save_revised_draft
from app.config import settings
from app.database import PlanRepository
from app.graph import create_draft, re_research_and_draft, revise_draft
from app.models import (
    PlanCreateResponse,
    PlanReviewRequest,
    PlanReviewResponse,
    PlanStatusResponse,
    ReviewAction,
    TravelRequest,
    WorkflowStage,
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)
repo = PlanRepository(settings.database_path)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting application; initializing SQLite database at %s", settings.database_path)
    repo.init_db()
    logger.info("Application startup complete")
    yield
    logger.info("Application shutdown")


app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan)


@app.post("/plan", response_model=PlanCreateResponse, status_code=status.HTTP_201_CREATED)
async def create_plan(request: TravelRequest) -> PlanCreateResponse:
    logger.info("POST /plan received destination=%s travelers=%s", request.destination, request.travelers)
    plan_id = repo.create(request)
    logger.info("Plan %s created in SQLite; starting LangGraph draft workflow", plan_id)
    state = await create_draft(plan_id, request)
    repo.update(
        plan_id,
        stage=WorkflowStage.awaiting_review,
        research=state.get("research"),
        draft=state.get("draft"),
    )
    artifact_path = save_first_draft(
        plan_id,
        request.model_dump(mode="json"),
        state.get("research") or {},
        state.get("draft") or {},
    )
    logger.info("Plan %s first draft artifact saved path=%s", plan_id, artifact_path)
    logger.info("Plan %s stored with stage=%s", plan_id, WorkflowStage.awaiting_review.value)
    return PlanCreateResponse(id=plan_id, stage=WorkflowStage.awaiting_review)


@app.get("/plan/{plan_id}", response_model=PlanStatusResponse)
async def get_plan(plan_id: str) -> PlanStatusResponse:
    logger.info("GET /plan/%s received", plan_id)
    plan = _get_existing_plan(plan_id)
    logger.info("Plan %s found with stage=%s", plan_id, plan["stage"])
    return PlanStatusResponse(
        id=plan["id"],
        stage=WorkflowStage(plan["stage"]),
        request=plan["request"],
        research=plan["research"],
        draft=plan["draft"],
        final=plan["final"],
        feedback=plan["feedback"],
    )


@app.post("/plan/{plan_id}/review", response_model=PlanReviewResponse)
async def review_plan(plan_id: str, review: PlanReviewRequest) -> PlanReviewResponse:
    logger.info("POST /plan/%s/review received action=%s", plan_id, review.action.value)
    plan = _get_existing_plan(plan_id)
    if plan["stage"] == WorkflowStage.finalized.value:
        raise HTTPException(status_code=409, detail="Plan is already finalized")
    if plan["stage"] != WorkflowStage.awaiting_review.value:
        raise HTTPException(status_code=409, detail="Plan is not awaiting review")

    feedback = review.model_dump(mode="json")
    if review.action == ReviewAction.approve:
        logger.info("Plan %s approved; finalizing", plan_id)
        repo.update(
            plan_id,
            stage=WorkflowStage.finalized,
            feedback=feedback,
            final=plan["draft"],
        )
        artifact_path = save_final_plan(plan_id, plan["request"], feedback, plan["draft"])
        logger.info("Plan %s final artifact saved path=%s", plan_id, artifact_path)
        return PlanReviewResponse(
            id=plan_id,
            stage=WorkflowStage.finalized,
            message="Plan approved and finalized",
            final=plan["draft"],
        )

    logger.info("Plan %s sent for revision with action=%s", plan_id, review.action.value)

    if review.action == ReviewAction.reject:
        # Reject → full re-research + re-plan so the agent gathers fresh data
        # with the rejection feedback in mind before rebuilding the itinerary.
        logger.info("Plan %s reject: running full re-research workflow", plan_id)
        state = await re_research_and_draft(plan_id, plan["request"], feedback)
        repo.update(
            plan_id,
            stage=WorkflowStage.awaiting_review,
            feedback=feedback,
            research=state.get("research"),   # store the freshly gathered research
            draft=state.get("draft"),
        )
        artifact_path = save_revised_draft(plan_id, plan["request"], feedback, state.get("draft") or {})
        logger.info("Plan %s reject re-research artifact saved path=%s", plan_id, artifact_path)
        return PlanReviewResponse(
            id=plan_id,
            stage=WorkflowStage.awaiting_review,
            message="Plan rejected — fresh research done and new draft ready for review",
            draft=state.get("draft"),
        )

    # Modify → reuse existing research, re-run planning agent with targeted feedback.
    logger.info("Plan %s modify: re-running planning agent with feedback", plan_id)
    state = await revise_draft(plan_id, plan["request"], plan["research"], feedback)
    repo.update(
        plan_id,
        stage=WorkflowStage.awaiting_review,
        feedback=feedback,
        draft=state.get("draft"),
    )
    artifact_path = save_revised_draft(plan_id, plan["request"], feedback, state.get("draft") or {})
    logger.info("Plan %s revised draft artifact saved path=%s", plan_id, artifact_path)
    return PlanReviewResponse(
        id=plan_id,
        stage=WorkflowStage.awaiting_review,
        message="Draft revised and ready for review",
        draft=state.get("draft"),
    )


@app.get("/plan/{plan_id}/final")
async def get_final_plan(plan_id: str) -> dict:
    logger.info("GET /plan/%s/final received", plan_id)
    plan = _get_existing_plan(plan_id)
    if plan["stage"] != WorkflowStage.finalized.value or not plan["final"]:
        raise HTTPException(status_code=409, detail="Final plan is only available after approval")
    return {"id": plan_id, "stage": WorkflowStage.finalized, "final": plan["final"]}


def _get_existing_plan(plan_id: str) -> dict:
    plan = repo.get(plan_id)
    if not plan:
        logger.warning("Plan %s not found", plan_id)
        raise HTTPException(status_code=404, detail="Plan not found")
    return plan