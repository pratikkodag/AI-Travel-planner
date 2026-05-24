from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class WorkflowStage(str, Enum):
    research = "research"
    research_tools = "research_tools"
    planning = "planning"
    planning_tools = "planning_tools"
    awaiting_review = "awaiting_review"
    revising = "revising"
    finalized = "finalized"


class ReviewAction(str, Enum):
    approve = "approve"
    reject = "reject"
    modify = "modify"


class TravelRequest(BaseModel):
    destination: str = Field(..., min_length=2, max_length=120)
    start_date: date
    end_date: date
    budget_min: float = Field(..., ge=0)
    budget_max: float = Field(..., ge=0)
    interests: list[str] = Field(default_factory=list, max_length=12)
    travelers: int = Field(..., ge=1, le=30)

    @field_validator("interests")
    @classmethod
    def normalize_interests(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        return cleaned or ["sightseeing", "food", "culture"]

    @model_validator(mode="after")
    def validate_dates_and_budget(self) -> "TravelRequest":
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        if self.budget_max < self.budget_min:
            raise ValueError("budget_max must be greater than or equal to budget_min")
        return self


class PlanCreateResponse(BaseModel):
    id: str
    stage: WorkflowStage


class PlanStatusResponse(BaseModel):
    id: str
    stage: WorkflowStage
    request: dict[str, Any]
    research: dict[str, Any] | None = None
    draft: dict[str, Any] | None = None
    final: dict[str, Any] | None = None
    feedback: dict[str, Any] | None = None


class PlanReviewRequest(BaseModel):
    action: ReviewAction
    comments: str | None = Field(default=None, max_length=2000)
    modifications: dict[str, Any] | None = None

    @model_validator(mode="after")
    def validate_feedback(self) -> "PlanReviewRequest":
        if self.action == ReviewAction.reject and not self.comments:
            raise ValueError("comments are required when rejecting a draft")
        if self.action == ReviewAction.modify and not (self.comments or self.modifications):
            raise ValueError("comments or modifications are required when modifying a draft")
        return self


class PlanReviewResponse(BaseModel):
    id: str
    stage: WorkflowStage
    message: str
    draft: dict[str, Any] | None = None
    final: dict[str, Any] | None = None


class ToolResult(BaseModel):
    name: str
    ok: bool = True
    data: Any
    error: str | None = None


FinalAvailability = Literal["finalized"]

