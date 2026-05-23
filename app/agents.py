from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

from app.llm import GroqToolClient
from app.models import TravelRequest
from app.tools import allocate_budget, find_attractions, get_weather, serper_search


logger = logging.getLogger(__name__)


class ResearchAgent:
    def __init__(self) -> None:
        self.llm = GroqToolClient()

    async def run(self, request: TravelRequest) -> dict[str, Any]:
        logger.info("ResearchAgent started destination=%s", request.destination)
        fallback = await self._fallback(request)
        result = await self.llm.complete_with_tools(
            system_prompt=(
                "You are a destination research agent. Use the available tools before answering. "
                "Return compact JSON with keys: summary, attractions, local_tips, safety, "
                "seasonal_notes, weather, sources."
            ),
            user_prompt=(
                f"Research {request.destination} for {request.travelers} travelers from "
                f"{request.start_date} to {request.end_date}. Interests: {', '.join(request.interests)}. "
                f"Budget range: {request.budget_min}-{request.budget_max}."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "description": "Search the web with Serper for current destination intelligence.",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}, "num_results": {"type": "integer"}},
                            "required": ["query"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "weather_forecast",
                        "description": "Fetch daily weather forecast using Open-Meteo.",
                        "parameters": {
                            "type": "object",
                            "properties": {"destination": {"type": "string"}},
                            "required": ["destination"],
                        },
                    },
                },
            ],
            executors={
                "web_search": lambda args: serper_search(args["query"], args.get("num_results", 5)),
                "weather_forecast": lambda args: get_weather(
                    args.get("destination", request.destination),
                    request.start_date,
                    request.end_date,
                ),
            },
            fallback=fallback,
        )
        logger.info(
            "ResearchAgent completed destination=%s fallback_or_warning=%s",
            request.destination,
            result is fallback or "llm_error" in result or "llm_text" in result,
        )
        return result

    async def _fallback(self, request: TravelRequest) -> dict[str, Any]:
        logger.info("ResearchAgent building fallback research destination=%s", request.destination)
        search = await serper_search(f"{request.destination} travel tips attractions safety", 5)
        weather = await get_weather(request.destination, request.start_date, request.end_date)
        return {
            "summary": f"Research snapshot for {request.destination}.",
            "attractions": [item["title"] for item in search.get("results", []) if item.get("title")],
            "local_tips": ["Group activities by neighborhood to reduce transit time."],
            "safety": ["Check official local guidance and keep copies of travel documents."],
            "seasonal_notes": ["Use the weather forecast to tune indoor/outdoor activities."],
            "weather": weather,
            "sources": search.get("results", []),
        }


class ItineraryPlannerAgent:
    def __init__(self) -> None:
        self.llm = GroqToolClient()

    async def run(
        self,
        request: TravelRequest,
        research: dict[str, Any],
        feedback: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        logger.info("ItineraryPlannerAgent started destination=%s", request.destination)
        days = (request.end_date - request.start_date).days + 1
        fallback = await self._fallback(request, research, feedback)
        result = await self.llm.complete_with_tools(
            system_prompt=(
                "You are an itinerary planner agent. Use tools to gather place options and budget. "
                "Return JSON with keys: title, assumptions, daily_plan, budget, logistics, revision_notes. "
                "daily_plan must be a list of day objects with date, theme, morning, afternoon, evening, notes."
            ),
            user_prompt=(
                f"Create a {days}-day itinerary for {request.destination}. Request: {request.model_dump(mode='json')}. "
                f"Research: {research}. Feedback to address: {feedback or {}}."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "find_attractions",
                        "description": "Find attractions and activities using OpenTripMap.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "destination": {"type": "string"},
                                "limit": {"type": "integer"},
                            },
                            "required": ["destination"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "allocate_budget",
                        "description": "Allocate the trip budget across lodging, food, activities, transport, and buffer.",
                        "parameters": {"type": "object", "properties": {}},
                    },
                },
            ],
            executors={
                "find_attractions": lambda args: find_attractions(
                    args.get("destination", request.destination),
                    request.interests,
                    args.get("limit", 8),
                ),
                "allocate_budget": lambda _args: _async_budget(
                    request.budget_min,
                    request.budget_max,
                    request.travelers,
                    days,
                ),
            },
            fallback=fallback,
        )
        logger.info(
            "ItineraryPlannerAgent completed destination=%s fallback_or_warning=%s",
            request.destination,
            result is fallback or "llm_error" in result or "llm_text" in result,
        )
        return result

    async def _fallback(
        self,
        request: TravelRequest,
        research: dict[str, Any],
        feedback: dict[str, Any] | None,
    ) -> dict[str, Any]:
        logger.info("ItineraryPlannerAgent building fallback draft destination=%s", request.destination)
        days = (request.end_date - request.start_date).days + 1
        attractions = await find_attractions(request.destination, request.interests, max(days * 2, 4))
        place_names = [place["name"] for place in attractions.get("places", [])] or research.get("attractions", [])
        budget = allocate_budget(request.budget_min, request.budget_max, request.travelers, days)
        daily_plan = []
        for index in range(days):
            current_date = request.start_date + timedelta(days=index)
            morning = _pick(place_names, index * 2, f"Explore a signature area of {request.destination}")
            afternoon = _pick(place_names, index * 2 + 1, "Flexible activity based on weather and energy")
            daily_plan.append(
                {
                    "date": current_date.isoformat(),
                    "theme": f"{request.destination} day {index + 1}",
                    "morning": morning,
                    "afternoon": afternoon,
                    "evening": "Dinner near the day route and light walk back",
                    "notes": "Keep transit grouped and leave buffer time.",
                }
            )
        return {
            "title": f"{days}-day {request.destination} itinerary",
            "assumptions": [
                "Activities are grouped for convenience.",
                "Bookings and opening hours should be verified before travel.",
            ],
            "daily_plan": daily_plan,
            "budget": budget,
            "logistics": ["Use local transit or rideshare for cross-neighborhood hops."],
            "revision_notes": feedback or {},
        }


async def _async_budget(budget_min: float, budget_max: float, travelers: int, days: int) -> dict[str, Any]:
    return allocate_budget(budget_min, budget_max, travelers, days)


def _pick(items: list[str], index: int, default: str) -> str:
    if not items:
        return default
    return items[index % len(items)]
