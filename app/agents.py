from __future__ import annotations

import logging
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.llm import get_groq_client
from app.models import TravelRequest
from app.tools import allocate_budget, find_attractions, get_weather, serper_search


logger = logging.getLogger(__name__)


# ── Structured output schemas ─────────────────────────────────────────────────
# These replace the fragile "return ONLY JSON" prompt instruction.
# The LLM is forced to conform to these shapes — no prose wrappers, no fences,
# no silent fallbacks due to parse errors.

class ResearchOutput(BaseModel):
    summary: str = Field(description="A rich narrative summary of the destination for the travel dates and interests.")
    attractions: list[str] = Field(description="List of specific named attractions, venues, and places of interest.")
    local_tips: list[str] = Field(description="Practical local tips for travellers.")
    safety: list[str] = Field(description="Safety notes relevant to the destination and travel period.")
    seasonal_notes: list[str] = Field(description="Notes about weather, season, and what to expect.")
    sources: list[str] = Field(default_factory=list, description="Source URLs or references used.")


class DayPlan(BaseModel):
    date: str = Field(description="ISO date string e.g. 2026-05-27")
    theme: str = Field(description="Short evocative theme for the day e.g. 'Cricket & History'")
    morning: str = Field(description="Named morning activity or venue — never a generic description.")
    afternoon: str = Field(description="Named afternoon activity or venue — never a generic description.")
    evening: str = Field(description="Evening plan including dinner recommendation.")
    notes: str = Field(description="Practical notes for the day.")


class BudgetBreakdown(BaseModel):
    total_midpoint: float
    per_traveler: float
    per_day: float
    categories: dict[str, float]


class ItineraryOutput(BaseModel):
    title: str
    assumptions: list[str]
    daily_plan: list[DayPlan]
    budget: BudgetBreakdown
    logistics: list[str]
    revision_notes: dict[str, Any] = Field(default_factory=dict)


# ── Tool definitions at module level so ToolNode can reference them ───────────

@tool
async def web_search(query: str, num_results: int = 5) -> dict[str, Any]:
    """Search the web with Serper for current destination intelligence."""
    return await serper_search(query, num_results)


@tool
async def weather_forecast(destination: str, start_date: str, end_date: str) -> dict[str, Any]:
    """Fetch daily weather forecast using Open-Meteo.
    start_date and end_date must be ISO-format strings (YYYY-MM-DD).
    """
    from datetime import date
    return await get_weather(destination, date.fromisoformat(start_date), date.fromisoformat(end_date))


@tool
async def find_places(destination: str, interests: list[str], limit: int = 8) -> dict[str, Any]:
    """Find attractions and activities using OpenTripMap."""
    return await find_attractions(destination, interests, limit)


@tool
def calculate_budget(
    budget_min: float,
    budget_max: float,
    travelers: int,
    days: int,
) -> dict[str, Any]:
    """Allocate the trip budget across lodging, food, activities, transport, and buffer."""
    return allocate_budget(budget_min, budget_max, travelers, days)


# Two flat lists — one per agent — passed straight into ToolNode
research_tools = [web_search, weather_forecast]
itinerary_tools = [find_places, calculate_budget]


# ── Agents ────────────────────────────────────────────────────────────────────

class ResearchAgent:
    def __init__(self) -> None:
        llm = get_groq_client()
        # Tool-calling LLM — used during the research loop
        self.llm_with_tools = llm.bind_tools(research_tools)
        # Structured output LLM — used ONLY for the final response after all
        # tool results are in the conversation. Separate instance because you
        # cannot combine bind_tools and with_structured_output on one call.
        self.llm_structured = llm.with_structured_output(ResearchOutput)

    async def run(self, messages: list) -> Any:
        """Called on every research node visit (tool loop). Returns an AIMessage
        which may contain tool_calls (continue looping) or content (done)."""
        system = (
            "You are a destination research expert. "
            "Call web_search and weather_forecast to gather current destination intelligence. "
            "Make multiple web_search calls to cover attractions, food, and accommodation. "
            "Once you have gathered enough tool results, stop calling tools — "
            "the graph will ask you to produce the final structured summary separately."
        )
        return await self.llm_with_tools.ainvoke(
            [{"role": "system", "content": system}] + messages
        )

    async def finalize(self, messages: list) -> ResearchOutput:
        """Called once after the tool loop ends. Uses structured output so the
        response is guaranteed to be a valid ResearchOutput — no JSON parsing needed."""
        system = (
            "You are a destination research expert. "
            "The conversation above contains web search results and weather data. "
            "Using ALL the tool results in the conversation, produce a comprehensive research summary. "
            "Extract specific named venues, attractions, and places from the search snippets — "
            "do not use generic descriptions like 'popular tourist attractions'. "
            "Name real places like 'Blades of Glory Cricket Museum', 'Shaniwar Wada', "
            "'Pataleshwar Cave Temple', 'Aga Khan Palace', etc. as found in the search results."
        )
        return await self.llm_structured.ainvoke(
            [{"role": "system", "content": system}] + messages
        )

    async def fallback(self, request: TravelRequest) -> dict[str, Any]:
        logger.info("ResearchAgent fallback destination=%s", request.destination)
        weather = await get_weather(request.destination, request.start_date, request.end_date)
        return {
            "summary": f"Research snapshot for {request.destination}.",
            "attractions": [
                "Popular tourist attractions and cultural sites.",
                "Local markets and shopping areas.",
                "Dining and food experiences.",
            ],
            "local_tips": [
                "Group activities by neighbourhood to reduce transit time.",
                "Book ahead for popular venues.",
            ],
            "safety": [
                "Check official local guidance and keep copies of travel documents.",
                "Use registered taxis or ride-share services.",
            ],
            "seasonal_notes": ["Use the weather forecast to tune indoor/outdoor activities."],
            "weather": weather,
            "sources": [],
        }


class ItineraryPlannerAgent:
    def __init__(self) -> None:
        llm = get_groq_client()
        # Tool-calling LLM — used during the planning loop
        self.llm_with_tools = llm.bind_tools(itinerary_tools)
        # Structured output LLM — used ONLY for the final itinerary response
        self.llm_structured = llm.with_structured_output(ItineraryOutput)

    async def run(self, messages: list) -> Any:
        """Called on every planning node visit (tool loop). Returns an AIMessage
        which may contain tool_calls (continue looping) or content (done)."""
        system = (
            "You are an expert travel itinerary planner. "
            "Call find_places and calculate_budget to gather the data you need. "
            "When calling find_places, include the user's specific interests "
            "(e.g. 'cricket', 'art', 'history') in the interests list. "
            "Once you have the tool results, stop calling tools — "
            "the graph will ask you to produce the final structured itinerary separately."
        )
        return await self.llm_with_tools.ainvoke(
            [{"role": "system", "content": system}] + messages
        )

    async def finalize(self, messages: list) -> ItineraryOutput:
        """Called once after the tool loop ends. Uses structured output so the
        response is guaranteed to be a valid ItineraryOutput — no JSON parsing needed."""
        system = (
            "You are an expert travel itinerary planner. "
            "The conversation above contains the research data and tool results (found places, budget). "
            "Build a detailed day-by-day itinerary using the specific named places from the research "
            "and tool results. "
            "RULES: "
            "1. morning/afternoon/evening fields must name a REAL specific place or activity — "
            "never write 'Explore art in Pune' or 'Explore cricket in Pune'. "
            "2. Use venues named in the research: e.g. 'Blades of Glory Cricket Museum', "
            "'Shaniwar Wada', 'Pataleshwar Cave Temple', 'Raja Kelkar Museum', 'Aga Khan Palace'. "
            "3. Give each day a themed title that reflects what is actually planned. "
            "4. If research data covers a venue, use it. Add from your own knowledge if needed."
        )
        return await self.llm_structured.ainvoke(
            [{"role": "system", "content": system}] + messages
        )

    async def fallback(
        self,
        request: TravelRequest,
        research: dict[str, Any],
        feedback: dict[str, Any] | None,
    ) -> dict[str, Any]:
        from datetime import timedelta
        logger.info("ItineraryPlannerAgent fallback destination=%s", request.destination)
        days = (request.end_date - request.start_date).days + 1
        attractions = await find_attractions(request.destination, request.interests, max(days * 2, 4))
        place_names = [p["name"] for p in attractions.get("places", [])] or research.get("attractions", [])
        place_names = _ensure_min_place_names(place_names, request.destination, request.interests)
        budget = allocate_budget(request.budget_min, request.budget_max, request.travelers, days)
        daily_plan = []
        for idx in range(days):
            current_date = request.start_date + timedelta(days=idx)
            daily_plan.append({
                "date": current_date.isoformat(),
                "theme": f"{request.destination} day {idx + 1}",
                "morning": _pick(place_names, idx * 2, f"Explore a signature area of {request.destination}"),
                "afternoon": _pick(place_names, idx * 2 + 1, "Flexible activity based on weather and energy"),
                "evening": "Dinner near the day route and light walk back",
                "notes": "Keep transit grouped and leave buffer time.",
            })
        return {
            "title": f"{days}-day {request.destination} itinerary",
            "assumptions": [
                "Activities are grouped for convenience.",
                "Bookings and opening hours should be verified before travel.",
            ],
            "daily_plan": daily_plan,
            "budget": budget,
            "logistics": ["Use local transit or rideshare for cross-neighbourhood hops."],
            "revision_notes": feedback or {},
        }


def _pick(items: list[str], index: int, default: str) -> str:
    return items[index % len(items)] if items else default


def _ensure_min_place_names(
    place_names: list[str],
    destination: str,
    interests: list[str],
    minimum: int = 5,
) -> list[str]:
    if len(place_names) >= minimum:
        return place_names
    interests = [i.strip() for i in interests if i.strip()] or ["local culture", "sightseeing", "food"]
    placeholders = [
        f"Explore {interests[idx % len(interests)]} in {destination}"
        for idx in range(minimum - len(place_names))
    ]
    return place_names + placeholders