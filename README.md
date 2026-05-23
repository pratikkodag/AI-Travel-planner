# AI Travel Planner

Multi-agent travel planning API built for the Express Analytics AI/ML Engineer take-home assignment.

## Overview

The app accepts a travel request, researches the destination, builds a structured itinerary, pauses for human review, and finalizes the plan only after approval.

## Architecture

FastAPI exposes the assignment API routes. A LangGraph `StateGraph` coordinates the workflow:

1. Orchestrator validates the request and starts the graph.
2. Research Agent gathers destination intelligence.
   - Tool 1: Serper web search.
   - Tool 2: Open-Meteo weather forecast.
3. Itinerary Planner Agent creates a draft itinerary.
   - Tool 1: OpenTripMap attractions/places.
   - Tool 2: local budget allocator.
4. HITL review pauses the workflow at `awaiting_review`.
5. `approve` finalizes the plan. `reject` or `modify` sends feedback back to the planner and creates a revised draft.

SQLite persists every plan, draft, feedback payload, and final result across API calls.

## Setup

```bash
cd AI-Travel-planner
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` in this folder:

```bash
GROQ_API_KEY=your_groq_key
GROQ_MODEL=openai/gpt-oss-20b
SERPER_API_KEY=your_serper_key
OPENTRIPMAP_API_KEY=your_opentripmap_key
DATABASE_PATH=travel_planner.sqlite3
```

`GROQ_API_KEY`, `SERPER_API_KEY`, and `OPENTRIPMAP_API_KEY` are recommended. The app still runs without them using deterministic fallbacks and the no-key Open-Meteo API.

## Run

```bash
uvicorn app.main:app --reload
```

Open API docs at `http://127.0.0.1:8000/docs`.

## Streamlit UI

Run the FastAPI app in one terminal:

```bash
python -m uvicorn app.main:app --reload
```

Run the Streamlit client in another terminal:

```bash
streamlit run streamlit_app.py
```

The UI calls the existing API routes only. It creates a plan, shows the workflow status with a spinner while requests are running, displays the draft, submits approve/reject/modify feedback, and renders the final plan after approval.

## API Routes

### POST `/plan`

Submit a new travel request. Returns a plan/session ID.

```bash
curl -X POST http://127.0.0.1:8000/plan \
  -H "Content-Type: application/json" \
  -d '{
    "destination": "Paris",
    "start_date": "2026-06-10",
    "end_date": "2026-06-12",
    "budget_min": 1200,
    "budget_max": 2200,
    "interests": ["art", "food", "history"],
    "travelers": 2
  }'
```

Example response:

```json
{
  "id": "c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39",
  "stage": "awaiting_review"
}
```

### GET `/plan/{id}`

Get current workflow stage, research, draft, feedback, and final plan if available.

```bash
curl http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39
```

### POST `/plan/{id}/review`

Submit human-in-the-loop feedback.

Approve:

```bash
curl -X POST http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/review \
  -H "Content-Type: application/json" \
  -d '{"action": "approve"}'
```

Reject with feedback:

```bash
curl -X POST http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/review \
  -H "Content-Type: application/json" \
  -d '{"action": "reject", "comments": "Make the itinerary slower and add more indoor activities."}'
```

Modify:

```bash
curl -X POST http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/review \
  -H "Content-Type: application/json" \
  -d '{
    "action": "modify",
    "comments": "Replace day 2 evening with a vegetarian-friendly dinner.",
    "modifications": {"day": 2, "evening": "vegetarian dinner"}
  }'
```

### GET `/plan/{id}/final`

Retrieve the finalized plan. Returns `409` until the user approves the draft.

```bash
curl http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/final
```

## Design Decisions and Tradeoffs

- The API route surface is limited to the four required assignment routes.
- SQLite is used directly through the standard library to keep persistence simple and transparent.
- Groq is called through its OpenAI-compatible HTTP API, which keeps dependencies light.
- The selected Groq model is `openai/gpt-oss-20b`, which supports tool use and JSON mode on Groq.
- HITL state is persisted in SQLite at `awaiting_review`; review calls either finalize or revise the draft.
- External tools have graceful fallbacks so the application remains runnable during local review.

## With More Time

- Add LangGraph checkpointer-backed resume semantics for deeper replay/debugging.
- Add automated tests with mocked Groq and API clients.
- Add richer validation around modification payloads.
- Cache tool responses and add rate-limit handling for production API usage.
- Add observability: structured logs, request IDs, latency metrics, and tool-call traces.
