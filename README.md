# AI Travel Planner

An AI-assisted travel planning system built with FastAPI, LangGraph, Groq, external travel tools, SQLite, and a Streamlit UI.

The application accepts a trip request, researches the destination, generates a day-by-day itinerary, pauses for human review, and finalizes the plan only after approval. Rejected plans trigger fresh research and a new itinerary. Modified plans reuse the existing research and re-run the planning agent with targeted feedback.

## Features

- Multi-agent workflow using LangGraph.
- Research agent with web search and weather tools.
- Itinerary planner agent with attraction search and budget allocation tools.
- Human-in-the-loop review with `approve`, `reject`, and `modify` actions.
- Structured LLM outputs with Pydantic schemas.
- SQLite persistence for plan state, drafts, feedback, and final plans.
- Text artifacts for first drafts, revised drafts, final plans, and tool outputs.
- Optional Streamlit frontend for running the complete workflow from a browser.

## Tech Stack

- Python
- FastAPI
- Uvicorn
- LangGraph
- LangChain Groq
- Pydantic v2
- SQLite
- HTTPX
- Streamlit
- Serper API for web search
- Open-Meteo for geocoding and weather
- OpenTripMap for places and attractions

## Project Structure

```text
AI-Travel-planner/
+-- app/
|   +-- agents.py        # Research and itinerary planner agents, tools, structured schemas
|   +-- artifacts.py     # Writes readable plan/tool artifacts to disk
|   +-- config.py        # Environment loading and runtime settings
|   +-- database.py      # SQLite repository for plan persistence
|   +-- graph.py         # LangGraph workflow, tool loops, revision workflows
|   +-- llm.py           # Groq ChatGroq client factory
|   +-- main.py          # FastAPI app and API routes
|   +-- models.py        # Pydantic request/response models and enums
|   +-- tools.py         # Serper, Open-Meteo, OpenTripMap, and budget tools
+-- artifacts/           # Generated plan and tool-output files
+-- requirements.txt
+-- streamlit_app.py     # Browser UI that calls the FastAPI backend
+-- README.md
```

## Workflow

```mermaid
flowchart TD
    A[Client submits trip request] --> B[POST /plan]
    B --> C[Create plan row in SQLite]
    C --> D[LangGraph research node]
    D --> E{Research agent needs tools?}
    E -- Yes --> F[Research ToolNode]
    F --> D
    E -- No --> G[Finalize structured research]
    G --> H[LangGraph planning node]
    H --> I{Planner needs tools?}
    I -- Yes --> J[Itinerary ToolNode]
    J --> H
    I -- No --> K[Finalize structured itinerary]
    K --> L[Save draft and artifacts]
    L --> M[Stage: awaiting_review]
    M --> N{Human review}
    N -- approve --> O[Save final plan]
    O --> P[Stage: finalized]
    N -- modify --> Q[Reuse research and re-run planner]
    Q --> M
    N -- reject --> R[Re-run research and planner]
    R --> M
```

## Agent and Tool Flow

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI
    participant DB as SQLite
    participant Graph as LangGraph
    participant Research as Research Agent
    participant Planner as Planner Agent
    participant Tools as External/Local Tools

    User->>API: POST /plan
    API->>DB: Create plan with stage=research
    API->>Graph: create_draft(plan_id, request)
    Graph->>Research: Research destination
    Research->>Tools: web_search, weather_forecast
    Tools-->>Research: Search results and weather
    Research-->>Graph: Structured research
    Graph->>Planner: Build itinerary from research
    Planner->>Tools: find_places, calculate_budget
    Tools-->>Planner: Places and budget
    Planner-->>Graph: Structured itinerary draft
    Graph-->>API: Draft state
    API->>DB: Store research and draft
    API-->>User: stage=awaiting_review

    User->>API: POST /plan/{id}/review
    alt approve
        API->>DB: Store final plan
        API-->>User: stage=finalized
    else modify
        API->>Graph: revise_draft with existing research
        Graph-->>API: Revised draft
        API->>DB: Store revised draft
    else reject
        API->>Graph: re_research_and_draft
        Graph-->>API: Fresh research and new draft
        API->>DB: Store new research and draft
    end
```

## Prerequisites

- Python 3.11 or newer.
- A Groq API key.
- Optional Serper API key for current web search.
- Optional OpenTripMap API key for attraction lookup.

Open-Meteo weather/geocoding does not require an API key.

## Environment Variables

Create a `.env` file in the `AI-Travel-planner/` directory:

```bash
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
SERPER_API_KEY=your_serper_api_key
OPENTRIPMAP_API_KEY=your_opentripmap_api_key
DATABASE_PATH=travel_planner.sqlite3
REQUEST_TIMEOUT_SECONDS=20
```

Variable notes:

| Variable | Required | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Used by LangChain Groq to run both agents. |
| `GROQ_MODEL` | No | Defaults to `openai/gpt-oss-20b`. |
| `SERPER_API_KEY` | Recommended | Enables web search through Serper. |
| `OPENTRIPMAP_API_KEY` | Recommended | Enables attraction/place lookup. |
| `DATABASE_PATH` | No | Defaults to `travel_planner.sqlite3`. |
| `REQUEST_TIMEOUT_SECONDS` | No | Timeout used by HTTP clients. Defaults to `20`. |

If `SERPER_API_KEY` or `OPENTRIPMAP_API_KEY` is missing, the corresponding tool returns an empty result with a note. The app still has fallback logic, but final itinerary quality will be lower.

## Local Setup

From the repository root:

```bash
cd AI-Travel-planner
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the FastAPI Backend

```bash
python3 -m uvicorn app.main:app
```

The API will be available at:

- API base URL: `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## Run the Streamlit UI

Start the FastAPI backend in one terminal:

```bash
cd AI-Travel-planner
source .venv/bin/activate
python3 -m uvicorn app.main:app
```

Start Streamlit in another terminal:

```bash
cd AI-Travel-planner
source .venv/bin/activate
streamlit run streamlit_app.py
```

Streamlit usually opens:

```text
http://localhost:8501
```

The sidebar contains the FastAPI base URL. Keep it as `http://127.0.0.1:8000` unless you run the backend on a different host or port.

## API Reference

### Create a Plan

`POST /plan`

Request body:

```json
{
  "destination": "Paris",
  "start_date": "2026-06-10",
  "end_date": "2026-06-12",
  "budget_min": 1200,
  "budget_max": 2200,
  "interests": ["art", "food", "history"],
  "travelers": 2
}
```

Example:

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

Response:

```json
{
  "id": "c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39",
  "stage": "awaiting_review"
}
```

### Get Plan Status

`GET /plan/{plan_id}`

```bash
curl http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39
```

Returns the original request, current stage, research, draft, feedback, and final plan when available.

### Review a Draft

`POST /plan/{plan_id}/review`

Approve the draft:

```bash
curl -X POST http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/review \
  -H "Content-Type: application/json" \
  -d '{"action": "approve"}'
```

Reject the draft and trigger fresh research plus a new plan:

```bash
curl -X POST http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/review \
  -H "Content-Type: application/json" \
  -d '{
    "action": "reject",
    "comments": "The itinerary is too rushed. Add more indoor activities and rebuild the plan."
  }'
```

Modify the draft using existing research:

```bash
curl -X POST http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/review \
  -H "Content-Type: application/json" \
  -d '{
    "action": "modify",
    "comments": "Replace day 2 evening with a vegetarian-friendly dinner.",
    "modifications": {
      "day": 2,
      "evening": "vegetarian-friendly dinner"
    }
  }'
```

Validation rules:

- `reject` requires `comments`.
- `modify` requires `comments` or `modifications`.
- Reviewing a finalized plan returns `409`.
- Getting a final plan before approval returns `409`.

### Get Final Plan

`GET /plan/{plan_id}/final`

```bash
curl http://127.0.0.1:8000/plan/c60b7d2c-5df0-4cf1-81ec-f35e29ff0b39/final
```

This endpoint is available only after the draft is approved.

## Data and Artifacts

The application writes runtime data to:

- SQLite database: `travel_planner.sqlite3` by default.
- Draft files: `artifacts/{plan_id}_first_draft.txt`
- Revised draft files: `artifacts/{plan_id}_revised_draft.txt`
- Final plan files: `artifacts/{plan_id}_final.txt`
- Tool output logs: `artifacts/tool_outputs/{plan_id}_{agent}_tool_outputs.txt`

Artifacts are helpful for debugging because they preserve the generated plan and the raw tool outputs that informed it.

## Workflow Stages

| Stage | Meaning |
| --- | --- |
| `research` | Plan has been created and the research workflow has started. |
| `research_tools` | Research tools are being executed. Present in the model enum for workflow visibility. |
| `planning` | The itinerary planner is building the draft. |
| `planning_tools` | Planning tools are being executed. Present in the model enum for workflow visibility. |
| `awaiting_review` | A draft exists and needs human review. |
| `revising` | A revision workflow is running. |
| `finalized` | The draft has been approved and saved as the final plan. |

## How Review Actions Behave

| Action | Behavior |
| --- | --- |
| `approve` | Copies the current draft into `final`, saves the final artifact, and moves the plan to `finalized`. |
| `modify` | Keeps existing research, injects feedback into the planning prompt, and generates a revised draft. |
| `reject` | Runs the full research and planning workflow again with the rejection feedback included. |

## Troubleshooting

### `python: command not found`

Use `python3` for environment creation:

```bash
python3 -m venv .venv
```

After activation, `python` should resolve to the virtual environment interpreter.

### API starts but agent calls fail

Check that `.env` exists in `AI-Travel-planner/` and contains:

```bash
GROQ_API_KEY=your_groq_api_key
```

### Streamlit cannot reach the API

Make sure the FastAPI server is running:

```bash
python3 -m uvicorn app.main:app
```

Then verify the Streamlit sidebar URL is:

```text
http://127.0.0.1:8000
```

### Weather is missing for some dates

The weather tool uses Open-Meteo forecast data and only requests dates inside the available forecast window. For far-future or past dates, the response includes a note instead of daily weather.

### Attractions are empty

Add `OPENTRIPMAP_API_KEY` to `.env`. Without it, the attraction tool returns an empty place list and the planner relies more heavily on research and fallback logic.

### Web search results are empty

Add `SERPER_API_KEY` to `.env`. Without it, the research agent cannot gather current web snippets through Serper.

## Development Notes

- The app loads `.env` manually in `app/config.py`; `python-dotenv` is not required.
- Agent outputs use `with_structured_output(...)` with Pydantic schemas in `app/agents.py`.
- LangGraph recursion limits are set in `app/graph.py`; fallback paths handle recursion-limit failures.
- SQLite schema initialization runs during the FastAPI lifespan startup.
- The Streamlit app is only a client; all planning logic stays behind the FastAPI API.

## Quick Smoke Test

1. Start the backend:

```bash
python3 -m uvicorn app.main:app
```

2. In a second terminal, create a plan:

```bash
curl -X POST http://127.0.0.1:8000/plan \
  -H "Content-Type: application/json" \
  -d '{
    "destination": "Pune",
    "start_date": "2026-06-10",
    "end_date": "2026-06-12",
    "budget_min": 10000,
    "budget_max": 25000,
    "interests": ["history", "food", "cricket"],
    "travelers": 2
  }'
```

3. Copy the returned `id`, inspect the draft:

```bash
curl http://127.0.0.1:8000/plan/YOUR_PLAN_ID
```

4. Approve it:

```bash
curl -X POST http://127.0.0.1:8000/plan/YOUR_PLAN_ID/review \
  -H "Content-Type: application/json" \
  -d '{"action": "approve"}'
```

5. Fetch the final plan:

```bash
curl http://127.0.0.1:8000/plan/YOUR_PLAN_ID/final
```
