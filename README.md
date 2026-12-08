# AI Travel Agency

A FastAPI app where a **LangGraph supervisor agent** coordinates four subordinate agents (Groq via LangChain) and saves every validated trip plan to a **SQL database** (SQLite by default, via SQLAlchemy).

| Agent | Responsibility | Depends on |
|-------|----------------|------------|
| Supervisor | Parses the request (destination, dates), routes subordinates in dependency order, aggregates and persists the `TravelPlan` | — |
| Weather Forecaster | Daily temperature + rain forecast for the trip dates ([Open-Meteo](https://open-meteo.com), **no API key**; seasonal estimate beyond 16 days) | Supervisor intake |
| Travel Options \| Hotels/flights from MakeMyTrip pages read through the [Bright Data MCP](https://brightdata.com) server (`search_engine` + `web_fetch`), extracted into Pydantic models; shortlist picked by the LLM \| Weather \|
| Tour Guide | Hiking trails, restaurants and sights chosen per day for the forecast (covered/easy options when wet, scenic hikes when dry) | Weather |
| Packer | Packing list justified by the forecast **and** the chosen activities | Weather + Tour Guide |

## Project structure

```
agentic_ai_assistant/
├── main.py                      # FastAPI app, routes, CORS
├── database.py                  # SQLAlchemy models + persistence (SQLite default)
├── travel_agency/
│   ├── schemas.py               # Pydantic contracts
│   ├── state.py                 # LangGraph state (Pydantic)
│   ├── graph.py                 # StateGraph wiring + run_travel_agency()
│   ├── llm.py                   # ChatGroq factory + validated structured output
│   ├── dates.py                 # Deterministic weekend date anchors
│   ├── tools/weather_api.py     # Open-Meteo geocoding + daily forecast
│   └── agents/                  # supervisor, weather_forecaster, tour_guide, packer
├── tests/test_travel_graph.py   # Offline tests (fake LLM, stubbed weather)
├── requirements.txt
├── .env.example
└── static/index.html            # Frontend
```

## How it works

1. The browser POSTs the request to `/api/plan-trip`.
2. The **supervisor** turns free text into a validated `TripRequest` (e.g. "next week" → exact Saturday/Sunday; "MMR mountains" → Lonavala).
3. It routes **Weather Forecaster → Tour Guide → Packer**, each returning a validated Pydantic model into the shared LangGraph state.
4. The supervisor's `finalize` step assembles a `TravelPlan`, renders a Markdown summary and saves it to SQL (`travel_plans`, `plan_activities`, `packing_items`).

## Prerequisites

- **Python 3.10+**
- **Groq API key (free):** sign up at <https://console.groq.com>, open **API Keys**, create a key.
- **Weather API key:** not needed (Open-Meteo is keyless).
- **Database:** nothing to install — SQLite file `travel_agency.db` is created automatically. Set `DATABASE_URL` for Postgres/MySQL.

## Setup

```bash
cd agentic_ai_assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# edit .env and fill in GROQ_API_KEY (DATABASE_URL is optional)
```

### SQL database

Tables are created automatically on startup (`database.init_db()`):

- `travel_plans` — one row per plan: id, created_at, user_query, destination, resolved location, dates, weather source/overall, Markdown summary, full `plan_json`, `agent_trace`
- `plan_activities` — one row per recommended activity (day, time, category, name, indoor/covered, difficulty)
- `packing_items` — one row per packing item (name, category, quantity, essential, reason)

Inspect with `sqlite3 travel_agency.db "select id, destination, start_date, weather_overall from travel_plans;"`.


## Run

```bash
uvicorn main:app --reload --port 8000
```

Open <http://localhost:8000>. Interactive API docs: <http://localhost:8000/docs>.

If the database is unreachable, the app still returns the plan; the UI shows a warning that it wasn't saved.

## Example questions

- I want to go on a weekend trip to the mountains next week. Can you plan some activities for MMR and tell me exactly what I need to pack?
- Plan this weekend in Matheran for two people; we prefer easy hikes and vegetarian food.
- 3 days in Manali starting next Friday — what should I do and pack?

## API

- `POST /api/plan-trip` with `{"question": "..."}` returns `{response, tool_logs, plan_id, saved, plan, errors}` (`plan` is the full `TravelPlan`, `tool_logs` is the agent trace)
- `POST /api/chat` — deprecated alias of `/api/plan-trip`
- `GET /api/history?limit=20` returns recent plan summaries
- `GET /api/plans/{plan_id}` returns one stored `TravelPlan`

```bash
curl -X POST http://localhost:8000/api/plan-trip \
  -H "Content-Type: application/json" \
  -d '{"question": "Weekend trip to the mountains near MMR next week - activities and packing list?"}'
```

## Troubleshooting

- **`GROQ_API_KEY is not set`:** check that `.env` is in the same directory you run `uvicorn` from.
- **`SQL database not ready` in logs:** check `DATABASE_URL` and that the directory is writable.
- **HTTP 422 "could not locate …":** be more specific about the destination (town name rather than an acronym).
- **Model errors:** set `GROQ_MODEL` to another Groq model that supports tool use / structured output.
- **Tests:** `pip install pytest httpx && pytest -q` (offline; no API key needed).