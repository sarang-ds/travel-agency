AI Travel Agency
A FastAPI app where a LangGraph supervisor agent coordinates four subordinate agents (Groq via LangChain) and saves every validated trip plan to a SQL database; a chat agent then answers follow-up questions about the saved plan.

Agents
Agent	Responsibility	Depends on
Supervisor	Parses the request (destination, dates), routes subordinates in dependency order, aggregates and persists the TravelPlan	—
Weather Forecaster	Daily temperature + rain forecast for the trip dates (Open-Meteo), no API key; seasonal estimate beyond 16 days	Supervisor intake
Travel Options	Hotels/flights from MakeMyTrip pages read through the Bright Data MCP server (search_engine + web_fetch), extracted into Pydantic models; shortlist picked by the LLM	Weather
Tour Guide	Hiking trails, restaurants and sights chosen per day for the forecast (covered/easy options when wet, scenic hikes when dry)	Weather + Travel Options
Packer	Packing list justified by the forecast and the chosen activities	Weather + Tour Guide
Chat Agent	Answers follow-up questions about the saved plan (structured Pydantic reply, grounded in the plan)	Saved plan
Project structure
agentic_ai_assistant/
├── main.py                         # FastAPI app, routes, CORS
├── database.py                     # SQLAlchemy models + persistence (SQLite default)
├── travel_agency/
│   ├── schemas.py                  # Pydantic contracts
│   ├── state.py                    # LangGraph state (Pydantic)
│   ├── graph.py                    # StateGraph wiring + run_travel_agency()
│   ├── llm.py                      # ChatGroq factory + validated structured output
│   ├── dates.py                    # Deterministic weekend date anchors
│   ├── tools/weather_api.py        # Open-Meteo geocoding + daily forecast
│   ├── tools/mmt_mcp.py            # Bright Data MCP client → hotels/flights
│   └── agents/                     # supervisor, weather_forecaster, travel_options,
│                                   # tour_guide, packer, chat_agent
├── tests/test_chat_agent.py        # Offline chat-agent tests (fake LLM)
├── requirements.txt
├── .env.example
└── static/index.html               # Frontend
How it works
The browser POSTs the request to /api/plan-trip.
The supervisor turns free text into a validated TripRequest (e.g. "next week" → exact Saturday/Sunday; "MMR mountains" → Lonavala).
It routes Weather Forecaster → Travel Options → Tour Guide → Packer, each returning a validated Pydantic model into the shared LangGraph state.
The supervisor's finalize step assembles a TravelPlan, renders a Markdown summary and saves it to SQL (travel_plans, plan_activities, packing_items).
After the plan is saved, the browser can POST questions to /api/chat; the chat agent answers from the stored plan.
Prerequisites
Python 3.10+
Groq API key (free): sign up at https://console.groq.com, open API Keys, create a key.
Weather API key: not needed (Open-Meteo is keyless).
Database: nothing to install — SQLite file travel_agency.db is created automatically. Set DATABASE_URL for Postgres/MySQL.
Setup
cd agentic_ai_assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
edit .env and fill in GROQ_API_KEY (DATABASE_URL is optional)
SQL database
Tables are created automatically on startup (database.init_db()):

travel_plans — one row per plan: id, created_at, user_query, destination, resolved location, dates, weather source/overall, Markdown summary, full plan_json, agent_trace
plan_activities — one row per recommended activity (day, time, category, name, indoor/covered, difficulty)
packing_items — one row per packing item (name, category, quantity, essential, reason)
Inspect with:

sqlite3 travel_agency.db "select id, destination, start_date, weather_overall from travel_plans;"
Run
uvicorn main:app --reload --port 8000
Open http://localhost:8000. Interactive API docs: http://localhost:8000/docs.

If the database is unreachable, the app still returns the plan; the UI shows a warning that it wasn't saved.

Example questions
I want to go on a weekend trip to the mountains next week. Can you plan some activities for MMR and tell me exactly what I need to pack?
Plan this weekend in Matheran for two people; we prefer easy hikes and vegetarian food.
3 days in Manali starting next Friday — what should I do and pack?
API
POST /api/plan-trip with {"question": "..."} returns {response, tool_logs, plan_id, saved, plan, errors} (plan is the full TravelPlan, tool_logs is the agent trace)

POST /api/chat with:

{
  "plan_id": "...",
  "message": "...",
  "history": [
    {
      "role": "user",
      "content": "..."
    },
    {
      "role": "assistant",
      "content": "..."
    }
  ]
}
returns:

{
  "answer": "...",
  "grounded_in": [
    "weather",
    "hotels"
  ],
  "suggested_followups": [
    "..."
  ]
}
GET /api/history?limit=20 returns recent plan summaries
GET /api/plans/{plan_id} returns one stored TravelPlan
Create a travel plan
curl -X POST http://localhost:8000/api/plan-trip \
 -H "Content-Type: application/json" \
 -d '{"question": "Weekend trip to the mountains near MMR next week - activities and packing list?"}'
Ask a follow-up question
curl -X POST http://localhost:8000/api/chat \
 -H "Content-Type: application/json" \
 -d '{"plan_id": "<plan_id from plan-trip>", "message": "Which hotel is best if it rains?"}'
Troubleshooting
GROQ_API_KEY is not set: check that .env is in the same directory you run uvicorn from.
SQL database not ready in logs: check DATABASE_URL and that the directory is writable.
HTTP 422 "could not locate …": be more specific about the destination (town name rather than an acronym).
Model errors: set GROQ_MODEL to another Groq model that supports tool use / structured output.
Tests: pip install pytest httpx && pytest -q (offline; no API key needed).