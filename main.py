import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
import groq
from pydantic import BaseModel, Field

import database

from travel_agency.agents.chat_agent import answer_question
from travel_agency.graph import run_travel_agency
from travel_agency.schemas import TravelPlan, ChatReply, ChatTurn

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        database.init_db()
    except database.DatabaseError as exc:
        # Keep serving; planning still works, saving will report failure.
        logger.error("SQL database not ready: %s", exc)
    yield


app = FastAPI(title="AI Travel Agency", lifespan=lifespan)

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TripPlanRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class TripPlanResponse(BaseModel):
    response: str
    tool_logs: list[dict]
    plan_id: str | None
    saved: bool
    plan: TravelPlan | None
    errors: list[str]

class ChatRequest(BaseModel):
    plan_id: str = Field(min_length=1, max_length=36)
    message: str = Field(min_length=1, max_length=1000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.post("/api/plan-trip", response_model=TripPlanResponse)
async def plan_trip(req: TripPlanRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        state = await run_travel_agency(question)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except groq.RateLimitError:
        logger.warning("Groq rate limit reached")
        raise HTTPException(status_code=429, detail="The AI service is rate-limited right now. Please retry in a few seconds.")
    except groq.APIConnectionError:
        logger.exception("Cannot reach Groq")
        raise HTTPException(status_code=503, detail="Cannot reach the AI service (network/DNS issue). Check your connection and retry.")
    except (groq.BadRequestError, ValueError):
        logger.exception("LLM failed to produce a valid structured answer")
        raise HTTPException(status_code=502, detail="The AI model could not produce a valid plan. Please try again.")
    except Exception:
        logger.exception("Travel agency graph failed")
        raise HTTPException(status_code=502, detail="The AI travel agents failed to respond.")

    if state.final_plan is None:
        raise HTTPException(status_code=422, detail=state.fatal_error or "Could not build a trip plan.")

    return TripPlanResponse(
        response=state.final_plan.summary_markdown,
        tool_logs=[e.model_dump(mode="json") for e in state.trace],
        plan_id=state.final_plan.plan_id if state.saved else None,
        saved=state.saved,
        plan=state.final_plan,
        errors=state.errors,
    )


@app.get("/api/history")
def history(limit: int = 20):
    try:
        return database.get_recent_plans(min(max(limit, 1), 100))
    except database.DatabaseError as exc:
        logger.error("%s", exc)
        raise HTTPException(status_code=500, detail="Could not read travel plan history.")


@app.get("/api/plans/{plan_id}", response_model=TravelPlan)
def get_plan(plan_id: str):
    try:
        plan = database.get_plan(plan_id)
    except database.DatabaseError as exc:
        logger.error("%s", exc)
        raise HTTPException(status_code=500, detail="Could not read travel plan.")
    if plan is None:
        raise HTTPException(status_code=404, detail="Plan not found.")
    return plan


@app.post("/api/chat", response_model=ChatReply)
async def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message must not be empty.")

    try:
        plan = await run_in_threadpool(database.get_plan, req.plan_id)
    except database.DatabaseError as exc:
        logger.error("%s", exc)
        raise HTTPException(status_code=500, detail="Could not read travel plan.")
    if plan is None:
        raise HTTPException(status_code=404, detail="Plan not found.")

    try:
        return await answer_question(plan, message, req.history)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except groq.RateLimitError:
        logger.warning("Groq rate limit reached")
        raise HTTPException(status_code=429, detail="The AI service is rate-limited right now. Please retry in a few seconds.")
    except groq.APIConnectionError:
        logger.exception("Cannot reach Groq")
        raise HTTPException(status_code=503, detail="Cannot reach the AI service (network/DNS issue). Check your connection and retry.")
    except (groq.BadRequestError, ValueError):
        logger.exception("Chat agent failed to produce a valid structured answer")
        raise HTTPException(status_code=502, detail="The assistant could not answer. Please rephrase and try again.")
    except Exception:
        logger.exception("Chat agent failed")
        raise HTTPException(status_code=502, detail="The chat agent failed to respond.")