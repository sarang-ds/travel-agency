"""Chat model factory (Groq via LangChain) + a validated structured-output helper with retry."""
from __future__ import annotations

import logging
import asyncio
import os
import time
from typing import TypeVar

import groq
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

load_dotenv()
logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
MAX_STRUCTURED_ATTEMPTS = 4
MAX_RATE_LIMIT_WAIT_S = 20.0
RETRYABLE_GROQ_CODES = {"tool_use_failed", "json_validate_failed"}

def get_chat_model() -> BaseChatModel:
    from langchain_groq import ChatGroq

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    extra: dict = {}
    if "gpt-oss" in model:
        # Less hidden reasoning leaves room for the tool-call JSON, the main cause of tool_use_failed.
        extra["reasoning_effort"] = os.getenv("GROQ_REASONING_EFFORT", "low")
    return ChatGroq(
        model=model,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
        max_retries=2,
        timeout=60,
        **extra,
    )


def _groq_error_code(exc: groq.APIStatusError) -> str | None:
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error", body)
    return error.get("code") if isinstance(error, dict) else None


def _retry_after_seconds(exc: groq.RateLimitError, default: float = 3.0) -> float:
    try:
        return min(float(exc.response.headers.get("retry-after", default)), MAX_RATE_LIMIT_WAIT_S)
    except (TypeError, ValueError):
        return default


def invoke_structured(llm: BaseChatModel, schema: type[T], system: str, user: str) -> T:
    """Ask the LLM for `schema`; retry on invalid output, Groq tool-call failures and rate limits."""
    structured = llm.with_structured_output(schema)
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    last_error: Exception | None = None
    for attempt in range(MAX_STRUCTURED_ATTEMPTS):
        try:
            result = structured.invoke(messages)
            return result if isinstance(result, schema) else schema.model_validate(result)
        except (ValidationError, ValueError) as exc:
            last_error = exc
            logger.warning("%s attempt %d invalid: %s", schema.__name__, attempt + 1, exc)
            messages.append(HumanMessage(content=f"Your previous answer was invalid: {exc}. Fix it and answer again."))
        except groq.RateLimitError as exc:
            last_error = exc
            wait = _retry_after_seconds(exc)
            logger.warning("%s attempt %d rate limited; sleeping %.1fs", schema.__name__, attempt + 1, wait)
            time.sleep(wait)
        except groq.BadRequestError as exc:
            if _groq_error_code(exc) not in RETRYABLE_GROQ_CODES:
                raise
            last_error = exc
            logger.warning("%s attempt %d: Groq %s, retrying", schema.__name__, attempt + 1, _groq_error_code(exc))
    raise ValueError(f"LLM could not produce a valid {schema.__name__}: {last_error}")


async def ainvoke_structured(llm: BaseChatModel, schema: type[T], system: str, user: str) -> T:
    """Async twin of invoke_structured (same retry policy, non-blocking sleeps)."""
    structured = llm.with_structured_output(schema)
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    last_error: Exception | None = None
    for attempt in range(MAX_STRUCTURED_ATTEMPTS):
        try:
            result = await structured.ainvoke(messages)
            return result if isinstance(result, schema) else schema.model_validate(result)
        except (ValidationError, ValueError) as exc:
            last_error = exc
            messages.append(HumanMessage(content=f"Your previous answer was invalid: {exc}. Fix it and answer again."))
        except groq.RateLimitError as exc:
            last_error = exc
            await asyncio.sleep(_retry_after_seconds(exc))
        except groq.BadRequestError as exc:
            if _groq_error_code(exc) not in RETRYABLE_GROQ_CODES:
                raise
            last_error = exc
    raise ValueError(f"LLM could not produce a valid {schema.__name__}: {last_error}")