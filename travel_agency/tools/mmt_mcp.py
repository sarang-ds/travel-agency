
"""MakeMyTrip data via the Bright Data MCP server.

Flow: search_engine (find MakeMyTrip pages) -> web_fetch (page as Markdown)
      -> LLM structured extraction -> Pydantic validation + grounding checks.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import date
from functools import lru_cache
from typing import Any
from urllib.parse import quote, urlparse

from langchain_core.language_models import BaseChatModel
from langchain_mcp_adapters.client import MultiServerMCPClient

from travel_agency.llm import ainvoke_structured
from travel_agency.schemas import ExtractedFlights, ExtractedHotels, TravelOptions

logger = logging.getLogger(__name__)

MMT_DOMAIN = "makemytrip.com"
SEARCH_TOOL = os.getenv("MMT_SEARCH_TOOL", "search_engine")
FETCH_TOOL = os.getenv("MMT_FETCH_TOOL", "web_fetch")
MAX_PAGES = 2
MAX_OPTIONS = 10
INDICATIVE_PRICE_WARNING = (
    "Prices come from MakeMyTrip listing pages and are indicative, not date-specific; confirm on the booking link."
)

HOTEL_PROMPT = """Extract hotel listings from the MakeMyTrip page text below.
Only include hotels that literally appear in the text, with the exact name and the INR price per night shown there.
Never invent or estimate values. Skip hotels without a per-night INR price. Return at most 8 hotels
(an empty list if there are none). Use null for anything not shown."""

FLIGHT_PROMPT = """Extract flights from the MakeMyTrip page text below.
Only include flights that literally appear in the text, with airline, departure/arrival date-times and INR price shown there.
Never invent or estimate values. Skip any flight without both departure and arrival date-times.
Return at most 8 flights (an empty list if there are none)."""


class MCPUnavailable(RuntimeError):
    pass


def _timeout_s() -> float:
    return float(os.getenv("MMT_MCP_TIMEOUT_S", "60"))


def _redact(message: str) -> str:
    token = os.getenv("MMT_MCP_TOKEN")
    return message.replace(token, "***") if token else message


def _config() -> dict[str, Any]:
    url = os.getenv("MMT_MCP_URL")
    if not url:
        raise MCPUnavailable("MMT_MCP_URL is not set.")
    params = []
    if (token := os.getenv("MMT_MCP_TOKEN")) and "token=" not in url:
        params.append(f"token={quote(token)}")
    if "tools=" not in url:
        params.append(f"tools={SEARCH_TOOL},{FETCH_TOOL}")
    if params:
        url += ("&" if "?" in url else "?") + "&".join(params)
    return {"makemytrip": {"transport": os.getenv("MMT_MCP_TRANSPORT", "streamable_http"), "url": url}}


@lru_cache(maxsize=1)
def _client() -> MultiServerMCPClient:
    return MultiServerMCPClient(_config())


async def get_mcp_tools() -> list:
    try:
        return await asyncio.wait_for(_client().get_tools(), _timeout_s())
    except Exception as exc:  # network/auth/protocol errors
        raise MCPUnavailable(_redact(f"Could not reach Bright Data MCP: {exc or type(exc).__name__}")) from exc


def _pick_tool(tools: list, name: str):
    for t in tools:
        if t.name == name:
            return t
    raise MCPUnavailable(f"Bright Data MCP does not expose a '{name}' tool.")


def _as_json(raw: Any) -> Any:
    """MCP tools return text/content blocks; extract and parse the JSON payload."""
    if isinstance(raw, list):
        raw = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


async def _call(tool, args: dict[str, Any]) -> Any:
    try:
        return _as_json(await asyncio.wait_for(tool.ainvoke(args), _timeout_s()))
    except Exception as exc:
        raise MCPUnavailable(_redact(f"{tool.name} failed: {exc or type(exc).__name__}")) from exc


def _is_mmt(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return host == MMT_DOMAIN or host.endswith("." + MMT_DOMAIN)


async def _find_pages(search_tool, query: str) -> list[str]:
    raw = await _call(search_tool, {"query": query, "engine": "google", "country": "in"})
    items = (raw.get("organic") or raw.get("results") or []) if isinstance(raw, dict) else raw
    links = [i.get("link") or i.get("url") for i in items if isinstance(i, dict)]
    return list(dict.fromkeys(l for l in links if l and _is_mmt(l)))[:MAX_PAGES]


async def _page_text(fetch_tool, url: str) -> str:
    raw = await _call(fetch_tool, {"url": url, "format": "markdown", "country": "in"})
    text = raw.get("content", "") if isinstance(raw, dict) else str(raw)
    return text[: int(os.getenv("MMT_MAX_PAGE_CHARS", "12000"))]  # keeps the prompt inside Groq token limits


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


async def _collect(tools: list, query: str, schema, prompt: str, warnings: list[str], llm: BaseChatModel,
                   label: str) -> list[tuple[Any, str, str]]:
    """Return (extracted item, page url, normalised page text) for every page that could be read and parsed."""
    found = []
    for url in await _find_pages(_pick_tool(tools, SEARCH_TOOL), query):
        try:
            text = await _page_text(_pick_tool(tools, FETCH_TOOL), url)
            extracted = await ainvoke_structured(llm, schema, prompt, f"Page: {url}\n\n{text}")
        except (MCPUnavailable, ValueError) as exc:
            warnings.append(f"Skipped {label} page {url}: {exc}")
            continue
        norm = _norm(text)
        items = extracted.hotels if hasattr(extracted, "hotels") else extracted.flights
        found += [(item, url, norm) for item in items]
    if not found:
        warnings.append(f"No {label} found on MakeMyTrip for: {query}")
    return found


async def search_travel_options(
    *, llm: BaseChatModel, destination: str, start: date, end: date, travelers: int,
    origin_iata: str | None, destination_iata: str | None, origin_city: str | None = None,
    want_hotels: bool = True, want_flights: bool = False,
) -> TravelOptions:
    tools = await get_mcp_tools()
    nights = max((end - start).days, 1)
    result = TravelOptions()

    if want_hotels:
        seen: set[str] = set()
        for hotel, url, page in await _collect(
            tools, f"site:{MMT_DOMAIN} hotels in {destination}", ExtractedHotels, HOTEL_PROMPT,
            result.warnings, llm, "hotels",
        ):
            key = _norm(hotel.name)
            if key in seen or hotel.price_per_night_inr <= 0 or key not in page:  # grounding: name must be on the page
                continue
            seen.add(key)
            result.hotels.append(hotel.model_copy(update={
                "total_price_inr": hotel.price_per_night_inr * nights,
                "booking_url": hotel.booking_url if hotel.booking_url and hotel.booking_url in page else url,
            }))
        result.hotels = result.hotels[:MAX_OPTIONS]

    if want_flights and origin_iata and destination_iata:
        for src, dst, src_name, dst_name, bucket in (
            (origin_iata, destination_iata, origin_city or origin_iata, destination, "outbound_flights"),
            (destination_iata, origin_iata, destination, origin_city or origin_iata, "return_flights"),
        ):
            flights = []
            for flight, url, page in await _collect(
                tools, f"site:{MMT_DOMAIN} flights {src_name} to {dst_name}", ExtractedFlights, FLIGHT_PROMPT,
                result.warnings, llm, f"{src}->{dst} flights",
            ):
                if _norm(flight.airline) in page:
                    flights.append(flight.model_copy(update={
                        "origin_iata": src, "destination_iata": dst, "booking_url": flight.booking_url or url,
                    }))
            setattr(result, bucket, flights[:MAX_OPTIONS])

    if result.hotels or result.outbound_flights or result.return_flights:
        result.warnings.append(INDICATIVE_PRICE_WARNING)
    return result