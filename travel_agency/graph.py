"""LangGraph wiring: supervisor hub with three subordinate spokes + finalize."""
from __future__ import annotations

from datetime import date
from functools import lru_cache, partial

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from travel_agency.agents.packer import packer_node
from travel_agency.agents.supervisor import SavePlanFn, finalize_node, route_from_supervisor, supervisor_node
from travel_agency.agents.tour_guide import tour_guide_node
from travel_agency.agents.travel_options import travel_options_node  
from travel_agency.agents.weather_forecaster import weather_forecaster_node
from travel_agency.llm import get_chat_model
from travel_agency.state import TravelAgencyState

SUBORDINATES = ("weather_forecaster", "travel_options", "tour_guide", "packer")
RECURSION_LIMIT = 30


def build_travel_graph(llm: BaseChatModel | None = None, save_plan: SavePlanFn | None = None):
    if llm is None:
        llm = get_chat_model()
    if save_plan is None:
        import database
        save_plan = database.save_travel_plan

    graph = StateGraph(TravelAgencyState)
    graph.add_node("supervisor", partial(supervisor_node, llm=llm))
    graph.add_node("weather_forecaster", partial(weather_forecaster_node, llm=llm))
    graph.add_node("travel_options", partial(travel_options_node, llm=llm))
    graph.add_node("tour_guide", partial(tour_guide_node, llm=llm))
    graph.add_node("packer", partial(packer_node, llm=llm))
    graph.add_node("finalize", partial(finalize_node, save_plan=save_plan))

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor", route_from_supervisor,
        {**{name: name for name in SUBORDINATES}, "finalize": "finalize", "__end__": END},
    )
    for name in SUBORDINATES:
        graph.add_edge(name, "supervisor")
    graph.add_edge("finalize", END)
    return graph.compile()


@lru_cache(maxsize=1)
def _default_graph():
    return build_travel_graph()


async def run_travel_agency(user_query: str, today: date | None = None, graph=None) -> TravelAgencyState:
    graph = graph or _default_graph()
    initial = TravelAgencyState(user_query=user_query, today=today or date.today())
    result = await graph.ainvoke(initial, config={"recursion_limit": RECURSION_LIMIT})
    return TravelAgencyState.model_validate(result)