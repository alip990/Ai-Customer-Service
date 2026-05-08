from graph.state import AgentState
from config import settings


def route_by_intent(state: AgentState) -> str:
    """
    Routes the graph after intent classification.

    Returns a key that maps to a node name in the conditional edge config
    defined in graph.py.
    """
    intent = state.get("intent", "out_of_scope")

    routing_map = {
        "question":     "reformulate_query",
        "follow_up":    "reformulate_query",
        "greeting":     "handle_greeting",
        "complaint":    "handle_complaint",
        "out_of_scope": "handle_out_of_scope",
    }

    return routing_map.get(intent, "handle_out_of_scope")


def route_by_quality(state: AgentState) -> str:
    """
    Routes the graph after answer quality evaluation.

    Three possible outcomes:
    - "sufficient"  → go to format_response
    - "retry"       → go back to reformulate_query (with incremented retry_count and new strategy)
    - "give_up"     → go to handle_fallback

    The retry decision also updates retry_count and retry_strategy in state,
    because conditional edge functions CAN return updated state as a second
    return value in LangGraph >= 0.2.
    """
    quality = state.get("answer_quality", "insufficient")
    retry_count = state.get("retry_count", 0)
    max_retries = settings.MAX_RETRIES  # default: 2

    if quality == "sufficient":
        return "sufficient"

    if quality == "no_context":
        # No documents at all — retrying won't help
        return "give_up"

    # quality == "insufficient"
    if retry_count < max_retries:
        # Update retry state — LangGraph picks this up before re-running reformulate_query
        state["retry_count"] = retry_count + 1
        state["retry_strategy"] = _next_strategy(retry_count + 1)
        return "retry"

    return "give_up"


def _next_strategy(retry_count: int) -> str:
    strategies = {
        1: "broader",
        2: "rephrase",
    }
    return strategies.get(retry_count, "rephrase")
