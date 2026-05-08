from langgraph.graph import StateGraph, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from graph.state import AgentState
from graph.nodes.context import load_context
from graph.nodes.classify import classify_intent
from graph.nodes.reformulate import reformulate_query
from graph.nodes.retrieve import call_query_service
from graph.nodes.evaluate import evaluate_answer
from graph.nodes.handlers import handle_greeting, handle_complaint, handle_out_of_scope, handle_fallback
from graph.nodes.format import format_response
from graph.nodes.persist import persist_and_checkpoint
from graph.edges import route_by_intent, route_by_quality


def build_graph() -> StateGraph:
    """
    Constructs the LangGraph state machine.
    Returns an uncompiled graph (compile separately with a checkpointer).
    """
    builder = StateGraph(AgentState)

    # ── Register all nodes ────────────────────────────────────
    builder.add_node("load_context",          load_context)
    builder.add_node("classify_intent",       classify_intent)
    builder.add_node("reformulate_query",     reformulate_query)
    builder.add_node("call_query_service",    call_query_service)
    builder.add_node("evaluate_answer",       evaluate_answer)
    builder.add_node("handle_greeting",       handle_greeting)
    builder.add_node("handle_complaint",      handle_complaint)
    builder.add_node("handle_out_of_scope",   handle_out_of_scope)
    builder.add_node("handle_fallback",       handle_fallback)
    builder.add_node("format_response",       format_response)
    builder.add_node("persist_and_checkpoint", persist_and_checkpoint)

    # ── Entry point ───────────────────────────────────────────
    builder.set_entry_point("load_context")

    # ── Linear edges ─────────────────────────────────────────
    builder.add_edge("load_context",       "classify_intent")
    builder.add_edge("reformulate_query",  "call_query_service")
    builder.add_edge("call_query_service", "evaluate_answer")
    builder.add_edge("handle_greeting",    "persist_and_checkpoint")
    builder.add_edge("handle_complaint",   "persist_and_checkpoint")
    builder.add_edge("handle_out_of_scope","persist_and_checkpoint")
    builder.add_edge("handle_fallback",    "persist_and_checkpoint")
    builder.add_edge("format_response",    "persist_and_checkpoint")
    builder.add_edge("persist_and_checkpoint", END)

    # ── Conditional edge: after intent classification ─────────────────
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "question":     "reformulate_query",
            "follow_up":    "reformulate_query",
            "greeting":     "handle_greeting",
            "complaint":    "handle_complaint",
            "out_of_scope": "handle_out_of_scope",
        }
    )

    # ── Conditional edge: after quality evaluation ────────────
    builder.add_conditional_edges(
        "evaluate_answer",
        route_by_quality,
        {
            "sufficient":   "format_response",
            "retry":        "reformulate_query",
            "give_up":      "handle_fallback",
        }
    )

    return builder


async def compile_graph(postgres_dsn: str):
    """
    Compiles the graph with a PostgreSQL async checkpointer.
    Call this once at application startup and reuse the compiled graph.
    """
    graph_builder = build_graph()

    async with await AsyncPostgresSaver.from_conn_string(postgres_dsn) as checkpointer:
        # Creates checkpoint tables if they do not exist
        await checkpointer.setup()

        compiled = graph_builder.compile(checkpointer=checkpointer)
        return compiled, checkpointer
