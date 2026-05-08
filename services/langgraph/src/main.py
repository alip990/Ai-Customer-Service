import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage

from config import settings
from graph.graph import compile_graph
from services.db import get_pool
from services.query_service import QueryServiceClient
from models.api import ChatRequest, ChatResponse, HealthResponse

log = logging.getLogger(__name__)

# Compiled graph and checkpointer — initialised at startup
_graph = None
_checkpointer = None
_query_client: QueryServiceClient = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph, _checkpointer, _query_client

    log.info("Starting LangGraph service...")

    # Initialise DB pool
    await get_pool()
    log.info("PostgreSQL pool ready")

    # Compile the graph with the PostgreSQL checkpointer
    _graph, _checkpointer = await compile_graph(settings.POSTGRES_DSN)
    log.info("LangGraph compiled and checkpointer ready")

    # Initialise Query Service client
    _query_client = QueryServiceClient(settings.QUERY_SERVICE_URL)
    healthy = await _query_client.health()
    if not healthy:
        log.warning("Query Service health check failed at startup — will retry on first call")

    yield

    # Cleanup
    if _query_client:
        await _query_client.aclose()
    log.info("LangGraph service shut down")


app = FastAPI(
    title="LangGraph Orchestration Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main endpoint. Receives a user message and returns a formatted response.
    Called exclusively by the Bale Gateway service.
    """
    if _graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialised")

    t0 = time.time()

    # LangGraph uses thread_id for conversation continuity (= Bale chat_id)
    config = {"configurable": {"thread_id": request.chat_id}}

    # Build the initial state for this turn
    initial_state = {
        "user_id": request.user_id,
        "chat_id": request.chat_id,
        "raw_input": request.message,
        "messages": [HumanMessage(content=request.message)],
        "intent": "",
        "reformulated_query": "",
        "raw_rag_answer": "",
        "retrieved_docs": [],
        "answer_quality": "",
        "quality_reason": "",
        "retry_count": 0,
        "retry_strategy": "original",
        "final_response": "",
        "response_type": "",
        "turn_metadata": {},
    }

    try:
        final_state = await _graph.ainvoke(initial_state, config=config)

        duration_ms = round((time.time() - t0) * 1000)
        log.info("Chat turn completed", extra={
            "chat_id": request.chat_id,
            "response_type": final_state.get("response_type"),
            "retry_count": final_state.get("retry_count", 0),
            "duration_ms": duration_ms,
        })

        return ChatResponse(
            response=final_state["final_response"],
            response_type=final_state.get("response_type", "answer"),
            retry_count=final_state.get("retry_count", 0),
            intent=final_state.get("intent", ""),
        )

    except Exception as e:
        log.error("Graph execution failed", extra={
            "chat_id": request.chat_id,
            "error": str(e),
        }, exc_info=True)
        raise HTTPException(status_code=500, detail="Internal processing error")


@app.get("/history/{chat_id}")
async def get_history(chat_id: str, limit: int = 20):
    """Returns recent message history for a given chat_id."""
    from .services.db import get_pool
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT m.role, m.raw_content, m.created_at, m.response_type,
                   m.answer_quality, m.retry_count
            FROM messages m
            JOIN sessions s ON s.id = m.session_id
            WHERE s.chat_id = $1
            ORDER BY m.created_at DESC
            LIMIT $2
            """,
            chat_id, limit,
        )
    return {"chat_id": chat_id, "messages": [dict(r) for r in reversed(rows)]}


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        graph_ready=_graph is not None,
        version="1.0.0",
    )
