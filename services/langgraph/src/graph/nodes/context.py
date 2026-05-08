import time
from langchain_core.messages import HumanMessage
from graph.state import AgentState
from services.db import get_or_create_session, get_user_state, touch_session


async def load_context(state: AgentState) -> dict:
    """
    First node in the graph. Loads supplementary data from PostgreSQL
    that is not stored in the LangGraph checkpoint itself.

    The LangGraph checkpointer already restores `messages` (full conversation
    history) and all other AgentState fields from the previous turn automatically.
    This node loads the relational data that lives outside the checkpoint:
    - Session metadata (created_at, last_active)
    - User state (current_topic, preferences, total_queries)

    It also initialises turn_metadata with the start timestamp.
    """
    session = await get_or_create_session(
        user_id=state["user_id"],
        chat_id=state["chat_id"],
    )
    await touch_session(state["chat_id"])

    user_state = await get_user_state(state["user_id"])

    return {
        "retry_count": 0,
        "retry_strategy": "original",
        "answer_quality": "",
        "quality_reason": "",
        "reformulated_query": "",
        "raw_rag_answer": "",
        "retrieved_docs": [],
        "final_response": "",
        "response_type": "",
        "turn_metadata": {
            "turn_start_ts": time.time(),
            "session_id": str(session["id"]),
            "user_topic": user_state.get("current_topic"),
            "total_queries": user_state.get("total_queries", 0),
        },
    }
