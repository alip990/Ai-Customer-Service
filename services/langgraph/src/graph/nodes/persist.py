import time
from graph.state import AgentState
from services.db import save_message, update_user_state
import logging

log = logging.getLogger(__name__)


async def persist_and_checkpoint(state: AgentState) -> dict:
    """
    Last node in every path. Saves the completed turn to the messages table
    and updates the user_state table.

    The LangGraph checkpoint (full state snapshot) is saved automatically
    by the PostgresSaver checkpointer after this node completes — this node
    only handles the application-level relational data.
    """
    metadata = state.get("turn_metadata", {})
    metadata["turn_end_ts"] = time.time()
    metadata["turn_duration_ms"] = round(
        (metadata["turn_end_ts"] - metadata.get("turn_start_ts", metadata["turn_end_ts"])) * 1000
    )

    await save_message(
        session_id=metadata.get("session_id"),
        role="user",
        raw_content=state["raw_input"],
        reformulated_query=state.get("reformulated_query"),
        retrieved_docs=state.get("retrieved_docs"),
        answer_quality=state.get("answer_quality"),
        retry_count=state.get("retry_count", 0),
        response_type=state.get("response_type"),
    )

    await save_message(
        session_id=metadata.get("session_id"),
        role="assistant",
        raw_content=state["final_response"],
    )

    await update_user_state(
        user_id=state["user_id"],
        current_topic=_extract_topic(state),
        increment_queries=(state["response_type"] == "answer"),
    )

    log.info("Turn persisted", extra={
        "chat_id": state["chat_id"],
        "response_type": state["response_type"],
        "turn_duration_ms": metadata["turn_duration_ms"],
        "retry_count": state.get("retry_count", 0),
    })

    return {"turn_metadata": metadata}


def _extract_topic(state: AgentState) -> str:
    """Extracts a short topic label from the reformulated query for user_state tracking."""
    q = state.get("reformulated_query", "") or state.get("raw_input", "")
    # Use first 80 chars of the query as the current topic
    return q[:80] if q else ""
