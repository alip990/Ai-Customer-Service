from typing import TypedDict, Annotated, List, Optional, Dict, Any
from langchain_core.messages import BaseMessage
import operator


class AgentState(TypedDict):
    """
    The complete state that flows through every node in the graph.
    Each node receives the full state and returns a dict with only
    the keys it wants to update.

    The `messages` field uses operator.add as its reducer — LangGraph
    will automatically concatenate new messages with existing ones
    rather than replacing the list.
    """

    # ── Conversation identity ──────────────────────────────────────────
    user_id: str
    # Bale chat_id — also used as LangGraph thread_id for checkpointing
    chat_id: str

    # ── Message history ────────────────────────────────────────────────
    # operator.add means: new messages are appended, never replaced
    messages: Annotated[List[BaseMessage], operator.add]

    # ── Current turn — input ──────────────────────────────────────────
    raw_input: str
    # One of: "question" | "follow_up" | "greeting" | "complaint" | "out_of_scope"
    intent: str

    # ── Current turn — retrieval ──────────────────────────────────────
    # Rewritten standalone version of the question, suitable for RAG search
    reformulated_query: str
    # Raw answer text returned by the Query Service
    raw_rag_answer: str
    # List of document dicts from the Query Service: {content, score, metadata}
    retrieved_docs: List[Dict[str, Any]]

    # ── Quality evaluation ────────────────────────────────────────────
    # One of: "sufficient" | "insufficient" | "no_context"
    answer_quality: str
    # Explanation from the evaluator (used for logging/debugging)
    quality_reason: str

    # ── Retry control ─────────────────────────────────────────────────
    retry_count: int
    # One of: "original" | "broader" | "rephrase"
    retry_strategy: str

    # ── Output ────────────────────────────────────────────────────────
    # Final formatted response to send to the user
    final_response: str
    # One of: "answer" | "fallback" | "greeting" | "complaint_ack" | "out_of_scope"
    response_type: str

    # ── Metadata ──────────────────────────────────────────────────────
    # Timestamps, latencies, and other observability fields
    turn_metadata: Dict[str, Any]
