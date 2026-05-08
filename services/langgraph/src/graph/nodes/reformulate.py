from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import AgentState
from prompts.reformulate import REFORMULATE_SYSTEM_PROMPT, build_reformulate_user_prompt
from config import settings
import logging

log = logging.getLogger(__name__)


async def reformulate_query(state: AgentState) -> dict:
    """
    Rewrites the user's raw input into a self-contained search query
    that can be understood without any conversation context.

    This node runs on the first attempt AND on every retry.
    On retries, it receives a different retry_strategy which changes
    how the LLM approaches the reformulation.

    Key responsibility: the reformulated_query must contain all the
    subject matter needed for the RAG retriever to find the right docs,
    even if the user only said "what about the second option?" in context.
    """
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=0.2,          # slight variation for retries
        max_tokens=120,
        api_key=settings.OPENAI_API_KEY,
    )

    recent_history = _get_recent_context(state["messages"], max_turns=5)

    user_prompt = build_reformulate_user_prompt(
        raw_input=state["raw_input"],
        recent_history=recent_history,
        retry_strategy=state["retry_strategy"],
        previous_query=state.get("reformulated_query", ""),
        previous_answer=state.get("raw_rag_answer", ""),
        quality_reason=state.get("quality_reason", ""),
    )

    response = await llm.ainvoke([
        SystemMessage(content=REFORMULATE_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    reformulated = response.content.strip()

    log.info("Query reformulated", extra={
        "chat_id": state["chat_id"],
        "retry_count": state["retry_count"],
        "retry_strategy": state["retry_strategy"],
        "raw_input": state["raw_input"][:80],
        "reformulated_query": reformulated,
    })

    return {"reformulated_query": reformulated}


def _get_recent_context(messages: list, max_turns: int) -> str:
    if not messages:
        return ""
    recent = messages[-(max_turns * 2):]
    lines = []
    for msg in recent:
        role = "User" if msg.type == "human" else "Assistant"
        lines.append(f"{role}: {msg.content[:300]}")
    return "\n".join(lines)
