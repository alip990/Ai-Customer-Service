from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from graph.state import AgentState
from prompts.format import FORMAT_SYSTEM_PROMPT, build_format_user_prompt
from config import settings
import logging

log = logging.getLogger(__name__)

BALE_MAX_CHARS = 4000  # Bale's message limit with safety margin


async def format_response(state: AgentState) -> dict:
    """
    Takes the raw RAG answer and formats it for the Bale user.

    Responsibilities:
    - Ask the LLM to write a clean, conversational response based on the answer
    - Append source document references
    - Ensure the message fits within Bale's character limit
    - Add a confidence note if the answer quality was borderline

    This node uses the main model because formatting quality matters for UX.
    """
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=0.3,
        max_tokens=600,
        api_key=settings.OPENAI_API_KEY,
    )

    source_refs = _extract_sources(state["retrieved_docs"])

    user_prompt = build_format_user_prompt(
        original_question=state["raw_input"],
        raw_answer=state["raw_rag_answer"],
        source_refs=source_refs,
        quality_reason=state.get("quality_reason", ""),
        retry_count=state.get("retry_count", 0),
    )

    response = await llm.ainvoke([
        SystemMessage(content=FORMAT_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    formatted = response.content.strip()

    # Append source refs if not already included by the LLM
    if source_refs and source_refs not in formatted:
        formatted += f"\n\n{source_refs}"

    # Truncate if over the Bale limit
    if len(formatted) > BALE_MAX_CHARS:
        formatted = formatted[:BALE_MAX_CHARS - 100] + "\n\n_(Message truncated. Contact support for full details.)_"

    log.info("Response formatted", extra={
        "chat_id": state["chat_id"],
        "response_length": len(formatted),
        "response_type": "answer",
    })

    return {
        "final_response": formatted,
        "response_type": "answer",
        "messages": [
            HumanMessage(content=state["raw_input"]),
            AIMessage(content=formatted),
        ],
    }


def _extract_sources(docs: list) -> str:
    """Builds a source reference block from retrieved documents."""
    seen = set()
    refs = []
    for doc in docs:
        source = doc.get("metadata", {}).get("source", "")
        if source and source not in seen:
            seen.add(source)
            page = doc.get("metadata", {}).get("page")
            ref = f"• {source}" + (f", page {page}" if page else "")
            refs.append(ref)
    if not refs:
        return ""
    return "_Sources: " + " | ".join(refs) + "_"
