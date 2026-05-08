from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import AgentState
from prompts.evaluate import EVALUATE_SYSTEM_PROMPT, build_evaluate_user_prompt
from config import settings
import json
import logging

log = logging.getLogger(__name__)


async def evaluate_answer(state: AgentState) -> dict:
    """
    Evaluates whether the answer from the Query Service is good enough to send
    to the user. This is the quality gate that drives the retry loop.

    Evaluation criteria:
    1. Relevance   — Does the answer address what the user asked?
    2. Completeness — Is there enough information to be genuinely useful?
    3. Groundedness — Is the answer supported by the retrieved documents?
                       (Not hallucinated by the LLM)

    Returns answer_quality:
    - "sufficient"   → proceed to format_response
    - "insufficient" → retry with a different strategy (if retry_count < MAX_RETRIES)
    - "no_context"   → no relevant documents found, go to fallback immediately

    Also returns quality_reason (a short explanation) which is:
    - Logged for observability
    - Passed back to reformulate_query on retries so it can adjust strategy
    """
    # Short-circuit: if the query service returned nothing, skip LLM evaluation
    if not state["raw_rag_answer"] or not state["retrieved_docs"]:
        return {
            "answer_quality": "no_context",
            "quality_reason": "No answer or documents returned by the Query Service.",
        }

    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=0,
        max_tokens=200,
        api_key=settings.OPENAI_API_KEY,
    )

    # Prepare a short document excerpt for context (avoid sending huge payloads)
    doc_excerpts = _prepare_doc_excerpts(state["retrieved_docs"], max_docs=3, max_chars=400)

    user_prompt = build_evaluate_user_prompt(
        original_question=state["raw_input"],
        reformulated_query=state["reformulated_query"],
        answer=state["raw_rag_answer"],
        doc_excerpts=doc_excerpts,
    )

    response = await llm.ainvoke([
        SystemMessage(content=EVALUATE_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    parsed = _parse_evaluation(response.content)

    log.info("Answer evaluated", extra={
        "chat_id": state["chat_id"],
        "retry_count": state["retry_count"],
        "answer_quality": parsed["quality"],
        "quality_reason": parsed["reason"],
    })

    return {
        "answer_quality": parsed["quality"],
        "quality_reason": parsed["reason"],
    }


def _prepare_doc_excerpts(docs: list, max_docs: int, max_chars: int) -> str:
    excerpts = []
    for i, doc in enumerate(docs[:max_docs]):
        content = doc.get("content", "")[:max_chars]
        source = doc.get("metadata", {}).get("source", f"doc_{i+1}")
        score = round(doc.get("score", 0), 3)
        excerpts.append(f"[{source} | score={score}]\n{content}")
    return "\n\n---\n\n".join(excerpts)


def _parse_evaluation(raw: str) -> dict:
    """
    Expects JSON from the LLM:
    {"quality": "sufficient|insufficient|no_context", "reason": "..."}
    Falls back gracefully if the LLM returns malformed output.
    """
    try:
        # Strip markdown code fences if present
        clean = raw.strip().strip("```json").strip("```").strip()
        data = json.loads(clean)
        quality = data.get("quality", "insufficient")
        if quality not in {"sufficient", "insufficient", "no_context"}:
            quality = "insufficient"
        return {"quality": quality, "reason": data.get("reason", "")}
    except Exception:
        # If parsing fails, assume insufficient (conservative)
        if "sufficient" in raw.lower() and "in" not in raw.lower()[:15]:
            return {"quality": "sufficient", "reason": raw[:200]}
        return {"quality": "insufficient", "reason": f"Evaluation parse error. Raw: {raw[:200]}"}
