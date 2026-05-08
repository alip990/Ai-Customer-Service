from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from graph.state import AgentState
from prompts.classify import CLASSIFY_SYSTEM_PROMPT, build_classify_user_prompt
from config import settings
import json
import logging

log = logging.getLogger(__name__)


async def classify_intent(state: AgentState) -> dict:
    """
    Classifies the user's intent into one of five categories.
    Uses a small, fast model to keep latency low — this node runs
    before any retrieval, so speed matters.

    Returns only the `intent` key update.
    """
    llm = ChatOpenAI(
        model=settings.CLASSIFIER_MODEL,   # e.g. "gpt-4o-mini"
        temperature=0,
        max_tokens=20,                     # intent is a single word
        api_key=settings.OPENAI_API_KEY,
    )

    # Build a compact message history summary (last 3 turns max)
    recent_history = _summarise_history(state["messages"], max_turns=3)

    user_prompt = build_classify_user_prompt(
        raw_input=state["raw_input"],
        recent_history=recent_history,
    )

    response = await llm.ainvoke([
        SystemMessage(content=CLASSIFY_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    intent_raw = response.content.strip().lower()
    intent = _normalise_intent(intent_raw)

    log.info("Intent classified", extra={
        "chat_id": state["chat_id"],
        "raw_input_preview": state["raw_input"][:60],
        "intent": intent,
    })

    return {"intent": intent}


def _summarise_history(messages: list, max_turns: int) -> str:
    """Returns the last N human/assistant turn pairs as plain text."""
    if not messages:
        return "No previous messages."

    recent = messages[-(max_turns * 2):]
    lines = []
    for msg in recent:
        role = "User" if msg.type == "human" else "Assistant"
        lines.append(f"{role}: {msg.content[:200]}")
    return "\n".join(lines)


def _normalise_intent(raw: str) -> str:
    import re
    valid = {"question", "follow_up", "greeting", "complaint", "out_of_scope"}
    if raw in valid:
        return raw
    
    raw_lower = raw.lower()
    
    # Helper to check whole word match
    def has_word(text: str, keywords: list) -> bool:
        for kw in keywords:
            pattern = r'\b' + re.escape(kw) + r'\b'
            if re.search(pattern, text):
                return True
        return False
    
    # Fuzzy fallback (order matters: greeting > complaint > follow_up > question)
    if has_word(raw_lower, ["hello", "hi", "hey", "thanks", "bye"]):
        return "greeting"
    if has_word(raw_lower, ["complaint", "angry", "frustrated", "bad", "wrong", "issue"]):
        return "complaint"
    if has_word(raw_lower, ["follow", "also", "more", "additionally"]):
        return "follow_up"
    if has_word(raw_lower, ["question", "ask", "how", "what", "when", "where", "why"]):
        return "question"
    return "out_of_scope"
