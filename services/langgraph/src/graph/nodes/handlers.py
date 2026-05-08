from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from graph.state import AgentState
from prompts.handlers import (
    GREETING_SYSTEM_PROMPT,
    COMPLAINT_SYSTEM_PROMPT,
    OUT_OF_SCOPE_SYSTEM_PROMPT,
    build_greeting_prompt,
    build_complaint_prompt,
    build_out_of_scope_prompt,
)
from config import settings


async def handle_greeting(state: AgentState) -> dict:
    """
    Responds to greetings, thanks, and sign-offs.
    Does NOT call the Query Service.
    Uses a warm, brief response.
    """
    llm = ChatOpenAI(
        model=settings.CLASSIFIER_MODEL,
        temperature=0.7,          # warm and slightly varied
        max_tokens=80,
        api_key=settings.OPENAI_API_KEY,
    )

    response = await llm.ainvoke([
        SystemMessage(content=GREETING_SYSTEM_PROMPT),
        HumanMessage(content=build_greeting_prompt(
            raw_input=state["raw_input"],
            user_id=state["user_id"],
        )),
    ])

    return {
        "final_response": response.content.strip(),
        "response_type": "greeting",
        "messages": [
            HumanMessage(content=state["raw_input"]),
            AIMessage(content=response.content.strip()),
        ],
    }


async def handle_complaint(state: AgentState) -> dict:
    """
    Acknowledges frustration and either:
    - Attempts to help if the complaint contains a question
    - Directs to human support if it is pure frustration

    Does NOT call the Query Service.
    """
    llm = ChatOpenAI(
        model=settings.OPENAI_MODEL,
        temperature=0.3,
        max_tokens=150,
        api_key=settings.OPENAI_API_KEY,
    )

    response = await llm.ainvoke([
        SystemMessage(content=COMPLAINT_SYSTEM_PROMPT),
        HumanMessage(content=build_complaint_prompt(raw_input=state["raw_input"])),
    ])

    return {
        "final_response": response.content.strip(),
        "response_type": "complaint_ack",
        "messages": [
            HumanMessage(content=state["raw_input"]),
            AIMessage(content=response.content.strip()),
        ],
    }


async def handle_out_of_scope(state: AgentState) -> dict:
    """
    Politely declines questions that are not related to the uploaded documents.
    Explains the bot's scope and invites a relevant question.
    """
    llm = ChatOpenAI(
        model=settings.CLASSIFIER_MODEL,
        temperature=0.4,
        max_tokens=100,
        api_key=settings.OPENAI_API_KEY,
    )

    response = await llm.ainvoke([
        SystemMessage(content=OUT_OF_SCOPE_SYSTEM_PROMPT),
        HumanMessage(content=build_out_of_scope_prompt(raw_input=state["raw_input"])),
    ])

    return {
        "final_response": response.content.strip(),
        "response_type": "out_of_scope",
        "messages": [
            HumanMessage(content=state["raw_input"]),
            AIMessage(content=response.content.strip()),
        ],
    }


async def handle_fallback(state: AgentState) -> dict:
    """
    Called when:
    - RAG returned no context (no_context quality)
    - All retries exhausted (retry_count >= MAX_RETRIES)

    Does NOT make another LLM call — the response is a deterministic
    template to avoid wasting tokens on a known failure case.
    """
    retry_count = state.get("retry_count", 0)
    quality_reason = state.get("quality_reason", "")

    if state.get("answer_quality") == "no_context":
        message = (
            "I searched through all available documents but couldn't find "
            "information related to your question. The uploaded documents may "
            "not cover this topic yet.\n\n"
            "Please try rephrasing your question, or contact our support team "
            "for further assistance."
        )
    else:
        message = (
            f"I tried {retry_count + 1} different search approaches but couldn't "
            "find a reliable answer in the available documents.\n\n"
            "Please try rephrasing your question more specifically, or contact "
            "our support team directly."
        )

    return {
        "final_response": message,
        "response_type": "fallback",
        "messages": [
            HumanMessage(content=state["raw_input"]),
            AIMessage(content=message),
        ],
    }
