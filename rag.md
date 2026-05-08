# LangGraph Orchestration Service — Full Technical Specification

> Complete implementation guide for the LangGraph service (`:8004`) including state schema, all node implementations, prompts, conditional edges, graph construction, API layer, and configuration.

---

## Table of Contents

1. [Service Overview](#1-service-overview)
2. [Dependencies](#2-dependencies)
3. [Project Structure](#3-project-structure)
4. [State Schema](#4-state-schema)
5. [Graph Construction](#5-graph-construction)
6. [Node Implementations](#6-node-implementations)
   - 6.1 [load_context](#61-load_context)
   - 6.2 [classify_intent](#62-classify_intent)
   - 6.3 [reformulate_query](#63-reformulate_query)
   - 6.4 [call_query_service](#64-call_query_service)
   - 6.5 [evaluate_answer](#65-evaluate_answer)
   - 6.6 [handle_greeting](#66-handle_greeting)
   - 6.7 [handle_complaint](#67-handle_complaint)
   - 6.8 [handle_out_of_scope](#68-handle_out_of_scope)
   - 6.9 [handle_fallback](#69-handle_fallback)
   - 6.10 [format_response](#610-format_response)
   - 6.11 [persist_and_checkpoint](#611-persist_and_checkpoint)
7. [Conditional Edge Functions](#7-conditional-edge-functions)
8. [All Prompts](#8-all-prompts)
   - 8.1 [Intent classification prompt](#81-intent-classification-prompt)
   - 8.2 [Query reformulation prompt](#82-query-reformulation-prompt)
   - 8.3 [Answer evaluation prompt](#83-answer-evaluation-prompt)
   - 8.4 [Greeting response prompt](#84-greeting-response-prompt)
   - 8.5 [Complaint response prompt](#85-complaint-response-prompt)
   - 8.6 [Out-of-scope response prompt](#86-out-of-scope-response-prompt)
   - 8.7 [Final answer formatting prompt](#87-final-answer-formatting-prompt)
9. [Query Service Client](#9-query-service-client)
10. [Database Layer](#10-database-layer)
11. [FastAPI Application](#11-fastapi-application)
12. [Configuration](#12-configuration)
13. [Dockerfile](#13-dockerfile)
14. [Requirements](#14-requirements)
15. [Error Handling Strategy](#15-error-handling-strategy)
16. [Logging Strategy](#16-logging-strategy)
17. [Prompt Tuning Guide](#17-prompt-tuning-guide)

---

## 1. Service Overview

The LangGraph service is the intelligence layer of the Bale customer service bot. It receives a user message and a conversation identifier, runs it through a multi-node state machine, and returns a formatted response.

**What it does:**
- Maintains full conversation history per user via PostgreSQL checkpointing
- Classifies the user's intent before doing anything expensive
- Rewrites follow-up questions into standalone search queries
- Calls the existing RAG Query Service and evaluates the answer quality
- Retries with a different search strategy if the answer is poor
- Produces a clean, Bale-compatible response with source references

**What it does NOT do:**
- It does not talk to Bale directly (that is the Bale Gateway's job)
- It does not index or store documents (that is the Indexing Service's job)
- It does not implement RAG itself (that is the Query Service's job)

**Key design principle:** Every node is a pure function. It receives state, returns a partial state update. No node holds mutable global state. This makes the graph testable node by node.

---

## 2. Dependencies

```
langchain>=0.3.0
langchain-openai>=0.2.0
langgraph>=0.2.0
langgraph-checkpoint-postgres>=2.0.0
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
httpx>=0.27.0
asyncpg>=0.29.0
psycopg[binary,pool]>=3.2.0
pydantic>=2.9.0
pydantic-settings>=2.5.0
python-dotenv>=1.0.0
structlog>=24.4.0
tenacity>=9.0.0
```

---

## 3. Project Structure

```
services/langgraph/
├── Dockerfile
├── requirements.txt
├── migrations/
│   └── 001_init.sql
└── src/
    ├── main.py                   # FastAPI app entry point
    ├── config.py                 # Settings (pydantic-settings)
    ├── graph/
    │   ├── __init__.py
    │   ├── state.py              # AgentState TypedDict
    │   ├── graph.py              # Graph builder and compiler
    │   ├── nodes/
    │   │   ├── __init__.py
    │   │   ├── context.py        # load_context
    │   │   ├── classify.py       # classify_intent
    │   │   ├── reformulate.py    # reformulate_query
    │   │   ├── retrieve.py       # call_query_service
    │   │   ├── evaluate.py       # evaluate_answer
    │   │   ├── handlers.py       # greeting, complaint, oos, fallback
    │   │   ├── format.py         # format_response
    │   │   └── persist.py        # persist_and_checkpoint
    │   └── edges.py              # Conditional edge functions
    ├── prompts/
    │   ├── __init__.py
    │   ├── classify.py
    │   ├── reformulate.py
    │   ├── evaluate.py
    │   ├── handlers.py
    │   └── format.py
    ├── services/
    │   ├── __init__.py
    │   ├── query_service.py      # HTTP client for Query Service :8002
    │   └── db.py                 # PostgreSQL helpers
    └── models/
        ├── __init__.py
        └── api.py                # Pydantic request/response models
```

---

## 4. State Schema

**File: `src/graph/state.py`**

```python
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
```

---

## 5. Graph Construction

**File: `src/graph/graph.py`**

```python
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from .state import AgentState
from .nodes.context import load_context
from .nodes.classify import classify_intent
from .nodes.reformulate import reformulate_query
from .nodes.retrieve import call_query_service
from .nodes.evaluate import evaluate_answer
from .nodes.handlers import handle_greeting, handle_complaint, handle_out_of_scope, handle_fallback
from .nodes.format import format_response
from .nodes.persist import persist_and_checkpoint
from .edges import route_by_intent, route_by_quality


def build_graph() -> StateGraph:
    """
    Constructs the LangGraph state machine.
    Returns an uncompiled graph (compile separately with a checkpointer).
    """
    builder = StateGraph(AgentState)

    # ── Register all nodes ────────────────────────────────────────────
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

    # ── Entry point ───────────────────────────────────────────────────
    builder.set_entry_point("load_context")

    # ── Linear edges ─────────────────────────────────────────────────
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

    # ── Conditional edge: after quality evaluation ────────────────────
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
```

---

## 6. Node Implementations

### 6.1 `load_context`

**File: `src/graph/nodes/context.py`**

```python
import time
from langchain_core.messages import HumanMessage
from ..state import AgentState
from ...services.db import get_or_create_session, get_user_state, touch_session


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
```

---

### 6.2 `classify_intent`

**File: `src/graph/nodes/classify.py`**

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from ..state import AgentState
from ...prompts.classify import CLASSIFY_SYSTEM_PROMPT, build_classify_user_prompt
from ...config import settings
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
    valid = {"question", "follow_up", "greeting", "complaint", "out_of_scope"}
    if raw in valid:
        return raw
    # Fuzzy fallback
    if any(kw in raw for kw in ["question", "ask", "how", "what", "when", "where", "why"]):
        return "question"
    if any(kw in raw for kw in ["follow", "also", "more", "additionally"]):
        return "follow_up"
    if any(kw in raw for kw in ["hello", "hi", "hey", "thanks", "bye"]):
        return "greeting"
    if any(kw in raw for kw in ["complaint", "angry", "frustrated", "bad", "wrong", "issue"]):
        return "complaint"
    return "out_of_scope"
```

---

### 6.3 `reformulate_query`

**File: `src/graph/nodes/reformulate.py`**

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from ..state import AgentState
from ...prompts.reformulate import REFORMULATE_SYSTEM_PROMPT, build_reformulate_user_prompt
from ...config import settings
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
```

---

### 6.4 `call_query_service`

**File: `src/graph/nodes/retrieve.py`**

```python
import time
from ..state import AgentState
from ...services.query_service import QueryServiceClient
from ...config import settings
import logging

log = logging.getLogger(__name__)

_client = QueryServiceClient(base_url=settings.QUERY_SERVICE_URL)


async def call_query_service(state: AgentState) -> dict:
    """
    Calls the existing RAG Query Service at :8002 with the reformulated query.
    This node treats the Query Service as a black box tool.

    No changes to the Query Service are required.
    The node stores the answer and retrieved documents in state
    for the evaluator to inspect.
    """
    t0 = time.time()

    try:
        result = await _client.search(
            query=state["reformulated_query"],
            filters={},
        )
        latency_ms = round((time.time() - t0) * 1000)

        log.info("Query service responded", extra={
            "chat_id": state["chat_id"],
            "query": state["reformulated_query"],
            "answer_length": len(result.get("answer", "")),
            "doc_count": len(result.get("documents", [])),
            "latency_ms": latency_ms,
        })

        metadata = state.get("turn_metadata", {})
        metadata["rag_latency_ms"] = latency_ms
        metadata["doc_count"] = len(result.get("documents", []))

        return {
            "raw_rag_answer": result.get("answer", ""),
            "retrieved_docs": result.get("documents", []),
            "turn_metadata": metadata,
        }

    except Exception as e:
        log.error("Query service call failed", extra={
            "chat_id": state["chat_id"],
            "error": str(e),
        })
        return {
            "raw_rag_answer": "",
            "retrieved_docs": [],
            "answer_quality": "no_context",
            "quality_reason": f"Query service unreachable: {str(e)}",
        }
```

---

### 6.5 `evaluate_answer`

**File: `src/graph/nodes/evaluate.py`**

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from ..state import AgentState
from ...prompts.evaluate import EVALUATE_SYSTEM_PROMPT, build_evaluate_user_prompt
from ...config import settings
import json
import logging

log = logging.getLogger(__name__)


async def evaluate_answer(state: AgentState) -> dict:
    """
    Evaluates whether the answer from the Query Service is good enough to send
    to the user. This is the quality gate that drives the retry loop.

    Evaluation criteria:
    1. Relevance   — Does the answer address what the user actually asked?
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
```

---

### 6.6 `handle_greeting`

**File: `src/graph/nodes/handlers.py`** (all handler nodes live here)

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from ..state import AgentState
from ...prompts.handlers import (
    GREETING_SYSTEM_PROMPT,
    COMPLAINT_SYSTEM_PROMPT,
    OUT_OF_SCOPE_SYSTEM_PROMPT,
    build_greeting_prompt,
    build_complaint_prompt,
    build_out_of_scope_prompt,
)
from ...config import settings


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
```

---

### 6.7 `handle_complaint`

```python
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
```

---

### 6.8 `handle_out_of_scope`

```python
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
```

---

### 6.9 `handle_fallback`

```python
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
```

---

### 6.10 `format_response`

**File: `src/graph/nodes/format.py`**

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from ..state import AgentState
from ...prompts.format import FORMAT_SYSTEM_PROMPT, build_format_user_prompt
from ...config import settings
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
```

---

### 6.11 `persist_and_checkpoint`

**File: `src/graph/nodes/persist.py`**

```python
import time
from ..state import AgentState
from ...services.db import save_message, update_user_state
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
```

---

## 7. Conditional Edge Functions

**File: `src/graph/edges.py`**

```python
from .state import AgentState
from ..config import settings


def route_by_intent(state: AgentState) -> str:
    """
    Routes the graph after intent classification.

    Returns a key that maps to a node name in the conditional edge config
    defined in graph.py.
    """
    intent = state.get("intent", "out_of_scope")

    routing_map = {
        "question":     "question",
        "follow_up":    "follow_up",
        "greeting":     "greeting",
        "complaint":    "complaint",
        "out_of_scope": "out_of_scope",
    }

    return routing_map.get(intent, "out_of_scope")


def route_by_quality(state: AgentState) -> str:
    """
    Routes the graph after answer quality evaluation.

    Three possible outcomes:
    - "sufficient"  → go to format_response
    - "retry"       → go back to reformulate_query (with incremented retry_count and new strategy)
    - "give_up"     → go to handle_fallback

    The retry decision also updates retry_count and retry_strategy in state,
    because conditional edge functions CAN return updated state as a second
    return value in LangGraph >= 0.2.
    """
    quality = state.get("answer_quality", "insufficient")
    retry_count = state.get("retry_count", 0)
    max_retries = settings.MAX_RETRIES  # default: 2

    if quality == "sufficient":
        return "sufficient"

    if quality == "no_context":
        # No documents at all — retrying won't help
        return "give_up"

    # quality == "insufficient"
    if retry_count < max_retries:
        # Update retry state — LangGraph picks this up before re-running reformulate_query
        state["retry_count"] = retry_count + 1
        state["retry_strategy"] = _next_strategy(retry_count + 1)
        return "retry"

    return "give_up"


def _next_strategy(retry_count: int) -> str:
    strategies = {
        1: "broader",
        2: "rephrase",
    }
    return strategies.get(retry_count, "rephrase")
```

---

## 8. All Prompts

### 8.1 Intent Classification Prompt

**File: `src/prompts/classify.py`**

```python
CLASSIFY_SYSTEM_PROMPT = """
You are an intent classifier for a customer service chatbot.
The chatbot answers questions based on a set of uploaded company documents.

Classify the user's latest message into EXACTLY ONE of these intents:

- question     : The user is asking a factual question that likely has an answer in the documents.
- follow_up    : The user is continuing or refining a previous question from this conversation.
- greeting     : The user is saying hello, thank you, goodbye, or making small talk.
- complaint    : The user is expressing frustration, dissatisfaction, or reporting a problem.
- out_of_scope : The user is asking about something unrelated to the company or its documents.

Rules:
- Respond with ONLY the intent word. No punctuation, no explanation.
- When in doubt between question and follow_up, prefer follow_up if there is conversation history.
- When in doubt between question and out_of_scope, prefer question.
- Complaints that also contain a question should be classified as complaint.
""".strip()


def build_classify_user_prompt(raw_input: str, recent_history: str) -> str:
    history_section = (
        f"Conversation history (last few turns):\n{recent_history}\n\n"
        if recent_history and recent_history != "No previous messages."
        else "This is the start of the conversation.\n\n"
    )
    return f"{history_section}User's latest message:\n{raw_input}"
```

---

### 8.2 Query Reformulation Prompt

**File: `src/prompts/reformulate.py`**

```python
REFORMULATE_SYSTEM_PROMPT = """
You are a search query specialist for a document retrieval system.
Your job is to rewrite a user's question into the best possible standalone search query
that a document retrieval system can use to find relevant information.

The output will be sent directly to a BM25 + semantic search engine.
The engine searches over company documents such as policies, manuals, and product specs.

General rules:
- Output ONLY the rewritten query. No explanation, no preamble, no punctuation at the end.
- The query must be self-contained and make sense without any conversation context.
- Keep the query concise (1-2 sentences maximum).
- Use keywords that are likely to appear in formal documents.
- Preserve all named entities: product names, policy names, amounts, dates.
- Do NOT add information that the user did not mention.

Strategy-specific rules (follow the active strategy):

ORIGINAL strategy:
  - Make the question clear and standalone.
  - Resolve pronouns ("it", "that", "this") using conversation context.
  - Keep the user's original intent intact.

BROADER strategy:
  - Remove very specific terms (exact dates, specific product codes, names).
  - Ask about the general concept or category instead.
  - Example: "How long is the warranty on SKU-4821 laptops?" → "laptop warranty period"

REPHRASE strategy:
  - Use completely different vocabulary and sentence structure.
  - Try synonyms for all key terms.
  - Example: "What is the return policy?" → "How can I send back a purchase I want to refund?"
""".strip()


def build_reformulate_user_prompt(
    raw_input: str,
    recent_history: str,
    retry_strategy: str,
    previous_query: str,
    previous_answer: str,
    quality_reason: str,
) -> str:
    parts = []

    if recent_history:
        parts.append(f"Conversation history:\n{recent_history}")

    parts.append(f"User's latest message:\n{raw_input}")

    parts.append(f"Active strategy: {retry_strategy.upper()}")

    if retry_strategy != "original" and previous_query:
        parts.append(f"Previous query attempt (did not work well):\n{previous_query}")

    if quality_reason:
        parts.append(f"Why the previous attempt failed:\n{quality_reason}")

    parts.append("Rewritten query:")

    return "\n\n".join(parts)
```

---

### 8.3 Answer Evaluation Prompt

**File: `src/prompts/evaluate.py`**

```python
EVALUATE_SYSTEM_PROMPT = """
You are a quality evaluator for a document-based question answering system.
You will receive:
- The user's original question
- The search query that was used
- The answer generated by the system
- Excerpts from the documents that were retrieved

Your job is to judge whether the answer is good enough to send to a customer.

Evaluate on three criteria:
1. Relevance     — Does the answer actually address what the user asked?
2. Completeness  — Does the answer contain enough information to be useful?
3. Groundedness  — Is the answer supported by the document excerpts?
                   (An answer that contradicts or ignores the documents is NOT grounded.)

Output ONLY a JSON object in this exact format:
{
  "quality": "sufficient" | "insufficient" | "no_context",
  "reason": "one short sentence explaining the judgment"
}

Quality definitions:
- "sufficient"   : All three criteria are met. Safe to send to the customer.
- "insufficient" : One or more criteria failed but there IS relevant content in the docs.
                   A better search query might fix this.
- "no_context"   : The retrieved documents contain no information relevant to the question.
                   Retrying with a different query will not help.

Rules:
- If the answer says "I don't know" or "not found in documents", use "no_context".
- If the answer is partially relevant but missing key details, use "insufficient".
- A short but accurate answer can be "sufficient".
- Do not output anything except the JSON object.
""".strip()


def build_evaluate_user_prompt(
    original_question: str,
    reformulated_query: str,
    answer: str,
    doc_excerpts: str,
) -> str:
    return f"""Original question: {original_question}

Search query used: {reformulated_query}

Answer generated:
{answer}

Retrieved document excerpts:
{doc_excerpts}"""
```

---

### 8.4 Greeting Response Prompt

**File: `src/prompts/handlers.py`**

```python
GREETING_SYSTEM_PROMPT = """
You are a friendly customer service assistant for a company.
You are responding to a greeting or casual message from a customer.

Rules:
- Be warm, brief, and helpful.
- Do NOT make up information about the company.
- Invite the customer to ask their question.
- Maximum 2 sentences.
- Do not use emoji.
""".strip()


def build_greeting_prompt(raw_input: str, user_id: str) -> str:
    return f"Customer message: {raw_input}"
```

---

### 8.5 Complaint Response Prompt

```python
COMPLAINT_SYSTEM_PROMPT = """
You are a customer service assistant responding to a frustrated or unhappy customer.

Rules:
- Acknowledge their frustration sincerely but briefly (one sentence).
- If their message contains a question, offer to look into it using the company documents.
- If it is pure frustration with no clear question, apologise and direct them to human support.
- Do NOT make promises you cannot keep (refunds, replacements, escalations).
- Do NOT make up information.
- Keep the response under 3 sentences.
- Do not use emoji.
""".strip()


def build_complaint_prompt(raw_input: str) -> str:
    return f"Customer message: {raw_input}"
```

---

### 8.6 Out-of-Scope Response Prompt

```python
OUT_OF_SCOPE_SYSTEM_PROMPT = """
You are a customer service assistant that only answers questions based on
company documents (policies, manuals, product information).

The customer has asked something outside your scope.

Rules:
- Politely explain that you can only answer questions related to the company's products and policies.
- Do NOT answer the out-of-scope question.
- Invite them to ask a relevant question.
- Maximum 2 sentences.
- Do not use emoji.
""".strip()


def build_out_of_scope_prompt(raw_input: str) -> str:
    return f"Customer message: {raw_input}"
```

---

### 8.7 Final Answer Formatting Prompt

**File: `src/prompts/format.py`**

```python
FORMAT_SYSTEM_PROMPT = """
You are a customer service assistant writing a final response to a customer.
You will be given a raw answer from a document retrieval system and your job
is to rewrite it as a clean, natural, helpful customer service response.

Rules:
- Write in second person ("you", "your"), not third person.
- Be conversational but professional. No jargon.
- Present information clearly. Use a short list if there are 3+ steps or items.
- Do NOT add information that was not in the raw answer.
- Do NOT say "according to the documents" or "based on retrieved context" — just state the facts.
- Do NOT include the source references in your response — those will be appended separately.
- If the answer mentions a condition ("if", "unless", "depending on"), preserve it — it matters.
- If the raw answer is already clean and short, you may return it with only minor edits.
- Maximum response length: 350 words.
""".strip()


def build_format_user_prompt(
    original_question: str,
    raw_answer: str,
    source_refs: str,
    quality_reason: str,
    retry_count: int,
) -> str:
    note = ""
    if retry_count > 0:
        note = (
            f"\n\nNote: This answer was found after {retry_count} search retry(ies). "
            "The answer may be partially complete — be careful not to overstate certainty."
        )

    return f"""Customer's question: {original_question}

Raw answer from retrieval system:
{raw_answer}{note}

Write the final customer-facing response:"""
```

---

## 9. Query Service Client

**File: `src/services/query_service.py`**

```python
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging

log = logging.getLogger(__name__)


class QueryServiceClient:
    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    async def search(self, query: str, filters: dict = None) -> dict:
        """
        Calls POST /search on the existing Query Service.
        Returns the parsed JSON response.
        Retries up to 3 times on network errors with exponential backoff.
        """
        payload = {
            "query": query,
            "filters": filters or {},
        }

        log.debug("Calling query service", extra={"query": query[:80]})

        response = await self._client.post("/search", json=payload)
        response.raise_for_status()

        return response.json()

    async def health(self) -> bool:
        try:
            response = await self._client.get("/health", timeout=5.0)
            return response.status_code == 200
        except Exception:
            return False

    async def aclose(self):
        await self._client.aclose()
```

---

## 10. Database Layer

**File: `src/services/db.py`**

```python
import uuid
import json
from datetime import datetime, timezone
from typing import Optional, List, Dict, Any
import asyncpg
from ..config import settings

_pool: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=settings.POSTGRES_DSN,
            min_size=2,
            max_size=10,
        )
    return _pool


async def get_or_create_session(user_id: str, chat_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM sessions WHERE chat_id = $1", chat_id
        )
        if row:
            return dict(row)
        new_id = uuid.uuid4()
        await conn.execute(
            """
            INSERT INTO sessions (id, user_id, chat_id, started_at, last_active)
            VALUES ($1, $2, $3, NOW(), NOW())
            ON CONFLICT (chat_id) DO NOTHING
            """,
            new_id, user_id, chat_id,
        )
        row = await conn.fetchrow("SELECT * FROM sessions WHERE chat_id = $1", chat_id)
        return dict(row)


async def touch_session(chat_id: str):
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "UPDATE sessions SET last_active = NOW() WHERE chat_id = $1",
            chat_id,
        )


async def get_user_state(user_id: str) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM user_state WHERE user_id = $1", user_id
        )
        if row:
            return dict(row)
        await conn.execute(
            """
            INSERT INTO user_state (user_id, total_queries, last_seen)
            VALUES ($1, 0, NOW())
            ON CONFLICT (user_id) DO NOTHING
            """,
            user_id,
        )
        return {"user_id": user_id, "total_queries": 0, "current_topic": None}


async def save_message(
    session_id: str,
    role: str,
    raw_content: str,
    reformulated_query: Optional[str] = None,
    retrieved_docs: Optional[List[Dict]] = None,
    answer_quality: Optional[str] = None,
    retry_count: int = 0,
    response_type: Optional[str] = None,
):
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO messages (
                id, session_id, role, raw_content,
                reformulated_query, retrieved_docs,
                answer_quality, retry_count, response_type, created_at
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,NOW())
            """,
            uuid.uuid4(),
            uuid.UUID(str(session_id)) if session_id else None,
            role,
            raw_content,
            reformulated_query,
            json.dumps(retrieved_docs) if retrieved_docs else None,
            answer_quality,
            retry_count,
            response_type,
        )


async def update_user_state(
    user_id: str,
    current_topic: Optional[str] = None,
    increment_queries: bool = False,
):
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO user_state (user_id, current_topic, total_queries, last_seen)
            VALUES ($1, $2, $3::int, NOW())
            ON CONFLICT (user_id) DO UPDATE SET
                current_topic = EXCLUDED.current_topic,
                total_queries = user_state.total_queries + $3::int,
                last_seen = NOW()
            """,
            user_id,
            current_topic,
            1 if increment_queries else 0,
        )
```

---

## 11. FastAPI Application

**File: `src/main.py`**

```python
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from langchain_core.messages import HumanMessage

from .config import settings
from .graph.graph import compile_graph
from .services.db import get_pool
from .services.query_service import QueryServiceClient
from .models.api import ChatRequest, ChatResponse, HealthResponse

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
```

**File: `src/models/api.py`**

```python
from pydantic import BaseModel
from typing import Optional


class ChatRequest(BaseModel):
    user_id: str
    chat_id: str
    message: str


class ChatResponse(BaseModel):
    response: str
    response_type: str
    retry_count: int
    intent: str


class HealthResponse(BaseModel):
    status: str
    graph_ready: bool
    version: str
```

---

## 12. Configuration

**File: `src/config.py`**

```python
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # PostgreSQL
    POSTGRES_DSN: str = Field(..., env="POSTGRES_DSN")

    # OpenAI
    OPENAI_API_KEY: str = Field(..., env="OPENAI_API_KEY")
    OPENAI_MODEL: str = Field("gpt-4o-mini", env="OPENAI_MODEL")
    CLASSIFIER_MODEL: str = Field("gpt-4o-mini", env="CLASSIFIER_MODEL")

    # Query Service
    QUERY_SERVICE_URL: str = Field("http://query-service:8002", env="QUERY_SERVICE_URL")

    # Retry settings
    MAX_RETRIES: int = Field(2, env="MAX_RETRIES")

    # Logging
    LOG_LEVEL: str = Field("INFO", env="LOG_LEVEL")

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
```

---

## 13. Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8004

HEALTHCHECK --interval=10s --timeout=5s --retries=18 --start-period=30s \
  CMD curl -f http://localhost:8004/health || exit 1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8004", "--workers", "1"]
```

---

## 14. Requirements

```
langchain>=0.3.0
langchain-openai>=0.2.0
langgraph>=0.2.0
langgraph-checkpoint-postgres>=2.0.0
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
httpx>=0.27.0
asyncpg>=0.29.0
psycopg[binary,pool]>=3.2.0
pydantic>=2.9.0
pydantic-settings>=2.5.0
python-dotenv>=1.0.0
structlog>=24.4.0
tenacity>=9.0.0
```

---

## 15. Error Handling Strategy

### At the node level
Every node wraps its LLM call in a try/except. On failure:
- Classification failures default to `"question"` (least harmful)
- Reformulation failures fall back to the raw user input
- Query Service failures set `answer_quality = "no_context"` immediately
- Evaluation failures default to `"insufficient"` (conservative)
- Formatting failures return the raw RAG answer unformatted

### At the graph level
The FastAPI `/chat` endpoint catches any unhandled exception and returns HTTP 500 to the Bale Gateway. The Gateway then sends a generic "something went wrong" message to the user.

### At the client level (Bale Gateway)
If the LangGraph service returns 503 (starting up) or 500, the Gateway:
- Waits 2 seconds and retries once
- If still failing, sends: *"I'm having technical difficulties. Please try again in a moment."*

### Network errors (Query Service unreachable)
The `QueryServiceClient` uses `tenacity` to retry 3 times with exponential backoff before raising. If the Query Service is genuinely down, the node sets `answer_quality = "no_context"` and the graph routes to `handle_fallback`.

---

## 16. Logging Strategy

All nodes log to the standard Python logger using structured extra fields so logs can be parsed by a log aggregator (e.g. Datadog, Loki).

**Standard log fields per turn:**

| Field | Source |
|---|---|
| `chat_id` | All nodes |
| `user_id` | load_context |
| `intent` | classify_intent |
| `reformulated_query` | reformulate_query |
| `retry_count` | evaluate_answer, persist |
| `retry_strategy` | reformulate_query |
| `answer_quality` | evaluate_answer |
| `response_type` | persist |
| `rag_latency_ms` | call_query_service |
| `turn_duration_ms` | persist |

**Metrics to track from logs (for tuning):**
- Fallback rate: `response_type == "fallback"` / total turns
- Retry rate: `retry_count > 0` / total turns
- `no_context` rate: `answer_quality == "no_context"` / total turns
- Average `rag_latency_ms`
- Intent distribution: count per intent value

---

## 17. Prompt Tuning Guide

### How to identify problems

Check the `messages` table:

```sql
-- Most common failure modes
SELECT answer_quality, quality_reason, COUNT(*)
FROM messages
WHERE role = 'user' AND answer_quality IS NOT NULL
GROUP BY answer_quality, quality_reason
ORDER BY COUNT(*) DESC
LIMIT 20;

-- Questions that triggered retries
SELECT raw_content, reformulated_query, retry_count, answer_quality
FROM messages
WHERE retry_count > 0
ORDER BY created_at DESC
LIMIT 50;

-- Fallback rate over time
SELECT DATE(created_at), COUNT(*) FILTER (WHERE response_type = 'fallback') AS fallbacks,
       COUNT(*) FILTER (WHERE role = 'user') AS total
FROM messages
GROUP BY DATE(created_at)
ORDER BY 1 DESC;
```

### Tuning the classification prompt

If questions are being classified as `out_of_scope`:
- Add domain-specific keywords to the system prompt
- Add few-shot examples in the user prompt

```python
# Add examples to build_classify_user_prompt:
examples = """
Examples:
User: "What is the warranty period?" → question
User: "And for laptops?" → follow_up
User: "Hi there!" → greeting
User: "This is terrible service" → complaint
User: "What is the capital of France?" → out_of_scope
"""
```

### Tuning the reformulation prompt

If the reformulated query is too generic:
- Add the document domain to the system prompt: *"The documents are about [company]'s products and policies."*
- Add negative examples: *"Do NOT add assumptions. If the user said 'laptop', do not broaden to 'device'."*

### Tuning the evaluation prompt

If the evaluator is too strict (too many `insufficient`):
- Relax the completeness criterion: *"A brief answer is sufficient if it directly answers the question."*

If the evaluator is too lenient (bad answers reach the user):
- Tighten groundedness: *"If the answer contains any claim not present in the excerpts, return insufficient."*

### Tuning the formatting prompt

If responses are too long:
- Add a hard word limit to the system prompt
- Instruct the LLM to prefer bullet points over prose for multi-step answers

If responses are too robotic:
- Increase temperature from 0.3 to 0.5
- Add persona instructions: *"You work for [Company]. Be helpful and human."*