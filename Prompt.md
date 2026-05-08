# LangGraph + Bale Chatbot Service — Comprehensive Design Plan

> Extension to the existing RAG chatbot architecture, adding a Bale messenger customer service bot powered by LangChain, LangGraph, and the existing Query Service.

---

## Table of Contents

1. [Architecture Decision](#1-architecture-decision)
2. [New Services Overview](#2-new-services-overview)
3. [LangGraph State Machine](#3-langgraph-state-machine)
4. [LangGraph State Schema](#4-langgraph-state-schema)
5. [Node Explanations](#5-node-explanations)
6. [Retry Strategy](#6-retry-strategy)
7. [Database Schema (PostgreSQL)](#7-database-schema-postgresql)
8. [Bale API Integration](#8-bale-api-integration)
9. [Docker Compose Additions](#9-docker-compose-additions)
10. [Environment Variables](#10-environment-variables)
11. [Project Structure](#11-project-structure)
12. [Implementation Order](#12-implementation-order)

---

## 1. Architecture Decision

### Should LangGraph call the Query Service or OpenSearch directly?

**Recommendation: Keep calling the existing Query Service — treat it as a tool.**

| Approach | Pros | Cons |
|---|---|---|
| **Call Query Service** `:8002` | No duplication, reuses Haystack pipeline, clear separation of concerns | One extra HTTP hop |
| **Direct OpenSearch** | Slightly faster, more control | Duplicates BM25 + embedding + OpenAI logic, couples LangGraph to OpenSearch internals |

LangGraph works best when retrieval is a *tool call* — a black box it can invoke with a refined query. The Query Service is exactly that. Re-implementing the pipeline inside LangGraph would be wasteful.

**Exception — optional direct OpenSearch use:**
- Metadata-only pre-flight checks ("does any document even mention X?")
- Filtering documents by customer/user tags before calling the full pipeline

---

## 2. New Services Overview

Two new services and one new database are added. All existing services remain unchanged.

```
┌─────────────────────────────────────────────────────────────┐
│                     NGINX Proxy :8080                        │
│  /api/bale* → Bale Gateway :8003                            │
└────────────────────────┬────────────────────────────────────┘
                         │
            ┌────────────▼─────────────┐
            │   Bale Gateway :8003     │  ← NEW
            │   (FastAPI, thin layer)  │
            │   Receives Bale webhooks │
            │   Sends via Bale API     │
            └────────────┬─────────────┘
                         │
            ┌────────────▼─────────────┐
            │  LangGraph Service :8004 │  ← NEW
            │  (FastAPI + LangGraph)   │
            │  Orchestrates all logic  │
            └────┬──────────────┬──────┘
                 │              │
    ┌────────────▼──┐   ┌───────▼──────────┐
    │  PostgreSQL   │   │  Query Svc :8002  │
    │  :5432  ← NEW │   │  (existing, RAG)  │
    │  History,     │   │  BM25 + OpenAI    │
    │  state, ckpt  │   └───────────────────┘
    └───────────────┘
```

### Service 1 — Bale Gateway `:8003`

**Role:** Protocol translation only. No business logic.

- Receives Bale webhook `POST` events
- Validates Bale token/signature
- Extracts `user_id`, `chat_id`, `text` from the payload
- Forwards to LangGraph service via internal HTTP
- Sends formatted response back via `tapi.bale.ai` Bot API
- Handles Bale-specific constraints: MarkdownV2 escaping, 4096-char message limit

**Endpoints:**
```
POST /webhook/bale     ← Bale calls this
GET  /health
```

### Service 2 — LangGraph Orchestration `:8004`

**Role:** The intelligence layer. Manages conversation state, orchestrates RAG, enforces quality.

- LangGraph state machine (see section 3)
- LangChain for all LLM calls (reformulation, classification, evaluation)
- PostgreSQL checkpointer for persistent conversation history
- Calls Query Service for RAG
- Returns structured JSON response to Bale Gateway

**Endpoints:**
```
POST /chat             ← Called by Bale Gateway
GET  /history/{chat_id}
GET  /health
```

### Database — PostgreSQL `:5432`

- Conversation sessions and message history
- User state (topic, preferences, query count)
- LangGraph checkpoint tables (managed automatically by `PostgresSaver`)

---

## 3. LangGraph State Machine

```
Bale message received
        │
        ▼
┌─────────────────────────────┐
│   Load conversation context │  ← PostgreSQL (history, user state, session)
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│      Classify intent        │  ← LLM fast call
│  question · greeting ·      │
│  complaint · out-of-scope   │
└──────────────┬──────────────┘
               │                    ╔══════════════════════╗
               │ (greeting / OOB)──▶║   Direct reply node  ║
               │                    ╚══════════════════════╝
               │ (question / follow-up)
               ▼
┌─────────────────────────────┐
│      Reformulate query      │  ← Rewrites as standalone question using history
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│    Call Query Service       │  ← POST /search on :8002 → answer + docs
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐     ┌──────────────────────────┐
│   Evaluate answer quality   │────▶│ retry < 2: back to       │
│  Relevant? Complete?        │     │ Reformulate (new strategy)│
│  Grounded in docs?          │     └──────────────────────────┘
└──────────────┬──────────────┘
               │                    ╔══════════════════════╗
               │ (retry ≥ 2) ──────▶║   Fallback response  ║
               │                    ╚══════════════════════╝
               │ (sufficient)
               ▼
┌─────────────────────────────┐
│      Format response        │  ← Markdown, sources, Bale length limits
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│   Persist & checkpoint      │  ← Messages, state, LangGraph checkpoint
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│   Send via Bale API         │
└─────────────────────────────┘
```

---

## 4. LangGraph State Schema

```python
from typing import TypedDict, Annotated, List, Optional
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    # Conversation identity
    user_id: str
    chat_id: str
    messages: Annotated[List[BaseMessage], operator.add]  # auto-appended each turn

    # Current turn
    raw_input: str
    intent: str              # "question" | "greeting" | "complaint" | "out_of_scope" | "follow_up"
    reformulated_query: str  # cleaned, standalone version of the question

    # RAG output
    retrieved_docs: List[dict]
    raw_rag_answer: str
    answer_quality: str      # "sufficient" | "insufficient" | "no_context"

    # Retry control
    retry_count: int
    retry_strategy: str      # "broader" | "narrower" | "rephrase" — changes per attempt

    # Output
    final_response: str
    response_type: str       # "answer" | "clarification" | "fallback" | "greeting"
```

---

## 5. Node Explanations

### `load_context`
Uses the LangGraph `PostgresSaver` checkpointer. The `thread_id` is the Bale `chat_id`, so every user's history is isolated automatically. No manual SQL queries — LangGraph handles hydration.

### `classify_intent`
A fast LLM call (GPT-3.5 or a small model) with a strict classification prompt. Returns one of:

| Intent | Description | Next node |
|---|---|---|
| `question` | Direct factual question about the documents | `reformulate_query` |
| `follow_up` | Refers to previous turn ("what about...", "and also...") | `reformulate_query` |
| `greeting` | Hello, thanks, bye | `handle_greeting` |
| `complaint` | Frustration, negative sentiment | `handle_complaint` |
| `out_of_scope` | Unrelated to the uploaded documents | `handle_fallback` |

### `reformulate_query`
One of the most critical nodes. Takes the raw user message + last N conversation turns and asks the LLM to rewrite it as a self-contained question that a search engine can answer without any conversation context.

**Example:**
```
Turn 1 — User: "what is the warranty period?"
Turn 2 — User: "what about for laptops?"

Reformulated: "What is the warranty period for laptops?"
```

Without this step, follow-up messages fail retrieval because the keywords are missing or ambiguous.

### `call_query_service`
Simple HTTP POST to the existing `/search` endpoint. LangGraph treats the Query Service as a tool — no changes needed to the Query Service itself.

```python
async def call_query_service(state: AgentState) -> AgentState:
    response = await httpx.post(
        f"{QUERY_SERVICE_URL}/search",
        json={"query": state["reformulated_query"], "filters": {}}
    )
    data = response.json()
    return {
        **state,
        "raw_rag_answer": data["answer"],
        "retrieved_docs": data["documents"],
    }
```

### `evaluate_answer`
The quality gate. Checks three criteria:

1. **Relevance** — Does the answer address what the user asked?
2. **Completeness** — Is there enough information to be useful?
3. **Groundedness** — Is the answer supported by the retrieved documents?

Returns `sufficient`, `insufficient`, or `no_context` (no relevant documents found at all).

### Retry loop
If `insufficient` and `retry_count < 2`, the graph loops back to `reformulate_query` with a different `retry_strategy`. After 2 retries, the `handle_fallback` node responds: *"I couldn't find a reliable answer in the available documents. Please rephrase your question or contact support."*

### `format_response`
Prepares the final message for Bale:
- Escapes special characters for Bale MarkdownV2
- Truncates to 4096 characters if needed
- Appends source document references (filename, page if available)
- Adds a confidence indicator if answer quality was borderline

### `persist_and_checkpoint`
Saves the full turn to the `messages` table. The LangGraph checkpointer also snapshots the state automatically, enabling conversation resumption after restarts.

---

## 6. Retry Strategy

```python
RETRY_STRATEGIES = {
    0: "original",   # First attempt — use reformulated query as-is
    1: "broader",    # Drop specific terms, ask about the general concept
    2: "rephrase",   # Completely different phrasing of the same intent
}
```

The reformulation prompt changes based on `retry_strategy`:

```
System: You are rewriting a question for document retrieval.

Strategy: {retry_strategy}

- "original": Create a clear, standalone question from the conversation.
- "broader": Remove specific names, dates, or product codes.
  Ask about the general concept instead.
- "rephrase": Express the same intent in a completely different way.
  Use different vocabulary and sentence structure.

Previous query attempt: {reformulated_query}
User's original message: {raw_input}
Conversation history: {last_3_turns}

Output only the rewritten question, nothing else.
```

---

## 7. Database Schema (PostgreSQL)

```sql
-- Sessions: one per Bale chat thread
CREATE TABLE sessions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     VARCHAR(100) NOT NULL,
    chat_id     VARCHAR(100) NOT NULL UNIQUE,
    started_at  TIMESTAMPTZ DEFAULT NOW(),
    last_active TIMESTAMPTZ DEFAULT NOW(),
    metadata    JSONB DEFAULT '{}'
);

-- Full message audit trail
CREATE TABLE messages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id          UUID REFERENCES sessions(id) ON DELETE CASCADE,
    role                VARCHAR(20) NOT NULL,   -- 'user' | 'assistant'
    raw_content         TEXT NOT NULL,
    reformulated_query  TEXT,
    retrieved_docs      JSONB,
    answer_quality      VARCHAR(20),            -- 'sufficient' | 'insufficient' | 'no_context'
    retry_count         INT DEFAULT 0,
    response_type       VARCHAR(30),            -- 'answer' | 'fallback' | 'greeting' | 'clarification'
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

-- Persistent user state across sessions
CREATE TABLE user_state (
    user_id         VARCHAR(100) PRIMARY KEY,
    current_topic   TEXT,
    preferences     JSONB DEFAULT '{}',
    total_queries   INT DEFAULT 0,
    last_seen       TIMESTAMPTZ
);

-- Indexes
CREATE INDEX idx_messages_session_id ON messages(session_id);
CREATE INDEX idx_messages_created_at ON messages(created_at);
CREATE INDEX idx_sessions_chat_id    ON sessions(chat_id);

-- Note: LangGraph checkpoint tables are created automatically by PostgresSaver:
--   checkpoints, checkpoint_writes, checkpoint_blobs
-- Do not manage these manually.
```

---

## 8. Bale API Integration

Bale's Bot API is similar to Telegram's.

### Receiving messages (webhook)

Bale sends a `POST` to your configured webhook URL:

```json
{
  "update_id": 123456,
  "message": {
    "message_id": 789,
    "from": {
      "id": 1001,
      "first_name": "Ali",
      "username": "ali_user"
    },
    "chat": {
      "id": 1001,
      "type": "private"
    },
    "text": "what is the return policy?"
  }
}
```

### Sending responses

```http
POST https://tapi.bale.ai/bot{BALE_TOKEN}/sendMessage
Content-Type: application/json

{
  "chat_id": 1001,
  "text": "According to the uploaded documents, the return policy...\n\n_Source: policy\\_document.pdf_",
  "parse_mode": "MarkdownV2"
}
```

### Bale Gateway service — key responsibilities

```python
@app.post("/webhook/bale")
async def bale_webhook(request: Request):
    payload = await request.json()

    # Extract fields
    message = payload.get("message", {})
    chat_id = str(message["chat"]["id"])
    user_id = str(message["from"]["id"])
    text = message.get("text", "")

    # Send typing indicator (optional UX improvement)
    await send_chat_action(chat_id, "typing")

    # Forward to LangGraph service
    result = await langgraph_client.post("/chat", json={
        "user_id": user_id,
        "chat_id": chat_id,
        "message": text,
    })

    # Send response back to Bale
    await send_message(chat_id, result["response"])
    return {"ok": True}
```

### MarkdownV2 escaping

Bale MarkdownV2 requires escaping: `. ! - ( ) [ ] { } # + = | > ~`

```python
import re

def escape_markdown_v2(text: str) -> str:
    special_chars = r'[\_\*\[\]\(\)\~\`\>\#\+\-\=\|\{\}\.\!]'
    return re.sub(special_chars, lambda m: f'\\{m.group()}', text)
```

---

## 9. Docker Compose Additions

Add the following to your existing `docker-compose.yml`. All existing services remain unchanged.

```yaml
services:

  # ─── NEW: PostgreSQL ───────────────────────────────────────────
  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_USER: langgraph
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: chatbot
    ports:
      - "5432:5432"
    volumes:
      - postgres-data:/var/lib/postgresql/data
      - ./services/langgraph/migrations:/docker-entrypoint-initdb.d
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U langgraph -d chatbot"]
      interval: 10s
      timeout: 5s
      retries: 5
      start_period: 10s

  # ─── NEW: Bale Gateway ─────────────────────────────────────────
  bale-gateway:
    build:
      context: ./services/bale-gateway
      dockerfile: Dockerfile
    ports:
      - "8003:8003"
    environment:
      BALE_TOKEN: ${BALE_TOKEN}
      BALE_API_URL: https://tapi.bale.ai
      LANGGRAPH_SERVICE_URL: http://langgraph-service:8004
      LOG_LEVEL: ${LOG_LEVEL:-INFO}
    depends_on:
      langgraph-service:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8003/health"]
      interval: 10s
      timeout: 5s
      retries: 10
      start_period: 15s

  # ─── NEW: LangGraph Orchestration ─────────────────────────────
  langgraph-service:
    build:
      context: ./services/langgraph
      dockerfile: Dockerfile
    ports:
      - "8004:8004"
    environment:
      POSTGRES_DSN: postgresql://langgraph:${POSTGRES_PASSWORD}@postgres:5432/chatbot
      QUERY_SERVICE_URL: http://query-service:8002
      OPENAI_API_KEY: ${OPENAI_API_KEY}
      OPENAI_MODEL: gpt-4o-mini
      MAX_RETRIES: 2
      LOG_LEVEL: ${LOG_LEVEL:-INFO}
    depends_on:
      postgres:
        condition: service_healthy
      query-service:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8004/health"]
      interval: 10s
      timeout: 5s
      retries: 18
      start_period: 30s

volumes:
  postgres-data:
```

### NGINX routing addition

Add this block to your existing NGINX config:

```nginx
# Bale webhook routing
location /api/bale {
    proxy_pass http://bale-gateway:8003;
    proxy_set_header Host $host;
    proxy_set_header X-Real-IP $remote_addr;
}
```

---

## 10. Environment Variables

Add to your `.env` file:

```env
# ─── PostgreSQL ────────────────────────────────────────────────
POSTGRES_PASSWORD=<complex-password-required>

# ─── Bale Bot ──────────────────────────────────────────────────
BALE_TOKEN=<your-bale-bot-token>

# ─── LangGraph Service ─────────────────────────────────────────
OPENAI_MODEL=gpt-4o-mini        # model for reformulation, classification, evaluation
MAX_RETRIES=2                   # max RAG retry attempts before fallback
```

---

## 11. Project Structure

```
services/
├── bale-gateway/
│   ├── Dockerfile
│   ├── requirements.txt          # fastapi, httpx, python-dotenv
│   └── src/
│       ├── main.py               # FastAPI app, webhook endpoint
│       ├── bale_client.py        # Bale API calls (sendMessage, sendChatAction)
│       └── langgraph_client.py   # HTTP client for LangGraph service
│
└── langgraph/
    ├── Dockerfile
    ├── requirements.txt          # fastapi, langchain, langgraph,
    │                             # langchain-openai, langgraph-checkpoint-postgres
    ├── migrations/
    │   └── 001_init.sql          # sessions, messages, user_state tables
    └── src/
        ├── main.py               # FastAPI app, /chat endpoint
        ├── graph/
        │   ├── state.py          # AgentState TypedDict
        │   ├── nodes.py          # All node functions
        │   ├── edges.py          # Conditional edge functions
        │   └── graph.py          # Graph construction and compilation
        ├── services/
        │   ├── query_service.py  # HTTP client for Query Service :8002
        │   └── db.py             # PostgreSQL session helpers
        └── prompts/
            ├── classify.py       # Intent classification prompt
            ├── reformulate.py    # Query reformulation prompt
            └── evaluate.py       # Answer quality evaluation prompt
```

---

## 12. Implementation Order

### Phase 1 — Foundation (Days 1–2)
Set up PostgreSQL, run migrations, verify the `PostgresSaver` checkpointer connects and auto-creates its checkpoint tables. Build a minimal LangGraph graph: `load_context → format_response → save`. Validate that a conversation thread persists correctly across two separate HTTP calls.

### Phase 2 — RAG Integration (Days 3–4)
Add `classify_intent`, `reformulate_query`, and `call_query_service` nodes. Test with direct HTTP calls to `/chat` — no Bale involved yet. Verify the Query Service receives a well-formed reformulated query and returns a meaningful answer. Log `reformulated_query` vs `raw_input` side by side to tune the reformulation prompt.

### Phase 3 — Quality Loop (Days 5–6)
Add `evaluate_answer` with the retry logic. This is the hardest part to tune. Start with a simple heuristic evaluator (answer length > N characters AND contains document references) before building the full LLM grader. Add `retry_count` and `answer_quality` logging to your messages table so you can analyze failure patterns.

### Phase 4 — Bale Gateway (Day 7)
Wire up the Bale webhook. Register your webhook URL with the Bale Bot API:

```
POST https://tapi.bale.ai/bot{TOKEN}/setWebhook
{"url": "https://yourdomain.com/api/bale/webhook"}
```

Test end-to-end with a real Bale bot in a private chat. Validate the full flow: message in → LangGraph → Query Service → response → Bale.

### Phase 5 — Tuning (Ongoing)
- Adjust reformulation prompts based on real failed queries
- Tune the quality threshold (what counts as "sufficient")
- Add monitoring: track `answer_quality` distribution, average `retry_count`, fallback rate
- Consider caching: if the same reformulated query appears twice within a session, skip the Query Service call and return the cached answer

---

## Summary of Key Design Decisions

| Decision | Choice | Reason |
|---|---|---|
| LangGraph ↔ retrieval | Call existing Query Service | Avoids duplicating Haystack pipeline |
| Conversation persistence | PostgreSQL + `PostgresSaver` | LangGraph-native, free history management |
| Intent classification model | Small/fast model (GPT-3.5 / 4o-mini) | Low latency, binary classification task |
| Retry strategy | Max 2 retries with strategy shift | Balances quality vs. response time |
| Bale gateway | Separate thin service | Keeps protocol logic out of orchestration |
| State management | LangGraph `thread_id` = Bale `chat_id` | Automatic per-user isolation |