-- Sessions: one per Bale chat thread
CREATE TABLE IF NOT EXISTS sessions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id     VARCHAR(100) NOT NULL,
    chat_id     VARCHAR(100) NOT NULL UNIQUE,
    started_at  TIMESTAMPTZ DEFAULT NOW(),
    last_active TIMESTAMPTZ DEFAULT NOW(),
    metadata    JSONB DEFAULT '{}'
);

-- Full message audit trail
CREATE TABLE IF NOT EXISTS messages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id          UUID REFERENCES sessions(id) ON DELETE CASCADE,
    role                VARCHAR(20) NOT NULL,
    raw_content         TEXT NOT NULL,
    reformulated_query  TEXT,
    retrieved_docs      JSONB,
    answer_quality      VARCHAR(20),
    retry_count         INT DEFAULT 0,
    response_type       VARCHAR(30),
    created_at          TIMESTAMPTZ DEFAULT NOW()
);

-- Persistent user state across sessions
CREATE TABLE IF NOT EXISTS user_state (
    user_id         VARCHAR(100) PRIMARY KEY,
    current_topic   TEXT,
    preferences     JSONB DEFAULT '{}',
    total_queries   INT DEFAULT 0,
    last_seen       TIMESTAMPTZ
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages(created_at);
CREATE INDEX IF NOT EXISTS idx_sessions_chat_id    ON sessions(chat_id);

-- Note: LangGraph checkpoint tables are created automatically by PostgresSaver:
--   checkpoints, checkpoint_writes, checkpoint_blobs
-- Do not manage these manually.