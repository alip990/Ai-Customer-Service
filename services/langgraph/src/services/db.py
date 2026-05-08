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
        return {"user_id": user_id, "total_queries": 0, "current_topic": None, "preferences": {}}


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
            uuid.UUID(session_id) if session_id else None,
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
