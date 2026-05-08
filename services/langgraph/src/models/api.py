from pydantic import BaseModel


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