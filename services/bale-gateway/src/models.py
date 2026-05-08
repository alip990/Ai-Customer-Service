from pydantic import BaseModel
from typing import Optional


class WebhookResponse(BaseModel):
    ok: bool
    message: Optional[str] = None
    bale_response: Optional[dict] = None