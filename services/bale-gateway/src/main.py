import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from config import settings
from bale_client import BaleClient
from langgraph_client import LangGraphClient
from utils import escape_markdown_v2, truncate_for_bale
from models import WebhookResponse

log = logging.getLogger(__name__)

# Clients — initialised at startup
_bale_client: Optional[BaleClient] = None
_langgraph_client: Optional[LangGraphClient] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bale_client, _langgraph_client

    log.info("Starting Bale Gateway...")

    # Initialise Bale client
    _bale_client = BaleClient(
        token=settings.BALE_TOKN,
        base_url=settings.BALE_API_URL,
    )
    log.info("Bale client ready")

    # Initialise LangGraph client
    _langgraph_client = LangGraphClient(settings.LANGGRAPH_SERVICE_URL)
    healthy = await _langgraph_client.health()
    if not healthy:
        log.warning("LangGraph service health check failed at startup — will retry on first call")

    yield

    # Cleanup
    if _bale_client:
        await _bale_client.aclose()
    if _langgraph_client:
        await _langgraph_client.aclose()
    log.info("Bale Gateway shut down")


app = FastAPI(
    title="Bale Gateway Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/webhook/bale")
async def bale_webhook(request: Request):
    """
    Main webhook endpoint. Receives messages from Bale and sends responses.
    """
    if _bale_client is None or _langgraph_client is None:
        raise HTTPException(status_code=503, detail="Service not ready")

    t0 = time.time()

    try:
        payload = await request.json()
    except Exception:
        log.error("Failed to parse webhook payload")
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    # Extract message fields
    message = payload.get("message", {})
    if not message:
        return JSONResponse(content={"ok": True, "message": "No message to process"})

    chat_id = str(message.get("chat", {}).get("id", ""))
    user_id = str(message.get("from", {}).get("id", ""))
    text = message.get("text", "").strip()

    if not chat_id or not user_id or not text:
        return JSONResponse(content={"ok": True, "message": "Missing required fields"})

    log.info("Webhook received", extra={
        "chat_id": chat_id,
        "user_id": user_id,
        "text_preview": text[:60],
    })

    # Send typing indicator
    try:
        await _bale_client.send_chat_action(chat_id, "typing")
    except Exception as e:
        log.warning("Failed to send typing indicator", extra={"error": str(e)})

    # Call LangGraph service with retry logic
    try:
        langgraph_response = await _langgraph_client.chat(
            user_id=user_id,
            chat_id=chat_id,
            message=text,
        )
        response_text = langgraph_response.get("response", "متأسفانه مشکلی پیش آمد.")
        intent = langgraph_response.get("intent", "")
    except Exception as e:
        log.error("LangGraph service failed", extra={"error": str(e)}, exc_info=True)
        # Retry once after 2 seconds
        try:
            import asyncio
            await asyncio.sleep(2)
            langgraph_response = await _langgraph_client.chat(
                user_id=user_id,
                chat_id=chat_id,
                message=text,
            )
            response_text = langgraph_response.get("response", "متأسفانه مشکلی پیش آمد.")
        except Exception as e2:
            log.error("LangGraph retry failed", extra={"error": str(e2)})
            response_text = "ببخشید، مشکلی پیش آمد. لطفاً چند لحظه دیگر دوباره تلاش کنید."

    # Format response for Bale
    formatted_response = escape_markdown_v2(response_text)
    formatted_response = truncate_for_bale(formatted_response)

    # Send response back to Bale
    try:
        result = await _bale_client.send_message(
            chat_id=chat_id,
            text=formatted_response,
            parse_mode="MarkdownV2"
        )

        duration_ms = round((time.time() - t0) * 1000)
        log.info("Webhook processed", extra={
            "chat_id": chat_id,
            "intent": intent,
            "duration_ms": duration_ms,
        })

        return JSONResponse(content={"ok": True, "bale_response": result})
    except Exception as e:
        log.error("Failed to send Bale message", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail="Failed to send message")


@app.get("/health")
async def health():
    langgraph_healthy = False
    if _langgraph_client:
        langgraph_healthy = await _langgraph_client.health()

    return {
        "status": "ok" if langgraph_healthy else "degraded",
        "langgraph_ready": langgraph_healthy,
        "version": "1.0.0",
    }
