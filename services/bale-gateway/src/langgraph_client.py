import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging

log = logging.getLogger(__name__)


class LangGraphClient:
    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip('/')
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
            proxy=None,
            trust_env=False,
        )

    @retry(
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=3),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    async def chat(self, user_id: str, chat_id: str, message: str) -> dict:
        """Send message to LangGraph service and get response."""
        payload = {
            "user_id": user_id,
            "chat_id": chat_id,
            "message": message,
        }
        log.info("Calling LangGraph service", extra={"chat_id": chat_id})
        response = await self._client.post("/chat", json=payload)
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
