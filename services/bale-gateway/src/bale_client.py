import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import logging

log = logging.getLogger(__name__)


class BaleClient:
    def __init__(self, token: str, base_url: str = "https://tapi.bale.ai", timeout: float = 30.0):
        self.token = token
        self.base_url = base_url.rstrip('/')
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            proxy=None,
            trust_env=False,
        )

    def _build_url(self, endpoint: str) -> str:
        return f"/bot{self.token}/{endpoint}"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    async def send_message(self, chat_id: str, text: str, parse_mode: str = "MarkdownV2") -> dict:
        """Send a text message via Bale Bot API."""
        url = self._build_url("sendMessage")
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": parse_mode,
        }
        log.info("Sending message to Bale", extra={"chat_id": chat_id, "text_length": len(text)})
        response = await self._client.post(url, json=payload)
        response.raise_for_status()
        return response.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.ConnectError)),
        reraise=True,
    )
    async def send_chat_action(self, chat_id: str, action: str = "typing") -> dict:
        """Send chat action (typing, upload_photo, etc.)."""
        url = self._build_url("sendChatAction")
        payload = {
            "chat_id": chat_id,
            "action": action,
        }
        response = await self._client.post(url, json=payload)
        response.raise_for_status()
        return response.json()

    async def aclose(self):
        await self._client.aclose()
