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
