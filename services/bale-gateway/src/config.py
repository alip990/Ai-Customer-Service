from pydantic_settings import BaseSettings
from pydantic import ConfigDict


class Settings(BaseSettings):
    # Bale Bot
    BALE_TOKEN: str
    BALE_API_URL: str = "https://tapi.bale.ai"

    # LangGraph Service
    LANGGRAPH_SERVICE_URL: str = "http://langgraph-service:8004"

    # Logging
    LOG_LEVEL: str = "INFO"

    model_config = ConfigDict(
        env_file=".env",
        case_sensitive=True
    )


settings = Settings()
