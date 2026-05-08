from pydantic_settings import BaseSettings
from pydantic import Field, ConfigDict


class Settings(BaseSettings):
    # PostgreSQL
    POSTGRES_DSN: str

    # OpenAI
    OPENAI_API_KEY: str
    OPENAI_MODEL: str = "gpt-4o-mini"
    CLASSIFIER_MODEL: str = "gpt-4o-mini"

    # Query Service
    QUERY_SERVICE_URL: str = "http://query-service:8002"

    # Retry settings
    MAX_RETRIES: int = 2

    # Logging
    LOG_LEVEL: str = "INFO"

    model_config = ConfigDict(
        env_file=".env",
        case_sensitive=True
    )


settings = Settings()
