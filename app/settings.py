"""Settings for learning, read from the environment (see .env.example)."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    database_url: str = "postgresql+asyncpg://dsd:dsd@db:5432/dsd"
    redis_url: str = "redis://redis:6379/0"
    simulator_url: str = "http://simulator:8004"
    inventory_url: str = "http://inventory:8002"
    memory_url: str = "http://memory:8005"
    learning_enabled: bool = True
    bus_enabled: bool = True  # internal: tests switch the Redis consumer off
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = ""
    azure_openai_chat_critic: str = "gpt-4o"
    azure_openai_embed: str = "text-embedding-3-small"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"


settings = Settings()
