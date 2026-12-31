"""Settings for learning, read from the environment (see .env.example)."""
from urllib.parse import urlsplit

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from dsd_common.secrets import load_key_vault

load_key_vault()  # D52: secrets from Azure Key Vault when AZURE_KEYVAULT_URL is set, else .env


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"
    sim_seed: int = 42  # the simulator's seed (SIM_SEED), shown beside the curve
    log_level: str = "INFO"
    database_url: str = "postgresql+asyncpg://dsd:dsd@db:5432/dsd"
    redis_url: str = "redis://redis:6379/0"
    simulator_url: str = "http://simulator:8004"
    inventory_url: str = "http://inventory:8002"
    memory_url: str = "http://memory:8005"
    storefront_url: str = "http://storefront:8011"  # D72: the B2B agent's offers and what became of them; "" = off
    learning_enabled: bool = True
    # The orchestrator's guardrails, same env names: lessons only suggest discounts they would allow.
    # replay_best (default): credit the best allowed replayed arm. sell_through: the brief's alpha += 5 x sold.
    posterior_update: str = "replay_best"
    posterior_decay: float = 0.9  # old evidence x this on every update; 1.0 = never forget
    replay_from_decision: bool = True  # D45: replay each batch from its last markdown, not from opening
    max_cut: float = 0.5
    below_cost_within_hours: float = 6.0
    bus_enabled: bool = True  # internal: tests switch the Redis consumer off
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = ""
    azure_openai_chat_critic: str = "gpt-4o"
    azure_openai_chat_mini: str = "gpt-4.1-mini"  # the What-if page's question parser (D67)
    azure_openai_embed: str = "text-embedding-3-small"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @field_validator("azure_openai_endpoint")
    @classmethod
    def _resource_url(cls, v: str) -> str:
        """LangChain wants the bare resource URL; accept the portal's '.../openai/v1' form too."""
        u = urlsplit(v.strip())
        return f"{u.scheme}://{u.netloc}/" if u.scheme and u.netloc else v.strip()


settings = Settings()
