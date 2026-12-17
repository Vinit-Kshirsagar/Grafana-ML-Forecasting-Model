from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed settings; no credentials are hard-coded."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./state/intelligence.db"
    loki_url: str = "http://localhost:3100"
    prometheus_url: str = "http://localhost:9090"
    service_config: Path = Path("config/services.yaml")
    model_dir: Path = Path("models")
    state_dir: Path = Path("state")
    processing_interval_seconds: int = Field(default=60, ge=5)
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    worker_port: int = 8001

    def ensure_directories(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if self.database_url.startswith("sqlite:///"):
            database_path = Path(self.database_url.removeprefix("sqlite:///"))
            database_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
