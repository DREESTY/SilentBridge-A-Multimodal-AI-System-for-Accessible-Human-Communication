"""Environment-driven settings. Every variable is prefixed ``SILENTBRIDGE_``."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SILENTBRIDGE_", env_file=BACKEND_DIR / ".env", extra="ignore"
    )

    environment: str = "development"
    log_level: str = "INFO"
    database_url: str = f"sqlite:///{(BACKEND_DIR / 'silentbridge.db').as_posix()}"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    models_dir: Path = BACKEND_DIR / "models"
    data_dir: Path = BACKEND_DIR.parent / "data"
    torch_threads: int = Field(default=2, ge=1, le=64)

    max_upload_mb: int = Field(default=40, ge=1, le=500)
    max_video_seconds: float = Field(default=20.0, gt=0)
    min_video_frames: int = Field(default=8, ge=1)
    max_audio_seconds: float = Field(default=60.0, gt=0)

    rate_limit_per_minute: int = Field(default=60, ge=1)
    stream_rate_limit_per_minute: int = Field(default=600, ge=1)
    trust_proxy_headers: bool = False

    whisper_model: str = "base"
    whisper_enabled: bool = True

    sign_model: str = "auto"
    lip_model: str = "auto"

    @field_validator("database_url")
    @classmethod
    def use_psycopg3(cls, value: str) -> str:
        """Hosting providers hand out postgres:// URLs; SQLAlchemy needs a driver name."""
        for prefix in ("postgres://", "postgresql://"):
            if value.startswith(prefix):
                return "postgresql+psycopg://" + value.removeprefix(prefix)
        return value

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
