#python
"""Application settings, loaded from environment variables / .env (never hard-coded)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="OMNI_",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ------------------------------------------------------

    app_name: str = "OmniAI"
    app_version: str = "0.1.0"

    environment: Literal[
        "development",
        "staging",
        "production"
    ] = "development"

    log_level: str = "INFO"

    # --- LLM --------------------------------------------------------------

    llm_provider: Literal["groq", "mock"] = "groq"

    groq_api_key: SecretStr | None = None

    # Main LLM: General conversations and complex reasoning
    llm_model: str = "openai/gpt-oss-120b"

    # Supervisor: Fast routing and agent classification
    supervisor_model: str = "openai/gpt-oss-20b"

    llm_temperature: float = Field(
        default=0.4,
        ge=0.0,
        le=2.0
    )

    max_output_tokens: int = Field(default=4096, ge=256, le=32768)

    reasoning_mode: Literal["concise", "balanced", "deep"] = "balanced"

    llm_timeout_s: float = 90.0
    llm_max_retries: int = 2

    # Vision model: Image understanding
    vision_model: str = "qwen/qwen3.8-27b"

    # Models available for runtime switching
    allowed_models: str = (
        "openai/gpt-oss-120b,"
        "openai/gpt-oss-20b,"
        "qwen/qwen3.8-27b"
    )

    # --- Speech -----------------------------------------------------------

    stt_provider: Literal["groq", "mock"] = "groq"

    whisper_model: str = "whisper-large-v3-turbo"

    tts_provider: Literal["edge", "mock"] = "edge"

    tts_voice: str = "en-US-AriaNeural"

    tts_max_chars: int = 3000

    # --- Generative AI (Image / Video / Audio / Doc creation) -------------

    image_gen_provider: Literal[
        "auto", "openai", "huggingface", "openai_compatible", "pollinations", "local"
    ] = "auto"

    image_gen_quality: Literal["standard", "hd", "4k"] = "4k"

    image_prompt_mode: Literal["exact", "balanced", "creative"] = "exact"

    image_verify_accuracy: bool = True

    image_max_attempts: int = Field(default=2, ge=1, le=3)

    image_min_accuracy_score: int = Field(default=7, ge=1, le=10)

    # Pollinations (gen.pollinations.ai when api key is set; public image.pollinations.ai fallback)
    pollinations_api_key: SecretStr | None = None
    pollinations_model: str = "black-forest-labs/flux.1-schnell"

    # OpenAI Images API (e.g. gpt-image-1.5 / gpt-image-1)
    openai_api_key: SecretStr | None = None
    openai_image_model: str = "gpt-image-1.5"

    # Hugging Face Inference Router (e.g. black-forest-labs/FLUX.1-schnell or FLUX.1-dev)
    hf_token: SecretStr | None = None
    hf_image_model: str = "black-forest-labs/FLUX.1-schnell"

    # Any OpenAI-compatible /images/generations endpoint (Together, fal, Fireworks, local SD)
    image_api_base: str | None = None
    image_api_key: SecretStr | None = None
    image_api_model: str | None = None

    image_gen_timeout_s: float = 90.0

    # --- Embeddings / RAG -------------------------------------------------

    embedding_provider: Literal[
        "auto",
        "hf",
        "hash"
    ] = "auto"

    embedding_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    chunk_size: int = 1200
    chunk_overlap: int = 200
    rag_top_k: int = 8

    # --- Context window & ChromaDB chat memory ----------------------------

    history_window: int = Field(default=50, ge=4, le=200)
    context_token_budget: int = Field(default=24000, ge=2000, le=128000)
    supervisor_history_turns: int = Field(default=10, ge=2, le=40)
    supervisor_turn_chars: int = Field(default=800, ge=100, le=4000)
    memory_top_k: int = Field(default=5, ge=0, le=20)
    enable_chat_memory: bool = True

    # --- Storage ----------------------------------------------------------

    database_url: str = "sqlite:///./data/omni.db"

    upload_dir: str = "./data/uploads"

    chroma_dir: str = "./data/chroma"

    # --- Upload limits (MB) -----------------------------------------------

    max_image_mb: int = 10
    max_audio_mb: int = 25
    max_video_mb: int = 100
    max_document_mb: int = 20

    max_video_seconds: int = 600

    video_max_frames: int = 8

    max_attachments_per_message: int = 6

    # --- Tools / MCP ------------------------------------------------------

    mcp_servers: str = ""

    mcp_auto_approve: str = ""

    max_tool_rounds: int = 3

    # --- Security ---------------------------------------------------------

    rate_limit_per_minute: int = 60

    api_keys: str = ""

    cors_origins: str = "http://localhost:5173"

    max_message_chars: int = 32000

    # --- Validators -------------------------------------------------------

    @field_validator("log_level")
    @classmethod
    def _upper(cls, value: str) -> str:
        return value.upper()

    # --- Properties -------------------------------------------------------

    @property
    def api_key_list(self) -> list[str]:
        return [
            key.strip()
            for key in self.api_keys.split(",")
            if key.strip()
        ]

    @property
    def allowed_model_list(self) -> list[str]:
        return [
            model.strip()
            for model in self.allowed_models.split(",")
            if model.strip()
        ]

    @property
    def mcp_auto_approve_set(self) -> set[str]:
        return {
            model.strip()
            for model in self.mcp_auto_approve.split(",")
            if model.strip()
        }

    @property
    def cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    # --- Runtime validation -----------------------------------------------

    def validate_for_runtime(self) -> None:

        if self.llm_provider == "groq" and not self.groq_api_key:
            raise RuntimeError(
                "OMNI_LLM_PROVIDER=groq requires "
                "OMNI_GROQ_API_KEY (or use provider 'mock')."
            )

        if self.stt_provider == "groq" and self.llm_provider != "mock" and not self.groq_api_key:
            raise RuntimeError(
                "OMNI_STT_PROVIDER=groq requires "
                "OMNI_GROQ_API_KEY."
            )

        if (
            self.environment != "development"
            and not self.api_key_list
        ):
            raise RuntimeError(
                "OMNI_API_KEYS must be set when "
                "OMNI_ENVIRONMENT is not 'development'."
            )


# --- Cached settings ------------------------------------------------------


@lru_cache
def get_settings() -> Settings:
    return Settings()
