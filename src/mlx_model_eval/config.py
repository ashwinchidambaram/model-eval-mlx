"""Application configuration via pydantic-settings."""

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Central configuration for ollama-model-eval.

    Values are read from environment variables or a `.env` file.
    All names are lower-case; env vars are case-insensitive by default.
    """

    # Ollama
    ollama_host: str = "http://localhost:11434"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000

    # Database
    db_path: Path = Path("ollama_eval.db")

    # Benchmark defaults
    default_max_tokens: int = 512
    default_temperature: float = 0.0
    default_seed: int = 42
    default_num_ctx: int = 4096
    prompt_timeout: int = 120  # seconds
    vision_timeout: int = 300  # seconds

    # LLM Judge (optional)
    judge_api_key: str = ""
    judge_api_url: str = ""
    judge_model: str = ""
    judge_concurrency: int = 3

    # Scoring weights (must sum to 1.0)
    quality_weight: float = 0.60
    performance_weight: float = 0.40

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}
