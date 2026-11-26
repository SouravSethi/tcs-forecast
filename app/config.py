from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: Path = PROJECT_ROOT / "data" / "models"
    vector_store_dir: Path = PROJECT_ROOT / "data" / "vector_store"
    database_url: str = (
        "mysql+pymysql://tcs:tcs@127.0.0.1:3306/tcs_forecast?charset=utf8mb4"
    )
    screener_url: str = "https://www.screener.in/company/TCS/consolidated/"
    transcript_dir: Path = PROJECT_ROOT / "data" / "raw"
    retrieval_top_k: int = 4


settings = Settings()
