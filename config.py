from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # OpenAI
    openai_api_key: Optional[str] = None

    # Model Configuration
    default_model: str = "qwen"  # qwen or openai

    # Paths
    chroma_persist_dir: str = "./chroma_db"
    books_dir: str = "./books"

    # Model names
    qwen_model_name: str = "Qwen/Qwen2.5-14B-Instruct"
    openai_model_name: str = "gpt-4"

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()
