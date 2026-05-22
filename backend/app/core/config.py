from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    openai_api_key: str
    embedding_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "gpt-4o-mini"
    postgres_url: str = "postgresql://searchiq:searchiq@localhost:5432/searchiq"
    redis_url: str = "redis://localhost:6379"

    class Config:
        env_file = ".env"

settings = Settings()
