# core/config.py

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    DEEPSEEK_API_KEY: str
    milvus_uri: str = "http://localhost:19530"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )
    
    MAX_HISTORY_MESSAGES: int = 10

    MAX_TOOL_RESULT_LENGTH: int = 4000

    MAX_CONTEXT_TOKENS: int = 8000

    CONVERSATION_TTL_SECONDS: int = 3600
    
    MAX_STORED_MESSAGES: int= 100
    

settings = Settings()

MAX_AGENT_STEPS = 5
MAX_TOOL_CALLS = 5
    
LLM_MAX_ATTEMPTS = 3

LLM_RETRY_BASE_DELAY =  0.5

TOOL_TIMEOUT_SECONDS = 10.0