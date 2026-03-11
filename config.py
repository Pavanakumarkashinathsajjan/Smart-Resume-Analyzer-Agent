"""
Configuration module for Smart Resume Analyzer Agent.
Loads all settings from environment variables.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Centralized configuration loaded from environment variables."""

    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
    MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "1500"))
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    # Embedding Model
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Server Configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "True").lower() == "true"

    # Agent Configuration
    MAX_RETRY_ATTEMPTS: int = int(os.getenv("MAX_RETRY_ATTEMPTS", "3"))
    MAX_RESUME_CHUNK_TOKENS: int = int(os.getenv("MAX_RESUME_CHUNK_TOKENS", "2000"))

    # Score weights (must sum to 1.0)
    SKILLS_WEIGHT: float = 0.40
    EXPERIENCE_WEIGHT: float = 0.30
    KEYWORDS_WEIGHT: float = 0.20
    EDUCATION_WEIGHT: float = 0.10

    @classmethod
    def validate(cls) -> bool:
        """Validate that required configuration is present."""
        if not cls.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. Please create a .env file with your API key."
            )
        return True

    @classmethod
    def to_dict(cls) -> dict:
        """Return configuration as a dictionary (safe for logging)."""
        return {
            "llm_model": cls.LLM_MODEL,
            "embedding_model": cls.EMBEDDING_MODEL,
            "max_tokens": cls.MAX_TOKENS,
            "temperature": cls.LLM_TEMPERATURE,
            "max_retries": cls.MAX_RETRY_ATTEMPTS,
        }


config = Config()
