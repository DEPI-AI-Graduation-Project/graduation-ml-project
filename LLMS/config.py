
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

# Prefer repository configuration while allowing LLMS/.env as a fallback.
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PACKAGE_DIR / ".env")


class Settings:

    # LLM Configuration
    LLM_API_KEY = os.getenv("LLM_API_KEY", "")

    LLM_BASE_URL = os.getenv(
        "LLM_BASE_URL",
        "https://openrouter.ai/api/v1"
    )

    LLM_MODEL = os.getenv(
        "LLM_MODEL",
        "openrouter/free"
    )

    LLM_TEMPERATURE = float(
        os.getenv("LLM_TEMPERATURE", "0.6")
    )

    LLM_MAX_TOKENS = int(
        os.getenv("LLM_MAX_TOKENS", "1000")
    )

    # Embedding Model
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # ChromaDB
    CHROMA_COLLECTION = os.getenv(
        "CHROMA_COLLECTION",
        "fight_detection_incidents"
    )

    CHROMA_PERSIST_DIR = PROJECT_ROOT / os.getenv(
        "CHROMA_PERSIST_DIR",
        "data/llm_intelligence/chroma"
    )

    # RAG
    RETRIEVAL_TOP_K = int(
        os.getenv("RETRIEVAL_TOP_K", "5")
    )


settings = Settings()
