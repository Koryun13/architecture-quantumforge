"""Bot settings. Everything can be overridden with environment variables (see .env.example)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    kb_dir: Path = Path(_env("KB_DIR", str(ROOT / "knowledge_base")))
    index_dir: Path = Path(_env("INDEX_DIR", str(ROOT / "index")))
    # Multilingual model: the knowledge base is in English, questions come in Russian and English
    embedding_model: str = _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
    chunk_size: int = int(_env("CHUNK_SIZE", "1000"))        # characters, ~110-150 words
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "150"))
    top_k: int = int(_env("TOP_K", "4"))
    # Cosine-similarity threshold: chunks below it are treated as irrelevant
    min_score: float = float(_env("MIN_SCORE", "0.79"))
    ollama_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = _env("LLM_MODEL", "qwen2.5:7b")
    temperature: float = float(_env("LLM_TEMPERATURE", "0"))
    # full - all protection layers, prompt - system rule only, off - no filtering (leak demo)
    protection: str = _env("PROTECTION", "full")


settings = Settings()
