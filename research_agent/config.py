"""Runtime settings, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # "auto" uses a local Ollama model if one is running, else the offline heuristic
    # reasoner. "ollama" and "heuristic" force one.
    llm_mode: str = "auto"
    # Local model settings, used when llm_mode resolves to Ollama.
    ollama_model: str = "qwen3:8b"
    ollama_url: str = "http://localhost:11434"
    # When True, the web_search and wikipedia tools refuse to touch the network.
    offline: bool = False
    # Tool names that should fail on purpose. Used to demo and test error handling.
    fail_tools: frozenset[str] = frozenset()
    # How many planner -> researcher -> evaluator rounds one question may take.
    max_iterations: int = 2
    # Results each tool returns per call.
    max_results: int = 3
    # How the responder checks that sources support each sentence: "lexical" (shared words
    # and numbers, free), "model" (the local model judges each sentence, about twice the
    # answer time), "off", or "auto": model when the local model writes the answer, else lexical.
    verify: str = "auto"
    # doc_search ranking: "auto" adds embeddings when the embedding model is pulled,
    # "hybrid" asks for them (falling back to BM25 if Ollama is down), "bm25" never uses them.
    retrieval: str = "auto"
    embed_model: str = "nomic-embed-text"
    # Chunks less similar than this to the query never enter the embedding ranking.
    min_similarity: float = 0.6
    # SQLite file that stores LangGraph checkpoints (conversation state).
    db_path: str = str(PROJECT_ROOT / "data" / "checkpoints.sqlite")
    # Folder of documents (.md, .txt, .pdf) searched by the doc_search tool.
    kb_dir: str = str(PROJECT_ROOT / "knowledge_base")
    # Extra files or folders (.md, .txt, .pdf) for doc_search, e.g. a book you own.
    # They are read in place and never copied into the project.
    extra_docs: tuple[str, ...] = ()

    def with_overrides(self, **kwargs) -> "Settings":
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean)


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def load_settings(**overrides) -> Settings:
    """Build Settings from RA_* environment variables, then apply keyword overrides."""
    fail = {t.strip() for t in os.getenv("RA_FAIL_TOOLS", "").split(",") if t.strip()}
    base = Settings(
        llm_mode=os.getenv("RA_LLM", Settings.llm_mode),
        ollama_model=os.getenv("RA_OLLAMA_MODEL", Settings.ollama_model),
        ollama_url=os.getenv("RA_OLLAMA_URL", Settings.ollama_url),
        offline=_flag("RA_OFFLINE"),
        fail_tools=frozenset(fail),
        max_iterations=int(os.getenv("RA_MAX_ITERATIONS", Settings.max_iterations)),
        max_results=int(os.getenv("RA_MAX_RESULTS", Settings.max_results)),
        verify=os.getenv("RA_VERIFY", Settings.verify).strip().lower(),
        retrieval=os.getenv("RA_RETRIEVAL", Settings.retrieval).strip().lower(),
        embed_model=os.getenv("RA_EMBED_MODEL", Settings.embed_model),
        min_similarity=float(os.getenv("RA_MIN_SIMILARITY", Settings.min_similarity)),
        db_path=os.getenv("RA_DB_PATH", Settings.db_path),
        kb_dir=os.getenv("RA_KB_DIR", Settings.kb_dir),
        extra_docs=tuple(p.strip().strip('"') for p in os.getenv("RA_EXTRA_DOCS", "").split(";") if p.strip()),
    )
    return base.with_overrides(**overrides)
