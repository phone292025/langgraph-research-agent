"""Embeddings from a local Ollama model, with an on-disk cache.

``doc_search`` uses these next to BM25 (see ``LocalDocIndex``). BM25 matches words, so
"keep the chat going after the program restarts" never finds a section that says
"resumes that conversation, even after a process restart" unless enough words line up.
An embedding model compares meaning instead.

The first search embeds every chunk, in batches, and caches the vectors in
``data/embeddings/`` keyed by model and chunk text, so later runs only embed new or
changed chunks. With ``nomic-embed-text`` on a laptop GPU, the 535-page book takes
about a minute once.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
from array import array
from pathlib import Path

import requests

from .ollama_http import SESSION

# nomic-embed-text was trained with these task prefixes and scores worse without them.
QUERY_PREFIX = "search_query: "
DOC_PREFIX = "search_document: "
BATCH = 64
_sumprod = getattr(math, "sumprod", None)  # available since Python 3.12


class EmbeddingError(Exception):
    """The embedding model could not be reached or returned something unusable."""


def _normalize(vec: list[float]) -> array:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return array("f", (x / norm for x in vec))


def cosine(a: array, b: array) -> float:
    """Both vectors are normalized, so the dot product is the cosine similarity."""
    if _sumprod is not None and len(a) == len(b):
        return _sumprod(a, b)
    return sum(x * y for x, y in zip(a, b))


def embedder_available(model: str, base_url: str) -> tuple[bool, str]:
    """Is Ollama running with this embedding model pulled? Returns (ok, reason)."""
    try:
        resp = SESSION.get(f"{base_url.rstrip('/')}/api/tags", timeout=2)
        resp.raise_for_status()
        names = {m.get("name", "") for m in resp.json().get("models", [])}
    except Exception as exc:
        return False, f"Ollama not reachable at {base_url} ({type(exc).__name__})"
    wanted = model if ":" in model else f"{model}:latest"
    if wanted not in names:
        return False, f"embedding model '{model}' is not pulled; run: ollama pull {model}"
    return True, "ok"


class OllamaEmbedder:
    def __init__(self, model: str, base_url: str, cache_dir: str | None = None, timeout: float = 120.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache_path = Path(cache_dir) / f"{model.replace(':', '_').replace('/', '_')}.json" if cache_dir else None
        self._cache: dict[str, str] = {}
        if self.cache_path and self.cache_path.exists():
            try:
                self._cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                self._cache = {}  # a damaged cache is rebuilt, not fatal

    def _post(self, texts: list[str]) -> list[list[float]]:
        try:
            resp = SESSION.post(
                f"{self.base_url}/api/embed", json={"model": self.model, "input": texts}, timeout=self.timeout
            )
            resp.raise_for_status()
            vectors = resp.json().get("embeddings", [])
        except (requests.RequestException, ValueError) as exc:
            raise EmbeddingError(f"Ollama embed request failed: {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    def embed_query(self, text: str) -> array:
        return _normalize(self._post([QUERY_PREFIX + text])[0])

    def embed_documents(self, texts: list[str]) -> list[array]:
        keys = [hashlib.sha256(f"{self.model}\n{t}".encode()).hexdigest()[:24] for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in self._cache]
        for start in range(0, len(missing), BATCH):
            batch = missing[start : start + BATCH]
            vectors = self._post([DOC_PREFIX + texts[i] for i in batch])
            for i, vec in zip(batch, vectors):
                self._cache[keys[i]] = base64.b64encode(_normalize(vec).tobytes()).decode()
        if missing and self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        out = []
        for k in keys:
            vec = array("f")
            vec.frombytes(base64.b64decode(self._cache[k]))
            out.append(vec)
        return out
