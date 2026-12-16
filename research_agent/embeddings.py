"""Embeddings from a local Ollama model, with an on-disk cache.

``doc_search`` uses these next to BM25 (see ``LocalDocIndex``). BM25 matches words, so
"keep the chat going after the program restarts" never finds a section that says
"resumes that conversation, even after a process restart" unless enough words line up.
An embedding model compares meaning instead.

The first search embeds every chunk, in batches, and caches the vectors in
``data/embeddings/`` keyed by model and chunk text, so later runs only embed new or
changed chunks. With ``nomic-embed-text`` on a laptop GPU, the 535-page book took
about four minutes once.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import tempfile
from array import array
from pathlib import Path

import requests

from .ollama_http import SESSION

# nomic-embed-text was trained with these task prefixes and scores worse without them.
QUERY_PREFIX = "search_query: "
DOC_PREFIX = "search_document: "
BATCH = 64


class EmbeddingError(Exception):
    """The embedding model could not be reached or returned something unusable."""


def _normalize(vec: list[float]) -> array:
    if not isinstance(vec, list) or not all(isinstance(x, (int, float)) for x in vec):
        raise EmbeddingError("expected a numeric embedding vector")
    norm = math.sqrt(sum(x * x for x in vec))
    if not norm or not math.isfinite(norm):
        raise EmbeddingError("empty, zero or non-finite embedding")
    return array("f", (x / norm for x in vec))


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
        self._cache = self._read_cache()

    def _read_cache(self) -> dict[str, str]:
        if self.cache_path:
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        return {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        temp = None
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.cache_path.parent, delete=False) as f:
                temp = Path(f.name)
                json.dump(self._read_cache() | self._cache, f)
            temp.replace(self.cache_path)
        except OSError:
            # Caching is optional. A read-only directory must not break a live search.
            if temp:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass

    def _post(self, texts: list[str]) -> list[list[float]]:
        try:
            resp = SESSION.post(
                f"{self.base_url}/api/embed", json={"model": self.model, "input": texts}, timeout=self.timeout
            )
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("embeddings"), list):
                raise EmbeddingError("missing or malformed embeddings")
            vectors = payload["embeddings"]
        except (requests.RequestException, ValueError) as exc:
            raise EmbeddingError(f"Ollama embed request failed: {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError(f"asked for {len(texts)} embeddings, got {len(vectors)}")
        return vectors

    def embed_query(self, text: str) -> array:
        return _normalize(self._post([QUERY_PREFIX + text])[0])

    def embed_documents(self, texts: list[str]) -> list[array]:
        keys = [hashlib.sha256(f"{self.model}\n{t}".encode()).hexdigest()[:24] for t in texts]
        decoded: dict[str, array] = {}
        unique = dict(zip(keys, texts))
        for key in unique.keys() & self._cache.keys():
            try:
                vec = array("f")
                vec.frombytes(base64.b64decode(self._cache[key], validate=True))
                # Base64 can decode successfully even after a vector was
                # truncated or corrupted. Cached vectors must have unit norm.
                if math.isclose(math.hypot(*vec), 1.0, rel_tol=1e-5):
                    decoded[key] = vec
            except (TypeError, ValueError):
                continue  # Re-embed damaged entries only.
        missing = [key for key in unique if key not in decoded]
        for start in range(0, len(missing), BATCH):
            batch = missing[start : start + BATCH]
            vectors = self._post([DOC_PREFIX + unique[key] for key in batch])
            for key, vec in zip(batch, vectors):
                decoded[key] = _normalize(vec)
                self._cache[key] = base64.b64encode(decoded[key].tobytes()).decode()
        if missing:
            self._save_cache()
        return [decoded[key] for key in keys]
