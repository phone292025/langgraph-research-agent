"""Research tools and the small registry the researcher node calls them through.

The tool calling mechanism is deliberately plain:

1. The planner returns steps shaped like ``{"tool": "web_search", "query": "..."}``.
2. The researcher looks the name up in ``ToolRegistry`` and calls ``registry.run(name, query)``.
3. ``run`` never raises. It returns a ``ToolResult`` with ``ok=False`` and an error
   message instead, so one broken tool can't crash the graph.

Tools:

* ``web_search``  Web text search through the ``ddgs`` package.
* ``wikipedia``   Wikipedia search plus intro extracts through the public MediaWiki API.
* ``doc_search``  BM25 with optional embeddings over the Markdown, text and PDF
  files in ``knowledge_base/`` and any extra paths in ``RA_EXTRA_DOCS``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator

import requests

from .config import Settings
from .embeddings import EmbeddingError, OllamaEmbedder, embedder_available
from .evidence import passage_sentences, web_url_parts

USER_AGENT = "langgraph-research-assistant/0.1 (educational project)"
HTTP_TIMEOUT = 10  # seconds

STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have how i if in into is it its
    me my of on or our so than that the their them then there these they this those to us
    was we what when where which who why will with you your about also any more most some
    tell explain describe please give show find research main key"""
    .split()
)


class ToolError(Exception):
    """A tool failed in a way the agent should report and recover from."""


@dataclass
class ToolResult:
    tool: str
    query: str
    ok: bool
    items: list[dict] = field(default_factory=list)  # each: title, url, snippet
    error: str | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable[[str], list[dict]]
    needs_network: bool


# Suffix rules for a tiny stemmer, checked in order. It maps "evaluate", "evaluated",
# "evaluating" and "evaluation" to the same stem "evaluat", which is all BM25 needs.
_SUFFIXES = (
    ("ational", "at"), ("ations", "at"), ("ation", "at"), ("ating", "at"), ("ated", "at"),
    ("ates", "at"), ("ate", "at"), ("ings", ""), ("ing", ""), ("ies", "y"), ("ed", ""),
    ("es", ""), ("s", ""), ("e", ""),
)


@lru_cache(maxsize=16384)
def stem(word: str) -> str:
    for suffix, repl in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str, stemmed: bool = True) -> list[str]:
    """Lowercase words minus stopwords. ``stemmed=False`` keeps whole words for building queries."""
    words = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]
    return [stem(t) for t in words] if stemmed else words


# Footnote marks a page carries in its own text, like "landed in 2021.[3][4]" or
# "[citation needed]". Left in, they look like this app's citation numbers.
FOOTNOTE = re.compile(r"\s*\[\s*(?:\d+(?:\s*[,\u2013-]\s*\d+)*|[a-z]|citation needed|note \d+|nb \d+)\s*\]", re.I)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", FOOTNOTE.sub("", text or "")).strip()


def _clean(text: str, limit: int = 600) -> str:
    text = _clean_text(text)
    return text if len(text) <= limit else text[: limit - 3].rsplit(" ", 1)[0] + "..."


# --------------------------------------------------------------------------- web_search


def make_web_search(max_results: int) -> Callable[[str], list[dict]]:
    def web_search(query: str) -> list[dict]:
        from ddgs import DDGS  # imported lazily so offline runs don't need it

        # Search snippets often start with a date like "Apr 14, 2026 · ". Drop it.
        date_prefix = re.compile(r"^\s*[A-Z][a-z]{2} \d{1,2}, \d{4}\s*[·\-]\s*")
        # Some providers return only opaque /go/v1/ redirects. Retry with a
        # different pool rather than guessing the origin of a relative URL.
        for backend in ("auto", "google,yahoo,yandex"):
            try:
                hits = DDGS(timeout=HTTP_TIMEOUT).text(query, max_results=max_results, backend=backend)
            except Exception as exc:
                if "no results" not in str(exc).lower():
                    raise ToolError(f"web search failed: {type(exc).__name__}: {exc}") from exc
                hits = []
            if not hits and backend == "auto":
                return []
            results = []
            for hit in hits or []:
                url = hit.get("href", "")
                snippet = _clean(date_prefix.sub("", hit.get("body") or ""))
                if snippet and web_url_parts(url):
                    results.append({"title": _clean(hit.get("title", ""), limit=120), "url": url, "snippet": snippet})
            if results:
                return results
        raise ToolError("web search returned no usable absolute links with snippets")

    return web_search


# --------------------------------------------------------------------------- wikipedia


def make_wikipedia(max_results: int) -> Callable[[str], list[dict]]:
    def wikipedia(query: str) -> list[dict]:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": max_results,
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 5,
            "inprop": "url",
            "redirects": 1,
        }
        try:
            resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=HTTP_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            raise ToolError(f"wikipedia request failed: {exc}") from exc

        if "error" in data:
            raise ToolError(f"wikipedia API error: {data['error'].get('code', 'unknown')}")
        pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
        return [
            {"title": p.get("title", ""), "url": p.get("fullurl", ""), "snippet": _clean(p.get("extract", ""))}
            for p in pages
            if p.get("extract") and web_url_parts(p.get("fullurl", ""))
        ]

    return wikipedia


# --------------------------------------------------------------------------- doc_search


@dataclass
class _Chunk:
    title: str
    url: str
    text: str
    length: int


def _sentence_slices(sentence: str, limit: int) -> Iterator[str]:
    """Overlap cuts in long PDF text so a phrase spanning a cut can still match."""
    width = limit - 4  # room for both ellipses
    for start in range(0, len(sentence), width // 2):
        end = start + width
        part = sentence[start:end]
        if start:
            part = "… " + part.split(" ", 1)[-1]
        if end < len(sentence):
            part = part.rsplit(" ", 1)[0] + " …"
        yield part
        if end >= len(sentence):
            break


def _best_passage(text: str, q_terms: set[str], window: int = 3, limit: int = 600) -> str:
    """Score only text the reader will see, preferring complete sentences."""
    text = _clean_text(text)
    sentences = passage_sentences(text)
    if len(sentences) <= window and len(text) <= limit:
        return text

    matches = [q_terms.intersection(tokenize(s)) if len(s) <= limit else set() for s in sentences]
    best, score = "", (-1, 0)
    for i, sentence in enumerate(sentences):
        if len(sentence) > limit:
            for part in _sentence_slices(sentence, limit):
                candidate = (len(q_terms.intersection(tokenize(part))), 0)
                if candidate > score:
                    best, score = part, candidate
            continue

        covered = set()
        size = 0
        for j in range(i, min(i + window, len(sentences))):
            size += len(sentences[j]) + (j > i)
            if size > limit:
                break
            covered.update(matches[j])
            candidate = (len(covered), j - i + 1)
            if candidate > score:
                best, score = " ".join(sentences[i:j + 1]), candidate
    return best


# PDF outline sections that are front or back matter, not content.
SKIP_SECTIONS = re.compile(r"^(cover|copyright|table of contents|contents|index|about the author|colophon)$", re.I)


def _pdf_title(path: Path) -> str:
    # Drop download-site tags like "(z-library.sk, 1lib.sk)" from the file name.
    name = re.sub(r"\s*\([^)]*lib[^)]*\)", "", path.stem, flags=re.I)
    return re.sub(r"\s+", " ", name).strip()


def _document_urls(files: list[Path]) -> dict[Path, str]:
    """Lengthen all colliding display paths together, independent of indexing order."""
    urls = {
        path: f"{_pdf_title(path)}.pdf" if path.suffix.lower() == ".pdf" else f"{path.parent.name}/{path.name}"
        for path in files
    }
    depth = 2
    while True:
        counts = Counter(urls.values())
        duplicates = [p for p in files if counts[urls[p]] > 1]
        if not duplicates:
            return urls
        for path in duplicates:
            urls[path] = Path(*path.parts[-depth:]).as_posix()
        depth += 1


class LocalDocIndex:
    """BM25 retrieval over local documents, plus embeddings when an embedder is given.

    With an embedder, a search merges the BM25 ranking with the embedding ranking by
    reciprocal rank fusion. Chunks below ``min_similarity`` never enter the embedding
    ranking, so a query about nothing in the documents still returns nothing. If the
    embedding model fails, the index logs why and keeps working on BM25 alone.

    * Markdown and text files: each ``##`` heading starts a new chunk.
    * PDF files: each page is split into passages of about 180 words (a short tail joins the one before), labelled
      with the nearest outline (bookmark) entry so a citation reads like
      "Book title, p. 212 (Chapter 6. RAG and Agents)". A search returns at most
      one passage per page.
    """

    K1 = 1.5
    B = 0.75
    PDF_PASSAGE_WORDS = 180
    RRF_K = 60  # the usual constant for reciprocal rank fusion
    SEMANTIC_CANDIDATES = 20
    SEMANTIC_PASSAGE_LIMIT = 1000

    def __init__(
        self,
        kb_dir: str,
        extra_paths: tuple[str, ...] = (),
        embedder: "OllamaEmbedder | None" = None,
        min_similarity: float = 0.0,
    ):
        self.chunks: list[_Chunk] = []
        self._postings: dict[str, dict[int, float]] = {}
        self.load_errors: list[str] = []
        self.embedder = embedder
        self.min_similarity = min_similarity
        self.embed_error = ""
        self._vectors = None
        # Keep recent questions in this index only. Failed calls are never cached.
        self._embed_query = lru_cache(maxsize=128)(embedder.embed_query) if embedder else None
        self._lock = threading.Lock()
        files = list(dict.fromkeys(self._document_paths(Path(kb_dir), extra_paths)))
        self._document_ids: dict[str, str] = {}
        for path, url in _document_urls(files).items():
            # A shorter display path after a configuration change still names the same file.
            self._document_ids[url] = hashlib.sha256(os.path.normcase(str(path)).encode()).hexdigest()
            try:
                if path.suffix.lower() == ".pdf":
                    self._load_pdf(path, url)
                else:
                    self._load_markdown(path, url)
            except Exception as exc:
                self.load_errors.append(f"could not read {path.name}: {type(exc).__name__}: {exc}")
        n = len(self.chunks)
        if n:
            avg_len = sum(c.length for c in self.chunks) / n
            norms = [self.K1 * (1 - self.B + self.B * c.length / avg_len) for c in self.chunks]
            # Once the corpus is loaded, each term's BM25 contribution is fixed.
            for postings in self._postings.values():
                df = len(postings)
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                for i, tf in postings.items():
                    postings[i] = idf * tf * (self.K1 + 1) / (tf + norms[i])

    @property
    def sources_summary(self) -> str:
        files = sorted({c.url.split("#")[0] for c in self.chunks})
        return f"{len(self.chunks)} chunks from {len(files)} files"

    def _add(self, title: str, url: str, text: str) -> None:
        toks = tokenize(title + " " + text)
        if toks:
            i = len(self.chunks)
            self.chunks.append(_Chunk(title=title, url=url, text=text, length=len(toks)))
            for term, tf in Counter(toks).items():
                self._postings.setdefault(term, {})[i] = tf

    def _document_paths(self, kb_dir: Path, extra_paths: tuple[str, ...]) -> Iterator[Path]:
        for root in (kb_dir, *map(Path, extra_paths)):
            try:
                root = root.expanduser()
                if not root.exists():
                    if root != kb_dir:
                        self.load_errors.append(f"extra doc not found: {root}")
                    continue
                for path in sorted(root.iterdir()) if root.is_dir() else [root]:
                    if path.suffix.lower() in {".md", ".txt", ".pdf"} and path.is_file():
                        yield path.resolve()
            except (OSError, RuntimeError) as exc:
                self.load_errors.append(f"could not index {root}: {exc}")

    def _load_markdown(self, path: Path, url: str) -> None:
        text = path.read_text(encoding="utf-8")
        anchors: set[str] = set()
        doc_title = path.stem.replace("_", " ").title()
        title_match = re.search(r"^# (.+)$", text, flags=re.M)
        if title_match:
            doc_title = title_match.group(1).strip()
        # Split on second-level headings and keep the heading with its body.
        for section in re.split(r"(?m)^(?=## )", text):
            section = section.strip()
            if not section:
                continue
            heading_match = re.match(r"## (.+)", section)
            heading = heading_match.group(1).strip() if heading_match else "Overview"
            body = re.sub(r"^#+ .*$", "", section, flags=re.M).strip()
            if body:
                base = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-") or "section"
                anchor, suffix = base, 1
                while anchor in anchors:
                    anchor = f"{base}-{suffix}"
                    suffix += 1
                anchors.add(anchor)
                self._add(f"{doc_title}: {heading}", f"{url}#{anchor}", body)

    def _load_pdf(self, path: Path, file_url: str) -> None:
        import logging

        from pypdf import PdfReader

        logging.getLogger("pypdf").setLevel(logging.ERROR)  # font warnings are noise here
        reader = PdfReader(str(path))
        title = _pdf_title(path)
        if "/" in file_url:
            title = file_url.rsplit(".", 1)[0]

        # Map each page to the outline entry that starts on or before it.
        starts: list[tuple[int, str]] = []

        def walk(items) -> None:
            for item in items:
                if isinstance(item, list):
                    walk(item)
                    continue
                try:
                    page_no = reader.get_destination_page_number(item)
                    if page_no is not None and page_no >= 0:
                        starts.append((page_no, str(item.title)))
                except Exception:
                    pass

        try:
            walk(reader.outline or [])
        except Exception:
            starts = []
        starts.sort()

        section, j = "", 0
        for page_no, page in enumerate(reader.pages):
            while j < len(starts) and starts[j][0] <= page_no:
                section = starts[j][1]
                j += 1
            if SKIP_SECTIONS.search(section):
                continue  # a contents or index page matches every query but says nothing
            text = page.extract_text() or ""
            if len(text.strip()) < 80:  # skip blank and figure-only pages
                continue
            label = f"{title}, p. {page_no + 1}" + (f" ({section})" if section else "")
            url = f"{file_url}#page={page_no + 1}"
            # Split each page into passages about as long as a knowledge-base section,
            # so BM25's length normalization treats both kinds of document fairly.
            for passage in self.split_page(text, self.PDF_PASSAGE_WORDS):
                self._add(label, url, passage)

    @staticmethod
    def split_page(text: str, size: int) -> list[str]:
        """Passages of about ``size`` words. A short leftover joins the passage before it, so one can run longer.

        A page of 185 words would otherwise end in a five-word passage too short to keep,
        and its words would be in no passage at all.
        """
        words = text.split()
        passages = [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
        if len(passages) > 1 and len(passages[-1]) < 80:
            last = passages.pop()
            passages[-1] += " " + last
        return [p for p in passages if len(p) >= 80]

    @property
    def mode(self) -> str:
        return "hybrid" if self.embedder is not None else "bm25"

    def _bm25(self, q_terms: set[str], *, require_all: bool = False) -> list[int]:
        """Chunk indexes ranked by BM25, best first."""
        # A chunk must match at least half of the query terms to count as relevant.
        min_matches = len(q_terms) if require_all else max(1, math.ceil(len(q_terms) / 2))
        scores: dict[int, float] = defaultdict(float)
        matches: dict[int, int] = defaultdict(int)
        for term in q_terms:
            for i, weight in self._postings.get(term, {}).items():
                scores[i] += weight
                matches[i] += 1
        candidates = (i for i in scores if matches[i] >= min_matches)
        # Equal scores keep the original document order, even across different postings.
        return sorted(candidates, key=lambda i: (-scores[i], i))

    def _disable_embeddings(self, exc: Exception) -> None:
        self.embedder = None
        self.embed_error = f"embeddings off, using BM25 only: {exc}"

    def _semantic(self, query: str) -> list[int]:
        """Chunk indexes whose embedding is close enough to the query's, best first."""
        if self.embedder is None or self._embed_query is None:
            return []
        try:
            import numpy as np  # BM25-only runs don't need the numerical stack

            with self._lock:  # the researcher runs searches in parallel; embed the chunks once
                embedder = self.embedder
                if embedder is None:  # another search fell back to BM25 while this one waited
                    return []
                if self._vectors is None:
                    docs = embedder.embed_documents([f"{c.title}\n{c.text}" for c in self.chunks])
                    matrix = np.asarray(docs, dtype=np.float32)
                    if matrix.ndim != 2 or len(matrix) != len(self.chunks) or not matrix.shape[1]:
                        raise EmbeddingError("invalid document embedding dimensions")
                    if not np.isfinite(matrix).all():
                        raise EmbeddingError("invalid document embeddings")
                    self._vectors = matrix
            q = self._embed_query(query)
            if len(q) != self._vectors.shape[1] or not np.isfinite(q).all():
                raise EmbeddingError("query embedding incompatible with document embeddings")
            # Normalized rows: one dot product per chunk, accumulated in double precision.
            sims = np.einsum("ij,j->i", self._vectors, q, dtype=np.float64)
        except (EmbeddingError, ImportError, ValueError) as exc:
            self._disable_embeddings(exc)
            return []
        eligible = np.flatnonzero(sims >= self.min_similarity)
        order = np.argsort(-sims[eligible], kind="stable")
        return eligible[order].tolist()

    def _diversify(self, selected: list[int], semantic: list[int], terms: set[str]) -> None:
        """Offer another file when a single book fills the result list."""
        if len(selected) < 2 or not semantic:
            return
        file = self.chunks[selected[0]].url.partition("#")[0]

        def same_file(i: int) -> bool:
            return self.chunks[i].url.partition("#")[0] == file

        if not all(map(same_file, selected)):
            return
        pool = semantic[:self.SEMANTIC_CANDIDATES]
        if selected[-1] not in pool:
            for i in pool[:len(selected)]:
                if not same_file(i):
                    selected[-1] = i
                    return

        # A long book can also occupy the entire fusion pool. Only reach
        # beyond it for a qualifying vector backed by two query terms.
        if len(semantic) <= len(pool) or len(terms) < 2 or not all(map(same_file, pool)):
            return
        for i in semantic[len(pool):]:
            if same_file(i) or sum(i in self._postings.get(t, {}) for t in terms) < 2:
                continue
            # Keep both the fused leader and the strongest semantic match.
            if selected[-1] != semantic[0]:
                selected[-1] = i
            elif len(selected) > 2:
                selected[-2:] = [semantic[0], i]
            return

    def search(self, query: str, k: int) -> list[dict]:
        q_terms = set(tokenize(query))
        if not q_terms or not self.chunks:
            return []
        semantic = self._semantic(query)
        # When the embedding search finds nothing related, don't combine a
        # short query's known terms across unrelated pages ("population of Norway").
        require_all = (
            self.embedder is not None and not semantic and len(q_terms) <= 3
            and q_terms <= self._postings.keys()
        )
        ranked = self._bm25(q_terms, require_all=require_all)
        if semantic:
            # Reciprocal rank fusion: each list adds 1 / (60 + rank) for a chunk it ranks.
            # It needs no score scaling, because BM25 scores and cosines aren't comparable.
            fused: dict[int, float] = {}
            for ranking in (ranked, semantic):
                for rank, i in enumerate(ranking[:self.SEMANTIC_CANDIDATES]):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.RRF_K + rank + 1)
            ranked = sorted(fused, key=lambda i: fused[i], reverse=True)
        selected, seen_urls = [], set()
        for i in ranked:
            c = self.chunks[i]
            if c.url in seen_urls:  # one passage per page or section
                continue
            seen_urls.add(c.url)
            selected.append(i)
            if len(selected) == k:
                break

        # Chunks that both lists rank outscore the semantic leader in fusion. Keep it in the
        # last slot, because the evidence filter admits a paraphrase only through that match.
        if semantic and semantic[0] not in selected:
            lead_url = self.chunks[semantic[0]].url
            same = [n for n, i in enumerate(selected) if self.chunks[i].url == lead_url]
            if same:
                selected[same[0]] = semantic[0]
            elif len(selected) < k:
                selected.append(semantic[0])
            else:
                selected[-1] = semantic[0]

        if len(selected) == k:
            self._diversify(selected, semantic, q_terms)

        results = []
        for i in selected:
            c = self.chunks[i]
            document_id = self._document_ids[c.url.rpartition("#")[0]]
            item: dict = {"title": c.title, "url": c.url, "document_id": document_id}
            if semantic and i == semantic[0]:
                item["best_semantic_match"] = True
                # The embedding describes the entire chunk. A three-sentence
                # keyword window can omit the answer to a paraphrased question.
                if len(c.text) <= self.SEMANTIC_PASSAGE_LIMIT:
                    item["snippet"] = _clean(c.text, limit=self.SEMANTIC_PASSAGE_LIMIT)
            if "snippet" not in item:
                item["snippet"] = _best_passage(c.text, q_terms)
            results.append(item)
        return results


# --------------------------------------------------------------------------- registry

# When a tool errors, the researcher tries these instead, in order.
FALLBACKS: dict[str, list[str]] = {
    "web_search": ["wikipedia", "doc_search"],
    "wikipedia": ["web_search", "doc_search"],
    "doc_search": [],
}


def make_embedder(settings: Settings) -> tuple[OllamaEmbedder | None, str]:
    """The embedder for doc_search, or None for BM25 only, with a one-line reason."""
    if settings.retrieval == "bm25":
        return None, "BM25"
    ok, reason = embedder_available(settings.embed_model, settings.ollama_url)
    if not ok:
        return None, f"BM25 ({reason})"
    cache = settings.cache_dir
    return OllamaEmbedder(settings.embed_model, settings.ollama_url, cache), f"hybrid: BM25 + {settings.embed_model}"


class ToolRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        embedder, self.retrieval_note = make_embedder(settings)
        self._index = LocalDocIndex(settings.kb_dir, settings.extra_docs, embedder, settings.min_similarity)
        self.load_errors = self._index.load_errors
        self.tools: dict[str, Tool] = {}
        self.register(
            Tool(
                name="web_search",
                description="Search the public web. Best for recent news, products, blog posts and broad questions.",
                fn=make_web_search(settings.max_results),
                needs_network=True,
            )
        )
        self.register(
            Tool(
                name="wikipedia",
                description="Look up encyclopedic background on a named concept, person, company or technology. Use short noun-phrase queries.",
                fn=make_wikipedia(settings.max_results),
                needs_network=True,
            )
        )
        self.register(
            Tool(
                name="doc_search",
                description=(
                    "Search local documents: the project knowledge base (LangGraph, agent design patterns, RAG, "
                    "manufacturing ERP/WMS/MES) plus any files listed in RA_EXTRA_DOCS, such as an AI engineering "
                    "book. Use keyword queries."
                ),
                fn=lambda q: self._index.search(q, settings.max_results),
                needs_network=False,
            )
        )

    @property
    def hybrid_search(self) -> bool:
        return self._index.mode == "hybrid"

    @property
    def docs_summary(self) -> str:
        return self._index.sources_summary

    @property
    def has_pdf_pages(self) -> bool:
        return any(".pdf#page=" in chunk.url.lower() for chunk in self._index.chunks)

    @property
    def corpus_digest(self) -> str:
        """Fingerprint the actual passages and their order for resumable evaluations."""
        digest = hashlib.sha256()
        for chunk in self._index.chunks:
            digest.update(json.dumps([chunk.url, chunk.title, chunk.text]).encode())
        return digest.hexdigest()

    @property
    def has_documents(self) -> bool:
        return bool(self._index.chunks)

    @property
    def retrieval_warning(self) -> str:
        """Set when the embedding model failed mid-session and doc_search fell back to BM25."""
        return self._index.embed_error

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self.tools)

    def usable(self, name: str) -> bool:
        """False for unknown tools and for web tools while offline mode is on.

        A tool that offline mode turns off isn't an outage, so it is left out of plans and
        fallbacks instead of being called, failing and showing up as a failed lookup.
        """
        tool = self.tools.get(name)
        return tool is not None and not (tool.needs_network and self.settings.offline)

    def describe(self) -> str:
        return "\n".join(f"- {t.name}: {t.description}" for t in self.tools.values() if self.usable(t.name))

    def run(self, name: str, query: str) -> ToolResult:
        """Call a tool by name. Never raises: failures come back as ``ok=False``."""
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(name, query, ok=False, error=f"unknown tool '{name}'")
        if not query.strip():
            return ToolResult(name, query, ok=False, error="empty query")
        if name in self.settings.fail_tools:
            return ToolResult(name, query, ok=False, error=f"{name} is unavailable (simulated outage via RA_FAIL_TOOLS)")
        if tool.needs_network and self.settings.offline:
            return ToolResult(name, query, ok=False, error=f"{name} needs the network but offline mode is on")
        try:
            # A page title alone gives the responder no passage to verify. Let
            # the researcher continue down the fallback chain in that case.
            items = [item for item in tool.fn(query) if (item.get("snippet") or "").strip()]
        except ToolError as exc:
            return ToolResult(name, query, ok=False, error=str(exc))
        except Exception as exc:  # last line of defence: report any bug instead of crashing the graph
            return ToolResult(name, query, ok=False, error=f"unexpected {type(exc).__name__}: {exc}")
        return ToolResult(name, query, ok=True, items=items)
