"""Research tools and the small registry the researcher node calls them through.

The tool calling mechanism is deliberately plain:

1. The planner returns steps shaped like ``{"tool": "web_search", "query": "..."}``.
2. The researcher looks the name up in ``ToolRegistry`` and calls ``registry.run(name, query)``.
3. ``run`` never raises. It returns a ``ToolResult`` with ``ok=False`` and an error
   message instead, so one broken tool can't crash the graph.

Tools:

* ``web_search``  Web text search through the ``ddgs`` package.
* ``wikipedia``   Wikipedia search plus intro extracts through the public MediaWiki API.
* ``doc_search``  BM25 keyword retrieval over the Markdown, text and PDF files in
  ``knowledge_base/`` and any extra paths in ``RA_EXTRA_DOCS``.
"""

from __future__ import annotations

import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests

from .config import Settings
from .embeddings import EmbeddingError, OllamaEmbedder, cosine, embedder_available
from .evidence import web_url_parts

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
FOOTNOTE = re.compile(r"\s*\[(?:\d+|[a-z]|citation needed|note \d+|nb \d+)\]", re.I)


def _clean(text: str, limit: int = 600) -> str:
    text = FOOTNOTE.sub("", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 3].rsplit(" ", 1)[0] + "..."


# --------------------------------------------------------------------------- web_search


def make_web_search(max_results: int) -> Callable[[str], list[dict]]:
    def web_search(query: str) -> list[dict]:
        from ddgs import DDGS  # imported lazily so offline runs don't need it

        try:
            hits = DDGS(timeout=HTTP_TIMEOUT).text(query, max_results=max_results) or []
        except Exception as exc:  # ddgs raises its own exception types for timeouts and blocks
            # "No results found" is an empty answer, not an outage.
            if "no results" in str(exc).lower():
                return []
            raise ToolError(f"web search failed: {type(exc).__name__}: {exc}") from exc
        # Search snippets often start with a date like "Apr 14, 2026 · ". Drop it.
        date_prefix = re.compile(r"^\s*[A-Z][a-z]{2} \d{1,2}, \d{4}\s*[·\-]\s*")
        results = [
            {
                "title": _clean(h.get("title", ""), limit=120),
                "url": h.get("href", ""),
                "snippet": _clean(date_prefix.sub("", h.get("body") or "")),
            }
            for h in hits
            if web_url_parts(h.get("href", ""))
        ]
        if hits and not results:
            raise ToolError("web search returned no usable absolute links")
        return results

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


def _best_passage(text: str, q_terms: set[str], window: int = 3) -> str:
    """Pick the run of ``window`` sentences that mentions the most query terms.

    Book pages are long, so returning the first 600 characters of a page often misses
    the part that matched. This finds the matching part instead.
    """
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if s]
    if len(sentences) <= window:
        return _clean(text)
    best_i, best_score = 0, -1
    for i in range(len(sentences) - window + 1):
        toks = set(tokenize(" ".join(sentences[i : i + window])))
        score = len(toks & q_terms)
        if score > best_score:
            best_i, best_score = i, score
    return _clean(" ".join(sentences[best_i : best_i + window]))


# PDF outline sections that are front or back matter, not content.
SKIP_SECTIONS = re.compile(r"^(cover|copyright|table of contents|contents|index|about the author|colophon)$", re.I)


def _pdf_title(path: Path) -> str:
    # Drop download-site tags like "(z-library.sk, 1lib.sk)" from the file name.
    name = re.sub(r"\s*\([^)]*lib[^)]*\)", "", path.stem, flags=re.I)
    return re.sub(r"\s+", " ", name).strip()


class LocalDocIndex:
    """BM25 retrieval over local documents, plus embeddings when an embedder is given.

    With an embedder, a search merges the BM25 ranking with the embedding ranking by
    reciprocal rank fusion. Chunks below ``min_similarity`` never enter the embedding
    ranking, so a query about nothing in the documents still returns nothing. If the
    embedding model fails, the index logs why and keeps working on BM25 alone.

    * Markdown and text files: each ``##`` heading starts a new chunk.
    * PDF files: each page is split into passages of at most 180 words, labelled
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
        self._vectors: list | None = None
        self._lock = threading.Lock()
        self._load_dir(Path(kb_dir))
        for raw in extra_paths:
            p = Path(raw).expanduser()
            if p.is_dir():
                self._load_dir(p)
            elif p.is_file():
                self._load_file(p)
            else:
                self.load_errors.append(f"extra doc not found: {raw}")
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

    def _load_dir(self, folder: Path) -> None:
        if not folder.is_dir():
            return
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in {".md", ".txt", ".pdf"}:
                self._load_file(path)

    def _load_file(self, path: Path) -> None:
        try:
            if path.suffix.lower() == ".pdf":
                self._load_pdf(path)
            else:
                self._load_markdown(path)
        except Exception as exc:  # a broken file should not stop the agent from starting
            self.load_errors.append(f"could not read {path.name}: {type(exc).__name__}: {exc}")

    def _load_markdown(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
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
                anchor = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
                self._add(f"{doc_title}: {heading}", f"{path.parent.name}/{path.name}#{anchor}", body)

    def _load_pdf(self, path: Path) -> None:
        import logging

        from pypdf import PdfReader

        logging.getLogger("pypdf").setLevel(logging.ERROR)  # font warnings are noise here
        reader = PdfReader(str(path))
        title = _pdf_title(path)

        # Map each page to the outline entry that starts on or before it.
        starts: list[tuple[int, str]] = []

        def walk(items) -> None:
            for item in items:
                if isinstance(item, list):
                    walk(item)
                    continue
                try:
                    starts.append((reader.get_destination_page_number(item), str(item.title)))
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
            url = f"{title}.pdf#page={page_no + 1}"
            # Split each page into passages about as long as a knowledge-base section,
            # so BM25's length normalization treats both kinds of document fairly.
            for passage in self.split_page(text, self.PDF_PASSAGE_WORDS):
                self._add(label, url, passage)

    @staticmethod
    def split_page(text: str, size: int) -> list[str]:
        """Passages of at most ``size`` words. A short leftover joins the passage before it.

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

    def _bm25(self, q_terms: set[str]) -> list[int]:
        """Chunk indexes ranked by BM25, best first."""
        # A chunk must match at least half of the query terms to count as relevant.
        min_matches = max(1, math.ceil(len(q_terms) / 2))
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
        if self.embedder is None:
            return []
        try:
            with self._lock:  # the researcher runs searches in parallel; embed the chunks once
                embedder = self.embedder
                if embedder is None:  # another search fell back to BM25 while this one waited
                    return []
                if self._vectors is None:
                    self._vectors = embedder.embed_documents([f"{c.title}\n{c.text}" for c in self.chunks])
            q = embedder.embed_query(query)
        except EmbeddingError as exc:
            self._disable_embeddings(exc)
            return []
        sims = [(cosine(q, v), i) for i, v in enumerate(self._vectors)]
        sims = [s for s in sims if s[0] >= self.min_similarity]
        sims.sort(key=lambda x: x[0], reverse=True)
        return [i for _, i in sims[: self.SEMANTIC_CANDIDATES]]

    def search(self, query: str, k: int) -> list[dict]:
        q_terms = set(tokenize(query))
        if not q_terms or not self.chunks:
            return []
        ranked = self._bm25(q_terms)
        semantic = self._semantic(query)
        if semantic:
            # Reciprocal rank fusion: each list adds 1 / (60 + rank) for a chunk it ranks.
            # It needs no score scaling, because BM25 scores and cosines aren't comparable.
            fused: dict[int, float] = {}
            for ranking in (ranked[: self.SEMANTIC_CANDIDATES], semantic):
                for rank, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (self.RRF_K + rank + 1)
            ranked = sorted(fused, key=lambda i: fused[i], reverse=True)
        results, seen_urls = [], set()
        for i in ranked:
            c = self.chunks[i]
            if c.url in seen_urls:  # one passage per page or section
                continue
            seen_urls.add(c.url)
            item: dict = {"title": c.title, "url": c.url, "snippet": _best_passage(c.text, q_terms)}
            if semantic and i == semantic[0]:
                item["best_semantic_match"] = True
                # The embedding describes the entire chunk. A three-sentence
                # keyword window can omit the answer to a paraphrased question.
                if len(c.text) <= self.SEMANTIC_PASSAGE_LIMIT:
                    item["snippet"] = _clean(c.text, limit=self.SEMANTIC_PASSAGE_LIMIT)
            results.append(item)
            if len(results) == k:
                break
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
    cache = str(Path(settings.db_path).parent / "embeddings")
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
