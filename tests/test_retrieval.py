"""Tests for hybrid doc_search: BM25 plus embeddings, merged by reciprocal rank fusion.

A fake embedder stands in for Ollama, so the tests are deterministic and need no model.
"""

from __future__ import annotations

from array import array
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from research_agent.config import Settings
from research_agent.embeddings import EmbeddingError, OllamaEmbedder, _normalize
from research_agent.graph import ResearchAgent
from research_agent.ollama_http import SESSION
from research_agent.reasoners import PlanDecision, PlanStepModel
from research_agent.tools import LocalDocIndex, ToolRegistry, make_embedder, tokenize
from tests.test_agent import ScriptedReasoner

# Concept words the fake embedder recognises. Texts that share a concept get similar vectors.
CONCEPTS = [
    {"restart", "reopened", "resumes", "conversation", "chat"},
    {"loop", "looping", "forever", "recursion", "runaway"},
    {"warehouse", "pallet", "shelves", "picking", "bin"},
]


class FakeEmbedder:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.document_calls = 0

    def _vec(self, text: str) -> array:
        words = set(text.lower().replace(",", " ").split())
        return _normalize([len(words & c) + 0.01 for c in CONCEPTS] + [0.01])

    def embed_query(self, text: str) -> array:
        if self.fail:
            raise EmbeddingError("server went away")
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[array]:
        self.document_calls += 1
        return [self._vec(t) for t in texts]


def write_docs(tmp_path) -> str:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "notes.md").write_text(
        "# Notes\n\n"
        "## Checkpointers\n\nA saved thread resumes that conversation, even after a process restart.\n\n"
        "## Recursion limit\n\nEach run has a recursion limit that stops runaway loops.\n\n"
        "## WMS\n\nA warehouse management system tracks bin locations, picking and put-away.\n",
        encoding="utf-8",
    )
    return str(kb)


def test_bm25_alone_misses_a_paraphrase_that_embeddings_find(tmp_path):
    kb = write_docs(tmp_path)
    query = "keep the chat going after the program is reopened"
    assert LocalDocIndex(kb).search(query, 3) == []
    hits = LocalDocIndex(kb, embedder=FakeEmbedder(), min_similarity=0.6).search(query, 3)
    assert hits[0]["url"].endswith("#checkpointers")


def test_semantic_hit_with_no_shared_words_reaches_the_answer(monkeypatch, tmp_path):
    monkeypatch.setattr("research_agent.tools.make_embedder", lambda _: (FakeEmbedder(), "fake"))
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "locations.md").write_text(
        "# Stock\n\n## WMS\n\nA warehouse management system runs receiving. "
        "Workers scan incoming goods. Operators verify quantities. "
        "The bin code identifies the exact storage location.",
        encoding="utf-8",
    )
    settings = Settings(kb_dir=str(kb), offline=True, llm_mode="heuristic", db_path=str(tmp_path / "cp.sqlite"))
    agent = ResearchAgent(settings)
    try:
        question = "Where is each pallet on the shelves?"
        first = agent.ask("t", question)
        assert first["tool_log"][0]["query"] == question
        assert first["iteration"] == 1
        assert "warehouse management" in first["answer"]
        assert "exact storage location" in first["answer"]
        assert f"[{first['semantic_source_id']}]" in first["answer"]
        assert "#wms" in first["answer"]
        second = agent.ask("t", "sourdough bread temperature")
        assert second["semantic_source_id"] is None
        assert "Sources:" not in second["answer"]
    finally:
        agent.checkpointer.conn.close()


def test_semantic_hit_for_unrelated_model_query_is_not_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr("research_agent.tools.make_embedder", lambda _: (FakeEmbedder(), "fake"))
    settings = Settings(kb_dir=write_docs(tmp_path), offline=True, max_iterations=1,
                        db_path=str(tmp_path / "cp.sqlite"))
    plan = PlanDecision(action="research", rationale="test", topic="sourdough",
                        steps=[PlanStepModel(tool="doc_search", query="pallet shelves")])
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([plan], []))
    try:
        state = agent.ask("t", "sourdough bread temperature")
        assert state["turn_source_ids"]
        assert state["semantic_source_id"] is None
        assert "couldn't find" in state["answer"]
        assert "#wms" not in state["answer"]
    finally:
        agent.checkpointer.conn.close()


def test_keyword_hits_still_rank_first_with_embeddings_on(tmp_path):
    hits = LocalDocIndex(write_docs(tmp_path), embedder=FakeEmbedder(), min_similarity=0.6).search("recursion limit", 3)
    assert hits[0]["url"].endswith("#recursion-limit")


def test_bm25_preserves_document_order_for_ties_across_postings(tmp_path):
    query = "bronze quartz"
    first, second = set(tokenize(query))
    (tmp_path / "notes.md").write_text(
        f"# Notes\n\n## First\n{second}\n\n## Second\n{first}\n", encoding="utf-8"
    )
    index = LocalDocIndex(str(tmp_path))
    assert [hit["title"] for hit in index.search(query, 3)] == ["Notes: First", "Notes: Second"]
    # An unknown third term still counts toward the two-of-three requirement.
    assert index.search(query + " iridium", 3) == []


def test_unrelated_query_returns_nothing(tmp_path):
    index = LocalDocIndex(write_docs(tmp_path), embedder=FakeEmbedder(), min_similarity=0.6)
    assert index.search("sourdough bread temperature", 3) == []


def test_chunks_are_embedded_once(tmp_path):
    embedder = FakeEmbedder()
    index = LocalDocIndex(write_docs(tmp_path), embedder=embedder, min_similarity=0.6)
    index.search("pallet on the shelves", 3)
    index.search("looping forever", 3)
    assert embedder.document_calls == 1


def test_embedding_failure_falls_back_to_bm25(tmp_path):
    index = LocalDocIndex(write_docs(tmp_path), embedder=FakeEmbedder(fail=True), min_similarity=0.6)
    hits = index.search("recursion limit", 3)
    assert hits[0]["url"].endswith("#recursion-limit"), "BM25 still answers"
    assert index.mode == "bm25"
    assert "server went away" in index.embed_error


def test_queued_search_falls_back_when_another_query_disables_embeddings(tmp_path, monkeypatch):
    index = LocalDocIndex(write_docs(tmp_path), embedder=FakeEmbedder(fail=True))
    waiting, resume = Event(), Event()
    lock = index._lock

    class DelayFirstAcquire:
        def __enter__(self):
            if not waiting.is_set():
                waiting.set()
                assert resume.wait(5)
            lock.acquire()

        def __exit__(self, *_):
            lock.release()

    monkeypatch.setattr(index, "_lock", DelayFirstAcquire())
    with ThreadPoolExecutor(max_workers=1) as pool:
        queued = pool.submit(index.search, "recursion limit", 3)
        try:
            assert waiting.wait(5)
            immediate = index.search("recursion limit", 3)
            assert index.mode == "bm25"
        finally:
            resume.set()
        assert queued.result() == immediate
        assert immediate[0]["url"].endswith("#recursion-limit")


def test_auto_mode_uses_bm25_when_the_embedding_model_is_missing(monkeypatch, tmp_path):
    class Tags:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "qwen3:8b"}]}

    monkeypatch.setattr(SESSION, "get", lambda url, timeout=None: Tags())
    embedder, note = make_embedder(Settings(retrieval="auto", db_path=str(tmp_path / "cp.sqlite")))
    assert embedder is None
    assert "ollama pull nomic-embed-text" in note


def test_bm25_mode_never_contacts_ollama(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise AssertionError("bm25 mode should not call Ollama")

    monkeypatch.setattr(SESSION, "get", boom)
    registry = ToolRegistry(Settings(retrieval="bm25", offline=True, db_path=str(tmp_path / "cp.sqlite")))
    assert registry.retrieval_note == "BM25"


class EmbeddingReply:
    def __init__(self, n):
        self.n = n

    def raise_for_status(self):
        pass

    def json(self):
        return {"embeddings": [[1.0, 0.0]] * self.n}


def test_embedder_caches_vectors_on_disk(monkeypatch, tmp_path):
    calls = []

    def post(url, json=None, timeout=None):
        calls.append(json["input"])
        return EmbeddingReply(len(json["input"]))

    monkeypatch.setattr(SESSION, "post", post)
    OllamaEmbedder("nomic-embed-text", "http://x", str(tmp_path)).embed_documents(["a", "b"])
    again = OllamaEmbedder("nomic-embed-text", "http://x", str(tmp_path)).embed_documents(["a", "b", "c"])
    assert calls == [["search_document: a", "search_document: b"], ["search_document: c"]]
    assert len(again) == 3
    assert json_files(tmp_path) == ["nomic-embed-text.json"]


def json_files(folder) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.suffix == ".json")


def test_a_short_end_of_page_joins_the_passage_before_it():
    page = " ".join(f"word{i}" for i in range(180)) + " the perihelion of quasar zeta"
    passages = LocalDocIndex.split_page(page, 180)
    assert len(passages) == 1
    assert passages[0].endswith("the perihelion of quasar zeta")


def test_passage_keeps_the_match_after_a_long_introduction(tmp_path):
    intro = "Background " * 70
    (tmp_path / "notes.md").write_text(
        f"## Operations\n{intro}ends. Dr. Rivera recommends monthly calibration. Record the date."
    )
    hit = LocalDocIndex(str(tmp_path)).search("calibration", 1)[0]
    assert "Dr. Rivera recommends monthly calibration." in hit["snippet"]
    assert len(hit["snippet"]) <= 600


def test_match_near_end_of_one_long_sentence_survives_clipping(tmp_path):
    text = "background " * 100 + "check the cobalt gauge before starting."
    (tmp_path / "notes.md").write_text(text)
    hit = LocalDocIndex(str(tmp_path)).search("cobalt gauge", 1)[0]
    assert "check the cobalt gauge before starting." in hit["snippet"]
    assert len(hit["snippet"]) <= 600


def test_repeat_query_reuses_embedding_only_within_one_index(tmp_path, monkeypatch):
    calls = []

    def post(url, json, timeout):
        texts = json["input"]
        calls.extend(t for t in texts if t.startswith("search_query: "))
        return EmbeddingReply(len(texts))

    monkeypatch.setattr(SESSION, "post", post)
    kb = write_docs(tmp_path)
    index = LocalDocIndex(kb, embedder=OllamaEmbedder("model", "http://x"))
    first = index.search("warehouse", 1)
    first[0]["snippet"] = "changed by caller"
    again = index.search("warehouse", 2)
    assert len(again) == 2 and "bin locations" in again[0]["snippet"]
    index.search("restart", 1)
    LocalDocIndex(kb, embedder=OllamaEmbedder("other", "http://x")).search("warehouse", 1)
    assert calls == ["search_query: warehouse", "search_query: restart", "search_query: warehouse"]


def test_semantic_ties_at_threshold_preserve_document_order(tmp_path):
    class Tied(FakeEmbedder):
        def embed_documents(self, texts):
            return [array("f", values) for values in ([1, 0], [0, 1], [1, 0])]

        def embed_query(self, text):
            return array("f", [1, 0])

    index = LocalDocIndex(write_docs(tmp_path), embedder=Tied(), min_similarity=1.0)
    hits = index.search("unseen", 3)
    assert [h["title"] for h in hits] == ["Notes: Checkpointers", "Notes: WMS"]
    assert [h.get("best_semantic_match") for h in hits] == [True, None]


def test_one_document_cannot_crowd_out_a_top_semantic_alternative(tmp_path):
    (tmp_path / "book.md").write_text(
        "## One\nStorage storage storage.\n## Two\nStorage storage.\n## Three\nStorage."
    )
    (tmp_path / "guide.md").write_text("## Backup\nKeep an archival copy.")

    class Ranked(FakeEmbedder):
        def embed_documents(self, texts):
            return [_normalize([1, x]) for x in (0, 1, 4, 1.2)]

        def embed_query(self, text):
            return array("f", [1, 0])

    index = LocalDocIndex(str(tmp_path), embedder=Ranked(), min_similarity=0.6)
    assert [h["title"] for h in index.search("storage", 3)] == ["Book: One", "Book: Two", "Guide: Backup"]
    assert index.search("storage", 1)[0]["title"] == "Book: One"


def test_incompatible_embeddings_fall_back_instead_of_scoring_partial_vectors(tmp_path):
    class WrongDimensions(FakeEmbedder):
        def embed_query(self, text):
            return array("f", [1.0])

    index = LocalDocIndex(write_docs(tmp_path), embedder=WrongDimensions())
    hits = index.search("recursion limit", 3)
    assert [hit["title"] for hit in hits] == ["Notes: Recursion limit"]
    assert index.mode == "bm25"
    assert index.embed_error
