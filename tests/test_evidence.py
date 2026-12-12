"""Search recovery, independent evidence and citation inspection. No live network."""

import pytest

from research_agent.cli import show_evidence
from research_agent.config import Settings
from research_agent.evidence import source_key, turn_evidence
from research_agent.graph import ResearchAgent
from research_agent.reasoners import PlanDecision, PlanStepModel
from research_agent.tools import Tool, ToolError, make_web_search
from tests.test_agent import ScriptedReasoner


def hit(url, passage):
    return {"title": "Orchid report", "url": url, "snippet": passage}


def test_reused_citations_follow_current_search_order():
    state = {
        "sources": [{"id": 1, "snippet": "earlier"}, {"id": 2, "snippet": "second"}],
        "turn_source_ids": [2, 1],
        "turn_passages": {"1": "updated"},
    }
    assert turn_evidence(state) == [{"id": 2, "snippet": "second"}, {"id": 1, "snippet": "updated"}]
    assert state["sources"][0]["snippet"] == "earlier"


@pytest.fixture
def agent(tmp_path):
    settings = Settings(llm_mode="heuristic", retrieval="bm25", db_path=str(tmp_path / "cp.sqlite"))
    plan = PlanDecision(
        action="research", topic="Orchid", rationale="test",
        steps=[PlanStepModel(tool="web_search", query="orchid report"),
               PlanStepModel(tool="doc_search", query="orchid notes")],
    )
    instance = ResearchAgent(settings, reasoner=ScriptedReasoner([plan], []))
    for name in instance.registry.names:
        instance.registry.register(Tool(name, "fake", lambda q: [], name != "doc_search"))
    try:
        yield instance
    finally:
        instance.checkpointer.conn.close()


def test_citation_number_survives_tracking_urls_and_restart(agent, capsys):
    url = "https://News.Example:443/story?id=7&utm_source=feed#intro"
    agent.registry.register(Tool("web_search", "fake", lambda q: [
        hit(url, "Orchid sales increased in April."),
        hit("https://news.example/story?fbclid=abc&id=7", "Orchid sales fell in May."),
    ], True))
    first = agent.ask("t", "What happened to orchid sales?")
    assert first["turn_source_ids"] == [1]
    assert first["sources"][0]["url"] == url
    assert "April" in first["turn_passages"]["1"] and "May" in first["turn_passages"]["1"]

    resumed = ResearchAgent(agent.settings)
    try:
        for name in resumed.registry.names:
            resumed.registry.register(Tool(name, "fake", lambda q: [], name != "doc_search"))
        resumed.registry.register(Tool("wikipedia", "fake", lambda q: [
            hit("https://news.example/story?id=7", "Orchid sales recovered in June."),
        ], True))
        second = resumed.ask("t", "What is the June orchid sales report?")
        assert second["turn_source_ids"] == [1] and len(second["sources"]) == 1
        assert "June" in second["answer"] and "April" not in second["answer"]
        show_evidence(resumed.state("t"), "1")
        out = capsys.readouterr().out
        assert "(cited)" in out and "June" in out and "April" not in out
    finally:
        resumed.checkpointer.conn.close()


@pytest.mark.parametrize("a,b", [
    ("https://site/story?id=7", "https://site/story?id=8"),
    ("https://site/#/article/1", "https://site/#/article/2"),
    ("https://site/book.pdf#page=1", "https://site/book.pdf#page=2"),
    ("https://site:8443", "https://site"),
    ("notes.md#erp", "notes.md#mes"),
    ("book.pdf#page=11", "book.pdf#page=12"),
])
def test_different_documents_keep_their_own_ids(a, b):
    assert source_key(a) != source_key(b)


def test_malformed_url_does_not_break_identity():
    assert source_key("https://example.org:bad") == "https://example.org:bad"
    assert source_key("HTTPS://EXAMPLE.ORG:443?utm_campaign=summer") == "https://example.org/"


def test_web_search_rejects_relative_redirects_and_retains_working_links(monkeypatch):
    import ddgs

    hits = [{"title": "Search result", "href": url, "body": "Orchid sales increased."}
            for url in ("/go/v1/opaque", "javascript:void(0)", "https://site:invalid", None)]

    class Search:
        def text(self, query, max_results, backend="auto"):
            return hits

    monkeypatch.setattr(ddgs, "DDGS", lambda timeout: Search())
    search = make_web_search(5)
    with pytest.raises(ToolError, match="no usable absolute links"):
        search("orchids")
    hits.append({"href": "https://news.example/orchids", "title": "Report", "body": "Orchid prices fell."})
    assert [h["url"] for h in search("orchids")] == ["https://news.example/orchids"]
    hits.clear()
    assert search("orchids") == []


@pytest.mark.parametrize("copies,rounds", [(True, 2), (False, 1)])
def test_copied_web_passages_do_not_close_an_evidence_gap(agent, copies, rounds):
    text = "Orchid sales increased this quarter."
    snippets = [text, text.upper(), text.replace(" ", "  ")] if copies else [f"{text} Region {i}." for i in range(3)]
    agent.registry.register(Tool("web_search", "fake", lambda q: [
        hit(f"https://news{i}.example/report", passage) for i, passage in enumerate(snippets)
    ], True))
    state = agent.ask("t", "What happened to orchid sales?")
    assert state["iteration"] == rounds
    assert len(state["sources"]) == 3  # All URLs remain available for inspection.
    if copies:
        assert state["answer"].lower().count("orchid sales increased") == 1


@pytest.mark.parametrize("empty", [[], [hit("https://example.org", "  ")]])
def test_empty_fallback_continues_to_local_documents(agent, empty):
    def fail(q):
        raise ToolError("unavailable")

    def local(q):
        return [hit("notes.md#orchid", "Orchid sales peaked in June.")] if q == "orchid report" else []

    agent.registry.register(Tool("web_search", "fake", fail, True))
    agent.registry.register(Tool("wikipedia", "fake", lambda q: empty, True))
    agent.registry.register(Tool("doc_search", "fake", local, False))
    state = agent.ask("t", "What happened to orchid sales?")
    calls = [c for c in state["tool_log"] if c.get("fallback_for") == "web_search"]
    assert [(c["tool"], c["results"]) for c in calls] == [("wikipedia", 0), ("doc_search", 1)]
    assert "June" in state["answer"]
    assert all(s["snippet"].strip() for s in state["sources"])


def test_empty_primary_uses_evaluator_and_no_fallback(agent):
    state = agent.ask("t", "What happened to orchid sales?")
    assert state["iteration"] == 2 and not state["sources"]
    assert not any(c.get("fallback_for") for c in state["tool_log"])


def test_evidence_command_handles_missing_numbers_and_prior_citations(capsys):
    state = {
        "route": "research", "answer": "June sales increased [1].",
        "sources": [dict(hit("notes.md#june", "June sales increased."), id=1),
                    dict(hit("notes.md#july", "July sales increased."), id=2)],
        "turn_source_ids": [2],
    }
    show_evidence(state)
    out = capsys.readouterr().out
    assert "cited, earlier turn" in out and "retrieved, uncited" in out
    show_evidence(state, "bad")
    assert "Usage" in capsys.readouterr().out
    show_evidence(state, "99")
    assert "neither retrieved nor cited" in capsys.readouterr().out


def test_web_search_recovers_from_provider_redirects_without_following_them(monkeypatch):
    import ddgs

    class Provider:
        def text(self, query, max_results, backend="auto"):
            if backend == "auto":
                return [{"href": "/go/v1/opaque", "title": "Report", "body": "Redirect only."}]
            return [{"href": "https://example.org/report", "title": "Report", "body": "Sales rose."}]

    monkeypatch.setattr(ddgs, "DDGS", lambda timeout: Provider())
    assert make_web_search(1)("orchids") == [
        {"url": "https://example.org/report", "title": "Report", "snippet": "Sales rose."}
    ]
