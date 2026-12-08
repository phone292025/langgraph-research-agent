"""Tests for the citation check in research_agent/grounding.py and the responder."""

from __future__ import annotations

import json

import pytest
import requests

from research_agent.config import Settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.grounding import (
    SUPPORT_SCHEMA,
    OllamaJudge,
    SupportVerdict,
    check_citations,
    lexical_support,
    split_claims,
)
from tests.test_agent import ScriptedReasoner
from tests.test_ollama import FakeOllama, chat_reply


def src(i: int, snippet: str, title: str = "Notes") -> dict:
    return {"id": i, "title": title, "url": f"kb.md#{i}", "snippet": snippet, "tool": "doc_search", "query": "q", "turn": 1}


CHECKPOINTS = src(1, "A checkpointer saves a snapshot of the state after every node. SqliteSaver writes them to a SQLite file.")
RECURSION = src(2, "Each run has a recursion limit, 25 by default, that stops runaway loops by raising GraphRecursionError.")
MES = src(3, "A manufacturing execution system records scrap, downtime and quality checks on the shop floor.")
SOURCES = {s["id"]: s for s in (CHECKPOINTS, RECURSION, MES)}


def test_split_claims_keeps_citations_with_their_sentence():
    answer = (
        "LangGraph saves state after every node [1]. It stops loops after 25 steps. [2]\n"
        "- **Reducers** append to lists [1][3].\n"
        "- This line cites nothing.\n\n"
        "Sources:\n[1] Notes - kb.md#1"
    )
    claims = split_claims(answer)
    assert [c.cited for c in claims] == [[1], [2], [1, 3]]
    assert claims[1].text == "It stops loops after 25 steps."
    assert claims[2].text == "Reducers append to lists."


def test_lexical_support_counts_shared_content_words():
    assert lexical_support("SqliteSaver writes snapshots to a SQLite file", [CHECKPOINTS]) > 0.8
    assert lexical_support("An MES handles payroll for factory workers", [CHECKPOINTS]) == 0.0


def test_supported_citation_is_kept():
    text = "A checkpointer saves a snapshot of the state after every node [1]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == text
    assert checks == []


def test_citation_to_the_wrong_source_moves_to_the_right_one():
    # The model cited [1] for a fact that is in [2].
    text = "Each run stops runaway loops by raising GraphRecursionError [1]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == "Each run stops runaway loops by raising GraphRecursionError [2]."
    assert checks[0]["action"] == "moved"


def test_claim_no_source_supports_loses_its_citation():
    text = "LangGraph has a steep learning curve and limited documentation [1]. The MES records scrap [3]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == "LangGraph has a steep learning curve and limited documentation. The MES records scrap [3]."
    assert [c["action"] for c in checks] == ["removed"]


def test_one_bad_citation_of_two_is_dropped():
    text = "SqliteSaver writes each snapshot to a SQLite file [1][3]."
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()))
    assert new == "SqliteSaver writes each snapshot to a SQLite file [1]."
    assert checks[0]["action"] == "dropped"


class ContradictionJudge:
    """Says 'not supported' for any claim containing 50, like the default-limit contradiction."""

    def supports(self, claim, sources):
        verdict = "not_supported" if "50" in claim else "supported"
        return SupportVerdict(reason="test", verdict=verdict)


def test_judge_catches_a_contradiction_that_shares_the_sources_words():
    text = "Each run has a recursion limit, 50 by default, that stops runaway loops [2]."
    assert check_citations(text, SOURCES, list(SOURCES.values()))[1] == [], "lexical alone keeps it"
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=ContradictionJudge())
    assert "[2]" not in new
    assert checks[0]["action"] == "removed"


class ParaphraseJudge:
    """Accepts a rewording of the checkpoint source, as the local model did in the eval."""

    def supports(self, claim, sources):
        ok = "survives" in claim and any(s["id"] == 1 for s in sources)
        return SupportVerdict(reason="test", verdict="supported" if ok else "not_supported")


def test_judge_keeps_a_paraphrase_the_word_count_rejects():
    text = "Progress survives because each step is stored [1]."
    assert "[1]" not in check_citations(text, SOURCES, list(SOURCES.values()))[0], "too few shared words"
    new, checks = check_citations(text, SOURCES, list(SOURCES.values()), judge=ParaphraseJudge())
    assert new == text
    assert checks == []


# ----------------------------------------------------------------------- through the graph


@pytest.fixture
def settings(tmp_path) -> Settings:
    # BM25 only, so results don't depend on whether this machine has an embedding model.
    return Settings(llm_mode="heuristic", offline=True, retrieval="bm25", db_path=str(tmp_path / "cp.sqlite"))


def ask_scripted(settings: Settings, answer: str) -> dict:
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], [answer]), checkpointer=open_checkpointer(settings.db_path))
    return agent.ask("t", "What is LangGraph?")


def test_responder_removes_an_unsupported_citation_and_says_so(settings):
    state = ask_scripted(settings, "LangGraph has a steep learning curve and poor documentation [1].")
    assert "[1]" not in state["answer"]
    assert "removed those citations" in state["answer"]
    assert "Sources:" not in state["answer"], "nothing cited is left, so nothing is listed"
    assert state["citation_checks"][0]["action"] == "removed"


def test_responder_check_can_be_turned_off(settings):
    state = ask_scripted(settings.with_overrides(verify="off"), "LangGraph has a steep learning curve [1].")
    assert "[1]" in state["answer"]
    assert state["citation_checks"] == []


def test_heuristic_answers_pass_the_check_unchanged(settings):
    agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
    state = agent.ask("t", "What is LangGraph?")
    assert state["citation_checks"] == []
    assert "Sources:" in state["answer"]


def test_judge_sends_a_pinned_request_with_the_claim_as_data(monkeypatch):
    server = FakeOllama([chat_reply(json.dumps({"reason": "The source says so.", "verdict": "supported"}))])
    monkeypatch.setattr(requests, "post", server.post)
    verdict = OllamaJudge("qwen3:8b", "http://localhost:11434").supports("SqliteSaver writes a file.", [CHECKPOINTS])
    assert verdict.verdict == "supported"
    body = server.posts[0]
    assert body["options"]["temperature"] == 0.0
    assert body["format"] == SUPPORT_SCHEMA
    assert "<claim>\nSqliteSaver writes a file.\n</claim>" in body["messages"][1]["content"]
