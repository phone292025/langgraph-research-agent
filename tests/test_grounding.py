"""Tests for claim splitting and the support judge in research_agent/grounding.py."""

from __future__ import annotations

import json

import requests

from research_agent.grounding import SUPPORT_SCHEMA, OllamaJudge, lexical_support, split_claims
from tests.test_ollama import FakeOllama, chat_reply


def src(i: int, snippet: str, title: str = "Notes") -> dict:
    return {"id": i, "title": title, "url": f"kb.md#{i}", "snippet": snippet, "tool": "doc_search", "query": "q", "turn": 1}


CHECKPOINTS = src(1, "A checkpointer saves a snapshot of the state after every node. SqliteSaver writes them to a SQLite file.")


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


def test_judge_sends_a_pinned_request_with_the_claim_as_data(monkeypatch):
    server = FakeOllama([chat_reply(json.dumps({"reason": "The source says so.", "verdict": "supported"}))])
    monkeypatch.setattr(requests, "post", server.post)
    verdict = OllamaJudge("qwen3:8b", "http://localhost:11434").supports("SqliteSaver writes a file.", [CHECKPOINTS])
    assert verdict.verdict == "supported"
    body = server.posts[0]
    assert body["options"]["temperature"] == 0.0
    assert body["format"] == SUPPORT_SCHEMA
    assert "<claim>\nSqliteSaver writes a file.\n</claim>" in body["messages"][1]["content"]
