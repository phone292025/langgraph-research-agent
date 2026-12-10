"""Tests for OllamaReasoner against a fake Ollama HTTP API (no Ollama install needed)."""

from __future__ import annotations

import json

import pytest
import requests

from research_agent.config import Settings
from research_agent.graph import ResearchAgent, make_reasoner, open_checkpointer
from research_agent.ollama_http import SESSION
from research_agent.reasoners import PLAN_SCHEMA, AnswerContext, OllamaReasoner, PlanContext, ReasonerError

GOOD_PLAN = {
    "action": "research",
    "rationale": "Need background and the persistence docs.",
    "topic": "LangGraph",
    "steps": [
        {"tool": "doc_search", "query": "langgraph checkpointer"},
        {"tool": "wikipedia", "query": "LangGraph"},
    ],
}


class FakeResponse:
    def __init__(self, status: int, payload: dict | None = None, text: str = ""):
        self.status_code = status
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


class FakeOllama:
    """Records requests and answers /api/chat from a queue of replies."""

    def __init__(self, replies: list[FakeResponse], models: tuple[str, ...] = ("qwen3:8b",)):
        self.replies = list(replies)
        self.models = models
        self.posts: list[dict] = []

    def get(self, url, timeout=None):
        return FakeResponse(200, {"models": [{"name": m} for m in self.models]})

    def post(self, url, json=None, timeout=None):
        self.posts.append(json)
        return self.replies.pop(0)


def chat_reply(content: str) -> FakeResponse:
    return FakeResponse(200, {"message": {"role": "assistant", "content": content}})


def plan_ctx(**kw) -> PlanContext:
    base = dict(
        question="What is LangGraph?",
        history=[],
        topic="",
        known_sources=[],
        iteration=0,
        gaps=[],
        failed_tools=[],
        tool_descriptions="- doc_search: local docs",
    )
    return PlanContext(**{**base, **kw})


def bypassed(*args, **kwargs):
    raise AssertionError("Ollama calls must go through research_agent.ollama_http.SESSION")


@pytest.fixture
def fake(monkeypatch):
    def install(replies, models=("qwen3:8b",)):
        server = FakeOllama(replies, models)
        monkeypatch.setattr(SESSION, "get", server.get)
        monkeypatch.setattr(SESSION, "post", server.post)
        # A call that skips the shared session would open a new connection each time.
        monkeypatch.setattr(requests, "get", bypassed)
        monkeypatch.setattr(requests, "post", bypassed)
        return server

    return install


def test_default_address_avoids_the_windows_localhost_delay():
    # "localhost" tries IPv6 first, and Ollama listens on IPv4, so each new connection waited 2 seconds.
    assert Settings().ollama_url == "http://127.0.0.1:11434"


def test_plan_schema_is_flat():
    assert "$ref" not in json.dumps(PLAN_SCHEMA)
    assert PLAN_SCHEMA["properties"]["steps"]["items"]["properties"]["tool"]["enum"] == ["web_search", "wikipedia", "doc_search"]


def test_plan_parses_json_and_strips_think_tags(fake):
    server = fake([chat_reply("<think>hmm</think>" + json.dumps(GOOD_PLAN))])
    decision = OllamaReasoner("qwen3:8b", "http://x").plan(plan_ctx())
    assert [s.tool for s in decision.steps] == ["doc_search", "wikipedia"]
    sent = server.posts[0]
    assert sent["format"] == PLAN_SCHEMA
    assert sent["think"] is False
    assert sent["options"]["temperature"] == 0.0


def test_invalid_plan_raises_reasoner_error(fake):
    fake([chat_reply('{"action": "research", "steps": [{"tool": "teleport"}]}')])
    with pytest.raises(ReasonerError, match="invalid plan"):
        OllamaReasoner("qwen3:8b", "http://x").plan(plan_ctx())


def test_model_without_thinking_mode_is_retried_without_the_flag(fake):
    server = fake([FakeResponse(400, text='{"error":"llama3.1 does not support thinking"}'), chat_reply("An answer [1].")])
    reasoner = OllamaReasoner("llama3.1", "http://x")
    text = reasoner.answer(AnswerContext(question="q", history=[], topic="", route="research", evidence=[]))
    assert text == "An answer [1]."
    assert "think" in server.posts[0] and "think" not in server.posts[1]


def test_parallel_calls_to_a_model_without_thinking_mode_both_retry(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    both_sent = threading.Barrier(2, timeout=5)

    def post(url, json=None, timeout=None):
        if "think" in json:
            both_sent.wait()  # both requests carry the flag before either learns it fails
            return FakeResponse(400, {"error": "think value not supported"})
        return chat_reply("ok")

    monkeypatch.setattr(SESSION, "post", post)
    model = OllamaReasoner("llama3.2:3b", "http://x")
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda _: model.chat("s", "p", None, 0.0), range(2)))
    assert replies == ["ok", "ok"]

def test_unreachable_server_or_missing_model_is_reported(monkeypatch, fake):
    fake([], models=("llama3.1:latest",))
    ok, reason = OllamaReasoner.available("qwen3:8b", "http://x")
    assert not ok and "ollama pull qwen3:8b" in reason

    def down(*a, **k):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(SESSION, "get", down)
    ok, reason = OllamaReasoner.available("qwen3:8b", "http://x")
    assert not ok and "not reachable" in reason


def test_auto_mode_picks_ollama_when_running(fake, monkeypatch):
    fake([])
    reasoner, label = make_reasoner(Settings(llm_mode="auto"))
    assert isinstance(reasoner, OllamaReasoner) and "qwen3:8b" in label


def test_full_turn_with_ollama(fake, tmp_path):
    server = fake([chat_reply(json.dumps(GOOD_PLAN)), chat_reply("LangGraph saves state with checkpointers [1].")])
    settings = Settings(llm_mode="ollama", offline=True, verify="lexical", db_path=str(tmp_path / "cp.sqlite"))
    agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
    assert agent.reasoner_label.startswith("local Ollama")

    state = agent.ask("t", "What is LangGraph?")
    assert state["answer"].startswith("LangGraph saves state with checkpointers [1].")
    assert "Sources:\n[1]" in state["answer"]
    assert len(server.posts) == 2  # one planner call, one responder call
    # Evidence reaches the responder inside <evidence> tags.
    assert "<evidence>" in server.posts[1]["messages"][1]["content"]


def test_bad_ollama_plan_falls_back_to_heuristic(fake, tmp_path):
    server = fake([chat_reply("not json at all"), chat_reply("Answer [1].")])
    settings = Settings(llm_mode="ollama", offline=True, verify="lexical", db_path=str(tmp_path / "cp.sqlite"))
    agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
    state = agent.ask("t", "What is LangGraph?")
    # Both calls reached the fake, so the fallback came from the bad JSON, not a bypassed transport.
    assert len(server.posts) == 2
    assert any("ollama plan step failed" in e for e in state["errors"])
    assert state["plan"], "the heuristic planner should have produced a plan"
