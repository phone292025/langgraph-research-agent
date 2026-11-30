"""Offline tests for the research agent. No network and no API key needed.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import pytest

from research_agent.config import Settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.reasoners import HeuristicReasoner, PlanDecision, PlanStepModel


@pytest.fixture
def settings(tmp_path) -> Settings:
    # offline=True makes web_search and wikipedia fail fast, so results come from the local docs.
    return Settings(llm_mode="heuristic", offline=True, db_path=str(tmp_path / "cp.sqlite"))


def make_agent(settings: Settings, reasoner=None) -> ResearchAgent:
    return ResearchAgent(settings, reasoner=reasoner, checkpointer=open_checkpointer(settings.db_path))


def nodes_run(agent: ResearchAgent, thread: str, question: str) -> list[str]:
    return [node for node, _ in agent.stream(thread, question)]


def test_graph_has_expected_nodes_and_branches(settings):
    graph = make_agent(settings).graph.get_graph()
    assert {"planner", "researcher", "evaluator", "responder"} <= set(graph.nodes)
    conditional = {(e.source, e.target) for e in graph.edges if e.conditional}
    assert ("planner", "researcher") in conditional
    assert ("planner", "responder") in conditional
    assert ("evaluator", "planner") in conditional
    assert ("evaluator", "responder") in conditional


def test_research_turn_calls_tools_and_cites_sources(settings):
    agent = make_agent(settings)
    path = nodes_run(agent, "t", "What is LangGraph?")
    assert path == ["planner", "researcher", "evaluator", "responder"]

    state = agent.state("t")
    assert any(call["tool"] == "doc_search" and call["ok"] for call in state["tool_log"])
    assert state["turn_source_ids"], "expected at least one source"
    assert "Sources:" in state["answer"]
    assert "[1]" in state["answer"]


def test_state_survives_restart_and_follow_up_uses_topic(settings):
    first = make_agent(settings)
    first.ask("t", "What is retrieval-augmented generation?")
    sources_after_turn_1 = len(first.state("t")["sources"])

    # A brand-new agent object with a new SQLite connection stands in for a process restart.
    second = make_agent(settings)
    restored = second.state("t")
    assert len(restored["messages"]) == 2
    assert restored["topic"].lower().startswith("retrieval")

    second.ask("t", "How do you evaluate it?")
    state = second.state("t")
    assert len(state["messages"]) == 4
    # The pronoun "it" was replaced by the topic before searching.
    assert any("retrieval" in step["query"].lower() for step in state["plan"])
    # Citation numbers keep counting up across turns instead of restarting at 1.
    assert len(state["sources"]) >= sources_after_turn_1
    assert state["turn"] == 2


def test_threads_are_isolated(settings):
    agent = make_agent(settings)
    agent.ask("a", "What is LangGraph?")
    agent.ask("b", "What is an MES?")
    assert agent.state("a")["topic"] != agent.state("b")["topic"]
    assert len(agent.state("a")["messages"]) == 2


def test_failed_tool_falls_back_and_is_reported(settings):
    failing = Settings(**{**settings.__dict__, "offline": False, "fail_tools": frozenset({"web_search", "wikipedia"})})
    agent = make_agent(failing)
    agent.ask("t", "What is LangGraph?")
    state = agent.state("t")

    failed = [c for c in state["tool_log"] if not c["ok"]]
    fallbacks = [c for c in state["tool_log"] if c.get("fallback_for")]
    assert failed, "the simulated outage should be logged"
    assert any(c["tool"] == "doc_search" and c["ok"] for c in fallbacks)
    assert any("simulated outage" in e for e in state["errors"])
    assert "worked around" in state["answer"]


def test_meta_question_is_answered_from_memory(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    path = nodes_run(agent, "t", "Which sources have you used so far?")
    assert path == ["planner", "responder"]
    assert agent.state("t")["route"] == "answer"


def test_no_results_loops_then_answers_gracefully(settings):
    agent = make_agent(settings)
    path = nodes_run(agent, "t", "Zxqv plorbtastic wumble?")
    # Round 1 finds nothing, the evaluator sends it back to the planner, round 2 also fails.
    assert path.count("planner") == settings.max_iterations
    assert path[-1] == "responder"
    state = agent.state("t")
    assert "couldn't find" in state["answer"]
    # The retry plan has no duplicate steps, and its queries use whole words, not stems.
    steps = [(s["tool"], s["query"]) for s in state["plan"]]
    assert len(steps) == len(set(steps))
    question_words = set("zxqv plorbtastic wumble".split())
    assert all(set(q.split()) <= question_words for _, q in steps)


class BrokenReasoner:
    """Stands in for a model whose server is down."""

    name = "ollama"

    def plan(self, ctx):
        raise ConnectionError("API unreachable")

    def answer(self, ctx):
        raise ConnectionError("API unreachable")


def test_llm_failure_falls_back_to_heuristic(settings):
    agent = make_agent(settings, reasoner=BrokenReasoner())
    state = agent.ask("t", "What is LangGraph?")
    assert state["answer"]
    assert any("used the offline heuristic instead" in e for e in state["errors"])


class UnknownToolReasoner(HeuristicReasoner):
    """Returns a plan naming a tool that doesn't exist, as a confused model might.

    model_construct skips validation, so the bad name reaches the planner's own guard.
    """

    def plan(self, ctx):
        return PlanDecision(
            action="research",
            rationale="test",
            topic="LangGraph",
            steps=[
                PlanStepModel.model_construct(tool="teleport", query="x"),
                PlanStepModel(tool="doc_search", query="langgraph"),
            ],
        )


def test_unknown_tool_in_plan_is_skipped(settings):
    agent = make_agent(settings, reasoner=UnknownToolReasoner())
    state = agent.ask("t", "What is LangGraph?")
    assert any("unknown tool 'teleport'" in e for e in state["errors"])
    assert [s["tool"] for s in state["plan"]] == ["doc_search"]


class ScriptedReasoner(HeuristicReasoner):
    """Returns fixed plans and answers, to reproduce what the local model did in a real run."""

    def __init__(self, plans, answers):
        self.plans, self.answers = list(plans), list(answers)

    def plan(self, ctx):
        return self.plans.pop(0) if self.plans else super().plan(ctx)

    def answer(self, ctx):
        return self.answers.pop(0) if self.answers else super().answer(ctx)


def test_answer_with_searches_is_treated_as_research(settings):
    # qwen3 once returned action="answer" plus search steps for a question it couldn't answer.
    contradictory = PlanDecision(
        action="answer",
        rationale="unrelated to earlier turns",
        topic="RAG",
        steps=[PlanStepModel(tool="doc_search", query="retrieval augmented generation")],
    )
    agent = make_agent(settings, reasoner=ScriptedReasoner([contradictory], []))
    path = nodes_run(agent, "t", "What is retrieval-augmented generation?")
    assert path[:2] == ["planner", "researcher"]
    assert agent.state("t")["route"] == "research"


def test_citations_from_earlier_turns_are_listed_and_made_up_ones_removed(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    first_turn_ids = {s["id"] for s in agent.state("t")["sources"]}
    old_id = min(first_turn_ids)

    scripted = make_agent(settings, reasoner=ScriptedReasoner([], [f"Reused fact [{old_id}] and invented [999]."]))
    scripted.ask("t", "What is an MES?")
    answer = scripted.state("t")["answer"]
    assert "[999]" not in answer
    assert f"[{old_id}]" in answer.split("Sources:")[1], "an earlier turn's source should be listed"


def test_source_listing_is_exact(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    n = len(agent.state("t")["sources"])
    answer = agent.ask("t", "Which sources have you used so far?")["answer"]
    assert f"used {n} sources" in answer
    assert "Sources:" not in answer, "no duplicate footer under the list"


def test_tool_failures_are_reported_even_if_the_model_omits_them(settings):
    failing = Settings(**{**settings.__dict__, "offline": False, "fail_tools": frozenset({"web_search", "wikipedia"})})
    agent = make_agent(failing, reasoner=ScriptedReasoner([], ["LangGraph is a library [1]."]))
    answer = agent.ask("t", "What is LangGraph?")["answer"]
    assert "Note: some lookups failed" in answer
    assert answer.index("Note:") < answer.index("Sources:")


@pytest.mark.parametrize("msg", ["hi", "Hello!", "thanks", "thank you so much", "good morning", "hey there"])
def test_small_talk_skips_research_and_lists_no_sources(settings, msg):
    # Even a model that plans a search for "hi" (as qwen3 did) is overridden.
    eager = PlanDecision(
        action="research", rationale="x", topic="greeting",
        steps=[PlanStepModel(tool="web_search", query="how to respond to a greeting")],
    )
    agent = make_agent(settings, reasoner=ScriptedReasoner([eager], []))
    path = nodes_run(agent, "t", msg)
    state = agent.state("t")
    assert path == ["planner", "responder"]
    assert state["tool_log"] == []
    assert "Sources:" not in state["answer"]
    assert "research assistant" in state["answer"]


@pytest.mark.parametrize("msg", ["hi, what is LangGraph?", "thanks, now explain RAG"])
def test_greeting_with_a_real_question_still_researches(settings, msg):
    agent = make_agent(settings)
    assert nodes_run(agent, "t", msg)[:2] == ["planner", "researcher"]


def test_answer_without_citations_gets_no_source_list(settings):
    agent = make_agent(settings, reasoner=ScriptedReasoner([], ["LangGraph is a graph library."]))
    state = agent.ask("t", "What is LangGraph?")
    assert state["turn_source_ids"], "sources were retrieved"
    assert "Sources:" not in state["answer"], "but none were cited, so none are listed"


def test_book_sources_print_title_only():
    from research_agent.nodes import _source_label

    book = {"title": "Some Book, p. 56 (Setting Expectations)", "url": "Some Book.pdf#page=56"}
    web = {"title": "LangGraph docs", "url": "https://example.com/langgraph"}
    assert _source_label(book) == "Some Book, p. 56 (Setting Expectations)"
    assert _source_label(web) == "LangGraph docs - https://example.com/langgraph"
