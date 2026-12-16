"""Offline tests for the research agent. No network and no API key needed.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import re

import pytest

from research_agent.config import Settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.reasoners import HeuristicReasoner, PlanDecision, PlanStepModel


@pytest.fixture
def settings(tmp_path) -> Settings:
    # offline=True makes web_search and wikipedia fail fast, so results come from the local docs.
    # BM25 only, so results don't depend on whether this machine has an embedding model.
    return Settings(llm_mode="heuristic", offline=True, retrieval="bm25", db_path=str(tmp_path / "cp.sqlite"))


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


def test_one_sided_comparison_retries_and_reports_the_missing_subject(settings):
    agent = make_agent(settings)
    state = agent.ask("t", "Compare ERP and Zorblax")
    assert state["iteration"] == 2
    assert state["gaps"] == ["Zorblax"]
    assert all("zorblax" in s["query"].lower() for s in state["plan"])
    assert "I couldn't find evidence for Zorblax" in state["answer"]
    assert "enterprise resource planning" in state["answer"]
    assert "Sources:" in state["answer"]
    followup = agent.ask("t", "What is LangGraph?")
    assert "Zorblax" not in followup["answer"]


def test_comparison_recovers_from_a_search_that_only_returned_the_other_side(settings):
    from research_agent.tools import Tool

    agent = make_agent(settings)

    def lookup(query):
        if "mes" in query.lower() and query.lower() != "mes":
            return [{"title": "MES", "url": "mes", "snippet": "MES records work on the factory floor."}]
        return [
            {"title": "ERP and MES: ERP", "url": str(i), "snippet": "ERP handles finance and production planning."}
            for i in range(3)
        ]

    agent.registry.register(Tool("doc_search", "test", lookup, False))
    state = agent.ask("t", "What is the difference between ERP and MES?")
    assert state["iteration"] == 2 and not state["gaps"]
    assert "factory floor" in state["answer"] and "finance" in state["answer"]
    assert "incomplete" not in state["answer"]


def test_comparison_resolves_followup_and_prefers_the_two_specific_sections(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is ERP?")
    state = agent.ask("t", "How does it compare to MES for manufacturing?")
    assert state["iteration"] == 1
    assert "manufacturing_systems.md#erp" in state["answer"]
    assert "manufacturing_systems.md#mes" in state["answer"]
    assert "manufacturing_systems.md#wms" not in state["answer"]


@pytest.mark.parametrize(
    "question, subjects",
    [
        ("Compare ERP and MES", ["ERP", "MES"]),
        ("What is the difference between a reducer and a checkpointer?", ["reducer", "checkpointer"]),
        ("When should I use RAG versus finetuning?", ["RAG", "finetuning"]),
        ("Should I pick ERP vs MES for manufacturing?", ["ERP", "MES"]),
        ("Is it better to use BM25 or embeddings, BM25 vs embeddings?", []),
        ("Which is better: BM25 vs embeddings?", ["BM25", "embeddings"]),
        ("Compare the pros and cons of BM25.", []),
        ("What are the advantages and disadvantages of RAG compared to finetuning?", []),
        ("Is a checkpointer better with SQLite or Postgres, and how do they compare with each other?", []),
    ],
)
def test_comparison_needs_two_short_named_subjects(question, subjects):
    from research_agent.reasoners import comparison_subjects

    assert comparison_subjects(question, "LangGraph") == subjects


@pytest.mark.parametrize(
    "question, section",
    [
        ("Compare the pros and cons of BM25.", "#term-based-retrieval"),
        ("Should I pick ERP vs MES for manufacturing?", "manufacturing_systems.md#erp"),
    ],
)
def test_questions_that_only_look_like_comparisons_still_get_answers(settings, question, section):
    state = make_agent(settings).ask("t", question)
    assert "couldn't find" not in state["answer"]
    assert section in state["answer"]


def test_failed_model_check_replaces_the_unchecked_draft(settings, monkeypatch):
    def unavailable(*args):
        raise ConnectionError("judge unavailable")

    monkeypatch.setattr("research_agent.nodes.OllamaJudge.supports", unavailable)
    draft = "LangGraph runs exclusively on wind turbines [1]. It costs 999 dollars."
    agent = make_agent(settings.with_overrides(verify="model"), ScriptedReasoner([], [draft]))
    state = agent.ask("t", "What is LangGraph?")
    assert "wind turbines" not in state["answer"] and "999" not in state["answer"]
    assert "Sources:" in state["answer"]
    assert "verification failed" in state["answer"]
    assert "judge unavailable" in str(state["errors"])
    assert state["messages"][-1]["content"] == state["answer"]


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
    old = min(agent.state("t")["sources"], key=lambda s: s["id"])
    old_id = old["id"]
    # The sentence repeats the earlier source's words, so the citation check keeps it.
    reused = " ".join(old["snippet"].split()[:12])

    scripted = make_agent(settings, reasoner=ScriptedReasoner([], [f"{reused} [{old_id}] and invented [999]."]))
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


def test_source_list_needs_no_model_even_before_research(settings):
    agent = make_agent(settings, BrokenReasoner())
    empty = agent.ask("t", "List your sources.")
    assert not empty["errors"] and not empty["tool_log"]
    assert "no sources" in empty["answer"].lower()
    first = agent.ask("t", "What is LangGraph?")
    listing = agent.ask("t", "Which sources did you cite in that answer?")
    assert not listing["errors"] and not listing["tool_log"]
    assert listing["topic"] == first["topic"]
    assert "LangGraph" in listing["answer"]


@pytest.mark.parametrize("ask", ["Can you list your sources?", "Could you please show me the sources?"])
def test_a_polite_request_for_the_source_list_is_listed_from_memory(settings, ask):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    listing = agent.ask("t", ask)
    assert listing["tool_log"] == []
    assert "used" in listing["answer"] and "sources" in listing["answer"]

def test_new_question_about_sources_is_researched(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    state = agent.ask("t", "What sources of inventory errors occur in manufacturing?")
    assert state["route"] == "research" and state["tool_log"]


def test_tool_failures_are_reported_even_if_the_model_omits_them(settings):
    failing = Settings(**{**settings.__dict__, "offline": False, "fail_tools": frozenset({"web_search", "wikipedia"})})
    agent = make_agent(failing, reasoner=ScriptedReasoner([], ["LangGraph is a library [1]."]))
    answer = agent.ask("t", "What is LangGraph?")["answer"]
    assert "Note: some lookups failed" in answer
    assert answer.index("Note:") < answer.index("Sources:")


@pytest.mark.parametrize("msg", ["hi", "Hello!", "thanks", "thank you so much", "good morning", "hey there"])
def test_small_talk_skips_model_and_preserves_topic(settings, msg, monkeypatch):
    reasoner = HeuristicReasoner()
    agent = make_agent(settings, reasoner)
    previous = agent.ask("t", "What is LangGraph?")

    def unexpected_call(ctx):
        pytest.fail("A greeting called the reasoner")

    monkeypatch.setattr(reasoner, "plan", unexpected_call)
    monkeypatch.setattr(reasoner, "answer", unexpected_call)
    path = nodes_run(agent, "t", msg)
    state = agent.state("t")
    assert path == ["planner", "responder"]
    assert state["turn"] == previous["turn"] + 1
    assert state["topic"] == previous["topic"] == "LangGraph"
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


# The local model once planned only wikipedia('LangGraph') for "What is LangGraph?". Wikipedia
# has no LangGraph page, so it returned LangChain, the DOT language and unsolved maths problems.
# The evaluator counted 3 sources and the model guessed an answer from unrelated pages.
OFF_TOPIC_PAGES = [
    {"title": "LangChain", "url": "https://en.wikipedia.org/wiki/LangChain", "snippet": "LangChain is a framework for building applications with large language models."},
    {"title": "DOT (graph description language)", "url": "https://en.wikipedia.org/wiki/DOT", "snippet": "DOT is a graph description language."},
    {"title": "List of unsolved problems in mathematics", "url": "https://en.wikipedia.org/wiki/Unsolved", "snippet": "Many mathematical problems have not been solved."},
]


class EvidenceRecorder(ScriptedReasoner):
    """A scripted reasoner that remembers which sources reached the responder."""

    def answer(self, ctx):
        self.evidence_titles = [s["title"] for s in ctx.evidence]
        return super().answer(ctx)


def agent_with_off_topic_wikipedia(settings, reasoner):
    from research_agent.tools import Tool

    online = settings.with_overrides(offline=False)
    agent = make_agent(online, reasoner=reasoner)
    agent.registry.tools["wikipedia"] = Tool("wikipedia", "fake", lambda q: list(OFF_TOPIC_PAGES), needs_network=True)
    agent.registry.tools["web_search"] = Tool("web_search", "fake", lambda q: [], needs_network=True)
    return agent


def test_first_round_always_searches_local_docs_and_ignores_off_topic_pages(settings):
    wikipedia_only = PlanDecision(
        action="research", rationale="named concept", topic="LangGraph",
        steps=[PlanStepModel(tool="wikipedia", query="LangGraph")],
    )
    reasoner = EvidenceRecorder([wikipedia_only], [])
    agent = agent_with_off_topic_wikipedia(settings, reasoner)
    state = agent.ask("t", "What is LangGraph?")

    assert "doc_search" in [s["tool"] for s in state["plan"]], "round one should always search local docs"
    assert reasoner.evidence_titles, "the local LangGraph notes should reach the responder"
    assert not {"LangChain", "List of unsolved problems in mathematics"} & set(reasoner.evidence_titles)


def test_sources_that_never_mention_the_subject_trigger_another_round(settings):
    # doc_search for an unrelated query returns pages that never say "LangGraph".
    off_topic = PlanDecision(
        action="research", rationale="test", topic="LangGraph",
        steps=[PlanStepModel(tool="doc_search", query="manufacturing execution system")],
    )
    agent = make_agent(settings, reasoner=ScriptedReasoner([off_topic], []))
    path = nodes_run(agent, "t", "What is LangGraph?")

    assert path.count("planner") == 2, "no relevant source, so the evaluator should ask for another round"
    second_round = [c["query"].lower() for c in agent.state("t")["tool_log"] if c["round"] == 2]
    assert any("langgraph" in q for q in second_round), "the retry should search for the subject itself"


def test_follow_up_the_model_wants_to_answer_from_memory_is_researched(settings):
    # qwen3 answered "How do you evaluate it?" from the first turn's sources, which don't cover it.
    from_memory = PlanDecision(action="answer", rationale="known sources cover it", topic="RAG", steps=[])
    agent = make_agent(settings)
    agent.ask("t", "What is retrieval-augmented generation?")
    scripted = make_agent(settings, reasoner=ScriptedReasoner([from_memory], []))
    state = scripted.ask("t", "How do you evaluate it?")
    assert state["route"] == "research"
    assert state["plan"], "the offline planner's searches should be used"


def test_recap_the_model_answers_from_memory_stays_an_answer(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    from_memory = PlanDecision(action="answer", rationale="recap", topic="LangGraph", steps=[])
    scripted = make_agent(settings, reasoner=ScriptedReasoner([from_memory], []))
    assert scripted.ask("t", "Can you summarize what we found so far?")["route"] == "answer"


def test_plan_steps_run_in_parallel_and_keep_plan_order(settings):
    import time

    from research_agent.tools import Tool

    def slow(name: str, delay: float):
        def fn(query: str):
            time.sleep(delay)
            return [{"title": f"{name} LangGraph page", "url": f"https://{name}.example/langgraph", "snippet": "LangGraph keeps state."}]
        return fn

    plan = PlanDecision(
        action="research", rationale="test", topic="LangGraph",
        steps=[PlanStepModel(tool="wikipedia", query="LangGraph"), PlanStepModel(tool="web_search", query="LangGraph")],
    )
    agent = make_agent(settings.with_overrides(offline=False), reasoner=ScriptedReasoner([plan], []))
    # The first step is the slowest, so it finishes last.
    agent.registry.tools["wikipedia"] = Tool("wikipedia", "fake", slow("wiki", 0.6), needs_network=True)
    agent.registry.tools["web_search"] = Tool("web_search", "fake", slow("web", 0.3), needs_network=True)
    agent.registry.tools["doc_search"] = Tool("doc_search", "fake", slow("docs", 0.3), needs_network=False)

    start = time.perf_counter()
    state = agent.ask("t", "What is LangGraph?")
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0, f"three searches of 0.6, 0.3 and 0.3 s took {elapsed:.2f} s, so they ran one after another"
    first_three = [s["url"] for s in sorted(state["sources"], key=lambda s: s["id"])][:3]
    assert first_three == ["https://wiki.example/langgraph", "https://web.example/langgraph", "https://docs.example/langgraph"]
    assert all(c["seconds"] >= 0.3 for c in state["tool_log"])


def test_footnote_marks_in_a_web_snippet_never_become_citations(settings):
    # A live search returned a snippet with the page's own footnotes, and they were
    # published as this conversation's citation numbers [2][4].
    from research_agent.tools import Tool, _clean

    snippet = "Perseverance is a car-sized Mars rover.[2] It landed in Jezero crater in 2021.[3][4] [citation needed]"
    assert "[" not in _clean(snippet)

    def search(query):
        # Four results, so the footnote numbers [2] to [4] match real source ids.
        pages = [("Perseverance (rover)", snippet)] + [(f"Mars rover page {i}", f"Perseverance Mars rover facts, part {i}.") for i in (2, 3, 4)]
        return [{"title": title, "url": f"https://example.com/{n}", "snippet": _clean(text)} for n, (title, text) in enumerate(pages)]

    agent = make_agent(settings.with_overrides(offline=False))
    for name in ("web_search", "wikipedia", "doc_search"):
        agent.registry.tools[name] = Tool(name, "fake", search, needs_network=False)
    answer = agent.ask("t", "What is the Mars rover Perseverance?")["answer"]
    first_line = next(line for line in answer.splitlines() if "car-sized" in line)
    assert re.findall(r"\[(\d+)\]", first_line) == ["1", "1"]


def test_a_repeated_source_gives_each_turn_its_own_passage(settings, tmp_path):
    # Two facts in one section. The second question retrieves the December passage of
    # the same section, and the answer used to repeat the first turn's April passage.
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "plant.md").write_text(
        "# Plant\n\n## Maintenance schedule\n\n"
        "The amber inspection of the press line happens every April. Crews check hydraulic seals and guards. "
        "Results go into the maintenance log. Supervisors sign the log. Spare parts are ordered after review. "
        "The violet calibration of the scales happens every December. Technicians use certified weights.\n",
        encoding="utf-8",
    )
    agent = make_agent(settings.with_overrides(kb_dir=str(kb)))
    agent.ask("t", "When is the amber inspection?")
    state = agent.ask("t", "When is the violet calibration of the scales?")
    assert "December" in state["answer"]
    assert len(state["sources"]) == 1, "the section keeps one citation number"


def test_when_every_tool_fails_the_agent_says_so_instead_of_recapping(settings):
    from research_agent.tools import Tool

    agent = make_agent(settings)
    agent.ask("t", "What is a WMS?")

    def down(query):
        raise RuntimeError("service down")

    for name in list(agent.registry.tools):
        agent.registry.tools[name] = Tool(name, "down", down, needs_network=False)
    state = agent.ask("t", "How tall is Mount Fuji?")
    assert state["route"] == "research"
    assert "couldn't find" in state["answer"]
    assert "Recap" not in state["answer"]
    assert not re.search(r"\[\d+\]", state["answer"])


def test_off_topic_results_are_not_cited_after_the_retry(settings):
    from research_agent.tools import Tool

    lavender = [{"title": "Lavender nursery", "url": "https://example.com/lavender", "snippet": "Our nursery grows lavender and rosemary."}]
    agent = make_agent(settings)
    for name in list(agent.registry.tools):
        agent.registry.tools[name] = Tool(name, "fake", lambda q: list(lavender), needs_network=False)
    state = agent.ask("t", "Who discovered Neptune?")
    assert "couldn't find" in state["answer"]
    assert "[1]" not in state["answer"]


def test_offline_mode_neither_calls_web_tools_nor_reports_an_outage(settings):
    state = make_agent(settings).ask("t", "What is a WMS?")
    assert {c["tool"] for c in state["tool_log"]} == {"doc_search"}
    assert not any(" failed: " in e for e in state["errors"])
    assert "failed" not in state["answer"]


@pytest.mark.parametrize("question", ["Summarize how LangGraph checkpoints work", "Can you summarize LangGraph for me?"])
def test_summarize_a_topic_is_researched_not_recapped(settings, question):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    assert agent.ask("t", question)["route"] == "research"


@pytest.mark.parametrize("question", ["Summarize our conversation", "Can you summarize what we found so far?", "Recap please"])
def test_summarize_the_conversation_is_a_recap(settings, question):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    assert agent.ask("t", question)["route"] == "answer"


def test_sources_of_that_answer_lists_only_what_it_cited(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    last = agent.ask("t", "What is a warehouse management system?")["answer"]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", last.split("\n\nSources:")[0])}
    everything = {s["id"] for s in agent.state("t")["sources"]}
    assert cited and cited < everything, "the test needs earlier sources the last answer didn't cite"

    listing = agent.ask("t", "Which sources did you cite in that answer?")["answer"]
    assert {int(n) for n in re.findall(r"^- \[(\d+)\]", listing, re.M)} == cited


def test_heuristic_answer_uses_the_passage_whose_heading_matches(settings):
    # The "Evaluating RAG" section never repeats "evaluate" or "RAG" in its text, only in its heading.
    answer = make_agent(settings).ask("t", "How do you evaluate a RAG system?")["answer"]
    first_point = next(line for line in answer.splitlines() if line.startswith("- "))
    assert "recall at k" in first_point


@pytest.mark.parametrize(
    "bad",
    [{"max_results": 0}, {"max_iterations": 0}, {"verify": "strict"}, {"retrieval": "vector"}, {"min_similarity": 1.5}],
)
def test_bad_settings_are_rejected_at_startup(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        Settings(**bad)


def test_cli_reports_a_bad_setting_instead_of_crashing(monkeypatch, capsys):
    from research_agent.cli import main

    monkeypatch.setenv("RA_MAX_RESULTS", "three")
    assert main(["--ask", "hi"]) == 2
    assert "RA_MAX_RESULTS must be a number" in capsys.readouterr().err


def test_a_long_research_budget_never_hits_the_graph_step_limit(settings):
    # Nothing in the knowledge base matches, so every allowed round runs.
    state = make_agent(settings.with_overrides(max_iterations=12)).ask("t", "zxqv flurble wobnik")
    assert state["iteration"] == 12


class GatedReasoner(HeuristicReasoner):
    """Signals when its planner starts, then waits until the test lets it go on."""

    def __init__(self, gate=None):
        import threading

        self.started, self.gate = threading.Event(), gate

    def plan(self, ctx):
        self.started.set()
        if self.gate:
            self.gate.wait(10)
        return super().plan(ctx)


def test_overlapping_turns_on_one_thread_run_one_after_the_other(settings):
    import threading

    gate = threading.Event()
    first, second = GatedReasoner(gate), GatedReasoner()
    # Two agents with their own connections to one database stand in for two CLI windows.
    agents = [make_agent(settings, first), make_agent(settings, second)]
    results = {}
    runs = [
        threading.Thread(target=lambda: results.setdefault("lg", agents[0].ask("t", "What is LangGraph?"))),
        threading.Thread(target=lambda: results.setdefault("wms", agents[1].ask("t", "What is a WMS?"))),
    ]
    runs[0].start()
    assert first.started.wait(5)
    runs[1].start()
    assert not second.started.wait(0.5), "the second turn must wait for the first"
    gate.set()
    for run in runs:
        run.join(20)

    questions = [m["content"] for m in make_agent(settings).state("t")["messages"] if m["role"] == "user"]
    assert questions == ["What is LangGraph?", "What is a WMS?"]
    assert results["wms"]["question"] == "What is a WMS?", "ask() returns its own turn's state"


def test_model_cannot_turn_an_empty_retry_into_a_recap(settings):
    search = PlanDecision(action="research", topic="neon", rationale="test",
                          steps=[PlanStepModel(tool="doc_search", query="neon")])
    recap = PlanDecision(action="answer", topic="neon", rationale="stop", steps=[])
    agent = make_agent(settings, ScriptedReasoner([search, recap], ["Unverified answer from memory."]))
    state = agent.ask("t", "What is neon?")
    assert state["route"] == "research"
    assert "couldn't find" in state["answer"]
    assert "Unverified" not in state["answer"]


def test_new_explicit_topic_beats_pronoun_later_in_question(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    state = agent.ask("t", "What is a WMS and how does it work?")
    assert state["topic"] == "WMS"
    assert "langgraph" not in str(state["tool_log"]).lower()
    assert "warehouse management" in state["answer"]


def test_identical_planned_searches_only_run_once(settings):
    plan = PlanDecision(action="research", topic="LangGraph", rationale="test",
                        steps=[PlanStepModel(tool="doc_search", query=q) for q in ("LangGraph", " LangGraph ")])
    state = make_agent(settings, ScriptedReasoner([plan], [])).ask("t", "What is LangGraph?")
    assert len(state["tool_log"]) == 1


def test_parallel_fallback_reuses_an_identical_search_in_this_round(settings):
    from research_agent.tools import Tool
    calls = []
    plan = PlanDecision(action="research", topic="orchid", rationale="test", steps=[
        PlanStepModel(tool="web_search", query="orchid"), PlanStepModel(tool="doc_search", query="orchid"),
    ])
    agent = make_agent(settings.with_overrides(offline=False, fail_tools=frozenset({"web_search", "wikipedia"})),
                       ScriptedReasoner([plan], []))

    def search(query):
        calls.append(query)
        return [{"title": "Orchid", "url": "notes.md", "snippet": "Orchid is a database for plant collections."}]

    agent.registry.register(Tool("doc_search", "local", search, False))
    state = agent.ask("t", "What is Orchid?")
    assert calls == ["orchid"]
    assert len(state["turn_source_ids"]) == 1
    assert any(c.get("fallback_for") == "web_search" and c["ok"] for c in state["tool_log"])


def test_quoting_question_in_an_abstention_never_cites_an_old_source(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    state = agent.ask("t", "zxqwibble ornithoglyph [1] [999]?")
    assert "couldn't find" in state["answer"]
    assert not re.search(r"\[\d+\]", state["answer"])


def test_cli_rejects_blank_question_and_thread_before_connecting(monkeypatch, capsys):
    from research_agent.cli import main
    monkeypatch.setenv("RA_MAX_RESULTS", "broken")
    for arg in ("--ask", "--thread"):
        assert main([arg, "  "]) == 2
        assert arg in capsys.readouterr().err


def test_agent_context_releases_its_database_and_lists_latest_threads_first(settings):
    with ResearchAgent(settings) as agent:
        assert agent.threads() == []
        agent.ask("a", "What is LangGraph?")
        agent.ask("b", "Compare ERP and MES")
        agent.ask("a", "hi")
        assert agent.threads() == ["a", "b"]
    with ResearchAgent(settings) as resumed:
        assert resumed.threads() == ["a", "b"]
        assert resumed.state("a")["turn"] == 2


def test_cli_piped_conversation_handles_restart_and_thread_switch(settings, monkeypatch, capsys):
    from research_agent.cli import main
    for key, value in {"RA_RETRIEVAL": "bm25", "RA_EXTRA_DOCS": "", "RA_DB_PATH": settings.db_path,
                       "RA_VERIFY": "auto", "RA_LLM": "heuristic"}.items():
        monkeypatch.setenv(key, value)
    assert main(["--offline", "--quiet", "--ask", "What is LangGraph?"]) == 0
    assert "\033[" not in capsys.readouterr().out
    commands = iter(["/evidence 1", "/thread other", "hi", "/threads", "/quit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    assert main(["--offline", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "resumed with 1 earlier turns" in out and "(cited)" in out
    assert "other, default" in out


def test_a_recap_keeps_its_sentences_about_the_conversation_under_the_model_check(settings, monkeypatch):
    # The judge sees sources, not the conversation, so it rejected every sentence of a recap.
    from research_agent.grounding import OllamaJudge, SupportVerdict

    monkeypatch.setattr(OllamaJudge, "supports", lambda self, claim, sources: SupportVerdict(
        reason="x", verdict="supported" if "library" in claim else "not_supported"))
    agent = make_agent(settings.with_overrides(verify="model"),
                       ScriptedReasoner([], ["LangGraph is a library [1].", "You first asked what LangGraph is."]))
    agent.ask("t", "What is LangGraph?")
    state = agent.ask("t", "Summarize our conversation so far")
    assert state["route"] == "answer"
    assert "You first asked what LangGraph is." in state["answer"]
    assert not state["citation_checks"]


def test_a_recap_keeps_a_later_turns_citation_of_a_reused_source(settings, tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "plant.md").write_text(
        "# Plant\n\n## Maintenance schedule\n\n"
        "The amber inspection of the press line happens every April. Crews check hydraulic seals and guards. "
        "Results go into the maintenance log. Supervisors sign the log. Spare parts are ordered after review. "
        "The violet calibration of the scales happens every December. Technicians use certified weights.\n",
        encoding="utf-8",
    )
    agent = make_agent(settings.with_overrides(kb_dir=str(kb)))
    agent.ask("t", "When is the amber inspection?")
    agent.ask("t", "When is the violet calibration of the scales?")
    assert not agent.ask("t", "Recap please")["citation_checks"]


@pytest.mark.parametrize("first", ["What is ERP used for?", "What is ERP good for?", "What is ERP for?"])
def test_a_comparison_follow_up_resolves_it_to_the_subject_not_the_question_wording(settings, first):
    agent = make_agent(settings)
    agent.ask("t", first)
    state = agent.ask("t", "How does it compare to MES?")
    assert state["comparison"] == ["ERP", "MES"]
    assert not state["gaps"]
    assert "couldn't find evidence" not in state["answer"]


@pytest.mark.parametrize("value, expected", [("Ollama", "ollama"), (" HEURISTIC ", "heuristic"), ("", "auto")])
def test_mode_settings_ignore_case_and_treat_empty_as_the_default(monkeypatch, value, expected):
    from research_agent.config import load_settings
    for name in ("RA_LLM", "RA_VERIFY", "RA_RETRIEVAL"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("RA_LLM", value)
    settings = load_settings()
    assert settings.llm_mode == expected
    assert settings.verify == "auto" and settings.retrieval == "auto"


def test_a_draft_left_with_only_a_heading_after_deletion_says_it_found_nothing(settings, monkeypatch):
    from research_agent.grounding import OllamaJudge, SupportVerdict

    monkeypatch.setattr(OllamaJudge, "supports", lambda self, claim, sources: SupportVerdict(reason="x", verdict="not_supported"))
    from research_agent.grounding import is_assertion

    draft = "Key points:\n- LangGraph runs on wind turbines [1]."
    assert not is_assertion("Key points:"), "a known lead-in survives the check on its own"
    state = make_agent(settings.with_overrides(verify="model"), ScriptedReasoner([], [draft])).ask("t", "What is LangGraph?")
    assert state["answer"].startswith("I couldn't find sources that support an answer")
    assert "Key points" not in state["answer"] and "wind" not in state["answer"]
    assert [c["action"] for c in state["citation_checks"]] == ["deleted"]


@pytest.mark.parametrize("question, sides", [
    ("Compare ERP and MES in a factory", ["ERP", "MES"]),
    ("Compare ERP and MES in the plant", ["ERP", "MES"]),
])
def test_a_comparison_ignores_the_setting_after_the_second_subject(settings, question, sides):
    state = make_agent(settings).ask("t", question)
    assert state["comparison"] == sides
    assert not state["gaps"]


def test_a_follow_up_comparison_drops_purpose_and_setting_words_from_the_topic(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is ERP used for in manufacturing?")
    assert agent.ask("t", "How does it compare to MES?")["comparison"] == ["ERP", "MES"]


def test_a_model_draft_that_is_only_a_footer_is_reported_as_a_fallback(settings):
    from research_agent.nodes import fallback_notes

    class FakeModel(ScriptedReasoner):
        name = "ollama"

    agent = make_agent(settings.with_overrides(verify="off"), FakeModel([], ["Sources:\n[1] LangGraph"]))
    state = agent.ask("t", "What is LangGraph?")
    assert fallback_notes(state["errors"])


@pytest.mark.parametrize("question, sides", [
    ("Compare ERP and MES in detail", ["ERP", "MES"]),
    ("How does ERP compare to MES in terms of cost and features?", ["ERP", "MES"]),
])
def test_comparison_criteria_are_not_part_of_the_subject(question, sides):
    from research_agent.reasoners import comparison_subjects
    assert comparison_subjects(question, "") == sides


def test_a_follow_up_comparison_after_a_question_with_a_setting(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is ERP in factories?")
    state = agent.ask("t", "How does it compare to MES?")
    assert state["comparison"] == ["ERP", "MES"]
    assert not state["gaps"]


@pytest.mark.parametrize("question", [
    "Which sources did you cite in your answer?",
    "Which sources did you use for that?",
])
def test_a_question_about_the_last_answers_sources_lists_them_from_memory(settings, question):
    agent = make_agent(settings)
    last = agent.ask("t", "Compare ERP and MES")["answer"]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", last.split("\n\nSources:")[0])}
    state = agent.ask("t", question)
    assert state["route"] == "answer"
    assert {int(n) for n in re.findall(r"^- \[(\d+)\]", state["answer"], re.M)} == cited


@pytest.mark.parametrize("question", ["Which sources did you cite?", "Which sources have you cited so far?"])
def test_a_request_for_cited_sources_lists_only_cited_ones(settings, question):
    agent = make_agent(settings)
    last = agent.ask("t", "Compare ERP and MES")["answer"]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", last.split("\n\nSources:")[0])}
    assert cited < {s["id"] for s in agent.state("t")["sources"]}, "the test needs uncited sources"
    listing = agent.ask("t", question)["answer"]
    assert {int(n) for n in re.findall(r"^- \[(\d+)\]", listing, re.M)} == cited


def test_a_summary_of_research_on_a_new_subject_is_researched(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    state = agent.ask("t", "Summarize the research on ERP.")
    assert state["route"] == "research"
    assert "ERP" in state["answer"]


@pytest.mark.parametrize("draft", ["[999]", "[1]"])
def test_a_draft_of_bare_citation_numbers_becomes_the_abstention(settings, draft):
    state = make_agent(settings, ScriptedReasoner([], [draft])).ask("t", "What is LangGraph?")
    assert state["answer"].startswith("I couldn't find sources that support an answer")
    assert "Sources:" not in state["answer"]


def test_a_follow_up_comparison_uses_the_named_subject_not_the_models_topic(settings):
    # A model names the topic "LangGraph state management"; "it" still means LangGraph.
    def plan(topic):
        return PlanDecision(action="research", rationale="r", topic=topic,
                            steps=[PlanStepModel(tool="doc_search", query="LangGraph")])

    agent = make_agent(settings, ScriptedReasoner([plan("LangGraph state management")] * 4, []))
    agent.ask("t", "What is LangGraph and how does it keep state between steps?")
    state = agent.ask("t", "How does it compare to a plain ReAct loop?")
    assert state["comparison"][0] == "LangGraph"


@pytest.mark.parametrize("question", [
    "Compare ERP and MES by cost", "Compare ERP and MES on cost", "Compare ERP and MES briefly",
    "Compare ERP and MES side by side",
])
def test_comparison_instructions_are_not_part_of_the_subject(question):
    from research_agent.reasoners import comparison_subjects
    assert comparison_subjects(question, "") == ["ERP", "MES"]


def test_sources_for_my_last_question_lists_only_the_last_answers_citations(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is LangGraph?")
    last = agent.ask("t", "Compare ERP and MES")["answer"]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", last.split("\n\nSources:")[0])}
    listing = agent.ask("t", "Which sources did you cite for my last question?")["answer"]
    assert {int(n) for n in re.findall(r"^- \[(\d+)\]", listing, re.M)} == cited


def test_listing_sources_does_not_change_what_the_agent_says_it_cited(settings):
    agent = make_agent(settings)
    agent.ask("t", "Compare ERP and MES")
    first = agent.ask("t", "Which sources did you cite?")["answer"]
    agent.ask("t", "List your sources")
    assert agent.ask("t", "Which sources did you cite?")["answer"] == first


@pytest.mark.parametrize("question, subject", [
    ("What does an ERP system do in a factory?", "ERP"),
    ("What is a WMS responsible for?", "WMS"),
    ("What does an MES record on the shop floor?", "MES"),
])
def test_the_named_subject_is_the_name_not_search_keywords(question, subject):
    from research_agent.reasoners import named_subject
    assert named_subject(question) == subject


def test_a_comparison_after_a_what_does_question_finds_both_sides(settings):
    agent = make_agent(settings)
    agent.ask("t", "What does an ERP system do in a factory?")
    state = agent.ask("t", "How does it compare to MES?")
    assert state["comparison"] == ["ERP", "MES"] and not state["gaps"]


def test_sources_cited_in_the_answer_means_the_last_answer(settings):
    agent = make_agent(settings)
    agent.ask("t", "Compare ERP and MES")
    last = agent.ask("t", "What is LangGraph?")["answer"]
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", last.split("\n\nSources:")[0])}
    listing = agent.ask("t", "Which sources did you cite in the answer?")["answer"]
    assert {int(n) for n in re.findall(r"^- \[(\d+)\]", listing, re.M)} == cited


def test_build_graph_resolves_the_automatic_citation_check(settings):
    from research_agent.graph import build_graph
    from research_agent.state import new_turn_input
    from research_agent.tools import ToolRegistry

    auto = settings.with_overrides(verify="auto")
    graph = build_graph(ScriptedReasoner([], ["An MES handles payroll for factory workers [1]."]), ToolRegistry(auto), auto)
    state = graph.invoke(new_turn_input("What is LangGraph?"))
    assert "payroll" not in state["answer"].split("\n\nSources:")[0] or "[1]" not in state["answer"].split("\n\nSources:")[0]


@pytest.mark.parametrize("question, previous, subject", [
    ("How does BM25 rank documents?", "", "BM25"),
    ("How does a checkpointer work?", "", "checkpointer"),
    ("What does ERP do and how does it differ from MES?", "LangGraph", "ERP"),
    ("How does it handle errors?", "LangGraph", "LangGraph"),
])
def test_named_subject_in_how_does_questions(question, previous, subject):
    from research_agent.reasoners import named_subject
    assert named_subject(question, previous) == subject


def test_a_comparison_after_a_how_does_question_finds_both_sides(settings):
    agent = make_agent(settings)
    agent.ask("t", "How does BM25 rank documents?")
    state = agent.ask("t", "How does it compare to embeddings?")
    assert state["comparison"] == ["BM25", "embeddings"] and not state["gaps"]


@pytest.mark.parametrize("middle", [
    "What does ERP do and how does it differ from MES?",
    "Compare ERP and MES",
])
def test_followup_searches_the_new_subject_after_restart(settings, middle):
    with ResearchAgent(settings) as agent:
        agent.ask("t", "What is LangGraph?")
        changed = agent.ask("t", middle)
    with ResearchAgent(settings) as resumed:
        state = resumed.ask("t", "How does it compare to WMS?")
    assert state["comparison"] == ["ERP", "WMS"]
    assert {c["query"] for c in state["tool_log"]} == {"ERP", "WMS"}
    assert "manufacturing_systems.md#erp" in state["answer"]
    assert "manufacturing_systems.md#wms" in state["answer"]
    assert "langgraph" not in str(changed["tool_log"]).lower()


def test_intervening_pronoun_question_keeps_the_subject(settings):
    with ResearchAgent(settings) as agent:
        agent.ask("t", "What is ERP?")
        agent.ask("t", "How do you use it?")
        state = agent.ask("t", "How does it compare to WMS?")
    assert state["comparison"] == ["ERP", "WMS"]
    assert "manufacturing_systems.md#erp" in state["answer"]


def test_summarize_your_answer_about_a_subject_is_a_recap(settings):
    agent = make_agent(settings)
    agent.ask("t", "What is ERP?")
    state = agent.ask("t", "Summarize your answer about ERP.")
    assert state["route"] == "answer"


def test_recap_about_open_source_is_not_a_source_listing(settings):
    with ResearchAgent(settings) as agent:
        agent.ask("t", "What is LangGraph?")
        recap = agent.ask("t", "Summarize your answer about open-source software.")
    assert "Recap" in recap["answer"] and "LangGraph" in recap["answer"]


def test_reopening_a_legacy_local_citation_preserves_its_number(settings):
    with ResearchAgent(settings) as agent:
        first = agent.ask("t", "What is LangGraph?")
        old = [{k: v for k, v in s.items() if k != "document_id"} for s in first["sources"]]
        agent.graph.update_state({"configurable": {"thread_id": "t"}}, {"sources": old})
    with ResearchAgent(settings) as agent:
        second = agent.ask("t", "What is LangGraph?")
    assert first["turn_source_ids"] == second["turn_source_ids"]
    assert len(first["sources"]) == len(second["sources"])


def test_the_lock_follows_a_passed_in_checkpointer(tmp_path):
    shared = str(tmp_path / "shared.sqlite")
    one = ResearchAgent(Settings(offline=True, llm_mode="heuristic", retrieval="bm25", db_path=shared))
    two = ResearchAgent(Settings(offline=True, llm_mode="heuristic", retrieval="bm25", db_path=str(tmp_path / "other.sqlite")),
                        checkpointer=open_checkpointer(shared))
    assert one._lock_path == two._lock_path
