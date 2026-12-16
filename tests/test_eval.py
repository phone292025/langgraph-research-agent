"""The eval scripts' own scoring, checked offline with scripted answers and a fake judge."""

from __future__ import annotations

import json

import pytest

from eval import quality
from eval.run_eval import eval_answer_sources, eval_retrieval
from research_agent.config import Settings
from research_agent.graph import ResearchAgent, open_checkpointer
from research_agent.grounding import SupportVerdict, RelevanceVerdict
from research_agent.tools import ToolRegistry
from tests.test_agent import ScriptedReasoner


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(llm_mode="heuristic", offline=True, retrieval="bm25", verify="off", db_path=str(tmp_path / "cp.sqlite"))


class KeywordJudge:
    """Rejects claims about wind turbines; everything else is supported and relevant."""

    version = "test"

    def supports(self, claim, sources):
        return SupportVerdict(reason="test", verdict="not_supported" if "wind" in claim else "supported")

    def relevant(self, question, answer):
        return RelevanceVerdict(reason="test", verdict="relevant")


def scored(settings: Settings, answer: str) -> dict:
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], [answer]), checkpointer=open_checkpointer(settings.db_path))
    row = quality.run_case(agent, {"id": "x", "ask": "What is LangGraph?", "expect_docs": ["langgraph.md"]}, "t")
    quality.judge_case(KeywordJudge(), row)
    return row


def test_an_uncited_false_sentence_makes_the_answer_unfaithful(settings):
    # The responder strips the invented [999]; the sentence must still be scored.
    row = scored(settings, "LangGraph runs exclusively on wind turbines [999].")
    assert [c["text"] for c in row["claims"]] == ["LangGraph runs exclusively on wind turbines."]
    assert row["faithful"] is False
    assert quality.summarize([row], judged=False)["citation_coverage"] == "0/1"


def test_an_answer_that_only_abstains_is_not_counted_as_faithful(settings):
    row = scored(settings, "I couldn't find sources that answer this.")
    assert row["claims"] == [] and row["abstentions"] == 1
    assert row["faithful"] is None
    assert quality.summarize([row], judged=False)["citation_coverage"] == "-"


def test_responder_notes_are_not_scored_as_claims(settings):
    row = scored(settings, "A checkpointer saves state after every node [1].")
    assert len(row["claims"]) == 1 and row["faithful"] is True


def test_first_citation_metric_uses_reading_order_and_counts_missing_citations(settings):
    answers = [
        "More detail [2]. The definition [1].",
        "The definition [1]. More detail [2].",
        "No citation.",
    ]
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], answers))
    case = {"id": "x", "ask": "What is LangGraph?", "expect_docs": ["langgraph.md#what-langgraph-is"]}
    try:
        rows = [quality.run_case(agent, case, str(i)) for i in range(3)]
        summary = quality.summarize(rows, judged=False)
        assert summary["cited_expected"] == "2/3"
        assert summary["first_citation_expected"] == "1/3"
    finally:
        agent.checkpointer.conn.close()


def test_a_failed_search_never_passes_a_no_match_case(tmp_path):
    broken = Settings(offline=True, retrieval="bm25", fail_tools=("doc_search",), db_path=str(tmp_path / "cp.sqlite"))
    scores, failures = eval_retrieval([{"query": "sourdough starter", "expect_none": True}], ToolRegistry(broken), False)
    assert scores["none"] == [0, 1]
    assert "error" in failures[0]


def test_answer_eval_requires_a_citation_in_the_body(settings):
    cases = [{"query": "What is LangGraph?", "expect_doc": "langgraph.md#what-langgraph-is"}] * 2
    answers = ["LangGraph is a library.\n\nSources:\n[1] Notes", "LangGraph is a library [1]."]
    agent = ResearchAgent(settings, reasoner=ScriptedReasoner([], answers))
    try:
        scores, failures = eval_answer_sources(cases, agent, False)
        assert scores == {"keyword": [1, 2]}
        assert len(failures) == 1
    finally:
        agent.checkpointer.conn.close()


def test_answer_eval_does_not_credit_an_outage_as_abstention(settings):
    agent = ResearchAgent(settings.with_overrides(fail_tools=frozenset({"doc_search"})))
    try:
        scores, failures = eval_answer_sources([{"query": "sourdough bread", "expect_none": True}], agent, False)
        assert scores == {"abstention": [0, 1]}
        assert "unavailable" in failures[0]
    finally:
        agent.checkpointer.conn.close()


def test_heuristic_fallback_cannot_earn_credit_for_model_citations(settings):
    from tests.test_agent import BrokenReasoner

    with ResearchAgent(settings, reasoner=BrokenReasoner()) as agent:
        cases = [{"query": "What is LangGraph?", "expect_doc": "langgraph.md#what-langgraph-is"}]
        scores, failures = eval_answer_sources(cases, agent, False)
    assert scores == {"keyword": [0, 1]}
    assert len(failures) == 1 and "fell back" in failures[0]


def test_judge_only_fails_without_a_judge(monkeypatch):
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "test: no server")))
    assert quality.main(["--judge-only"]) == 1


def test_a_stopped_run_saves_finished_cases_and_resumes(monkeypatch, tmp_path):
    # main() reads RA_* settings; keep this machine's .env (an extra PDF, embeddings) out of it.
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_VERIFY", "auto")  # a model check here would call a real Ollama server
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "test: no server")))
    real_run_case = quality.run_case
    calls = []

    def flaky(agent, case, thread):
        calls.append(case["id"])
        if len(calls) == 2:
            raise TimeoutError("judge timed out")
        return real_run_case(agent, case, thread)

    monkeypatch.setattr(quality, "run_case", flaky)
    with pytest.raises(TimeoutError):
        quality.main(["--llm", "heuristic", "--limit", "3"])
    [partial] = tmp_path.glob("*.partial.jsonl")
    assert len(partial.read_text(encoding="utf-8").splitlines()) == 2, "header plus the one finished case"

    assert quality.main(["--resume", str(partial)]) == 0
    first, failed, *resumed = calls
    assert resumed[0] == failed and len(resumed) == 2, "the resumed run starts at the case that failed"
    [result] = tmp_path.glob("*.json")
    assert [r["id"] for r in json.loads(result.read_text(encoding="utf-8"))["rows"]] == [first, *resumed]
    assert not partial.exists()


def test_resume_rejects_wrong_filename_without_changing_input(tmp_path, monkeypatch):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    source = tmp_path / "important.json"
    data = json.dumps({"llm": "heuristic", "verify_arg": "off", "limit": 1, "label": ""})
    source.write_text(data)
    with pytest.raises(SystemExit) as exc:
        quality.main(["--resume", str(source)])
    assert exc.value.code == 2
    assert source.read_text() == data


def test_resume_rejects_existing_final_output(tmp_path):
    partial = tmp_path / "run.partial.jsonl"
    partial.write_text('{"llm": "heuristic"}')
    final = tmp_path / "run.json"
    final.write_text("keep")
    with pytest.raises(ValueError, match="already exist"):
        quality.load_partial(partial)
    assert final.read_text() == "keep"


def test_eval_does_not_pass_a_requested_model_run_on_a_fallback(tmp_path, monkeypatch):
    from eval import run_eval
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    monkeypatch.setattr("sys.argv", ["run_eval", "--llm", "ollama"])
    monkeypatch.setattr(run_eval, "CASES", tmp_path / "cases.json")
    run_eval.CASES.write_text(json.dumps({"version": 1, "retrieval": [], "conversations": []}))
    assert run_eval.main() != 0


def test_quality_model_run_refuses_silent_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    assert quality.main(["--llm", "ollama", "--limit", "1"]) != 0
    assert not list(tmp_path.glob("*.json"))


def test_judge_only_signals_disagreement(monkeypatch):
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (True, "ok")))
    monkeypatch.setattr(quality, "check_judge", lambda judge: {"agree": 19, "total": 20})
    assert quality.main(["--judge-only"]) != 0


def _ollama_up_but_every_call_times_out(monkeypatch):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (True, "ok")))

    def timeout(*args, **kwargs):
        raise TimeoutError("model timed out")

    monkeypatch.setattr(quality.OllamaReasoner, "chat", timeout)


def test_run_eval_fails_a_model_run_whose_turns_fell_back_to_the_heuristic(tmp_path, monkeypatch):
    from eval import run_eval
    _ollama_up_but_every_call_times_out(monkeypatch)
    monkeypatch.setenv("RA_VERIFY", "lexical")
    monkeypatch.setattr("sys.argv", ["run_eval", "--llm", "ollama"])
    monkeypatch.setattr(run_eval, "CASES", tmp_path / "cases.json")
    run_eval.CASES.write_text(json.dumps({"version": 1, "retrieval": [], "conversations": [
        {"name": "x", "turns": [{"ask": "What is LangGraph?", "route": "research"}]}]}))
    assert run_eval.main() != 0


def test_quality_fails_a_model_run_whose_turns_fell_back_to_the_heuristic(tmp_path, monkeypatch):
    _ollama_up_but_every_call_times_out(monkeypatch)
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality, "check_judge", lambda judge: {"agree": 20, "total": 20})
    monkeypatch.setattr(quality, "judge_case", lambda judge, row: row.update(
        relevant=True, faithful=True, claims=[dict(c, judge="supported") for c in row["claims"]]))
    monkeypatch.setattr(quality, "summarize", lambda rows, judged: {})
    assert quality.main(["--llm", "ollama", "--verify", "lexical", "--limit", "1"]) != 0


def test_book_cases_require_an_indexed_page_even_for_folder_inputs(tmp_path, monkeypatch):
    import pypdf
    from types import SimpleNamespace

    docs = tmp_path / "docs"
    docs.mkdir()
    settings = Settings(kb_dir=str(tmp_path), extra_docs=(str(docs),), retrieval="bm25")
    assert not ToolRegistry(settings).has_pdf_pages
    (docs / "book.pdf").touch()
    reader = SimpleNamespace(outline=[], pages=[])
    monkeypatch.setattr(pypdf, "PdfReader", lambda path: reader)
    assert not ToolRegistry(settings).has_pdf_pages
    reader.pages.append(SimpleNamespace(extract_text=lambda: "Orchid flower prices. " * 10))
    assert ToolRegistry(settings).has_pdf_pages


def test_quality_fails_a_resumed_run_whose_earlier_case_lost_embeddings(monkeypatch, tmp_path):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_VERIFY", "lexical")
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    real_run_case = quality.run_case
    calls = []

    def downgraded_then_stopped(agent, case, thread):
        calls.append(case["id"])
        if len(calls) == 2:
            raise TimeoutError("stopped")
        row = real_run_case(agent, case, thread)
        if len(calls) == 1:
            row["retrieval_warning"] = "embeddings failed; doc_search used BM25 for the rest of the run"
        return row

    monkeypatch.setattr(quality, "run_case", downgraded_then_stopped)
    with pytest.raises(TimeoutError):
        quality.main(["--llm", "heuristic", "--limit", "2"])
    [partial] = tmp_path.glob("*.partial.jsonl")
    assert quality.main(["--resume", str(partial)]) != 0


def test_quality_fails_when_every_lookup_failed(monkeypatch, tmp_path):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_VERIFY", "lexical")
    monkeypatch.setenv("RA_FAIL_TOOLS", "doc_search")
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    assert quality.main(["--llm", "heuristic", "--limit", "1"]) != 0
    [result] = tmp_path.glob("*.json")
    row = json.loads(result.read_text(encoding="utf-8"))["rows"][0]
    assert not row["claims"], "the agent's own lookup diagnostics are not claims"


def test_a_failed_lookup_in_a_setup_turn_is_recorded(settings):
    agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
    real = agent.registry.run
    turn = {"n": 0}

    def fail_during_setup(tool, query):
        result = real(tool, query)
        if turn["n"] == 0:
            result.ok, result.results, result.error = False, [], "doc_search failed: test"
        return result

    def count_turns(thread, question, on_event=None, _ask=agent.ask):
        state = _ask(thread, question, on_event)
        turn["n"] += 1
        return state

    agent.registry.run = fail_during_setup
    agent.ask = count_turns
    row = quality.run_case(agent, {"id": "fu", "setup": ["What is an MES?"], "ask": "How does it connect to the ERP?",
                                   "expect_docs": []}, "t")
    assert not row["lookups_ok"]


def test_judge_only_and_resume_cannot_be_combined(tmp_path):
    with pytest.raises(SystemExit) as exc:
        quality.main(["--judge-only", "--resume", str(tmp_path / "run.partial.jsonl")])
    assert exc.value.code == 2


def test_trace_shows_invented_citation_numbers(capsys):
    from research_agent.cli import print_event
    check = {"action": "dropped", "cited": [1], "invented": [999], "kept": [1], "claim": "LangGraph is a library."}
    print_event("responder", {"citation_checks": [check]})
    assert "999" in capsys.readouterr().out


def test_resume_requires_recorded_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("RA_EXTRA_DOCS", "")
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    partial = tmp_path / "run.partial.jsonl"
    header = {"llm": "heuristic", "verify_arg": "lexical", "limit": 1, "label": "", "judge_check": None}
    partial.write_text(json.dumps(header) + "\n")
    with pytest.raises(SystemExit) as exc:
        quality.main(["--resume", str(partial)])
    assert exc.value.code == 2


def test_conversation_eval_fails_a_research_turn_whose_lookups_all_failed(tmp_path):
    from eval.run_eval import eval_conversations
    settings = Settings(offline=True, llm_mode="heuristic", retrieval="bm25", max_iterations=1,
                        fail_tools=frozenset({"doc_search"}), db_path=str(tmp_path / "c.sqlite"))
    agent = ResearchAgent(settings, checkpointer=open_checkpointer(settings.db_path))
    passed, total, failures = eval_conversations(
        [{"name": "x", "turns": [{"ask": "What is LangGraph?", "route": "research"}]}], agent)
    assert passed == 0 and failures


def test_a_case_can_accept_either_of_two_sections_but_not_a_third():
    from eval.run_eval import finds_wanted
    case = {"expect_doc": ["patterns.md#tool-design", "patterns.md#failure-handling"]}
    assert finds_wanted(case, ["kb/patterns.md#tool-design"])
    assert finds_wanted(case, ["kb/patterns.md#failure-handling"])
    assert not finds_wanted(case, ["kb/patterns.md#memory"])
    assert not finds_wanted(case, ["kb/patterns.md#tool-design-1", "kb/old-patterns.md#tool-design"])


def test_resume_rejects_changed_passages_at_the_same_path(monkeypatch, tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    doc = kb / "notes.md"
    doc.write_text("LangGraph runs a graph.")
    monkeypatch.setenv("RA_KB_DIR", str(kb))
    monkeypatch.setenv("RA_RETRIEVAL", "bm25")
    monkeypatch.setenv("RA_VERIFY", "off")
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    with monkeypatch.context() as m:
        def stopped(*args):
            raise TimeoutError
        m.setattr(quality, "run_case", stopped)
        with pytest.raises(TimeoutError):
            quality.main(["--llm", "heuristic", "--limit", "1"])
    partial, = tmp_path.glob("*.partial.jsonl")
    doc.write_text("LangGraph now has different evidence.")
    with pytest.raises(SystemExit) as exc:
        quality.main(["--resume", str(partial)])
    assert exc.value.code == 2
    assert partial.exists()


def test_quality_rejects_requested_hybrid_if_embedder_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("RA_RETRIEVAL", "hybrid")
    monkeypatch.setenv("RA_VERIFY", "off")
    monkeypatch.setattr(quality, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(quality.OllamaReasoner, "available", staticmethod(lambda *a: (False, "offline")))
    monkeypatch.setattr("research_agent.tools.embedder_available", lambda *a: (False, "offline"))
    assert quality.main(["--llm", "heuristic", "--limit", "1"]) != 0
    assert not list(tmp_path.glob("*.json"))
